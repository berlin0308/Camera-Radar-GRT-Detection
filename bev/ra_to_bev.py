"""C+R-RA input (Protocol v4 Amendment A, docs/designs/v4-ra-freeze.md): a range-azimuth magnitude map of the radar frame GRT sees. No CFAR, no learning, no Doppler.

Chain (constants frozen in configs/ra_freeze.yaml; its sha256 goes into every output's meta.json):
  IQ (64 chirps x 3 TX x 4 RX x 256 samples) -> xwr AWR1843Boost(window=True) range-Doppler FFT (Hann) -> zero-padded elevation (8) x azimuth (128) FFT
  -> power = sum over ALL Doppler bins and ALL elevation bins of |.|^2 -> [128 azimuth bins, 256 range bins] -> dB = 10 log10(power + 1)
  -> u8 = round(255 clip((dB - db_lo) / (db_hi - db_lo), 0, 1)), the same radar frame and the same radar degradation (augment/radar_degrade) as the GRT and CFAR paths.
Azimuth bin k is the angle arcsin(u_k), u_k = -1 + 2k / 127 (xwr PointCloud's mapping, half-wavelength spacing); BEV azimuth = that angle in degrees (az-sign -1 of the CFAR path),
so `to_polar` resamples the 128 bins linearly in u = sin(angle) onto the 1024-bin polar grid (az = -90 + 180 i / 1023) that GRT's probability map uses; range bin = native range bin, bin 0 zero.

Capstone baseline only. Never copy this into the CP project repo (CLAUDE.md rule 5).

  envs/cfar/bin/python bev/ra_to_bev.py --stats --traces <train traces>                       # percentiles of dB on clean training frames (sets db_lo / db_hi once)
  envs/cfar/bin/python bev/ra_to_bev.py --rows rows.npy --degrade rain_s2 --out <dir> --jobs 12 --traces outdoor/fifth      # <dir>/<trace>/{ra.npy, rows.npy, meta.json}
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
FREEZE = REPO / "configs/ra_freeze.yaml"
N_AZ_OUT, N_RNG, AZ_BINS, EL_BINS = 1024, 256, 128, 8


def freeze() -> tuple:
    raw = FREEZE.read_bytes()
    return yaml.safe_load(raw), hashlib.sha256(raw).hexdigest()


def quantise(power: np.ndarray, cfg: dict) -> np.ndarray:
    """power [..., 128, 256] (sum of |.|^2) -> uint8 of the normalised dB."""
    db = 10.0 * np.log10(power.astype(np.float64) + cfg["db_offset"])
    return np.rint(255.0 * np.clip((db - cfg["db_lo"]) / (cfg["db_hi"] - cfg["db_lo"]), 0.0, 1.0)).astype(np.uint8)


def to_polar(ra_u8: np.ndarray) -> np.ndarray:
    """uint8 [128, 256] (azimuth bin, range bin) -> float32 [1024, 256] in [0, 1] on GRT's polar grid; linear in sin(angle); range bin 0 = 0."""
    az = -90.0 + 180.0 * np.arange(N_AZ_OUT) / (N_AZ_OUT - 1)
    u = np.sin(np.deg2rad(az))                                   # in [-1, 1]
    kf = (u + 1.0) / 2.0 * (AZ_BINS - 1)
    k0 = np.clip(np.floor(kf).astype(int), 0, AZ_BINS - 2)
    w = (kf - k0)[:, None].astype(np.float32)
    x = ra_u8.astype(np.float32) / 255.0
    out = (1.0 - w) * x[k0] + w * x[k0 + 1]
    out[:, 0] = 0.0
    return out


def make_ra():
    import jax
    from jax import numpy as jnp
    from xwr.rsp import jax as rsp
    proc = rsp.AWR1843Boost(window=True, size={"elevation": EL_BINS, "azimuth": AZ_BINS})

    @jax.jit
    def ra_power(iq):                                            # complex [B, 64, 3, 4, 256] -> [B, 128, 256]
        rd = proc.doppler_range(iq)
        ea = jnp.abs(proc.elevation_azimuth(rd))                 # [B, d, el, az, r]
        return jnp.sum(ea ** 2, axis=(1, 2))
    return ra_power


def shard(args, radar, frames, rts, out: Path, lo: int, hi: int, cfg: dict) -> None:
    from jax import numpy as jnp
    from augment.radar_degrade import degradation_of
    from bev.cfar_to_bev import read_iq
    degrade = degradation_of(args.degrade)
    res = json.load(open(Path(args.data) / "iq1m" / args.traces[0] / "radar/radar.json"))["range_resolution"]
    ra = make_ra()
    chunks = []
    for s0 in range(lo, hi, args.batch):
        fr = frames[s0:min(s0 + args.batch, hi)]
        iq = read_iq(radar, fr, degrade, res, rts[s0:min(s0 + args.batch, hi)])
        n = len(fr)
        if n < args.batch:
            iq = np.concatenate([iq, np.zeros((args.batch - n,) + iq.shape[1:], iq.dtype)])
        p = np.asarray(ra(jnp.asarray(iq)))[:n]
        chunks.append(p if args.stats else quantise(p, cfg))
        if args.shard == 0 and (s0 - lo) % (args.batch * 100) == 0:
            print(f"worker 0: {s0 - lo}/{hi - lo} frames", flush=True)
    np.save(out / f"ra.{args.shard}.npy", np.concatenate(chunks))


def run(args, trace: str, cfg: dict, sha: str) -> None:
    from bev.cfar_to_bev import radar_frames
    rows = np.load(args.rows)
    radar, gt_idx, _, _, _ = radar_frames(trace, 1)
    frames = gt_idx[rows]
    rts = radar.metadata.timestamps[frames]
    out = Path(args.out) / trace
    if args.shard is not None:
        bounds = np.linspace(0, len(frames), args.jobs + 1).astype(int)
        shard(args, radar, frames, rts, out, bounds[args.shard], bounds[args.shard + 1], cfg)
        return
    if (out / "rows.npy").exists():
        assert np.array_equal(np.load(out / "rows.npy"), rows), f"{out}: finished with other rows"
        print(f"{out}: finished, skipping")
        return
    out.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    n = max(1, min(args.jobs, len(frames) // args.batch))
    threads = max(1, (os.cpu_count() or 2) // 2 // n)
    env = os.environ | {"JAX_PLATFORMS": "cpu", "XLA_FLAGS": f"--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads={threads}",
                        "OMP_NUM_THREADS": str(threads), "OPENBLAS_NUM_THREADS": str(threads)}
    ws = [subprocess.Popen([sys.executable, __file__, "--traces", trace, "--out", args.out, "--batch", str(args.batch), "--jobs", str(n), "--rows", args.rows,
                            "--data", args.data, *(["--degrade", args.degrade] if args.degrade else []), *(["--stats"] if args.stats else []), "--shard", str(k)],
                           env=env, preexec_fn=lambda: os.nice(10)) for k in range(n)]
    if any(w.wait() for w in ws):
        raise RuntimeError(f"{trace}: an RA worker failed")
    parts = [np.load(out / f"ra.{k}.npy") for k in range(n)]
    ra = np.concatenate(parts)
    assert len(ra) == len(frames), (len(ra), len(frames))
    for k in range(n):
        (out / f"ra.{k}.npy").unlink()
    if args.stats:
        db = 10.0 * np.log10(ra.astype(np.float64) + cfg["db_offset"])
        np.save(out / "db_percentiles.npy", np.percentile(db, [0.1, 1, 5, 25, 50, 75, 95, 99, 99.9, 99.99]))
        print(f"{trace}: dB percentiles (0.1 1 5 25 50 75 95 99 99.9 99.99) {np.round(np.percentile(db, [0.1, 1, 5, 25, 50, 75, 95, 99, 99.9, 99.99]), 2)}", flush=True)
        return
    np.save(out / "ra.npy", ra)
    json.dump({"trace": trace, "rows": int(len(rows)), "degrade": args.degrade, "freeze_sha256": sha, "shape": list(ra.shape[1:]), "dtype": "uint8",
               "commit": subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()}, open(out / "meta.json", "w"), indent=1)
    tmp = out / f".rows.{os.getpid()}.npy"
    np.save(tmp, rows)
    os.replace(tmp, out / "rows.npy")
    print(f"{trace}: {len(rows)} rows in {time.perf_counter() - start:.0f}s with {n} workers -> {out}", flush=True)


def main() -> None:
    from fusion.dev_split import refuse_final
    from iq1m_paths import DATA
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--traces", nargs="+", required=True)
    p.add_argument("--rows", required=True, help=".npy of GT rows")
    p.add_argument("--out", required=True, help="outside $IQ1M_DATA/cache")
    p.add_argument("--degrade", help="radar variant, e.g. rain_s2; `clean` or none = no degradation")
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--stats", action="store_true", help="write dB percentiles of the sampled rows instead of the cache (db_lo / db_hi are read from them once)")
    p.add_argument("--data", default=str(DATA), help=argparse.SUPPRESS)
    p.add_argument("--shard", type=int, help=argparse.SUPPRESS)
    args = p.parse_args()
    if Path(args.out).resolve().is_relative_to((Path(DATA) / "cache").resolve()):
        p.error("--out must be outside the formal caches")
    cfg, sha = freeze()
    for t in args.traces:
        refuse_final(t)
        run(args, t, cfg, sha)


if __name__ == "__main__":
    main()
