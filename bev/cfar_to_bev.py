"""Classical radar baseline R_CFAR: xwr's CFAR-CASO + angle-FFT point cloud -> GRT polar BEV.

Uses the RadarML group's own TI radar library (`xwr.rsp.jax`, the same package GRT depends on),
with its default detector parameters (no tuning on our data):
  IQ (64 chirps x 3 TX x 4 RX x 256 samples) -> range-Doppler FFT (Hann) -> CFARCASO detection
  on the non-coherently summed range-Doppler map -> per detection, argmax over a zero-padded
  elevation x azimuth FFT (arcsin angle mapping, xwr.rsp.jax.PointCloud) -> points ->
  horizontal range + azimuth -> the same 1024 x 256 polar grid as GT / R_GRT.
No height filter: with 2 elevation rows the radar's elevation estimate is too coarse to
reproduce the LiDAR height band; this favours GT-mismatching clutter and is noted in results.

Capstone baseline only (R (classical) column). Never copy this into the CP project repo.

Runs in its own env (CPU jax; not in the GRT env), split over --jobs worker processes that each
write their own slice of the same output file (~6.6 frames/s per worker):
  $CAPSTONE_ROOT/envs/cfar/bin/python bev/cfar_to_bev.py --check-sign 400 --traces outdoor/fifth
  $CAPSTONE_ROOT/envs/cfar/bin/python bev/cfar_to_bev.py --az-sign -1 --jobs 12 --traces outdoor/fifth
Protocol v3.1 (docs/designs/baselines-clean-split.md): --degrade <variant> applies augment.radar_degrade to the raw I/Q first, as bev/radar_degraded.py does for GRT; the
detector is unchanged. --every N keeps every Nth GT row. Either needs --out, outside $IQ1M_DATA/cache, and a finished ts.npy is skipped.
Protocol v4 (docs/experiments.md): --meta --rows rows.npy --sweeps 5 keeps every detection's power, Doppler and SNR for the rows' radar frames and the 4 before
them (per radar frame, not accumulated: bev/cfar_sweeps.py ego-compensates and accumulates them with the trace's `_radar/pose.npz`).
Output (same layout as the other caches): data/cache/radar_bev/cfar/<trace>/{occ,ts}.npy, meta.json
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import jax
import numpy as np
from jax import numpy as jnp
from roverd.sensors import XWRRadar
from xwr.rsp import iq_from_iiqq
from xwr.rsp import jax as rsp

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from augment.radar_degrade import degrade_frame, degradation_of  # noqa: E402
from fusion.dev_split import refuse_final  # noqa: E402
from iq1m_paths import DATA  # noqa: E402  (IQ1M_DATA selects the data root)
N_AZ, N_RNG = 1024, 256
EL_SIZE, AZ_SIZE = 8, 128


def make_detector(range_res: float, doppler_res: float, meta: bool = False):
    """meta=False: detect(iq) -> (mask [B, r, d], xyzv [B, r, d, 4]), as always. meta=True (protocol v4, docs/experiments.md): detect(iq) -> (mask, xyzv, power, snr),
    power [B, r, d] = CFARCASO's own range-Doppler spectrum for detection (sum over the antenna array of |.|^2, plus 1; amplitude units of xwr's FFT),
    snr [B, r, d] its signal to noise ratio. The mask and xyzv are the same arrays in both modes."""
    proc = rsp.AWR1843Boost(window=True, size={"elevation": EL_SIZE, "azimuth": AZ_SIZE})
    cfar = rsp.CFARCASO()
    pc = rsp.PointCloud(range_res, doppler_res, angle_fov=(90.0, 90.0),
                        angle_size=(EL_SIZE, AZ_SIZE))

    @jax.jit
    def detect(iq):  # complex [B, 64, 3, 4, 256] -> (mask [B, r, d], xyzv [B, r, d, 4])
        rd = proc.doppler_range(iq)  # [B, d, tx, rx, r]
        mask = jax.vmap(lambda x: cfar(jnp.abs(x))[0])(rd)
        ea = jnp.abs(proc.elevation_azimuth(rd))  # [B, d, el, az, r]
        return jax.vmap(pc)(ea, mask)

    @jax.jit
    def detect_meta(iq):
        rd = proc.doppler_range(iq)
        mask, power, snr = jax.vmap(lambda x: cfar(jnp.abs(x)))(rd)
        ea = jnp.abs(proc.elevation_azimuth(rd))
        m, xyzv = jax.vmap(pc)(ea, mask)
        return m, xyzv, power, snr

    return detect_meta if meta else detect


def read_iq(radar, idx, degrade=None, res=None, ts=None) -> np.ndarray:
    iq = [np.asarray(iq_from_iiqq(radar[int(i)].iq[0, 0])) for i in idx]
    if degrade is not None:
        iq = [degrade_frame(degrade, x, res, t) for x, t in zip(iq, ts)]
    return np.stack(iq)


def to_bev(mask: np.ndarray, xyzv: np.ndarray, res: float, az_sign: float) -> np.ndarray:
    pts = xyzv[mask]
    occ = np.zeros((N_AZ, N_RNG), dtype=bool)
    if len(pts) == 0:
        return occ
    r = np.hypot(pts[:, 0], pts[:, 1])
    az = az_sign * np.degrees(np.arctan2(pts[:, 1], pts[:, 0]))  # BEV: negative = left
    ir = np.floor(r / res).astype(int)
    ia = np.rint((az + 90.0) / 180.0 * (N_AZ - 1)).astype(int)
    ok = (ir > 0) & (ir < N_RNG) & (ia >= 0) & (ia < N_AZ)
    occ[ia[ok], ir[ok]] = True
    return occ


def radar_frames(trace: str, every: int = 1):
    refuse_final(trace)
    radar = XWRRadar(str(DATA / "iq1m" / trace / "radar"))
    gt_ts = np.load(DATA / "cache/lidar_bev/clean" / trace / "ts.npy")
    idx = np.searchsorted(radar.metadata.timestamps, gt_ts)
    if not np.array_equal(radar.metadata.timestamps[np.clip(idx, 0, None)], gt_ts):
        raise ValueError(f"{trace}: GT timestamps not found among radar frames")
    info = json.load(open(DATA / "iq1m" / trace / "radar/radar.json"))
    idx, gt_ts = idx[::every], gt_ts[::every]
    return radar, idx, gt_ts, info["range_resolution"], info["doppler_resolution"]


def check_sign(trace: str, n: int) -> None:
    """Which azimuth sign lines CFAR points up with GT? Share of CFAR cells within 3 bins of GT."""
    radar, idx, _, res, dres = radar_frames(trace)
    detect = make_detector(res, dres)
    gt_path = DATA / "cache/lidar_bev/clean" / trace / "occ.npy"
    gt_all = np.load(gt_path, mmap_mode="r")
    k = np.ones(7, dtype=np.uint8)
    hits = {+1.0: [], -1.0: []}
    for f in np.linspace(0, len(idx) - 1, n).astype(int):
        mask, xyzv = map(np.asarray, detect(jnp.asarray(read_iq(radar, [idx[f]]))))
        mask, xyzv = mask[0], xyzv[0]
        gt = np.unpackbits(np.asarray(gt_all[f]), axis=-1, count=N_RNG)
        # dilate GT by ±3 cells in both axes (separable box)
        near = np.apply_along_axis(lambda v: np.convolve(v, k, "same"), 0, gt)
        near = np.apply_along_axis(lambda v: np.convolve(v, k, "same"), 1, near) > 0
        for s in hits:
            occ = to_bev(mask, xyzv, res, s)
            if occ.any():
                hits[s].append(near[occ].mean())
    for s, v in hits.items():
        print(f"az_sign {s:+.0f}: {np.mean(v):.3f} of CFAR cells lie within 3 cells of GT "
              f"({len(v)} frames)")


META_COLS = ("x", "y", "z", "power_db", "doppler", "snr")   # per detection; x forward, y left (BEV: negative azimuth = left), metres; Doppler m/s


def meta_frames(rows: np.ndarray, gt_idx: np.ndarray, sweeps: int) -> np.ndarray:
    """Radar frames a set of GT rows needs: the row's own radar frame and the previous sweeps - 1 (consecutive radar frames, as the official
    Simple-BEV radar sweeps are consecutive sweeps), sorted, unique, not below 0."""
    f = gt_idx[rows][:, None] - np.arange(sweeps)[None]
    return np.unique(f[f >= 0])


def meta_shard(args, radar, frames, rts, res, dres, out: Path, lo: int, hi: int) -> None:
    """One worker's contiguous slice of `frames`: detections with meta, to dets.<k>.npy / offs.<k>.npy."""
    degrade = degradation_of(args.degrade)
    detect = make_detector(res, dres, meta=True)
    chunks, counts = [], []
    for s0 in range(lo, hi, args.batch):
        fr = frames[s0:min(s0 + args.batch, hi)]
        iq = read_iq(radar, fr, degrade, res, rts[s0:min(s0 + args.batch, hi)])
        if len(fr) < args.batch:  # pad the last batch: one compiled shape only
            iq = np.concatenate([iq, np.zeros((args.batch - len(fr),) + iq.shape[1:], iq.dtype)])
        mask, xyzv, power, snr = map(np.asarray, detect(jnp.asarray(iq)))
        for b in range(len(fr)):
            m = mask[b]
            d = np.concatenate([xyzv[b][m][:, :3], 10 * np.log10(power[b][m])[:, None], xyzv[b][m][:, 3:4], snr[b][m][:, None]], axis=1).astype(np.float32)
            chunks.append(d)
            counts.append(len(d))
        if args.shard == 0 and (s0 - lo) % (args.batch * 100) == 0:
            print(f"worker 0: {s0 - lo}/{hi - lo} frames", flush=True)
    np.save(out / f"dets.{args.shard}.npy", np.concatenate(chunks) if chunks else np.zeros((0, len(META_COLS)), np.float32))
    np.save(out / f"counts.{args.shard}.npy", np.asarray(counts, np.int64))


def run_meta(args, trace: str) -> None:
    """Protocol v4 CFAR input: for the GT rows in --rows (an .npy file), detections WITH meta (power, Doppler, SNR) of the rows' radar frames and the previous
    --sweeps - 1 frames, one record per radar frame, in <out>/<trace>/{frames,rts,offs,dets,rows}.npy + meta.json (rows.npy last = finished). The detector is
    make_detector's, with the radar degradation of augment/radar_degrade as --degrade; frames are not accumulated here (bev/cfar_sweeps.py does that)."""
    rows = np.load(args.rows)
    radar, gt_idx, _, res, dres = radar_frames(trace, 1)
    frames = meta_frames(rows, gt_idx, args.sweeps)
    rts = radar.metadata.timestamps[frames]
    out = Path(args.out) / trace
    if args.shard is not None:
        n = args.jobs
        bounds = np.linspace(0, len(frames), n + 1).astype(int)
        meta_shard(args, radar, frames, rts, res, dres, out, bounds[args.shard], bounds[args.shard + 1])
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
    ws = [subprocess.Popen([sys.executable, __file__, "--traces", trace, "--az-sign", str(args.az_sign), "--out", args.out, "--batch", str(args.batch), "--jobs", str(n),
                            "--rows", args.rows, "--sweeps", str(args.sweeps), "--meta", *(["--degrade", args.degrade] if args.degrade else []), "--shard", str(k)],
                           env=env, preexec_fn=lambda: os.nice(10)) for k in range(n)]
    if any(w.wait() for w in ws):
        raise RuntimeError(f"{trace}: a CFAR meta worker failed")
    dets, counts = [], []
    for k in range(n):
        dets.append(np.load(out / f"dets.{k}.npy"))
        counts.append(np.load(out / f"counts.{k}.npy"))
    counts = np.concatenate(counts)
    assert len(counts) == len(frames), (len(counts), len(frames))
    np.save(out / "dets.npy", np.concatenate(dets))
    np.save(out / "offs.npy", np.concatenate([[0], np.cumsum(counts)]).astype(np.int64))
    np.save(out / "frames.npy", frames)
    np.save(out / "rts.npy", rts)
    for k in range(n):
        (out / f"dets.{k}.npy").unlink()
        (out / f"counts.{k}.npy").unlink()
    json.dump({"trace": trace, "frames": int(len(frames)), "rows": int(len(rows)), "sweeps": args.sweeps, "az_sign": args.az_sign, "degrade": args.degrade, "columns": META_COLS,
               "power": "10 log10 of CFARCASO's spectrum for detection (sum |.|^2 over antennas + 1)", "detector": "xwr.rsp.jax CFARCASO() defaults + PointCloud argmax AoA",
               "commit": subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()}, open(out / "meta.json", "w"), indent=1)
    tmp = out / f".rows.{os.getpid()}.npy"
    np.save(tmp, rows)
    os.replace(tmp, out / "rows.npy")
    print(f"{trace}: {len(frames)} radar frames ({len(rows)} rows x {args.sweeps} sweeps) in {time.perf_counter() - start:.0f}s with {n} workers, "
          f"median {int(np.median(counts))} detections/frame -> {out}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--traces", nargs="+", required=True)
    p.add_argument("--az-sign", type=float, choices=[-1.0, 1.0])
    p.add_argument("--check-sign", type=int, metavar="N", help="only compare signs on N frames")
    p.add_argument("--out", default=str(DATA / "cache/radar_bev/cfar"))
    p.add_argument("--batch", type=int, default=8, help="frames per jit call (vmap)")
    p.add_argument("--jobs", type=int, default=1, help="worker processes per trace")
    p.add_argument("--shard", type=int, help=argparse.SUPPRESS)  # internal: worker index
    p.add_argument("--degrade", help="radar variant, e.g. rain_s2; `clean` means none")
    p.add_argument("--every", type=int, default=1, help="keep every Nth GT row")
    p.add_argument("--meta", action="store_true", help="protocol v4: detections with power / Doppler / SNR of --rows' radar frames and the previous --sweeps - 1 (needs --out, --rows)")
    p.add_argument("--rows", help="--meta: .npy of GT rows")
    p.add_argument("--sweeps", type=int, default=5, help="--meta: radar frames per row (the official Simple-BEV nsweeps)")
    args = p.parse_args()
    if args.meta:
        if not args.rows or args.out == str(DATA / "cache/radar_bev/cfar") or Path(args.out).resolve().is_relative_to((DATA / "cache").resolve()):
            p.error("--meta needs --rows and --out outside the formal caches")
        for t in args.traces:
            run_meta(args, t)
        return
    guarded = args.degrade is not None or args.every != 1
    if guarded:
        if args.out == str(DATA / "cache/radar_bev/cfar") or Path(args.out).resolve().is_relative_to((DATA / "cache").resolve()):
            p.error("--degrade / --every need --out outside the formal caches")
    if args.check_sign:
        for t in args.traces:
            check_sign(t, args.check_sign)
        return
    if args.az_sign is None:
        p.error("--az-sign is required (run --check-sign first)")
    commit = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"],
                            capture_output=True, text=True).stdout.strip()
    for t in args.traces:
        radar, idx, ts, res, dres = radar_frames(t, args.every)
        out = Path(args.out) / t
        if args.shard is not None:  # worker: fill one contiguous slice of the shared file
            run_shard(args, radar, idx, ts, res, dres, out)
            continue
        if guarded and (out / "ts.npy").exists():
            print(f"{out}: finished, skipping")
            continue
        out.mkdir(parents=True, exist_ok=True)
        (out / "ts.npy").unlink(missing_ok=True)  # ts.npy marks a finished cache
        np.lib.format.open_memmap(out / "occ.npy", "w+", np.uint8, (len(idx), N_AZ, 32)).flush()
        start = time.perf_counter()
        # Shared server: each worker gets an equal share of at most half the cores (XLA would
        # otherwise spawn a thread per core in every worker; 12 workers hit load 257 on 9/25),
        # and workers run at low priority.
        threads = max(1, (os.cpu_count() or 2) // 2 // args.jobs)
        env = os.environ | {
            "JAX_PLATFORMS": "cpu",
            "XLA_FLAGS": f"--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads={threads}",
            "OMP_NUM_THREADS": str(threads), "OPENBLAS_NUM_THREADS": str(threads)}
        workers = [subprocess.Popen(
            [sys.executable, __file__, "--traces", t, "--az-sign", str(args.az_sign),
             "--out", args.out, "--batch", str(args.batch), "--jobs", str(args.jobs),
             "--every", str(args.every), *(["--degrade", args.degrade] if args.degrade else []),
             "--shard", str(k)], env=env, preexec_fn=lambda: os.nice(10))
            for k in range(args.jobs)]
        if any(w.wait() for w in workers):
            raise RuntimeError(f"{t}: a CFAR worker failed")
        npts = np.concatenate([np.load(out / f"num_detections.{k}.npy") for k in range(args.jobs)])
        for k in range(args.jobs):
            (out / f"num_detections.{k}.npy").unlink()
        np.save(out / "num_detections.npy", npts)
        json.dump({"trace": t, "frames": int(len(idx)), "az_sign": args.az_sign,
                   "detector": "xwr.rsp.jax CFARCASO() defaults + PointCloud argmax AoA",
                   "fft_size": {"elevation": EL_SIZE, "azimuth": AZ_SIZE}, "window": "hann",
                   "height_filter": None, "jobs": args.jobs, "commit": commit, "degrade": args.degrade, "every": args.every},
                  open(out / "meta.json", "w"), indent=2)
        np.save(out / "ts.npy", ts)
        print(f"{t}: {len(idx)} frames in {time.perf_counter() - start:.0f}s with {args.jobs} "
              f"workers, median {int(np.median(npts))} detections/frame -> {out}")


def run_shard(args, radar, idx, ts, res, dres, out: Path) -> None:
    degrade = degradation_of(args.degrade)
    bounds = np.linspace(0, len(idx), args.jobs + 1).astype(int)
    lo, hi = bounds[args.shard], bounds[args.shard + 1]
    detect = make_detector(res, dres)
    occ = np.load(out / "occ.npy", mmap_mode="r+")
    npts = np.zeros(hi - lo, dtype=np.int32)
    start = time.perf_counter()
    for s0 in range(lo, hi, args.batch):
        chunk = idx[s0:min(s0 + args.batch, hi)]
        iq = read_iq(radar, chunk, degrade, res, ts[s0:min(s0 + args.batch, hi)])
        if len(chunk) < args.batch:  # pad the last batch: one compiled shape only
            iq = np.concatenate([iq, np.zeros((args.batch - len(chunk),) + iq.shape[1:],
                                              iq.dtype)])
        masks, xyzvs = map(np.asarray, detect(jnp.asarray(iq)))
        for b in range(len(chunk)):
            occ[s0 + b] = np.packbits(to_bev(masks[b], xyzvs[b], res, args.az_sign), axis=-1)
            npts[s0 - lo + b] = int(masks[b].sum())
        if args.shard == 0 and (s0 - lo) % (args.batch * 200) == 0:
            done = s0 - lo
            eta = (hi - lo - done) / max(done, 1) * (time.perf_counter() - start)
            print(f"worker 0: {done}/{hi - lo} frames, ETA {eta / 60:.0f} min", flush=True)
    occ.flush()
    np.save(out / f"num_detections.{args.shard}.npy", npts)

if __name__ == "__main__":
    main()
