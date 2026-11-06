# NOT FOR THE OSHKOSH DELIVERABLE: uses CC BY-NC 4.0 code (third_party/LiDAR_fog_sim)
"""Filtered LiDAR BEV + observability maps for the availability-aware fusion (plan 2026-10-03).

For every GT row of a trace and every requested variant, from the *same* degraded range image:
  occ.npy     packed bool [N, 1024, 32]   GRT's BEV occupancy (nrdk.roverd.Occupancy2D re-implemented;
                                         with --no-filter it must equal the cached export bit for bit)
  obs.npy     uint8 [N, 256, 64]          `traversed`: fraction (x255) of the beams that cross the BEV
                                         height band at that range whose return lies beyond it, i.e. the
                                         ray passed through the cell. 0 = the LiDAR cannot vouch for it.
  ground.npy  uint8 [N, 3, 256]           [0] `ground_ok`: fraction of the steep downward beams whose
                                         return is at the expected ground range (0 = window blocked or
                                         medium opaque); [1] `ground_drop`: median ground_ok of the
                                         previous 2 s minus now (the sector returned a moment ago);
                                         [2] `reach`: horizontal range (x255 / 22.4 m) that 2% of all
                                         beams of the column still return from (how far the LiDAR sees
                                         in this direction: a wall, the smoke, or nothing = 0)
Coarse grids: 4 BEV azimuth columns x 4 range bins per cell. An empty BEV cell is "free" only if it was
traversed; without this the fusion heads read a blocked sector as free space (docs/experiments.md 10/02).

Pipeline per frame: staggered range image -> weather (augment/lidar_weather.py, same seed as the export)
-> outlier filter (augment/lidar_filter.py) -> destagger -> mud sector (augment/lidar_corrupt.py) ->
projection. Output variants are named f_<variant> (filtered); rows / timestamps come from the clean cache.

  python bev/lidar_observability.py --trace outdoor/fifth --variants clean rain:1 smoke:4 mud:2 --jobs 8
  python bev/lidar_observability.py --trace outdoor/fifth --variants clean rain:3 mud:2 --no-filter \
      --check --limit 300          # verification against the cached BEVs, writes nothing
Variants `hsmoke:<level>` (10/08, P2.4) use the mismatched Hahner et al. fog simulator at the smoke level's alpha instead of
augment/lidar_weather.py (augment/lidar_fog_hahner.py, CC BY-NC research code, imported only for these variants; CLAUDE.md
rule 11), with the frame's reflectivity image (`lidar/rfl`).
`--entropy` (10/08, B1 baseline) adds `entropy.npy` uint8 [N, 256] to finished <prefix><variant> caches: the local
Shannon entropy (bev/entropy.py, 16 x 16 blocks, bits x 32) of the same range image that makes the BEV (after
weather, filter and mud sector; range in 0.1 m steps, 8-bit, 0 = no return), all beams, per coarse azimuth cell.
"""
import argparse
import json
import os
import sys
import time

os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "1"  # one thread per pool worker (shared server)
from multiprocessing import Pool
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import yaml  # noqa: E402
from ouster.sdk import client  # noqa: E402

from augment.lidar_corrupt import sector_mask  # noqa: E402
from augment.lidar_filter import filter_config, keep_mask  # noqa: E402
from augment.lidar_weather import LidarWeather  # noqa: E402
from bev.entropy import SCALE as ENT_SCALE, column_entropy  # noqa: E402
from fusion.dev_split import refuse_final  # noqa: E402
from detect.iq1m_lidar import LidarFrames  # noqa: E402
from iq1m_paths import DATA  # noqa: E402

N_AZ, N_RNG = 1024, 256
CA, CR = 4, 4                     # coarse cell = 4 azimuth columns x 4 range bins
Z_MIN, Z_MAX, CROP_EL, CROP_AZ = -0.3, 0.6, 0.4, 0.25   # the occ2d checkpoint's Occupancy2D arguments
GROUND_EL_DEG = -12.0             # beams below this must hit the ground (detect/iq1m_lidar.py)
GROUND_TOL = (0.6, 1.5)           # accepted return range / expected ground range
DROP_WINDOW_S = 2.0
REACH_Q = 0.98                    # reach = range exceeded by 2% of the column's beams
CFG = yaml.safe_load(open(REPO / "configs/degradation.yaml"))


def variant_name(v: str) -> str:
    return "clean" if v == "clean" else v.replace(":", "_s")


class Projector:
    def __init__(self, trace: str) -> None:
        self.lf = LidarFrames(trace, with_rfl=False)
        self.res = json.load(open(DATA / "iq1m" / trace / "radar/radar.json"))["range_resolution"]
        n_el, n_az = len(self.lf.alt), self.lf.meta.format.columns_per_frame
        e, a = int(CROP_EL * n_el), int(CROP_AZ * n_az)
        self.el, self.az = slice(e, n_el - e), slice(a, n_az - a)
        alt = self.lf.alt[self.el]
        self.sin, self.cos = np.sin(alt)[:, None], np.cos(alt)[:, None]
        rho = (np.arange(N_RNG // CR) * CR + CR / 2) * self.res          # coarse range centres
        z = np.tan(alt)[:, None] * rho[None]
        self.in_band = ((z >= Z_MIN) & (z <= Z_MAX)).astype(np.float32)  # [beams, coarse range]
        self.rho = rho
        self.ground = np.flatnonzero(self.lf.alt < np.radians(GROUND_EL_DEG))
        self.height = self.lf.ground_height()
        self.r_ground = (self.height / np.sin(-self.lf.alt[self.ground]))[:, None]

    def __call__(self, d_mm: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Destaggered range image [beams, columns] (mm) -> occ bool [1024, 256], traversed [256, 64],
        [ground_ok, reach] [2, 256] (all float 0..1)."""
        x = d_mm[self.el, self.az] * 1e-3                       # float64, as nrdk
        z, r = self.sin * x, self.cos * x
        rz = r.copy()
        rz[(z > Z_MAX) | (z < Z_MIN)] = 0
        b = (rz // self.res).astype(np.uint16)
        b[b >= N_RNG] = 0
        occ = np.zeros((N_AZ, N_RNG), dtype=bool)
        occ[np.arange(N_AZ)[None, :].repeat(b.shape[0], 0), b] = True
        occ[:, 0] = False
        beyond = (r[:, :, None] > self.rho[None, None, :]).astype(np.float32)     # [beams, 1024, 64]
        trav = np.einsum("bk,bak->ak", self.in_band, beyond) / np.maximum(self.in_band.sum(0), 1.0)[None]
        trav = trav.reshape(N_AZ // CA, CA, -1).mean(1)
        g = d_mm[self.ground][:, self.az] * 1e-3
        ok = (g > GROUND_TOL[0] * self.r_ground) & (g < GROUND_TOL[1] * self.r_ground)
        full = np.cos(self.lf.alt)[:, None] * d_mm[:, self.az] * 1e-3                 # every beam
        reach = np.quantile(full.reshape(len(full), N_AZ // CA, CA).transpose(1, 0, 2).reshape(N_AZ // CA, -1),
                            REACH_Q, axis=1)
        return occ, trav, np.stack([ok.mean(0).reshape(N_AZ // CA, CA).mean(1),
                                    np.clip(reach / (N_RNG * self.res), 0, 1)])


def make_weather(variants) -> dict:
    out = {}
    for v in variants:
        cond, level = v.split(":")[0], (int(v.split(":")[1]) if ":" in v else 0)
        if cond == "hsmoke":
            from augment.lidar_fog_hahner import HahnerFog  # noqa: PLC0415 (CC BY-NC research code, see header)
            out[v] = HahnerFog(LidarWeather("smoke", level).alpha)
        elif cond not in ("clean", "mud"):
            out[v] = LidarWeather(cond, level)
    return out


def degrade(img: np.ndarray, ts: float, variant: str, weather: dict, info, use_filter: bool,
            rfl: np.ndarray | None = None, min_range_m: float = 0.0) -> np.ndarray:
    """Staggered range image (+ its reflectivity image for `needs_rfl` simulators) -> destaggered, degraded
    (+ filtered) image in mm."""
    cond = variant.split(":")[0]
    if cond not in ("clean", "mud"):
        w = weather[variant]
        img = w(img, ts, rfl) if getattr(w, "needs_rfl", False) else w(img, ts)
    d = client.destagger(info, img)
    if use_filter:
        f = filter_config()
        keep = keep_mask(d.astype(np.float32) / 1000.0, f["cols"], f["rows"], f["k_min"], f["tol_abs_m"], f["tol_rel"],
                         f.get("near"))
        d = np.where(keep, d, 0)
    if min_range_m > 0:  # formal benchmark (Po-Lin 10/16): no filter, only returns closer than min_range_m removed
        d = np.where((d > 0) & (d < min_range_m * 1000.0), 0, d)
    if cond == "mud":  # no returns inside the blocked sector (same columns as the BEV-level mask)
        width = CFG["lidar"]["mud"]["sector_deg"][int(variant.split(":")[1]) - 1]
        cols = np.flatnonzero(sector_mask(ts, float(width), n_az=N_AZ))
        d = d.copy()
        d[:, cols + int(CROP_AZ * d.shape[1])] = 0
    return d


def run_chunk(job) -> dict:
    trace, variants, rows, frames, lidar_ts, out_dirs, use_filter, check, entropy, min_range = job
    proj = Projector(trace)
    weather = make_weather(variants)
    rfl_frames = LidarFrames(trace, with_rfl=True) if any(getattr(w, "needs_rfl", False) for w in weather.values()) else None
    names = ("entropy.tmp",) if entropy else ("occ", "obs", "ground")
    mm = {v: {k: np.load(Path(d) / f"{k}.npy", mmap_mode="r+") for k in names}
          for v, d in out_dirs.items()} if not check else {}
    ref = {v: np.load(DATA / "cache/lidar_bev" / variant_name(v) / trace / "occ.npy", mmap_mode="r")
           for v in variants} if check else {}
    stats = {v: {"cells": 0, "diff": 0} for v in variants}
    for row, i, ts in zip(rows, frames, lidar_ts):
        img = proj.lf.range_image(int(i))
        rfl = np.asarray(rfl_frames.rfl.read(int(i), samples=1))[0] if rfl_frames is not None else None
        for v in variants:
            d_mm = degrade(img, float(ts), v, weather, proj.lf.meta, use_filter, rfl, min_range)
            if entropy:
                e = column_entropy(np.clip(d_mm[:, proj.az] // 100, 0, 255).astype(np.uint8))
                mm[v]["entropy.tmp"][row] = np.clip(np.rint(e.reshape(N_AZ // CA, CA).mean(1) * ENT_SCALE), 0, 255)
                continue
            occ, trav, ground = proj(d_mm)
            if check:
                want = np.unpackbits(ref[v][row], axis=-1, count=N_RNG).astype(bool)
                stats[v]["cells"] += int(want.sum())
                stats[v]["diff"] += int((want != occ).sum())
            else:
                mm[v]["occ"][row] = np.packbits(occ, axis=-1)
                mm[v]["obs"][row] = np.rint(trav * 255).astype(np.uint8)
                mm[v]["ground"][row, [0, 2]] = np.rint(ground * 255).astype(np.uint8)
    for m in mm.values():
        for a in m.values():
            a.flush()
    return {"height": proj.height, "stats": stats}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--trace", required=True)
    p.add_argument("--variants", nargs="+", required=True, help="clean | <condition>:<level>")
    p.add_argument("--out", default=str(DATA / "cache/lidar_bev"))
    p.add_argument("--prefix", default="f_", help="output variant prefix")
    p.add_argument("--no-filter", action="store_true")
    p.add_argument("--min-range", type=float, default=0.0, help="drop returns closer than this (m); formal benchmark 0.6 with --no-filter, prefix u_")
    p.add_argument("--check", action="store_true", help="compare the occupancy with the cached BEVs; write nothing")
    p.add_argument("--limit", type=int, help="only the first N rows (tests)")
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument("--entropy", action="store_true", help="add entropy.npy to finished caches (B1 baseline)")
    p.add_argument("--entropy-out", help="write entropy under this root instead of the caches (protocol v3.1): <root>/<prefix><variant>/<trace>/{entropy,done}.npy")
    p.add_argument("--rows", help="with --entropy-out: GT rows to compute, a .npy; default every row")
    args = p.parse_args()
    if args.entropy and (args.limit or args.check):
        p.error("--entropy writes full-length files: no --limit / --check")

    refuse_final(args.trace)
    if args.rows and not args.entropy_out:
        p.error("--rows needs --entropy-out")
    src = DATA / "cache/lidar_bev/clean" / args.trace
    ts, lidar_ts = np.load(src / "ts.npy"), np.load(src / "lidar_ts.npy")
    lf = LidarFrames(args.trace, with_rfl=False)
    frames = np.searchsorted(lf.ts, lidar_ts)
    frames = np.where(np.abs(lf.ts[np.clip(frames, 0, len(lf.ts) - 1)] - lidar_ts) < 1e-4, frames, frames - 1)
    assert np.abs(lf.ts[frames] - lidar_ts).max() < 1e-3, "GT rows do not match LiDAR scans"
    n = len(ts) if args.limit is None else min(args.limit, len(ts))
    todo, out_dirs = [], {}
    for v in args.variants:
        d = Path(args.out) / (args.prefix + variant_name(v)) / args.trace
        if args.entropy:
            assert (d / "meta.json").exists(), f"{d}: export the cache first"
            e_dir = d
            if args.entropy_out:   # the entropy must be of the image behind this cache: same filter, same minimum range
                meta = json.load(open(d / "meta.json"))
                assert (meta["filter"] is None) == args.no_filter and abs(meta["min_range_m"] - args.min_range) < 1e-9, (d, meta["filter"], meta["min_range_m"])
                e_dir = Path(args.entropy_out) / (args.prefix + variant_name(v)) / args.trace
                e_dir.mkdir(parents=True, exist_ok=True)
                want_rows = np.load(args.rows) if args.rows else np.arange(n)
                if (e_dir / "done.npy").exists():
                    assert np.load(e_dir / "done.npy")[want_rows].all(), f"{e_dir}: finished on fewer rows than asked; move it aside by hand"
                    print(f"{e_dir}: finished, skipping")
                    continue
            elif (d / "entropy.npy").exists():
                print(f"{d}/entropy.npy: finished, skipping")
                continue
            todo.append(v)
            np.lib.format.open_memmap(e_dir / "entropy.tmp.npy", "w+", np.uint8, (n, N_AZ // CA)).flush()
            out_dirs[v] = str(e_dir)
            continue
        if not args.check and (d / "meta.json").exists():
            print(f"{d}: finished, skipping")
            continue
        todo.append(v)
        if not args.check:
            d.mkdir(parents=True, exist_ok=True)
            np.lib.format.open_memmap(d / "occ.npy", "w+", np.uint8, (n, N_AZ, N_RNG // 8)).flush()
            np.lib.format.open_memmap(d / "obs.npy", "w+", np.uint8, (n, N_AZ // CA, N_RNG // CR)).flush()
            np.lib.format.open_memmap(d / "ground.npy", "w+", np.uint8, (n, 3, N_AZ // CA)).flush()
            out_dirs[v] = str(d)
    if not todo:
        return
    start = time.perf_counter()
    rows_todo = np.load(args.rows) if args.rows else np.arange(n)
    chunks = np.array_split(rows_todo, max(1, min(args.jobs * 4, len(rows_todo) // 50 or 1)))
    jobs = [(args.trace, todo, c, frames[c], lidar_ts[c], out_dirs, not args.no_filter, args.check, args.entropy, args.min_range)
            for c in chunks]
    with Pool(args.jobs) as pool:
        results = pool.map(run_chunk, jobs)
    if args.entropy:
        for v, d in out_dirs.items():
            e = np.load(Path(d) / "entropy.tmp.npy", mmap_mode="r")
            print(f"{args.prefix}{variant_name(v)}/{args.trace}: mean entropy {e[rows_todo].mean() / ENT_SCALE:.2f} bits")
            (Path(d) / "entropy.tmp.npy").replace(Path(d) / "entropy.npy")
            if args.entropy_out:   # last: done.npy means every listed row was written
                done = np.zeros(n, bool)
                done[rows_todo] = True
                np.save(Path(d) / "done.tmp.npy", done)
                (Path(d) / "done.tmp.npy").replace(Path(d) / "done.npy")
        print(f"{args.trace}: entropy of {len(todo)} variants x {n} rows in {time.perf_counter() - start:.0f}s")
        return
    if args.check:
        for v in todo:
            cells = sum(r["stats"][v]["cells"] for r in results)
            diff = sum(r["stats"][v]["diff"] for r in results)
            print(f"CHECK {v:10s} {n} rows: {cells} occupied cells in the cache, {diff} cells differ")
        return
    for v, d in out_dirs.items():
        d = Path(d)
        g = np.load(d / "ground.npy", mmap_mode="r+")
        ok = np.asarray(g[:, 0], dtype=np.float32)
        for i in range(n):  # temporal cue: how much lower than the recent past
            past = (lidar_ts[:i] >= lidar_ts[i] - DROP_WINDOW_S) if i else np.zeros(0, bool)
            j = i - int(past.sum())
            g[i, 1] = np.clip(np.median(ok[j:i], axis=0) - ok[i], 0, 255).astype(np.uint8) if i > j else 0
        g.flush()
        np.save(d / "ts.npy", ts[:n])
        np.save(d / "lidar_ts.npy", lidar_ts[:n])
        json.dump({"variant": args.prefix + variant_name(v), "source": v, "trace": args.trace, "frames": int(n),
                   "filter": None if args.no_filter else filter_config(), "min_range_m": args.min_range, "lidar_height_m": results[0]["height"],
                   "band_m": [Z_MIN, Z_MAX], "coarse": [CA, CR], "ground_el_deg": GROUND_EL_DEG,
                   "ground_tol": GROUND_TOL}, open(d / "meta.json", "w"), indent=2)
    print(f"{args.trace}: {len(todo)} variants x {n} rows in {time.perf_counter() - start:.0f}s")


if __name__ == "__main__":
    main()
