"""Score LiDAR outlier-filter settings on *training* traces (2026-10-05; never the test trace).

  python augment/filter_check.py --variants clean rain:3 snow:3 smoke:2 smoke:3 --frames 60 --jobs 12

For each filter setting (built-in grid `SETTINGS`, or the one in configs/degradation.yaml) and each
variant, on the BEV occupancy of GRT's projection (bev/lidar_observability.py, same weather seeds):
  clean kept        share of the clean BEV cells that survive the filter on the clean scan (all / < 5 m)
  false removed     share of the cells that the weather adds (in the degraded BEV, not in the clean one)
                    that the filter removes (all / < 5 m)
  true kept         share of the degraded scan's correct cells (also in the clean BEV) that survive
Writes <root>/results/sweep/filter_check.md.
"""
import argparse
import json
import os
import sys

os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "1"
from multiprocessing import Pool
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import yaml  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

from augment.lidar_filter import filter_config, keep_mask  # noqa: E402
from augment.lidar_weather import LidarWeather  # noqa: E402
from bev.lidar_observability import N_AZ, N_RNG, Z_MAX, Z_MIN, Projector, degrade  # noqa: E402
from detect.iq1m_lidar import LidarFrames  # noqa: E402
from fusion.dataset import fov_columns  # noqa: E402
from iq1m_paths import DATA  # noqa: E402

TRACES = ["outdoor/shadyside.central", "bike/edgewood.back", "bike/ptbreeze.out"]
BASE = {"cols": 3, "rows": 1, "tol_abs_m": 0.05, "tol_rel": 0.03}
FAR = [[5.0, 3], [10.0, 2], [float("inf"), 1]]
SETTINGS = {  # name -> filter config; `near` = stricter coherence test close to the sensor (lidar_filter.keep_mask)
    "current": dict(BASE, k_min=FAR),
    "near3_k8": dict(BASE, k_min=FAR, near={"r_m": 3.0, "k": 8}),
    "near3_w6_k12": dict(BASE, k_min=FAR, near={"r_m": 3.0, "cols": 6, "k": 12}),
    "near3_w6_k16": dict(BASE, k_min=FAR, near={"r_m": 3.0, "cols": 6, "k": 16}),
    "near3_f35": dict(BASE, k_min=FAR, near={"r_m": 3.0, "k": 3, "frac": 0.35}),
    "near3_f45": dict(BASE, k_min=FAR, near={"r_m": 3.0, "k": 3, "frac": 0.45}),
    "near3_w6_f35": dict(BASE, k_min=FAR, near={"r_m": 3.0, "cols": 6, "k": 3, "frac": 0.35}),
    "near5_w6_f35": dict(BASE, k_min=FAR, near={"r_m": 5.0, "cols": 6, "k": 3, "frac": 0.35}),
    "near3_w6r2_f35": dict(BASE, k_min=FAR, near={"r_m": 3.0, "cols": 6, "rows": 2, "k": 3, "frac": 0.35}),
    # second grid (the first one's best, near3_w6_k16, was at its edge)
    "near3_w6_k20": dict(BASE, k_min=FAR, near={"r_m": 3.0, "cols": 6, "k": 20}),
    "near3_w6_k24": dict(BASE, k_min=FAR, near={"r_m": 3.0, "cols": 6, "k": 24}),
    "near3_w8_k20": dict(BASE, k_min=FAR, near={"r_m": 3.0, "cols": 8, "k": 20}),
    "near3_w8_k26": dict(BASE, k_min=FAR, near={"r_m": 3.0, "cols": 8, "k": 26}),
    "near5_w6_k16": dict(BASE, k_min=FAR, near={"r_m": 5.0, "cols": 6, "k": 16}),
    "near5_w6_k20": dict(BASE, k_min=FAR, near={"r_m": 5.0, "cols": 6, "k": 20}),
    "near2_w6_k16": dict(BASE, k_min=FAR, near={"r_m": 2.0, "cols": 6, "k": 16}),
}
NEAR_M = 5.0
FOV = fov_columns(**{k: v for k, v in yaml.safe_load(open(REPO / "configs/fov.yaml")).items() if k in ("az_min", "az_max")})
AZ = np.linspace(-np.pi / 2, np.pi / 2, N_AZ)


def chamfer_m(pred: np.ndarray, gt: np.ndarray, res: float) -> float:
    """nrdk PolarChamfer2D on the FOV columns, in metres (empty map: 64 bins)."""
    def pts(o):
        a, r = np.nonzero(o & FOV[:, None])
        return np.stack([np.cos(AZ[a]) * r, np.sin(AZ[a]) * r], 1) * res
    p, g = pts(pred), pts(gt)
    if not len(p) or not len(g):
        return 64 * res
    return float((cKDTree(g).query(p)[0].mean() + cKDTree(p).query(g)[0].mean()) / 2)


def occ_of(proj: Projector, d_mm: np.ndarray) -> np.ndarray:
    """Occupancy only (the first output of Projector.__call__, without the observability maps)."""
    x = d_mm[proj.el, proj.az] * 1e-3
    z, r = proj.sin * x, proj.cos * x
    r = r.copy()
    r[(z > Z_MAX) | (z < Z_MIN)] = 0
    b = (r // proj.res).astype(np.uint16)
    b[b >= N_RNG] = 0
    occ = np.zeros((N_AZ, N_RNG), dtype=bool)
    occ[np.arange(N_AZ)[None, :].repeat(b.shape[0], 0), b] = True
    occ[:, 0] = False
    return occ


def run(job) -> dict:
    trace, frames, lidar_ts, variants, settings, corr = job
    proj = Projector(trace)
    near = np.arange(N_RNG) * proj.res < NEAR_M
    wcfg = yaml.safe_load(open(REPO / "configs/degradation.yaml"))
    if corr:  # sensitivity test: spatially correlated false returns (augment/lidar_weather.py corr_block)
        wcfg["lidar"]["smoke"]["corr_block"] = corr
    weather = {v: LidarWeather(v.split(":")[0], int(v.split(":")[1]), wcfg) for v in variants if v != "clean"}
    keys = ("clean_all", "clean_near", "kept_all", "kept_near", "false_all", "false_near",
            "removed_all", "removed_near", "true_all", "true_kept", "chamfer", "n")
    acc = {(s, v): dict.fromkeys(keys, 0) for s in settings for v in variants}
    for i, ts in zip(frames, lidar_ts):
        img = proj.lf.range_image(int(i))
        d_clean = degrade(img, float(ts), "clean", weather, proj.lf.meta, False)
        occ_c = occ_of(proj, d_clean)
        for v in variants:
            d = d_clean if v == "clean" else degrade(img, float(ts), v, weather, proj.lf.meta, False)
            occ_raw = occ_c if v == "clean" else occ_of(proj, d)
            false = occ_raw & ~occ_c
            true = occ_raw & occ_c
            for s, cfg in settings.items():
                keep = keep_mask(d.astype(np.float32) / 1000.0, cfg["cols"], cfg["rows"], cfg["k_min"],
                                 cfg["tol_abs_m"], cfg["tol_rel"], cfg.get("near"))
                occ_f = occ_of(proj, np.where(keep, d, 0))
                a = acc[(s, v)]
                a["chamfer"] += chamfer_m(occ_f, occ_c, proj.res); a["n"] += 1
                if v == "clean":
                    a["clean_all"] += int(occ_c.sum()); a["clean_near"] += int(occ_c[:, near].sum())
                    a["kept_all"] += int((occ_c & occ_f).sum()); a["kept_near"] += int((occ_c & occ_f)[:, near].sum())
                else:
                    a["false_all"] += int(false.sum()); a["false_near"] += int(false[:, near].sum())
                    rem = false & ~occ_f
                    a["removed_all"] += int(rem.sum()); a["removed_near"] += int(rem[:, near].sum())
                    a["true_all"] += int(true.sum()); a["true_kept"] += int((true & occ_f).sum())
    return {f"{s}|{v}": a for (s, v), a in acc.items()}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--traces", nargs="+", default=TRACES)
    p.add_argument("--variants", nargs="+", default=["clean", "rain:3", "snow:3", "smoke:2", "smoke:3"])
    p.add_argument("--settings", nargs="+", default=list(SETTINGS), help=f"subset of {list(SETTINGS)} or 'config'")
    p.add_argument("--frames", type=int, default=60, help="frames per trace, evenly spaced")
    p.add_argument("--jobs", type=int, default=12)
    p.add_argument("--name", default="filter_check")
    p.add_argument("--corr-block", type=int, nargs=2, metavar=("COLS", "BEAMS"),
                   help="sensitivity test: weather false returns share one range per block")
    args = p.parse_args()
    settings = {s: (filter_config() if s == "config" else SETTINGS[s]) for s in args.settings}

    jobs = []
    for t in args.traces:
        lidar_ts = np.load(DATA / "cache/lidar_bev/clean" / t / "lidar_ts.npy")
        lf = LidarFrames(t, with_rfl=False)
        rows = np.linspace(0, len(lidar_ts) - 1, args.frames).astype(int)
        frames = np.clip(np.searchsorted(lf.ts, lidar_ts[rows] - 1e-4), 0, len(lf.ts) - 1)
        assert np.abs(lf.ts[frames] - lidar_ts[rows]).max() < 1e-3
        for c in np.array_split(np.arange(len(rows)), max(1, args.jobs // len(args.traces))):
            jobs.append((t, frames[c], lidar_ts[rows][c], args.variants, settings, args.corr_block))
    with Pool(args.jobs) as pool:
        parts = pool.map(run, jobs)
    tot = {}
    for part in parts:
        for k, a in part.items():
            t = tot.setdefault(k, dict.fromkeys(a, 0))
            for kk, vv in a.items():
                t[kk] += vv
    f = lambda a, b: f"{a / max(b, 1):.3f}"  # noqa: E731
    deg = [v for v in args.variants if v != "clean"]
    lines = [f"# LiDAR filter check: {len(args.traces)} training traces x {args.frames} frames (near = < {NEAR_M:g} m)"
             + (f", false returns correlated in blocks of {args.corr_block} (columns, beams)" if args.corr_block else "") + "\n",
             "| setting | mean Chamfer (m) | clean: Chamfer, kept (all / near) | "
             + " | ".join(f"{v}: Chamfer, false removed (all / near), true kept" for v in deg) + " |",
             "|---|---|---|" + "---|" * len(deg)]
    ch = lambda s, v: tot[f"{s}|{v}"]["chamfer"] / max(tot[f"{s}|{v}"]["n"], 1)  # noqa: E731
    for s in settings:
        c = tot[f"{s}|clean"] if "clean" in args.variants else None
        row = f"| `{s}` | {np.mean([ch(s, v) for v in args.variants]):.3f} | " + (
            f"{ch(s, 'clean'):.3f}, {f(c['kept_all'], c['clean_all'])} / {f(c['kept_near'], c['clean_near'])}" if c else "—")
        for v in deg:
            a = tot[f"{s}|{v}"]
            row += f" | {ch(s, v):.3f}, {f(a['removed_all'], a['false_all'])} / {f(a['removed_near'], a['false_near'])}, {f(a['true_kept'], a['true_all'])}"
        lines.append(row + " |")
    best = min(settings, key=lambda s: np.mean([ch(s, v) for v in args.variants]))
    lines.append(f"\nLowest mean Chamfer over {args.variants}: `{best}` (rule fixed before the run, 2026-10-05).")
    lines.append("\nSettings: " + json.dumps({s: {k: settings[s][k] for k in ("k_min", "near") if k in settings[s]} for s in settings}))
    out = DATA / "results/sweep" / f"{args.name}.md"
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("->", out)


if __name__ == "__main__":
    main()
