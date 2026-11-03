"""Ego-speed vs radar Chamfer on our own chirp (lever A1 check, 10/13): is GRT's "low speed relative to the chirp's
maximum Doppler = worse occupancy" (GRT paper Fig. 20, bike chirp) true on the outdoor handheld chirp and the occ2d
checkpoint we use?

Speed sources per radar frame: (1) SLAM trajectory (`_slam/trajectory.csv`, 10 Hz poses; central difference over
+-WIN s, interpolated at the radar timestamps) = ground truth; (2) GRT `vel/small` head (speed = y[0]^2, run here).
Max Doppler of the chirp = doppler_resolution x n_chirps / 2 from `radar/radar.json`. Bins of v / v_max; per bin the
mean / median per-frame Chamfer of the stored rows (`results/chamfer/<name>/<trace>/metrics.npz`).

  python eval/ego_speed_curve.py --trace outdoor/fifth --device cuda:0
"""
import argparse
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "bev"))
sys.path.insert(0, str(REPO / "GRT/nrdk/grt"))  # `grt.models.*` targets in the hydra configs

import hydra  # noqa: E402
import numpy as np  # noqa: E402
import optree  # noqa: E402
import torch  # noqa: E402
from nrdk.framework import Result  # noqa: E402
from tqdm import tqdm  # noqa: E402

from export_lidar_bev import build_loader  # noqa: E402
from iq1m_paths import DATA  # noqa: E402

ROWS = ["R_t_clean_fov56", "fusion_avail_resid_g1_clean_CR", "fusion_avail_resid_g1_clean_CLR",
        "fusion_pp_dstar2_clean_CR", "fusion_pp_dstar2_clean_CLR", "fusion_pp_att_phys_cal_clean_CR"]
EDGES = [0.0, 0.05, 0.2, 0.5, 1.0, 10.0]
WIN = 0.3


def slam_speed(trace: str, ts: np.ndarray) -> np.ndarray:
    rows = np.genfromtxt(DATA / "iq1m" / trace / "_slam/trajectory.csv", delimiter=",", skip_header=1)
    t = rows[:, 2] * 1e-9
    xyz = rows[:, 5:8]
    v = np.zeros(len(t))
    for k in range(len(t)):
        lo, hi = np.searchsorted(t, t[k] - WIN), np.searchsorted(t, t[k] + WIN) - 1
        hi = min(hi, len(t) - 1)
        if hi > lo:
            v[k] = np.linalg.norm(xyz[hi] - xyz[lo]) / (t[hi] - t[lo])
    return np.interp(ts, t, v)


def vel_head(trace: str, device: str, batch: int, workers: int) -> np.ndarray:
    """Speed per radar frame from the released `vel/small` head, run on the occ2d loader's batches so the frames are
    exactly the stride-4 frames of `cache/radar_bev/clean/<trace>/ts.npy` (the vel config's own loader drops edge
    frames). nrdk.objectives.Velocity: speed = y[0] ** 2, direction = y[1:] / ||y[1:]||."""
    occ = Result(str(DATA / "iq1m-checkpoints/occ2d/small"))
    cfg = occ.config()
    cfg["meta"]["dataset"] = str(DATA / "iq1m")
    cfg["datamodule"]["batch_size"] = batch
    cfg["datamodule"]["num_workers"] = workers
    vel = Result(str(DATA / "iq1m-checkpoints/vel/small"))
    model = hydra.utils.instantiate(vel.config()["lightningmodule"], transforms=hydra.utils.instantiate(vel.config()["transforms"]))
    model.load_weights(vel.best)
    model = model.to(device).eval()
    loader = build_loader(cfg, os.path.join(str(DATA / "iq1m"), trace))
    out = []
    with torch.no_grad():
        for b in tqdm(loader, desc=f"vel:{trace}"):
            b = optree.tree_map(lambda x: x.to(device), b)
            y = model(model.transform(b))["vel"]
            y = y.reshape(y.shape[0], -1)
            out.append((y[:, 0] ** 2).float().cpu().numpy())
    return np.concatenate(out)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--trace", default="outdoor/fifth")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--skip-vel", action="store_true")
    args = p.parse_args()
    ts = np.load(DATA / "cache/radar_bev/clean" / args.trace / "ts.npy")
    rj = json.load(open(DATA / "iq1m" / args.trace / "radar/radar.json"))
    v_max = rj["doppler_resolution"] * rj["shape"][0] / 2
    v_slam = slam_speed(args.trace, ts)
    cache = DATA / "results/sweep" / f"ego_speed_{args.trace.replace('/', '_')}.npz"
    if args.skip_vel and cache.exists():
        v_vel = np.load(cache)["v_vel"]
    else:
        v_vel = vel_head(args.trace, args.device, args.batch, args.workers)
    assert len(v_vel) == len(ts), (len(v_vel), len(ts))
    src_vel = "vel/small on the occ2d loader"
    np.savez(cache, ts=ts, v_slam=v_slam, v_vel=v_vel, v_max=v_max)
    # vel head calibration against SLAM (the head may be in range bins per frame; fit one scale on moving frames)
    m = v_slam > 0.3
    scale = float(np.median(v_slam[m] / np.maximum(v_vel[m], 1e-6)))
    v_vel_c = v_vel * scale
    mae = float(np.mean(np.abs(v_vel_c - v_slam)))
    corr = float(np.corrcoef(v_vel, v_slam)[0, 1])
    lines = [f"# Ego-speed vs Chamfer, trace `{args.trace}` ({len(ts)} frames, stride 4)\n",
             f"Chirp: doppler resolution {rj['doppler_resolution']:.4f} m/s x {rj['shape'][0]} chirps / 2 -> **v_max = {v_max:.2f} m/s**. "
             f"SLAM speed (+-{WIN} s): median {np.median(v_slam):.2f} m/s, p10 {np.percentile(v_slam, 10):.2f}, p90 {np.percentile(v_slam, 90):.2f}; "
             f"fraction of frames below 5 % of v_max ({0.05 * v_max:.2f} m/s): {(v_slam < 0.05 * v_max).mean():.3f}, below 20 %: {(v_slam < 0.2 * v_max).mean():.3f}.\n",
             f"GRT vel head ({src_vel}) vs SLAM: raw correlation {corr:.3f}; one fitted scale {scale:.3f} (raw units -> m/s); MAE after scaling {mae:.3f} m/s "
             f"(paper: 0.025 m/s on outdoor). Scale != 1 means the head's units are not m/s (nrdk's objective counts speed in range bins per frame).\n"]
    for src, v in (("SLAM", v_slam), ("vel head (scaled)", v_vel_c)):
        frac = v / v_max
        idx = np.digitize(frac, EDGES[1:-1])
        header = "| v / v_max | frames | " + " | ".join(ROWS) + " |"
        lines += [f"\n## Speed from {src}\n", "Mean / median per-frame Chamfer (m); last line = all frames.\n", header,
                  "|" + "---|" * (len(ROWS) + 2)]
        rows_data = {}
        for name in ROWS:
            f = DATA / "results/chamfer" / name / args.trace / "metrics.npz"
            if f.exists():
                d = np.load(f)
                assert len(d["chamfer_m"]) == len(ts), name
                rows_data[name] = d["chamfer_m"]
        for k in range(len(EDGES) - 1):
            sel = idx == k
            lab = f"{EDGES[k]:.0%}–{EDGES[k + 1]:.0%}" if EDGES[k + 1] <= 1 else f"≥ {EDGES[k]:.0%}"
            cells = [f"{np.mean(rows_data[n][sel]):.3f} / {np.median(rows_data[n][sel]):.3f}" if n in rows_data and sel.any() else "—" for n in ROWS]
            lines.append(f"| {lab} | {int(sel.sum())} | " + " | ".join(cells) + " |")
        cells = [f"{np.mean(rows_data[n]):.3f} / {np.median(rows_data[n]):.3f}" if n in rows_data else "—" for n in ROWS]
        lines.append(f"| all | {len(ts)} | " + " | ".join(cells) + " |")
        if "R_t_clean_fov56" in rows_data:
            r = rows_data["R_t_clean_fov56"]
            rel = [np.mean(r[idx == k]) / np.mean(r) if (idx == k).any() else np.nan for k in range(len(EDGES) - 1)]
            lines.append("\nRadar alone, mean Chamfer per bin relative to all frames: " + ", ".join(f"{x:.2f}" for x in rel)
                         + " (GRT Fig. 20, bike chirp: ≈ 1.28 in the 0–5 % bin, 1.08–1.12 at 5–20 %, 1.00–1.10 above).")
    out = DATA / "results/sweep" / f"ego_speed_curve_{args.trace.replace('/', '_')}.md"
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        r = np.load(DATA / "results/chamfer/R_t_clean_fov56" / args.trace / "metrics.npz")["chamfer_m"]
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        ax[0].scatter(v_slam, v_vel_c, s=2, alpha=0.3); ax[0].plot([0, 3], [0, 3], "k--", lw=1)
        ax[0].set_xlabel("SLAM speed (m/s)"); ax[0].set_ylabel("GRT vel head, scaled (m/s)"); ax[0].set_title(f"corr {corr:.2f}, MAE {mae:.2f} m/s")
        frac = v_slam / v_max
        bins = np.linspace(0, min(2.0, frac.max()), 21)
        idx = np.digitize(frac, bins) - 1
        means = [np.mean(r[idx == k]) if (idx == k).sum() > 20 else np.nan for k in range(len(bins) - 1)]
        ax[1].bar((bins[:-1] + bins[1:]) / 2, means, width=np.diff(bins) * 0.9)
        ax[1].axhline(np.mean(r), color="k", ls="--", lw=1)
        ax[1].set_xlabel("ego-speed / max Doppler"); ax[1].set_ylabel("radar-alone Chamfer (m), mean"); ax[1].set_title("R_t_clean_fov56 vs speed (SLAM)")
        fig.tight_layout()
        png = DATA / "figures/sweep" / f"ego_speed_curve_{args.trace.replace('/', '_')}.png"
        png.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(png, dpi=130)
        print("->", png)
    except Exception as e:  # noqa: BLE001
        print("figure skipped:", e)
    print("->", out)


if __name__ == "__main__":
    main()
