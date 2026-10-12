"""Look at pretrained LiDAR-detector boxes on I/Q-1M without labels: example frames + sanity statistics.

There is no box GT, so "success" is judged by proxies (all written to summary.json):
  support      fraction of a box's BEV footprint that is occupied in the clean-LiDAR GT grid
               (data/cache/lidar_bev/clean). Boxes with ~0 support float in empty space = false positive.
  persistence  for kept boxes, is there a same-class box (any score) within match_radius_m in one of the
               previous 3 processed frames? Real objects persist; flicker = false positives. Chance level
               for a random point is ~0.14. (Only meaningful at stride <= 5.)
Boxes are kept by the per-class thresholds in configs/det_teacher.yaml (classes not listed are dropped);
`--thresh X` overrides that with one threshold for all 10 classes (how the thresholds were chosen).
  class mix    outdoor handheld traces should be mostly pedestrian / car / bicycle; lots of
               trailer / construction_vehicle / bus means the domain shift is winning.
  sizes        box footprints vs nuScenes typical sizes (ped ~0.7x0.7, car ~1.9x4.6 m).

Figures -> data/figures/det/<name>/<trace>/:
  frames.png   K example frames: camera | LiDAR points top-down + boxes | GT polar fan + boxes.
               Frames chosen by rule: quantiles of the per-frame count of kept boxes in the eval region.
  summary.png  class counts, score histograms, detections over time, support, persistence, sizes.

Usage (env: envs/pcdet):
  /home/nas/Personal/Berlin/envs/pcdet/bin/python detect/vis_lidar_detector.py --trace outdoor/fifth --name voxelnext_nusc
"""
import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402
from matplotlib.patches import Polygon  # noqa: E402

from detect.iq1m_lidar import DATA, LidarFrames  # noqa: E402
from detect.run_lidar_detector import CLASSES  # noqa: E402
from eval.figures import FOV, N_AZ, N_RNG, RES, RMAX, camera_frame, to_fan  # noqa: E402

COLORS = {"car": "tab:blue", "truck": "tab:purple", "construction_vehicle": "tab:brown",
          "bus": "tab:pink", "trailer": "tab:gray", "barrier": "tab:olive", "motorcycle": "tab:cyan",
          "bicycle": "tab:green", "pedestrian": "tab:red", "traffic_cone": "tab:orange"}
NUSC_SIZE = {"pedestrian": (0.7, 0.7), "car": (1.9, 4.6), "bicycle": (0.6, 1.7), "truck": (2.5, 7.0)}


def corners_bev(b: np.ndarray) -> np.ndarray:
    """[x, y, z, dx, dy, dz, yaw, ...] -> 4 BEV corners in the sensor frame [4, 2]."""
    c, s = np.cos(b[6]), np.sin(b[6])
    px = np.array([1, 1, -1, -1]) * b[3] / 2
    py = np.array([1, -1, -1, 1]) * b[4] / 2
    return np.c_[b[0] + px * c - py * s, b[1] + px * s + py * c]


def sensor_to_fan(xy: np.ndarray) -> np.ndarray:
    """Sensor (x fwd, y left) -> fan axes (horizontal = right, vertical = forward), as in eval/figures."""
    return np.c_[-xy[:, 1], xy[:, 0]]


def support(box: np.ndarray, gt: np.ndarray, n: int = 7) -> float:
    """Fraction of the box footprint (n x n samples) that hits an occupied GT cell (GT dilated 1 cell)."""
    u, v = np.meshgrid(np.linspace(-0.5, 0.5, n), np.linspace(-0.5, 0.5, n))
    c, s = np.cos(box[6]), np.sin(box[6])
    px, py = u.ravel() * box[3], v.ravel() * box[4]
    x, y = box[0] + px * c - py * s, box[1] + px * s + py * c
    r = np.hypot(x, y)
    az = -np.degrees(np.arctan2(y, x))  # BEV convention: index 0 = left = -90
    ok = (r < RMAX) & (np.abs(az) < 90)
    if ok.sum() == 0:
        return np.nan
    j = np.clip(np.rint((az[ok] + 90) / 180 * (N_AZ - 1)).astype(int), 0, N_AZ - 1)
    ir = np.clip((r[ok] / RES).astype(int), 0, N_RNG - 1)
    hit = np.zeros(ok.sum(), bool)
    for dj in (-2, -1, 0, 1, 2):
        for di in (-1, 0, 1):
            hit |= gt[np.clip(j + dj, 0, N_AZ - 1), np.clip(ir + di, 0, N_RNG - 1)]
    return float(hit.mean())


def in_fov(b: np.ndarray) -> np.ndarray:
    az = -np.degrees(np.arctan2(b[:, 1], b[:, 0]))
    return (az > FOV[0]) & (az < FOV[1]) & (np.hypot(b[:, 0], b[:, 1]) < RMAX)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--trace", required=True)
    p.add_argument("--name", default="voxelnext_nusc")
    p.add_argument("--config", default="configs/det_teacher.yaml", help="per-class thresholds, repo-relative")
    p.add_argument("--thresh", type=float, default=None, help="override: one threshold for all classes")
    p.add_argument("--k", type=int, default=4, help="example frames")
    args = p.parse_args()
    tcfg = yaml.safe_load(open(REPO / args.config))["classes"]
    th = np.array([tcfg.get(c, {}).get("thresh", np.inf) for c in CLASSES])  # dropped class -> never kept
    rad = np.array([tcfg.get(c, {}).get("match_radius_m", 1.0) for c in CLASSES])
    if args.thresh is not None:
        th = np.full(len(CLASSES), args.thresh)
    thr_txt = f"score >= {args.thresh}" if args.thresh is not None else f"per-class thresholds ({args.config})"

    det_dir = DATA / "cache/det" / args.name / args.trace
    d = np.load(det_dir / "det.npz")
    meta = json.load(open(det_dir / "meta.json"))
    fig_dir = DATA / "figures/det" / args.name / args.trace
    fig_dir.mkdir(parents=True, exist_ok=True)
    boxes, scores, labels, frame = d["boxes"], d["scores"], d["labels"], d["frame"]
    frames = d["frames"]
    cls = np.array(CLASSES)[labels - 1]
    keep = scores >= th[labels - 1]
    fov = in_fov(boxes)
    print(f"{args.trace}: {len(frames)} frames, {len(scores)} boxes, {keep.sum()} kept ({thr_txt}), "
          f"{(keep & fov).sum()} of those inside the +-56 deg / 22.4 m eval region")

    # ---- GT alignment (cache is radar-aligned; map LiDAR frame ts -> nearest cache row)
    gt_dir = DATA / "cache/lidar_bev/clean" / args.trace
    lidar_ts = np.load(gt_dir / "lidar_ts.npy")
    occ = np.load(gt_dir / "occ.npy", mmap_mode="r")
    lf = LidarFrames(args.trace)

    def gt_for(i: int) -> np.ndarray:
        row = int(np.argmin(np.abs(lidar_ts - lf.ts[i])))
        return np.unpackbits(occ[row], axis=-1, count=N_RNG).astype(bool)

    # ---- support: footprint occupancy in GT, for boxes >= thresh inside the eval region
    sup = np.full(len(scores), np.nan)
    for i in np.unique(frame[keep & fov]):
        g = gt_for(int(i))
        for k in np.where((frame == i) & keep & fov)[0]:
            sup[k] = support(boxes[k], g)

    # ---- persistence: kept box -> same-class box of ANY score in one of the previous 3 processed frames
    # (any score: the test is "is something there", not "is it above threshold in every frame")
    pos = {int(i): n for n, i in enumerate(frames)}
    persist = np.full(len(scores), np.nan)
    all_by_frame = {int(i): np.where(frame == i)[0] for i in np.unique(frame)}
    for i in np.unique(frame[keep]):
        n = pos[int(i)]
        if n == 0:
            continue
        prev = np.concatenate([all_by_frame.get(int(frames[n - j]), np.array([], int)) for j in range(1, 4) if n - j >= 0])
        for k in np.where((frame == i) & keep)[0]:
            same = prev[labels[prev] == labels[k]]
            persist[k] = float(len(same) > 0 and np.min(np.hypot(*(boxes[same, :2] - boxes[k, :2]).T)) < rad[labels[k] - 1])

    # ---- summary numbers
    summ = {"trace": args.trace, "frames": int(len(frames)), "stride": meta["stride"],
            "thresh": args.thresh if args.thresh is not None else {c: float(t) for c, t in zip(CLASSES, th) if np.isfinite(t)},
            "boxes_total": int(len(scores)), "boxes_kept": int(keep.sum()), "boxes_kept_in_fov": int((keep & fov).sum()),
            "per_frame_kept": float(keep.sum() / len(frames)),
            "class_counts_kept": {c: int(((cls == c) & keep).sum()) for c in CLASSES},
            "support_mean": float(np.nanmean(sup)) if np.isfinite(sup).any() else None,
            "support_frac_below_0.2": float(np.nanmean(sup[np.isfinite(sup)] < 0.2)) if np.isfinite(sup).any() else None,
            "persistence_frac": float(np.nanmean(persist)) if np.isfinite(persist).any() else None,
            "support_by_class": {c: float(np.nanmean(sup[(cls == c) & np.isfinite(sup)]))
                                 for c in CLASSES if np.isfinite(sup[cls == c]).any()},
            "persistence_by_class": {c: float(np.nanmean(persist[(cls == c) & np.isfinite(persist)]))
                                     for c in CLASSES if np.isfinite(persist[cls == c]).any()},
            # the same two inside the eval region (teacher v2 rule, P1.14, 10/08)
            "class_counts_kept_in_fov": {c: int(((cls == c) & keep & fov).sum()) for c in CLASSES},
            "persistence_by_class_in_fov": {c: float(np.nanmean(persist[(cls == c) & fov & np.isfinite(persist)]))
                                            for c in CLASSES if np.isfinite(persist[(cls == c) & fov]).any()}}
    json.dump(summ, open(fig_dir / "summary.json", "w"), indent=2)
    if args.thresh is not None:
        json.dump(summ, open(fig_dir / f"summary_t{args.thresh:g}.json", "w"), indent=2)
    print(json.dumps(summ, indent=2))

    # ---- summary figure
    fig, ax = plt.subplots(2, 3, figsize=(17, 9))
    counts = [summ["class_counts_kept"][c] for c in CLASSES]
    ax[0, 0].barh(CLASSES, counts, color=[COLORS[c] for c in CLASSES])
    ax[0, 0].set_title(f"kept boxes, {thr_txt} (all {len(frames)} frames)", fontsize=9)
    ax[0, 0].invert_yaxis()
    for c in [c for c in CLASSES if (cls == c).sum() > 20][:5]:
        ax[0, 1].hist(scores[cls == c], bins=np.linspace(0.1, 1, 37), histtype="step", lw=1.5, color=COLORS[c], label=c)
    for c, t in zip(CLASSES, th):
        if np.isfinite(t):
            ax[0, 1].axvline(t, color=COLORS[c], ls="--", lw=0.8)
    ax[0, 1].set_title("score histogram (model already drops < 0.1)")
    ax[0, 1].set_yscale("log")
    ax[0, 1].legend(fontsize=8)
    t0 = frames[0]
    for c in ("pedestrian", "car", "bicycle"):
        n = np.array([((frame == i) & keep & (cls == c)).sum() for i in frames])
        ax[0, 2].plot((lf.ts[frames] - lf.ts[t0]) / 60, n, lw=0.8, color=COLORS[c], label=c)
    ax[0, 2].set_title("detections per frame along the trace")
    ax[0, 2].set_xlabel("minutes")
    ax[0, 2].legend(fontsize=8)
    for c in [c for c in CLASSES if np.isfinite(sup[cls == c]).sum() > 10]:
        ax[1, 0].hist(sup[(cls == c) & np.isfinite(sup)], bins=20, range=(0, 1), histtype="step", lw=1.5, color=COLORS[c], label=c)
    ax[1, 0].set_title("support: fraction of box footprint occupied in GT\n(near 0 = box in empty space)")
    ax[1, 0].legend(fontsize=8)
    pc = {c: v for c, v in summ["persistence_by_class"].items()}
    ax[1, 1].barh(list(pc), list(pc.values()), color=[COLORS[c] for c in pc])
    ax[1, 1].set_xlim(0, 1)
    ax[1, 1].set_title(f"persistence: same class (any score) within match radius\nin the previous 3 frames (stride {meta['stride']}; chance ~0.14)")
    ax[1, 1].invert_yaxis()
    for c in ("pedestrian", "car", "bicycle", "truck"):
        m = (cls == c) & keep
        ax[1, 2].scatter(boxes[m, 4], boxes[m, 3], s=4, alpha=0.4, color=COLORS[c], label=c)
        ax[1, 2].scatter(*NUSC_SIZE[c][::-1][::-1], marker="x", s=80, color=COLORS[c])
    ax[1, 2].set_xlabel("box width dy (m)")
    ax[1, 2].set_ylabel("box length dx (m)")
    ax[1, 2].set_title("box footprints (x = nuScenes typical size)")
    ax[1, 2].legend(fontsize=8)
    fig.suptitle(f"{meta.get('model', args.name)} (nuScenes pretrained) on {args.trace} clean LiDAR, no fine-tuning; "
                 f"z shift {meta['z_shift_m']:+.2f} m", fontsize=12)
    fig.tight_layout()
    fig.savefig(fig_dir / "summary.png", dpi=110)

    # ---- example frames, chosen by rule (quantiles of kept-box count)
    per_frame = np.array([((frame == i) & keep & fov).sum() for i in frames])
    order = np.argsort(per_frame, kind="stable")
    picks = [int(frames[order[int(q * (len(order) - 1))]]) for q in np.linspace(0.5, 0.97, args.k)]
    fig, ax = plt.subplots(args.k, 3, figsize=(18, 5.2 * args.k), squeeze=False)
    for r, i in enumerate(picks):
        g = gt_for(i)
        pts = lf.points(i)
        m = (frame == i) & keep
        # camera
        try:
            ax[r, 0].imshow(camera_frame(args.trace, float(lf.ts[i])))
        except Exception as e:  # noqa: BLE001
            ax[r, 0].text(0.5, 0.5, f"no camera: {e}", ha="center")
        ax[r, 0].set_title(f"frame {i}  t = {(lf.ts[i] - lf.ts[0]) / 60:.1f} min", fontsize=10)
        ax[r, 0].axis("off")
        # LiDAR points top-down + boxes
        a = ax[r, 1]
        near = np.hypot(pts[:, 0], pts[:, 1]) < 30
        a.scatter(-pts[near, 1], pts[near, 0], s=0.15, c=np.clip(pts[near, 2], -1.5, 2.5), cmap="viridis", rasterized=True)
        for k in np.where(m)[0]:
            a.add_patch(Polygon(sensor_to_fan(corners_bev(boxes[k])), fill=False, lw=1.4, color=COLORS[cls[k]]))
            a.text(-boxes[k, 1], boxes[k, 0] + boxes[k, 3] / 2 + 0.2, f"{cls[k][:3]} {scores[k]:.2f}", fontsize=6.5, color=COLORS[cls[k]], ha="center")
        for ang in FOV:
            t = np.radians(ang)
            a.plot([0, 30 * np.sin(t)], [0, 30 * np.cos(t)], color="tab:orange", lw=1)
        t = np.radians(np.linspace(-90, 90, 91))
        a.plot(RMAX * np.sin(t), RMAX * np.cos(t), color="tab:orange", lw=1, ls="--")
        a.set_xlim(-25, 25)
        a.set_ylim(-5, 30)
        a.set_aspect("equal")
        a.set_title("LiDAR points (colour = height) + kept boxes; orange = eval region", fontsize=10)
        # GT polar fan + boxes
        a = ax[r, 2]
        rgb = np.ones((*to_fan(g).shape, 3))
        rgb[to_fan(g)] = (0.55, 0.55, 0.55)
        a.imshow(rgb, extent=(-RMAX, RMAX, 0, RMAX))
        for k in np.where(m & fov)[0]:
            a.add_patch(Polygon(sensor_to_fan(corners_bev(boxes[k])), fill=False, lw=1.4, color=COLORS[cls[k]]))
            a.text(-boxes[k, 1], boxes[k, 0] + boxes[k, 3] / 2 + 0.2, f"{sup[k]:.1f}" if np.isfinite(sup[k]) else "", fontsize=6.5, color=COLORS[cls[k]], ha="center")
        for ang in FOV:
            t = np.radians(ang)
            a.plot([0, RMAX * np.sin(t)], [0, RMAX * np.cos(t)], color="tab:orange", lw=1)
        a.set_xlim(-RMAX, RMAX)
        a.set_ylim(0, RMAX)
        a.set_aspect("equal")
        a.axis("off")
        a.set_title("GT BEV occupancy (what the fusion model is scored on) + boxes; label = support", fontsize=10)
    handles = [plt.Line2D([], [], color=COLORS[c], label=c) for c in CLASSES]
    fig.legend(handles=handles, ncol=10, loc="lower center", fontsize=9)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(fig_dir / "frames.png", dpi=100)
    print(f"figures -> {fig_dir}")


if __name__ == "__main__":
    main()
