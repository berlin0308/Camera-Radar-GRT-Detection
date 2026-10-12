"""Camera <-> LiDAR extrinsics from the data itself (I/Q-1M publishes none; Tianshu, 2026-09-28).

Edge alignment (Levinson & Thrun 2013): LiDAR depth discontinuities should fall on image edges.
  * LiDAR edge points: in the destaggered range image, a return that is > `--jump` m nearer than
    a horizontal neighbour (the foreground side of a depth step), 1.5-30 m, in front of the rig.
  * Image edges: Sobel magnitude of the grey fisheye frame, blurred (coarse, then fine) so the
    cost is smooth, normalised per frame.
  * Projection: p_cam = R^T (p_lidar - t), R = Rz(yaw) Ry(pitch) Rx(roll) base exactly as in
    bev/camera_to_bev.py::rotation, then the official fisheye intrinsics (cv2.fisheye).
  * Cost: mean edge strength under the projected LiDAR edge points over `--frames` frames.
  * Search: coarse grid over yaw / pitch / roll with t = 0, then Nelder-Mead over all six
    (|t| <= 0.25 m), then the same for the camera time offset (whole camera frames).
Checks written to the report: cost at the optimum vs the assumed extrinsics (all zero) and vs
mismatched image / LiDAR pairs (null), the optimum of each half of the frames (repeatability),
and overlays (LiDAR points coloured by range on the image) before / after.

  python calib/self_calibrate.py --traces outdoor/fifth outdoor/shadyside.central --name handheld
Output: data/results/calibration/<name>/{report.json, overlay.png}; nothing is written to
configs/ (copy the numbers into configs/calibration/camera_lidar.yaml after looking at the overlays).

Q3 mode (Cosmos trial, 2026-10-01): score a fixed set of GT rows, optionally with the frames of a
generated video instead of the raw camera, as a geometry check of synthetic frames:
  IQ1M_DATA=.../data_s4 python calib/self_calibrate.py --traces outdoor/fifth --name q3_cosmos_clean_B_hr \
      --rows-from data/cosmos/trial_hr/meta.json:church_hr --video data/cosmos/out/.../church_hr_clean_B.mp4 --every 2
`--rows-from META:CLIP` takes the GT rows + camera frames of a clip cut by augment/cosmos_prep.py (LiDAR
frame = nearest to the row's lidar_ts); `--video` takes the images from that mp4 (put back on the
1920x1080 fisheye canvas, augment/cosmos_frames.py) instead of the AVI. The report then also has the
edge score at the extrinsics of configs/calibration/camera_lidar.yaml (and its null); `--no-search`
reports only that. No camera time-offset search in this mode.
"""
import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import cv2  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from ouster.sdk import client  # noqa: E402
import yaml  # noqa: E402
from scipy.optimize import minimize  # noqa: E402

from augment.cosmos_frames import clip_frames, restore_canvas  # noqa: E402
from bev.camera_to_bev import rotation  # noqa: E402
from detect.iq1m_lidar import LidarFrames  # noqa: E402
from iq1m_paths import DATA  # noqa: E402

FULL = Path("/home/nas/Personal/Berlin/data")  # raw data + results live in the full root


def lidar_edges(lf: LidarFrames, i: int, jump: float):
    """Foreground depth-step points [M, 3] (sensor frame) and all valid points [K, 3] of frame i."""
    rng = lf.range_image(i)
    xyz = client.destagger(lf.meta, lf.lut(rng).astype(np.float32))  # [beams, cols, 3]
    r = client.destagger(lf.meta, rng).astype(np.float32) / 1000.0
    ok = (r > 1.5) & (r < 30.0) & (xyz[..., 0] > 0.5)
    left, right = np.roll(r, 1, axis=1), np.roll(r, -1, axis=1)
    far_nb = np.maximum(np.where(left > 0, left, 0), np.where(right > 0, right, 0))
    edge = ok & (far_nb - r > jump)
    return xyz[edge], xyz[ok][::7]


def image_edges(img: np.ndarray, sigma: float) -> np.ndarray:
    g = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 1.5)
    mag = np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
    mag = cv2.GaussianBlur(mag, (0, 0), sigma)
    return mag / (np.percentile(mag, 99) + 1e-6)


class Projector:
    def __init__(self, calib: dict) -> None:
        self.k = np.array([[calib["fx"], 0, calib["cx"]], [0, calib["fy"], calib["cy"]], [0, 0, 1]])
        self.d = np.array(calib["k"], dtype=np.float64).reshape(4, 1)
        self.size = (1920, 1080)

    def __call__(self, pts: np.ndarray, p: np.ndarray):
        """LiDAR-frame points -> pixel coords [M, 2] and an in-image mask, for p = yaw pitch roll tx ty tz."""
        ext = {"yaw_deg": p[0], "pitch_deg": p[1], "roll_deg": p[2]}
        cam = (pts - p[3:6]) @ rotation(ext)  # rows: R^T (p - t)
        front = cam[:, 2] > 0.3
        uv = np.full((len(pts), 2), -1.0)
        if front.any():
            uv[front] = cv2.fisheye.projectPoints(cam[front].reshape(-1, 1, 3).astype(np.float64),
                                                  np.zeros(3), np.zeros(3), self.k, self.d)[0].reshape(-1, 2)
        ok = front & (uv[:, 0] >= 0) & (uv[:, 0] < self.size[0] - 1) & (uv[:, 1] >= 0) & (uv[:, 1] < self.size[1] - 1)
        # beyond ~85 deg off-axis the fisheye polynomial folds back: drop those points
        ang = np.degrees(np.arctan2(np.hypot(cam[:, 0], cam[:, 1]), cam[:, 2]))
        return uv, ok & (ang < 70)


MIN_IN_IMAGE = 50  # projected edge points a frame needs to count in the cost (--min-pts lowers it)


def cost(p, proj, samples, key="edges") -> float:
    tot, n = 0.0, 0
    for s in samples:
        uv, ok = proj(s["pts"], np.asarray(p, dtype=np.float64))
        if ok.sum() < MIN_IN_IMAGE:
            continue
        e = s[key]
        tot += float(e[uv[ok, 1].astype(int), uv[ok, 0].astype(int)].sum())
        n += int(ok.sum())
    return -tot / max(n, 1)


def overlay(sample, proj, p, title, ax) -> None:
    uv, ok = proj(sample["all"], np.asarray(p, dtype=np.float64))
    ax.imshow(cv2.cvtColor(sample["img"], cv2.COLOR_BGR2RGB))
    r = np.linalg.norm(sample["all"][ok], axis=1)
    ax.scatter(uv[ok, 0], uv[ok, 1], c=r, s=1.2, cmap="turbo", vmin=1.5, vmax=20, alpha=0.8, linewidths=0)
    ax.set_title(title, fontsize=9)
    ax.axis("off")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--traces", nargs="+", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--frames", type=int, default=60, help="frames per trace")
    ap.add_argument("--jump", type=float, default=0.5)
    ap.add_argument("--rows-from", help="META.json:CLIP of augment/cosmos_prep.py: use that clip's GT rows")
    ap.add_argument("--video", help="with --rows-from: images from this clip video instead of the AVI")
    ap.add_argument("--every", type=int, default=1, help="with --rows-from: every k-th row")
    ap.add_argument("--no-search", action="store_true", help="only score the camera_lidar.yaml extrinsics")
    ap.add_argument("--extrinsics", default=str(REPO / "configs/calibration/camera_lidar.yaml"))
    ap.add_argument("--min-pts", type=int, default=300, help="LiDAR edge points a frame needs (clips along "
                    "walls / buses have few depth steps: lower it and pool more rows)")
    args = ap.parse_args()
    if args.video and not args.rows_from:
        ap.error("--video needs --rows-from")
    global MIN_IN_IMAGE
    MIN_IN_IMAGE = min(MIN_IN_IMAGE, args.min_pts)
    out = FULL / "results/calibration" / args.name
    out.mkdir(parents=True, exist_ok=True)
    proj = Projector(json.load(open(REPO / "configs/calibration/iq1m_camera.json")))
    ext = yaml.safe_load(open(args.extrinsics))
    fixed = np.array([ext["yaw_deg"], ext["pitch_deg"], ext["roll_deg"], *ext["t"]], dtype=np.float64)

    samples = []
    for t in args.traces:
        lf = LidarFrames(t, with_rfl=False)
        cam_ts = np.fromfile(FULL / "iq1m" / t / "camera/ts", dtype="f8")
        cap = cv2.VideoCapture(str(FULL / "iq1m" / t / "camera/video.avi"))
        if args.rows_from:  # fixed GT rows (Q3 mode); no neighbouring frames, no time-offset search
            mpath, clip_name = args.rows_from.split(":")
            clip = json.load(open(mpath))["clips"][clip_name]
            rows, cam_frames = clip["gt_rows"][::args.every], clip["cam_frames"][::args.every]
            lidar_ts = np.load(DATA / "cache/lidar_bev/clean" / t / "lidar_ts.npy")
            images = {}
            if args.video:
                keep = set(rows)
                images = {r: restore_canvas(fr, clip) for r, fr in clip_frames(args.video, clip) if r in keep}
            for r, j in zip(rows, cam_frames):
                i = int(np.argmin(np.abs(lf.ts[:len(lf)] - lidar_ts[r])))
                if abs(lf.ts[i] - lidar_ts[r]) > 0.05:
                    raise ValueError(f"{t} row {r}: no LiDAR frame within 50 ms")
                pts, allp = lidar_edges(lf, i, args.jump)
                if len(pts) < args.min_pts:
                    continue
                if args.video:
                    img = images[r]
                else:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, j)
                    ok, img = cap.read()
                    if not ok:
                        continue
                samples.append({"trace": t, "frame": i, "row": int(r), "pts": pts.astype(np.float64),
                                "all": allp.astype(np.float64), "img": img, "dt": float(cam_ts[j] - lf.ts[i]),
                                "coarse": image_edges(img, 8.0), "edges": image_edges(img, 2.5)})
            print(f"{t}: {sum(s['trace'] == t for s in samples)} frames "
                  f"(rows {rows[0]}..{rows[-1]} every {args.every}, video={args.video})", flush=True)
            continue
        for i in np.linspace(200, len(lf) - 200, args.frames).astype(int):
            pts, allp = lidar_edges(lf, int(i), args.jump)
            if len(pts) < args.min_pts:
                continue
            j = int(np.argmin(np.abs(cam_ts - lf.ts[i])))
            imgs = {}
            for dj in range(-3, 4):  # neighbouring camera frames, for the time-offset search
                cap.set(cv2.CAP_PROP_POS_FRAMES, j + dj)
                ok, img = cap.read()
                if ok:
                    imgs[dj] = img
            if 0 not in imgs:
                continue
            samples.append({"trace": t, "frame": int(i), "pts": pts.astype(np.float64), "all": allp.astype(np.float64),
                            "img": imgs[0], "dt": float(cam_ts[j] - lf.ts[i]),
                            "coarse": image_edges(imgs[0], 8.0), "edges": image_edges(imgs[0], 2.5),
                            **{f"edges_dj{dj}": image_edges(im, 2.5) for dj, im in imgs.items()}})
        print(f"{t}: {sum(s['trace'] == t for s in samples)} frames", flush=True)
    if not samples:
        raise SystemExit("no usable frames")

    # null: LiDAR of one frame against the image of another (half the list away)
    shuffled = [dict(s, edges=samples[(k + len(samples) // 2) % len(samples)]["edges"]) for k, s in enumerate(samples)]
    zero = np.zeros(6)
    if args.no_search:
        report = {
            "traces": args.traces, "frames": len(samples), "rows_from": args.rows_from, "video": args.video,
            "every": args.every, "extrinsics": args.extrinsics,
            "min_pts": args.min_pts, "edge_points": int(sum(len(s["pts"]) for s in samples)),
            "edge_score": {"assumed_zero": -cost(zero, proj, samples), "camera_lidar_yaml": -cost(fixed, proj, samples),
                           "null_mismatched_pairs_at_yaml": -cost(fixed, proj, shuffled)},
            "camera_minus_lidar_dt_ms_median": float(np.median([s["dt"] for s in samples]) * 1e3),
        }
        json.dump(report, open(out / "report.json", "w"), indent=2)
        print(json.dumps(report, indent=2))
        return
    # coarse grid on rotation
    best, best_c = zero, cost(zero, proj, samples, "coarse")
    for yaw in np.arange(-8, 8.1, 1.0):
        for pitch in np.arange(-8, 8.1, 1.0):
            for roll in np.arange(-4, 4.1, 2.0):
                p = np.array([yaw, pitch, roll, 0, 0, 0])
                c = cost(p, proj, samples[::3], "coarse")
                if c < best_c:
                    best, best_c = p, c
    print("coarse optimum", best[:3], flush=True)

    def refine(start, subset, key="edges"):
        def f(p):
            if np.abs(p[3:]).max() > 0.25:
                return 0.0
            return cost(p, proj, subset, key)
        r = minimize(f, start, method="Nelder-Mead",
                     options={"initial_simplex": start + np.vstack([np.zeros(6), np.diag([1, 1, 1, .05, .05, .05])]),
                              "xatol": 0.01, "fatol": 1e-5, "maxiter": 600})
        r = minimize(lambda p: f(p), r.x, method="Nelder-Mead",
                     options={"initial_simplex": r.x + np.vstack([np.zeros(6), np.diag([.3, .3, .3, .02, .02, .02])]),
                              "xatol": 0.005, "fatol": 1e-6, "maxiter": 600})
        return r.x, float(r.fun)

    opt, c_opt = refine(best, samples)
    rot_only = minimize(lambda q: cost(np.r_[q, 0, 0, 0], proj, samples), best[:3], method="Nelder-Mead",
                        options={"xatol": 0.01, "fatol": 1e-6}).x
    halves = [refine(best, samples[0::2])[0], refine(best, samples[1::2])[0]]
    per_trace = {t: refine(best, [s for s in samples if s["trace"] == t])[0].round(3).tolist() for t in args.traces}
    offsets = {} if args.rows_from else {
        dj: -cost(opt, proj, [s for s in samples if f"edges_dj{dj}" in s], f"edges_dj{dj}") for dj in range(-3, 4)}
    report = {
        "traces": args.traces, "frames": len(samples), "convention": "p_lidar = R p_cam + t; see bev/camera_to_bev.py",
        "rows_from": args.rows_from, "video": args.video, "every": args.every, "extrinsics": args.extrinsics,
        "min_pts": args.min_pts, "edge_points": int(sum(len(s["pts"]) for s in samples)),
        "optimum": dict(zip(["yaw_deg", "pitch_deg", "roll_deg", "tx", "ty", "tz"], np.round(opt, 3).tolist())),
        "optimum_minus_yaml": dict(zip(["yaw_deg", "pitch_deg", "roll_deg", "tx", "ty", "tz"],
                                       np.round(opt - fixed, 3).tolist())),
        "rotation_only_optimum_deg": np.round(rot_only, 3).tolist(),
        "edge_score": {"assumed_zero": -cost(zero, proj, samples), "camera_lidar_yaml": -cost(fixed, proj, samples),
                       "optimum": -c_opt,
                       "rotation_only": -cost(np.r_[rot_only, 0, 0, 0], proj, samples),
                       "null_mismatched_pairs_at_optimum": -cost(opt, proj, shuffled),
                       "null_mismatched_pairs_at_yaml": -cost(fixed, proj, shuffled)},
        "repeatability_two_halves": [np.round(h, 3).tolist() for h in halves],
        "per_trace_optimum": per_trace,
        "edge_score_vs_camera_frame_offset": {str(k): round(v, 4) for k, v in offsets.items()},
        "camera_minus_lidar_dt_ms_median": float(np.median([s["dt"] for s in samples]) * 1e3),
    }
    json.dump(report, open(out / "report.json", "w"), indent=2)
    print(json.dumps(report, indent=2))

    pick = samples[:: max(1, len(samples) // 4)][:4]
    fig, ax = plt.subplots(len(pick), 2, figsize=(20, 5.8 * len(pick)))
    for r, s in enumerate(pick):
        overlay(s, proj, zero, f"{s['trace']} frame {s['frame']}: assumed (all zero)", ax[r, 0])
        overlay(s, proj, opt, f"self-calibrated {np.round(opt, 2).tolist()}", ax[r, 1])
    fig.tight_layout()
    fig.savefig(out / "overlay.png", dpi=70)
    print(out / "overlay.png")


if __name__ == "__main__":
    main()
