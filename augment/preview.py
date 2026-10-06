"""Preview figures of the degradation models (one frame, every condition and level).

  python augment/preview.py camera --trace outdoor/fifth --row 10450
  python augment/preview.py bev --trace outdoor/fifth --row 10450      (needs the BEV caches)
Output: <data root>/figures/degradation/{camera,lidar,radar}_<trace>_<row>.png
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
import yaml  # noqa: E402

from iq1m_paths import DATA  # noqa: E402

CFG = yaml.safe_load(open(REPO / "configs/degradation.yaml"))
LEVELS = CFG["levels"]


def label(sensor: str, cond: str, level: int) -> str:
    c = CFG[sensor].get(cond, {})
    i = level - 1
    for key, fmt in (("rate_mm_h", "{} mm/h"), ("visibility_m", "visibility {} m"), ("exposure", "light x{:.4f}"),
                     ("coverage", "{:.0%} covered"), ("sector_deg", "{} deg blocked"),
                     ("cover_two_way_db", "cover {} dB"), ("gamma_db_km", "{} dB/km")):
        if key in c:
            return fmt.format(c[key][i])
    return ""


def pinhole_image(trace: str, row: int):
    from bev.camera_geometry import nearest_camera, pinhole, undistort_maps
    ts = np.load(DATA / "cache/lidar_bev/clean" / trace / "ts.npy")
    cam_ts = np.fromfile(DATA / "iq1m" / trace / "camera/ts", dtype="f8")
    i = int(nearest_camera(cam_ts, ts[row:row + 1])[0])
    cap = cv2.VideoCapture(str(DATA / "iq1m" / trace / "camera/video.avi"))
    cap.set(cv2.CAP_PROP_POS_FRAMES, i)
    ok, frame = cap.read()
    k = pinhole(640, 360, 113.0)
    maps = undistort_maps(json.load(open(REPO / "configs/calibration/iq1m_camera.json")), k, (640, 360))
    return cv2.cvtColor(cv2.remap(frame, *maps, cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB), k


def cmd_camera(args) -> None:
    from augment.camera_physics import CONDITIONS, Degrader
    img, k = pinhole_image(args.trace, args.row)
    fig, ax = plt.subplots(len(CONDITIONS), 5, figsize=(22, 2.6 * len(CONDITIONS)))
    for r, cond in enumerate(CONDITIONS):
        ax[r, 0].imshow(img)
        ax[r, 0].set_title(f"{cond}: clean", fontsize=9)
        for level in LEVELS:
            out = Degrader(cond, level, args.trace, "clean", k)(img, args.row)
            ax[r, level].imshow(out)
            ax[r, level].set_title(f"{cond} S{level} ({label('camera', cond, level)})", fontsize=9)
    for a in ax.ravel():
        a.axis("off")
    fig.tight_layout()
    out = DATA / "figures/degradation" / f"camera_{args.trace.replace('/', '_')}_{args.row}.png"
    fig.savefig(out, dpi=90)
    print(out)


def cmd_bev(args) -> None:
    from eval.figures import draw_fan
    gt = np.unpackbits(np.load(DATA / "cache/lidar_bev/clean" / args.trace / "occ.npy", mmap_mode="r")[
        args.row], axis=-1, count=256).astype(bool)
    for sensor, folder, conds, color in (("lidar", "lidar_bev", ("rain", "snow", "smoke", "mud"), (0.1, 0.5, 0.1)),
                                         ("radar", "radar_bev", ("rain", "snow", "smoke", "mud"), (0.8, 0.1, 0.1)),
                                         ("camera", "camera_bev", ("night", "rain", "snow", "smoke", "mud"), (0.1, 0.3, 0.8))):
        fig, ax = plt.subplots(len(conds), 5, figsize=(24, 2.9 * len(conds)))
        for r, cond in enumerate(conds):
            for c, variant in enumerate(["clean"] + [f"{cond}_s{l}" for l in LEVELS]):
                f = DATA / "cache" / folder / variant / args.trace / "occ.npy"
                a = ax[r, c]
                if not f.exists():
                    a.axis("off")
                    a.set_title(f"{variant}: not built", fontsize=9)
                    continue
                occ = np.unpackbits(np.load(f, mmap_mode="r")[args.row], axis=-1, count=256).astype(bool)
                draw_fan(a, occ, gt, color, f"{sensor} {variant}" + (
                    f" ({label(sensor, cond, c)})" if c else ""))
        fig.tight_layout()
        out = DATA / "figures/degradation" / f"{sensor}_{args.trace.replace('/', '_')}_{args.row}.png"
        fig.savefig(out, dpi=80)
        print(out)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("what", choices=["camera", "bev"])
    p.add_argument("--trace", default="outdoor/fifth")
    p.add_argument("--row", type=int, default=10450)
    args = p.parse_args()
    {"camera": cmd_camera, "bev": cmd_bev}[args.what](args)


if __name__ == "__main__":
    main()
