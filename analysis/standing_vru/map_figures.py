"""Stage 4 (explore/standing-vru): figures of the C and C+R-GRT feature maps for the example pair and the extra pairs. CPU, reads maps/*.npz from feature_maps.py.

Panels (BEV, 7 m x 7 m window around the ground-truth box, drawn yellow; x right, forward up):
  camera      the fisheye frame as the networks see it (camnet cylinder), the box projected with the camera-LiDAR calibration
  GRT map     the radar channel that enters C+R-GRT (GRT occupancy probability on the BEV grid)
  C cam       C: L2 norm of the lifted camera features (1024 channels), relative to the frame's 99th percentile
  C score     C: VRU score field = centre head x VRU mask (what the detector ranks)
  C+R fused   C+R-GRT: first three principal components of the 128-channel BEV the decoder reads (per-frame colours)
  C+R score   C+R-GRT: VRU score field
  no camera / no radar   the same C+R-GRT network with its camera features / radar map zeroed (the rows camera_absent / radar_absent): out of its training
              distribution, so a readout of what each input carries, not a result about a trained single-sensor model
EXPLORATORY: development fold fifth, seed 0, clean-trained networks.

  python analysis/standing_vru/map_figures.py --maps <npz> --rows 5820 10368 --out docs/explore/standing-vru-assets/figures/example_pair.png
"""
import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import Polygon  # noqa: E402

import svru_lib as L  # noqa: E402
from detect import gt_build as GB  # noqa: E402

TRACE = "outdoor/fifth"
YEL = "#FFD400"
HALF = 3.5
heat = LinearSegmentedColormap.from_list("score", ["#FFFFFF", "#F6C7C7", "#C62828", "#4A0A0A"])
blue = LinearSegmentedColormap.from_list("feat", ["#FFFFFF", "#9DB8E8", "#1565C0", "#0B2A5B"])


def truth_box(T, row):
    t = T[(T.row == row) & T.near_vru].iloc[0]
    recs = [b for b in json.load(open(GB.ROOT / "det-gt-v1-dev" / "boxes.json")) if b["trace"] == TRACE and b["row"] == row and abs(b["x"] - t.x) < 1e-3]
    return t, recs[0]


def corners(b):
    c, s = np.cos(b["yaw"]), np.sin(b["yaw"])
    l, w = max(b["l"], 0.4) / 2, max(b["w"], 0.4) / 2
    xy = np.array([[l, w], [l, -w], [-l, -w], [-l, w]])
    xy = xy @ np.array([[c, s], [-s, c]]) + [b["x"], b["y"]]
    zb, zt = b["z"] - b["h"] / 2, b["z"] + b["h"] / 2
    return np.array([[x, y, z] for z in (zb, zt) for x, y in xy])


def camera_panel(ax, row, b, cam_img):
    from bev.camera_to_bev import rotation
    ext = yaml.safe_load(open(REPO / "configs/calibration/camera_lidar.yaml"))
    fov = yaml.safe_load(open(REPO / "configs/fov.yaml"))
    q = (corners(b) - np.array(ext["t"], dtype=np.float64)) @ rotation(ext)
    az0, az1 = float(fov["az_min"]), float(fov["az_max"])
    u = (np.degrees(np.arctan2(q[:, 0], q[:, 2])) - az0) / (az1 - az0) * 447
    v = (30.0 - np.degrees(np.arctan2(-q[:, 1], np.hypot(q[:, 0], q[:, 2])))) / 60.0 * 239
    ax.imshow(cam_img)
    for i, j in [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]:
        ax.plot([u[i], u[j]], [v[i], v[j]], color="k", lw=3.2)
        ax.plot([u[i], u[j]], [v[i], v[j]], color=YEL, lw=1.6)
    cx, cy = u.mean(), v.mean()
    ax.set_xlim(max(cx - 70, 0), min(cx + 70, 447)), ax.set_ylim(min(cy + 60, 239), max(cy - 80, 0))
    ax.set_xticks([]), ax.set_yticks([])


def bev_panel(ax, m, t, cmap, vmax, title, b):
    """m [224, 384]: rows Z forward (0.1 m), columns X right from -19.2."""
    ext = (-19.2, 19.2, 0, 22.4)
    ax.imshow(m.astype(np.float32), origin="lower", extent=ext, cmap=cmap, vmin=0, vmax=vmax, interpolation="nearest")
    c = corners(b)[:4]
    ax.add_patch(Polygon(np.c_[-c[:, 1], c[:, 0]], closed=True, fill=False, ec="k", lw=3.4))
    ax.add_patch(Polygon(np.c_[-c[:, 1], c[:, 0]], closed=True, fill=False, ec=YEL, lw=1.8))
    cx, cy = -t.y, t.x
    ax.set_xlim(cx - HALF, cx + HALF), ax.set_ylim(cy - HALF, cy + HALF)
    ax.set_aspect("equal"), ax.set_xticks([]), ax.set_yticks([])
    Z, X = np.meshgrid((np.arange(224) + .5) * .1, (np.arange(384) + .5) * .1 - 19.2, indexing="ij")
    box_max = float(m.astype(np.float32)[np.hypot(Z - t.x, X - cx) < 1.0].max())
    ax.set_title(f"{title}\nmax within 1 m: {box_max:.2f}", fontsize=9, linespacing=1.2)


def render(npz, rows: list, labels: list, out: Path, panels: list) -> None:
    from sbev.data import Sources
    T = L.truths("fifth")
    src = Sources("grt")
    fig, axes = plt.subplots(len(rows), len(panels), figsize=(2.3 * len(panels), 2.55 * len(rows)))
    axes = np.atleast_2d(axes)
    for i, row in enumerate(rows):
        t, b = truth_box(T, row)
        img = src.image(TRACE, row, "clean")
        g = lambda m, v, k: npz[f"{m}|{v}|{row}|{k}"].astype(np.float32)           # noqa: E731
        for j, (kind, m, v, k, title) in enumerate(panels):
            ax = axes[i, j]
            if kind == "cam":
                camera_panel(ax, row, b, img)
                ax.set_title(f"{labels[i]}\nrow {row}, {t.range:.1f} m, ego {t.ego_v:.1f} m/s", fontsize=9, linespacing=1.2)
            elif kind == "pca":
                x = npz[f"{m}|{v}|{row}|{k}"].astype(np.float32).transpose(1, 2, 0)
                ax.imshow(x, origin="lower", extent=(-19.2, 19.2, 0, 22.4), interpolation="nearest")
                c = corners(b)[:4]
                ax.add_patch(Polygon(np.c_[-c[:, 1], c[:, 0]], closed=True, fill=False, ec="k", lw=3.4))
                ax.add_patch(Polygon(np.c_[-c[:, 1], c[:, 0]], closed=True, fill=False, ec=YEL, lw=1.8))
                ax.set_xlim(-t.y - HALF, -t.y + HALF), ax.set_ylim(t.x - HALF, t.x + HALF), ax.set_aspect("equal"), ax.set_xticks([]), ax.set_yticks([])
                ax.set_title(title, fontsize=9, linespacing=1.2)
            else:
                mm = g(m, v, k)
                vmax = 1.0 if kind == "prob" else float(np.percentile(mm[mm > 0], 99)) if (mm > 0).any() else 1.0
                bev_panel(ax, mm, t, heat if kind == "prob" else blue, vmax, title, b)
    fig.tight_layout(h_pad=3.0)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)


PANELS_FULL = [("cam", None, None, None, ""),
               ("prob", "cr_grt", "clean", "grt_in", "GRT map\n(radar input of C+R)"),
               ("feat", "c", "clean", "cam_energy", "C: camera BEV\nfeature energy"),
               ("prob", "c", "clean", "score", "C: VRU score"),
               ("pca", "cr_grt", "clean", "fused_pca", "C+R: fused BEV\n(PCA colours)"),
               ("prob", "cr_grt", "clean", "score", "C+R-GRT: VRU score"),
               ("prob", "cr_grt", "camera_absent", "score", "C+R, camera zeroed:\nVRU score"),
               ("prob", "cr_grt", "radar_absent", "score", "C+R, radar zeroed:\nVRU score")]
PANELS_SHORT = [("cam", None, None, None, ""), ("prob", "cr_grt", "clean", "grt_in", "GRT map\n(radar input)"),
                ("prob", "c", "clean", "score", "C: VRU score"), ("prob", "cr_grt", "clean", "score", "C+R-GRT: VRU score"),
                ("prob", "cr_grt", "camera_absent", "score", "C+R, camera zeroed"), ("prob", "cr_grt", "radar_absent", "score", "C+R, radar zeroed")]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--maps", required=True)
    ap.add_argument("--rows", nargs="+", type=int, required=True)
    ap.add_argument("--labels", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--short", action="store_true")
    a = ap.parse_args()
    from fusion.dev_split import refuse_final
    refuse_final([TRACE])
    render(np.load(a.maps), a.rows, a.labels, Path(a.out), PANELS_SHORT if a.short else PANELS_FULL)


if __name__ == "__main__":
    main()
