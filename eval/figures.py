"""Figures for understanding + reports (kick-off 9/28, meetings, poster). Output: data/figures/.

  orient       3-frame landmark check: camera | LiDAR band used for GT | GT polar BEV, all sharing
               the BEV azimuth index. Result (9/25): index 0 = left (−90°), camera not mirrored.
  gt-pipeline  How GT is made (range image → 26 middle beams → height band → polar / fan BEV),
               plus why beam dropout was replaced by sector occlusion.
  table0       Per-frame Chamfer, our GRT rerun vs the authors' released eval (3D + BEV).
  panel        GT | R | L (sector blocked) | LR fusion for one frame, as fan and polar images.
               Frame (rule fixed before looking): among frames whose blocked sector holds ≥ 10% of
               the GT points, the one with LR error closest to their median.

Usage:
  python eval/figures.py orient --trace outdoor/fifth --fracs 0.3 0.55 0.8
  python eval/figures.py gt-pipeline --frame 23994
  python eval/figures.py table0
  python eval/figures.py panel --run pilot_rl --scenario sector60
"""

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import cv2  # noqa: E402
import matplotlib  # noqa: E402
import matplotlib.ticker  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402
from roverd.sensors import OSLidarDepth  # noqa: E402
from roverd.transforms.ouster import Destagger  # noqa: E402

from iq1m_paths import DATA  # noqa: E402  (IQ1M_DATA selects the data root)
FIG = DATA / "figures"
N_AZ, N_RNG = 1024, 256
# nrdk Occupancy2D (grt/config/transforms/lidar2d.yaml): crop_az 0.25, crop_el 0.4
CROP_AZ, CROP_EL = 0.25, 0.4
_FOV_CFG = yaml.safe_load(open(REPO / "configs/fov.yaml"))
FOV = (float(_FOV_CFG["az_min"]), float(_FOV_CFG["az_max"]))


def load_gt(trace: str, i: int) -> np.ndarray:
    d = DATA / "cache/lidar_bev/clean" / trace
    return np.unpackbits(np.load(d / "occ.npy", mmap_mode="r")[i], axis=-1, count=N_RNG).astype(bool)


def camera_frame(trace: str, t: float) -> np.ndarray:
    root = DATA / "iq1m" / trace
    cam_ts = np.fromfile(root / "camera/ts", dtype=np.float64)
    cap = cv2.VideoCapture(str(root / "camera/video.avi"))
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(np.argmin(np.abs(cam_ts - t))))
    ok, img = cap.read()
    if not ok:
        raise RuntimeError(f"could not read camera frame of {trace} at t={t}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def lidar_band(trace: str, t: float) -> np.ndarray:
    """Destaggered range (m) of exactly the beams / columns GRT's Occupancy2D uses."""
    lid = OSLidarDepth(str(DATA / "iq1m" / trace / "lidar"))
    j = int(np.argmin(np.abs(lid.metadata.timestamps - t)))
    rng = np.asarray(Destagger()(lid[j]).rng)[0, 0].astype(np.float32) / 1000.0
    el, az = rng.shape
    e0, a0 = int(CROP_EL * el), int(CROP_AZ * az)
    return rng[e0:el - e0, a0:az - a0]


def cmd_orient(args) -> None:
    trace = args.trace
    lidar_ts = np.load(DATA / "cache/lidar_bev/clean" / trace / "lidar_ts.npy")
    fig, axes = plt.subplots(3, len(args.fracs), figsize=(6 * len(args.fracs), 11))
    ticks = np.linspace(0, N_AZ - 1, 5)
    for c, frac in enumerate(args.fracs):
        i = int(frac * (len(lidar_ts) - 1))
        t = float(lidar_ts[i])
        axes[0, c].imshow(camera_frame(trace, t))
        axes[0, c].set_title(f"{trace} frame {i}: camera (as recorded)")
        band = lidar_band(trace, t)
        axes[1, c].imshow(np.where(band > 0, np.clip(band, 0, 22.4), np.nan), aspect="auto",
                          cmap="turbo_r", interpolation="nearest")
        axes[1, c].set_title("LiDAR band used for GT (range m, near = red)")
        gt = load_gt(trace, i)
        axes[2, c].imshow(gt.T, origin="lower", aspect="auto", cmap="gray_r",
                          interpolation="nearest")
        axes[2, c].set_title("GT polar BEV (y: range bin, up = far)")
        for r in (1, 2):
            axes[r, c].set_xticks(ticks, [f"{int(k)}" for k in ticks])
            axes[r, c].set_xlabel("BEV azimuth index (0 → 1023)")
        axes[0, c].axis("off")
    fig.tight_layout()
    out = FIG / f"orient_{trace.replace('/', '_')}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=80)
    print(out)


# ---------------------------------------------------------------- shared drawing helpers
RES = 0.0874  # m per range bin (all I/Q-1M outdoor / bike traces)
RMAX = N_RNG * RES


def unpack(path: Path, i: int) -> np.ndarray:
    return np.unpackbits(np.load(path, mmap_mode="r")[i], axis=-1, count=N_RNG).astype(bool)


def fan_lookup(height: int = 500):
    """Pixel -> (azimuth index, range bin) for a top-down fan; index 0 = left (-90°), verified
    by `orient`. Returns (j, ir, valid) arrays of shape [height, 2*height]."""
    x = np.linspace(-RMAX, RMAX, 2 * height)
    y = np.linspace(RMAX, 0, height)
    X, Y = np.meshgrid(x, y)
    r = np.hypot(X, Y)
    a = np.degrees(np.arctan2(X, Y))  # 0 = straight ahead, negative = left
    j = np.rint((a + 90.0) / 180.0 * (N_AZ - 1)).astype(int)
    ir = np.floor(r / RES).astype(int)
    valid = (r < RMAX) & (np.abs(a) <= 90.0)
    return np.clip(j, 0, N_AZ - 1), np.clip(ir, 0, N_RNG - 1), valid


_FAN = None


def to_fan(polar: np.ndarray, thicken: int = 2) -> np.ndarray:
    """Bool polar [1024, 256] -> bool fan image (dilated a little so points survive a slide)."""
    global _FAN
    if _FAN is None:
        _FAN = fan_lookup()
    j, ir, valid = _FAN
    img = polar[j, ir] & valid
    if thicken:
        img = cv2.dilate(img.astype(np.uint8), np.ones((thicken, thicken), np.uint8)) > 0
    return img


def draw_fan(ax, pred: np.ndarray | None, gt: np.ndarray, color, title: str,
             fov: tuple[float, float] | None = FOV,
             sector: np.ndarray | None = None) -> None:
    """Prediction (colour) over GT (light grey) in a top-down fan with range rings."""
    h = fan_lookup()[2].shape[0]
    rgb = np.ones((h, 2 * h, 3))
    valid = fan_lookup()[2]
    rgb[~valid] = 0.97
    rgb[to_fan(gt)] = (0.75, 0.75, 0.75)
    if pred is not None:
        rgb[to_fan(pred)] = color
    ax.imshow(rgb, extent=(-RMAX, RMAX, 0, RMAX))
    if sector is not None and sector.any():
        az = np.linspace(-90, 90, N_AZ)[sector]
        for a in (az.min(), az.max()):
            t = np.radians(a)
            ax.plot([0, RMAX * np.sin(t)], [0, RMAX * np.cos(t)], color="k", lw=0.8, ls="--")
        ts = np.radians(np.linspace(az.min(), az.max(), 30))
        ax.fill(np.r_[0, RMAX * np.sin(ts)], np.r_[0, RMAX * np.cos(ts)], color="k", alpha=0.08)
    for rr in (5, 10, 15, 20):
        t = np.radians(np.linspace(-90, 90, 181))
        ax.plot(rr * np.sin(t), rr * np.cos(t), color="0.85", lw=0.6, zorder=0)
        ax.text(0.3, rr + 0.2, f"{rr} m", fontsize=7, color="0.5")
    if fov is not None:
        for a in fov:
            t = np.radians(a)
            ax.plot([0, RMAX * np.sin(t)], [0, RMAX * np.cos(t)], color="tab:orange", lw=1.0)
    ax.set_title(title, fontsize=10)
    ax.set_xlim(-RMAX, RMAX)
    ax.set_ylim(0, RMAX)
    ax.set_aspect("equal")
    ax.axis("off")


def draw_polar(ax, pred: np.ndarray | None, gt: np.ndarray, color, title: str,
               fov: tuple[float, float] | None = FOV,
               sector: np.ndarray | None = None) -> None:
    """Same content in the model's own grid: x = azimuth (deg), y = range (m)."""
    rgb = np.ones((N_RNG, N_AZ, 3))
    rgb[gt.T] = (0.75, 0.75, 0.75)
    if pred is not None:
        rgb[pred.T] = color
    ax.imshow(rgb, origin="lower", aspect="auto", extent=(-90, 90, 0, RMAX),
              interpolation="nearest")
    if sector is not None and sector.any():
        az = np.linspace(-90, 90, N_AZ)[sector]
        ax.axvspan(az.min(), az.max(), color="k", alpha=0.08)
    if fov is not None:
        for a in fov:
            ax.axvline(a, color="tab:orange", lw=1.0)
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("azimuth (deg, − = left)")
    ax.set_ylabel("range (m)")


# ---------------------------------------------------------------- Figure: how GT is made
def cmd_gt_pipeline(args) -> None:
    from augment.lidar_corrupt import sector_mask
    from roverd.transforms.ouster import ConfigCache

    trace, i = args.trace, args.frame
    cache = DATA / "cache/lidar_bev"
    lidar_ts = np.load(cache / "clean" / trace / "lidar_ts.npy")
    t = float(lidar_ts[i])
    lid = OSLidarDepth(str(DATA / "iq1m" / trace / "lidar"))
    sample = lid[int(np.argmin(np.abs(lid.metadata.timestamps - t)))]
    rng = np.asarray(Destagger()(sample).rng)[0, 0].astype(np.float32) / 1000.0
    el, az = rng.shape
    e0, a0 = int(CROP_EL * el), int(CROP_AZ * az)
    front = rng[:, a0:az - a0]
    alt = np.radians(np.asarray(ConfigCache()[sample.intrinsics].beam_altitude_angles))

    fig = plt.figure(figsize=(16, 9.5))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.05])
    ax = fig.add_subplot(gs[0, 0])
    ax.imshow(camera_frame(trace, t))
    ax.set_title("① Scene (camera, for context only)", fontsize=10)
    ax.axis("off")

    ax = fig.add_subplot(gs[0, 1])
    ax.imshow(np.where(front > 0, np.clip(front, 0, RMAX), np.nan), aspect="auto",
              cmap="turbo_r", extent=(-90, 90, el - 0.5, -0.5), interpolation="nearest")
    ax.axhspan(e0 - 0.5, el - e0 - 0.5, fill=False, ec="k", lw=1.5)
    ax.set_title(f"② LiDAR range image, front 180° ({el} beams)\n"
                 f"box = middle {el - 2 * e0} beams kept for GT", fontsize=10)
    ax.set_xlabel("azimuth (deg, − = left)")
    ax.set_ylabel("beam")

    ax = fig.add_subplot(gs[0, 2])
    band = front[e0:el - e0]
    a_band = alt[e0:el - e0][:, None]
    r_h = np.cos(a_band) * band
    z = np.sin(a_band) * band
    ok = band > 0
    keep = ok & (z >= -0.3) & (z <= 0.6)
    ax.scatter(r_h[ok & ~keep], z[ok & ~keep], s=1, c="0.7", label="dropped (outside height band)")
    ax.scatter(r_h[keep], z[keep], s=1, c="k", label="kept → GT")
    ax.axhspan(-0.3, 0.6, color="tab:green", alpha=0.08)
    ax.set_xlim(0, RMAX)
    ax.set_xlabel("horizontal range (m)")
    ax.set_ylabel("height z vs LiDAR (m)")
    ax.set_title("③ Side view of those beams: keep z ∈ [−0.3, 0.6] m", fontsize=10)
    ax.legend(fontsize=8, markerscale=6, loc="upper right")

    gt = unpack(cache / "clean" / trace / "occ.npy", i)
    x4 = unpack(cache / "beam_dropout_x4" / trace / "occ.npy", i)
    s60 = unpack(cache / "sector60" / trace / "occ.npy", i)
    sec = sector_mask(t, 60.0)
    draw_fan(fig.add_subplot(gs[1, 0]), gt, np.zeros_like(gt), (0, 0, 0),
             "④ GT: kept points → polar grid (1024 az × 256 × 8.7 cm)", fov=None)
    draw_fan(fig.add_subplot(gs[1, 1]), x4, gt, (0.1, 0.5, 0.1),
             "⑤ Beam dropout ×4 (32 of 128 beams): L ≈ GT\n→ too mild, dropped", fov=None)
    draw_fan(fig.add_subplot(gs[1, 2]), s60, gt, (0.1, 0.5, 0.1),
             "⑥ Sector occlusion 60° (mud / dust): L loses a wedge\n→ used in Table 3",
             fov=None, sector=sec)
    fig.suptitle(f"How the BEV ground truth is built from LiDAR ({trace}, frame {i}); "
                 "grey = GT, green = corrupted LiDAR", fontsize=12)
    fig.tight_layout()
    out = FIG / "gt_pipeline.png"
    fig.savefig(out, dpi=args.dpi)
    print(out)


# ---------------------------------------------------------------- Figure: Table 0 reproduction
def cmd_table0(args) -> None:
    traces = ["outdoor/fifth", "outdoor/shadyside.central", "outdoor/shadyside.west"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.4))
    for ax, (ckpt, key, unit, label) in zip(axes, [
            ("base", "occupancy3d/chamfer", 4 * RES, "3D occupancy (base)"),
            ("occ2d", "occupancy2d/chamfer", RES, "BEV occupancy (occ2d)")]):
        a = np.concatenate([np.load(DATA / f"iq1m-checkpoints/{ckpt}/small/eval/{t}/metrics.npz")[key]
                            for t in traces]) * unit
        b = np.concatenate([np.load(DATA / f"results/grt_eval/{ckpt}/{t}/metrics.npz")[key]
                            for t in traces]) * unit
        lo, hi = max(min(a.min(), b.min()), 0.05), max(a.max(), b.max())
        ax.hexbin(a, b, gridsize=120, bins="log", xscale="log", yscale="log", cmap="Blues",
                  mincnt=1, extent=(np.log10(lo), np.log10(hi), np.log10(lo), np.log10(hi)))
        ax.plot([lo, hi], [lo, hi], color="tab:red", lw=0.8, ls="--")
        rel = abs(b.mean() - a.mean()) / a.mean() * 100
        ax.set_title(f"{label}\nauthors {a.mean():.3f} m · ours {b.mean():.3f} m "
                     f"(Δ {rel:.3f}%), {len(a):,} frames", fontsize=10)
        ax.set_xlabel("authors' released eval, per-frame Chamfer (m)")
        ax.set_ylabel("our rerun on this server (m)")
        ax.set_aspect("equal")
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
            axis.set_minor_formatter(matplotlib.ticker.FuncFormatter(
                lambda v, _: f"{v:g}" if f"{v:g}"[0] in "25" else ""))
    fig.suptitle("Table 0: GRT reproduces exactly on I/Q-1M outdoor test "
                 "(fifth, shadyside.central, shadyside.west)", fontsize=12)
    fig.tight_layout()
    out = FIG / "table0_reproduction.png"
    fig.savefig(out, dpi=args.dpi)
    print(out)


# ---------------------------------------------------------------- Figure: BEV comparison panel
def cmd_panel(args) -> None:
    from augment.lidar_corrupt import sector_mask

    trace, run, scen = args.trace, args.run, args.scenario
    res = DATA / "results/chamfer"
    lr = np.load(res / f"fusion_{run}_{scen}_LR_fov56" / trace / "metrics.npz")["chamfer_m"]
    r_m = np.load(res / "R_clean_fov56" / trace / "metrics.npz")["chamfer_m"]
    l_m = np.load(res / f"L_{scen}_fov56" / trace / "metrics.npz")["chamfer_m"]
    lidar_ts = np.load(DATA / "cache/lidar_bev/clean" / trace / "lidar_ts.npy")
    width = float(scen.replace("sector", ""))
    # Rule (decided 9/25, before looking): among frames whose blocked sector holds at least
    # `min_sector_gt` of the frame's GT points, take the one with LR error closest to the median
    # of those frames. The plain all-frame median mostly lands on an empty sector.
    packed = np.load(DATA / "cache/lidar_bev/clean" / trace / "occ.npy", mmap_mode="r")
    frac = np.zeros(len(lr))
    for s in range(0, len(lr), 2000):
        cols = np.unpackbits(np.asarray(packed[s:s + 2000]), axis=-1).sum(-1)  # [n, 1024]
        for k in range(cols.shape[0]):
            tot = cols[k].sum()
            m = sector_mask(float(lidar_ts[s + k]), width)
            frac[s + k] = cols[k, m].sum() / tot if tot else 0.0
    pool = np.nonzero(frac >= args.min_sector_gt)[0]
    if args.frame is not None:
        i = args.frame
    else:
        i = int(pool[np.argmin(np.abs(lr[pool] - np.median(lr[pool])))])
    print(f"{len(pool)} of {len(lr)} frames have >= {args.min_sector_gt:.0%} of GT in the "
          f"blocked sector; on those: L {np.median(l_m[pool]):.3f} / LR {np.median(lr[pool]):.3f} "
          f"/ R {np.median(r_m[pool]):.3f} m median")
    sec = sector_mask(float(lidar_ts[i]), width)
    c = DATA / "cache"
    gt = unpack(c / "lidar_bev/clean" / trace / "occ.npy", i)
    maps = [
        (None, "GT (clean LiDAR)", None, None),
        (unpack(c / "radar_bev/clean" / trace / "occ.npy", i), "R (GRT radar)", (0.15, 0.35, 0.8), r_m[i]),
        (unpack(c / f"lidar_bev/{scen}" / trace / "occ.npy", i),
         f"L with {scen[6:]}° sector blocked", (0.1, 0.55, 0.1), l_m[i]),
        (unpack(c / f"fusion_bev/{run}/{scen}/LR" / trace / "occ.npy", i),
         "LR fusion (pilot, no camera yet)", (0.55, 0.15, 0.6), lr[i]),
    ]
    for style, draw in (("fan", draw_fan), ("polar", draw_polar)):
        fig, axes = plt.subplots(1, 4, figsize=(20, 3.9 if style == "fan" else 4.6))
        for ax, (pred, name, color, cd) in zip(axes, maps):
            title = name if cd is None else f"{name}\nChamfer {cd:.2f} m"
            if pred is None:
                draw(ax, gt, np.zeros_like(gt), (0, 0, 0), title)
            else:
                draw(ax, pred, gt, color, title,
                     sector=sec if "sector" in name or "fusion" in name else None)
        fig.suptitle(
            f"{trace}, frame {i}: median-LR frame among the {len(pool):,} frames whose blocked "
            f"sector holds ≥ {args.min_sector_gt:.0%} of GT · "
            f"grey = GT · orange = camera FOV ±56° · shaded = blocked LiDAR sector",
            fontsize=11)
        fig.tight_layout()
        out = FIG / f"bev_panel_{scen}_{style}.png"
        fig.savefig(out, dpi=args.dpi)
        print(out, f"frame {i}: R {r_m[i]:.3f} L {l_m[i]:.3f} LR {lr[i]:.3f}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--dpi", type=int, default=150)
    sub = p.add_subparsers(dest="cmd", required=True)
    o = sub.add_parser("orient")
    o.add_argument("--trace", default="outdoor/fifth")
    o.add_argument("--fracs", type=float, nargs="+", default=[0.3, 0.55, 0.8])
    o.set_defaults(fn=cmd_orient)
    g = sub.add_parser("gt-pipeline")
    g.add_argument("--trace", default="outdoor/fifth")
    g.add_argument("--frame", type=int, default=23994)
    g.set_defaults(fn=cmd_gt_pipeline)
    t = sub.add_parser("table0")
    t.set_defaults(fn=cmd_table0)
    b = sub.add_parser("panel")
    b.add_argument("--trace", default="outdoor/fifth")
    b.add_argument("--run", default="pilot_rl")
    b.add_argument("--scenario", default="sector60")
    b.add_argument("--frame", type=int, help="default: rule-based, see cmd_panel")
    b.add_argument("--min-sector-gt", type=float, default=0.10,
                   help="only frames whose blocked sector holds this share of GT points")
    b.set_defaults(fn=cmd_panel)
    args = p.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
