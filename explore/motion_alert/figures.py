"""explore/motion-alert figures (1920 px wide PNGs, colours from eval/style.py, no em or en dashes in figure text). EXPLORATORY.

  error    part 1 error chart                          (reads part1_part2ego.json + closing_*.pkl)
  stills   part 1 stills by the pre-registered rule    (dev folds: IQ1M_DATA=data_s4; the real night stills read the batch roots by absolute path)
  ego      part 2 ego-speed chart                      (egostrata.json)
  rw       part 3 2 x 2 chart                          (rw_scores.json)

  IQ1M_DATA=<root>/data_s4 IQ1M_STRIDE=4 SCOREBOARD_ROOT=V5_ROOT=<root>/data_s4/scoreboard_v5 SCOREBOARD_PROFILE=v31 \
      python explore/motion_alert/figures.py error|stills|ego|rw --out docs/explore/motion-alert-assets
"""
import argparse
import json
import math
import pickle
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from iq1m_paths import DATA, SWEEP_DATA  # noqa: E402
from eval import style as ST  # noqa: E402

D = SWEEP_DATA / "explore/motion-alert"
MODE = "light"
R_COL, C_COL, RC_COL, L_COL = ST.sensor_color("R"), ST.sensor_color("C"), ST.sensor_color("R+C"), ST.sensor_color("L")
INK, MUTED, GRID = ST.INK[MODE], ST.MUTED[MODE], ST.GRID[MODE]
ALERT = ST.FP[MODE]
TAG = "EXPLORATORY, development folds, seed 0"


def fig(w_px=1920, h_px=820):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ST.apply(MODE)
    return plt, plt.figure(figsize=(w_px / 100, h_px / 100), dpi=100)


def closing_colour(c: float):
    """Sequential: grey (radially still or receding) to radar red (approaching at 2 m/s or more)."""
    from matplotlib.colors import to_rgb
    g, r = np.array(to_rgb(MUTED)), np.array(to_rgb(R_COL))
    if c is None or not np.isfinite(c):
        return to_rgb(GRID)
    t = float(np.clip(c / 2.0, 0, 1))
    return tuple(g + t * (r - g))


# ---------------------------------------------------------------- error chart

def cmd_error(a) -> None:
    from explore.motion_alert.score import load, sign_from_sweeps
    R = json.load(open(Path(a.out) / "part1_part2ego.json"))
    boxes, sweeps = load()
    sgn = sign_from_sweeps(sweeps)[0]
    ref = [b for b in boxes if b["ref_n"] >= 7 and np.isfinite(b["vr_ref"]) and b["n_pts"]]
    plt, f = fig(1920, 760)
    gs = f.add_gridspec(1, 3, width_ratios=[1, 1, 1.35], wspace=0.42, left=0.05, right=0.985, top=0.83, bottom=0.21)
    for k, (g, title, lim) in enumerate((("vru", "Pedestrians and riders, near (< 10 m)", 3.0), ("vehicle", "Vehicles, near (< 10 m)", 8.0))):
        ax = f.add_subplot(gs[0, k])
        for st, mk, fc in (("moving", "o", R_COL), ("stopped", "s", "none"), ("unknown", ".", MUTED)):
            sel = [b for b in ref if b["group"] == g and b["motion"] == st]
            x = [-b["vr_ref"] for b in sel]
            y = [-sgn * b["res_w"] for b in sel]
            ax.scatter(x, y, s=22 if mk != "." else 12, marker=mk, facecolors=fc, edgecolors=R_COL if st != "unknown" else MUTED, linewidths=1.0,
                       alpha=0.75, label=f"{st} ({len(sel)})")
        ax.plot([-lim, lim], [-lim, lim], c=INK, lw=0.8, ls=":")
        vm = 1.79
        if g == "vehicle":
            ax.axhspan(-vm, vm, color=GRID, alpha=0.5, lw=0)
            ax.text(0.0, -0.2, "gray band: the handheld chirp reads ±1.79 m/s (v_max); faster relative motion\nwraps around (bike chirp: ±7.98 m/s)", fontsize=9.5,
                    color=MUTED, transform=ax.transAxes, va="top")
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim if g == "vru" else -3, lim if g == "vru" else 3)
        if g == "vru":
            ax.annotate("walkers approaching at 5 to 10 m whose echo\nCFAR missed: the window holds only static clutter", (1.25, 0.0), xytext=(-0.2, -2.3),
                        fontsize=9.5, color=MUTED, arrowprops=dict(arrowstyle="->", color=MUTED, lw=0.8),
                        bbox=dict(boxstyle="square,pad=0.2", fc="#FFFFFF", ec="none", alpha=0.9))
        ax.set_xlabel("closing speed from the LiDAR track (m/s, + = toward the rig)")
        ax.set_ylabel("closing speed from one radar sweep (m/s)")
        ax.set_title(title, loc="left", fontsize=13)
        ax.legend(loc="upper left", fontsize=10, frameon=True, framealpha=0.92, edgecolor="none", facecolor="#FFFFFF")
    ax = f.add_subplot(gs[0, 2])
    want = [("vru moving, pooled", "people, moving"), ("vru stopped, pooled", "people, stopped"), ("vru moving, range 0 to 5 m", "people moving, 0 to 5 m"),
            ("vru moving, range 5 to 10 m", "people moving, 5 to 10 m"), ("vehicle stopped, pooled", "vehicles, stopped"),
            ("vehicle all, |ref v_r| <= v_max", "vehicles within v_max"), ("vehicle all, |ref v_r| > v_max (aliased)", "vehicles beyond v_max")]
    rows = {r["name"]: r for r in R["error_rows"]}
    ys = np.arange(len(want))[::-1]
    for y, (k, lab) in zip(ys, want):
        r = rows.get(k)
        if not r or "mae" not in r:
            continue
        v = r["mae"]
        hollow = r["small"]
        ax.barh(y, v[0], color="none" if hollow else R_COL, edgecolor=R_COL, height=0.6)
        ax.errorbar(v[0], y, xerr=[[v[0] - v[1]], [v[2] - v[0]]], color=INK, capsize=3, lw=1)
        txt = f"{v[0]:.2f} m/s   n {r['n_read']}, read {100 * r['coverage'][0]:.0f} %" + ("   n too small" if hollow else "")
        if v[2] < 3.5:
            ax.text(v[2] + 0.06, y, txt, va="center", fontsize=10, color=INK)
        else:                                                   # a long bar: the label goes inside it, right-aligned, clear of the axis labels
            ax.text(v[1] - 0.12, y, txt, va="center", ha="right", fontsize=10, color="#FFFFFF", fontweight="bold")
    ax.axvline(0.7, color=ALERT, lw=1.4, ls="--")
    ax.set_ylim(-0.6, len(want) - 0.1)
    ax.text(0.76, ys[0] + 0.5, "0.7 m/s limit set in advance (half a walking speed)", color=ST.FP_TEXT[MODE], fontsize=10, va="center")
    ax.set_yticks(ys)
    ax.set_yticklabels([lab for _, lab in want])
    ax.set_xlim(0, 7.5)
    ax.set_xlabel("median absolute error of the radar closing speed (m/s)\nbars: 95 % block-bootstrap interval")
    ax.set_title("Error by stratum (three development folds pooled)", loc="left", fontsize=13)
    k = R["kill"]
    f.suptitle(f"One radar sweep reads a walker's closing speed to {k['mae'][0]:.2f} m/s (median), well inside the 0.7 m/s limit set in advance; fast cars exceed the radar's speed range",
               x=0.05, ha="left", fontsize=16, y=0.97)
    f.text(0.05, 0.905, "Radar: ego-compensated Doppler of the CFAR points at the box (one sweep). Reference: radial part of the LiDAR track velocity (never radar). "
           + TAG, fontsize=10.5, color=MUTED)
    f.savefig(Path(a.out) / "part1_error.png")
    print("wrote part1_error.png")


# ---------------------------------------------------------------- stills

def bev_panel(ax, lid_xy, cfar, items, gts, title):
    """lid_xy [n, 2] sensor-frame LiDAR (gray), cfar [m, 3] (x, y, closing speed), items: [(x, y, l, w, yaw, closing, ttr, ref, label)], gts: [(x, y, l, w, yaw)]."""
    from matplotlib.patches import Polygon
    ax.set_facecolor("#FFFFFF")
    if len(lid_xy):
        ax.scatter(-lid_xy[:, 1], lid_xy[:, 0], s=1.2, c="#B9BEC6", lw=0, marker="s")
    if len(cfar):
        mov = np.abs(cfar[:, 2]) >= 0.25
        ax.scatter(-cfar[~mov, 1], cfar[~mov, 0], s=5, c="#C9CDD2", lw=0)
        ax.scatter(-cfar[mov, 1], cfar[mov, 0], s=14, c=[closing_colour(c) for c in cfar[mov, 2]], lw=0)

    def poly(x, y, l, w, yaw):
        cs, sn = math.cos(yaw), math.sin(yaw)
        out = []
        for dl, dw in ((0.5, 0.5), (0.5, -0.5), (-0.5, -0.5), (-0.5, 0.5)):
            px, py = x + dl * l * cs - dw * w * sn, y + dl * l * sn + dw * w * cs
            out.append((-py, px))
        return out
    for x, y, l, w, yaw in gts:
        ax.add_patch(Polygon(poly(x, y, l, w, yaw), closed=True, fill=False, ec=INK, lw=0.8, ls=":"))
    placed = []                                                     # (x0, x1, y0, y1) of labels already drawn, plot coordinates (m)
    for x, y, l, w, yaw, c, ttr, refc, lab in sorted(items, key=lambda it: -it[0]):
        col = closing_colour(c)
        alert = ttr is not None
        ax.add_patch(Polygon(poly(x, y, max(l, 0.7), max(w, 0.7), yaw), closed=True, fill=True, fc=col, ec=ALERT if alert else INK, lw=2.6 if alert else 1.0, alpha=0.9))
        nl = lab.count("\n") + 1
        wid = 0.30 * max(len(t) for t in lab.split("\n"))           # about 0.3 m per character at this scale and font size
        hei = 0.48 * nl
        lx, ly = -y + 0.45, x + 0.15
        for _ in range(12):                                         # step down until the label clears every label already placed
            if not any(lx < b[1] and lx + wid > b[0] and ly < b[3] and ly + hei > b[2] for b in placed):
                break
            ly -= 0.5
        placed.append((lx, lx + wid, ly, ly + hei))
        moved = abs(ly - (x + 0.15)) > 0.01
        ax.annotate(lab, (-y, x), xytext=(lx, ly), textcoords="data", fontsize=10, va="bottom", color=ST.FP_TEXT[MODE] if alert else INK,
                    fontweight="bold" if alert else "normal", arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6) if moved else None,
                    bbox=dict(boxstyle="square,pad=0.1", fc="#FFFFFF", ec="none", alpha=0.8))
    ax.scatter([0], [0], marker="^", s=120, c=INK)
    ax.set_xlim(-10, 10)
    ax.set_ylim(-0.5, 12)
    ax.set_aspect("equal")
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_xlabel("left / right (m)")
    ax.set_ylabel("forward (m)")
    ax.set_title(title, loc="left", fontsize=12)


def save_still(img, cam_lines, lid_xy, cfar, items, gts, title, sub, path):
    import cv2
    plt, f = fig(1920, 820)
    ax1 = f.add_axes([0.02, 0.06, 0.56, 0.80])
    ax2 = f.add_axes([0.63, 0.17, 0.35, 0.69])
    im = img.copy()
    for pl, col, w in cam_lines:
        bgr = tuple(int(255 * v) for v in col[::-1])
        for ln in pl:
            cv2.polylines(im, [np.round(ln).astype(np.int32)], False, bgr, w, cv2.LINE_AA)
    ax1.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
    ax1.axis("off")
    bev_panel(ax2, lid_xy, cfar, items, gts, "Top view: LiDAR (gray), radar CFAR points, boxes coloured by closing speed")
    f.suptitle(title, x=0.02, ha="left", fontsize=16, y=0.975)
    f.text(0.02, 0.905, sub, fontsize=10.5, color=MUTED)
    # colour key
    kx = f.add_axes([0.63, 0.06, 0.2, 0.02])
    kx.imshow(np.array([[closing_colour(c) for c in np.linspace(0, 2, 64)]]), aspect="auto", extent=[0, 2, 0, 1])
    kx.set_yticks([])
    kx.set_xticks([0, 1, 2])
    kx.set_xticklabels(["0", "1", "2 m/s"], fontsize=9)
    kx.set_title("closing speed toward the rig (radar)", fontsize=9.5, loc="left")
    f.text(0.84, 0.06, "orange outline: reaches the rig within 3 s\ndotted black: labelled boxes", fontsize=10, color=ST.FP_TEXT[MODE])
    f.savefig(path)
    plt.close(f)
    print("wrote", path)


def label_of(c, rng, refc=None):
    from explore.motion_alert.score import approaching
    ttr = rng / c if (c is not None and np.isfinite(c) and approaching(-c, rng, 3.0)) else None
    if c is None or not np.isfinite(c):
        return None, "no radar reading"
    s = "0.0 m/s" if round(c, 1) == 0 else f"{c:+.1f} m/s"
    if ttr is not None:
        s += f", reach in {ttr:.1f} s"
    if refc is not None and np.isfinite(refc):
        s += f"\n(LiDAR track {refc:+.1f})"
    return ttr, s


def dev_still(trace, row, items_src, which, title, path, dets=None):
    """items_src: boxes of the closing pickle on that row (GT); dets: cr_tok detections on that row (drawn as the system's items instead)."""
    import cv2
    from bev.camera_geometry import Frames, nearest_camera
    from bev.cfar_sweeps import MetaStore
    from detect import gt_candidates as GC
    from detect.camera_labels import LabelCamera
    from detect.gt_views import box_polylines, drawn
    from eval.figures import N_AZ, RES
    from explore.motion_alert.closing import CFAR, wrap
    from explore.motion_velocity.extract import ego_fit
    from roverd.sensors import Semseg
    from scoreboard.defs import gt_frame
    recs = {(b["trace"], b["row"], b["source"], b["src_idx"]): b for b in json.load(open(Path(DATA) / "labels/det_gt/det-gt-v1-dev/boxes.json")) if b["trace"] == trace and b["row"] == row}
    lh = json.load(open(Path(DATA) / "cache/det" / GC.OPENBOX[trace] / trace / "meta.json"))["lidar_height_m"]
    lts = np.load(Path(DATA) / "cache/lidar_bev/clean" / trace / "lidar_ts.npy")
    cam_ts = np.asarray(Semseg(str(Path(DATA) / "iq1m" / trace / "_camera")).metadata.timestamps)
    img = Frames(Path(DATA) / "iq1m" / trace / "_camera/video.avi").get(int(nearest_camera(cam_ts, np.array([lts[row]]))[0]))
    cam = LabelCamera()
    ia, ir = np.nonzero(gt_frame(trace, row))
    az = np.radians(-np.linspace(-90, 90, N_AZ)[ia])
    rr = (ir + 0.5) * RES
    lid = np.stack([rr * np.cos(az), rr * np.sin(az)], 1)
    vmax = json.load(open(Path(DATA) / "cache/radar_bev/clean" / trace / "speed_meta.json"))["v_max"]
    speed = np.load(Path(DATA) / "cache/radar_bev/clean" / trace / "speed.npy")
    store = MetaStore(CFAR / trace)
    ref = np.searchsorted(np.fromfile(Path(DATA) / "iq1m" / trace / "radar/ts", dtype="f8"), np.load(Path(DATA) / "cache/lidar_bev/clean" / trace / "ts.npy"))
    pts = store.frame(int(ref[row]))
    vx, vy, _ = ego_fit(pts, vmax, float(speed[row]))
    th = np.arctan2(pts[:, 1], pts[:, 0])
    res = wrap(pts[:, 4] - vx * np.cos(th) - vy * np.sin(th), vmax)
    cfar = np.stack([pts[:, 0], pts[:, 1], -res], 1)          # closing = -v_r (Doppler = range rate, score.py's sign check)
    items, lines, gts = [], [], []
    for b in items_src:
        rec = recs.get((trace, row, b["source"], b["src_idx"]))
        if rec is None:
            continue
        gts.append((rec["x"], rec["y"], rec["l"], rec["w"], rec["yaw"]))
        lines.append((box_polylines(cam, drawn(rec, lh)), (0.07, 0.07, 0.07), 1))
        if dets is None:
            c = -b["vr_rad"] if np.isfinite(b["vr_rad"]) else np.nan
            ttr, lab = label_of(c, b["range"], -b["vr_ref"] if np.isfinite(b["vr_ref"]) else None)
            items.append((rec["x"], rec["y"], rec["l"], rec["w"], rec["yaw"], c, ttr, None, lab))
            lines.append((box_polylines(cam, drawn(rec, lh)), (ALERT_RGB if ttr else closing_colour(c)), 4))
    for d in dets or []:
        c = -d["vr_rad"] if np.isfinite(d["vr_rad"]) else np.nan
        ttr, lab = label_of(c, d["range"], -d["vr_ref"] if np.isfinite(d.get("vr_ref", np.nan)) else None)
        s = (0.7, 0.7, 1.7) if d["g"] == "vru" else (4.5, 1.9, 1.6)
        pb = {"source": "openbox", "x": d["x"], "y": d["y"], "z": -lh + s[2] / 2, "l": s[0], "w": s[1], "h": s[2], "yaw": math.atan2(d["y"], d["x"])}
        items.append((d["x"], d["y"], s[0], s[1], pb["yaw"], c, ttr, None, ("detection " + lab)))
        lines.append((box_polylines(cam, pb), (ALERT_RGB if ttr else closing_colour(c)), 4))
    save_still(img, lines, lid, cfar, items, gts, title, which, path)


ALERT_RGB = tuple(int(ST.FP[MODE][i:i + 2], 16) / 255 for i in (1, 3, 5))


def cmd_stills(a) -> None:
    from explore.motion_alert.score import approaching, load, sign_from_sweeps
    boxes, sweeps = load()
    sgn = sign_from_sweeps(sweeps)[0]
    for b in boxes:
        b["vr_rad"] = sgn * b["res_w"] if b["n_pts"] else np.nan
    out = Path(a.out)
    chosen = []
    for fold in ("fifth", "central", "ptbreeze"):
        cand = [b for b in boxes if b["fold"] == fold and b["group"] == "vru" and b["ref_n"] >= 7 and np.isfinite(b["vr_ref"])
                and approaching(b["vr_ref"], b["range"]) and np.isfinite(b["vr_rad"])]
        if not cand:
            print(fold, "no reference-approaching near VRU box with a reading: no still")
            continue
        cand.sort(key=lambda b: (b["range"], b["trace"], b["row"]))
        b = cand[(len(cand) - 1) // 2]                              # lower median
        row_boxes = [x for x in boxes if x["trace"] == b["trace"] and x["row"] == b["row"]]
        chosen.append({"fold": fold, "trace": b["trace"], "row": b["row"], "rule": "reference-approaching near VRU box at the lower-median range", "n_cand": len(cand)})
        dev_still(b["trace"], b["row"], row_boxes, f"{fold}, row {b['row']}: radar closing speed at every near labelled box (rule: approaching walker at the lower-median range, "
                  f"{len(cand)} candidates). {TAG}", f"Development fold {fold}: closing speed of each nearby road user from a single radar sweep",
                  out / f"part1_still_{fold}.png")
    pd_ = D / "dets_cr_tok_fifth.pkl"
    if pd_.exists():
        dd = pickle.load(open(pd_, "rb"))["dets"]
        bx = {(b["trace"], b["row"], b["ti"]): b for b in boxes if b["fold"] == "fifth"}
        for d in dd:
            d["vr_rad"] = sgn * d["res_w"] if d["n_pts"] else np.nan
            bb = bx.get((d["trace"], d["row"], d["ti"])) if d["out"] == "tp" else None
            d["vr_ref"] = bb["vr_ref"] if bb is not None and bb["ref_n"] >= 7 else np.nan
        cnt = {}
        for d in dd:
            if d["out"] == "tp" and np.isfinite(d["vr_rad"]):
                cnt[(d["trace"], d["row"])] = cnt.get((d["trace"], d["row"]), 0) + 1
        if cnt:
            (t, r), n = sorted(cnt.items(), key=lambda kv: (-kv[1], kv[0][1]))[0]
            chosen.append({"fold": "fifth", "trace": t, "row": r, "rule": "cr_tok frame with the most matched detections with a reading", "n": n})
            dev_still(t, r, [x for x in boxes if x["trace"] == t and x["row"] == r], f"fifth, row {r}: C+R-GRT detections at the operating point "
                      f"(rule: the frame with the most matched detections that have a reading, {n}). {TAG}",
                      "Detection plus closing speed: the C+R-GRT detector's boxes, each with a one-sweep radar closing speed", out / "part1_still_fifth_crtok.png",
                      dets=[d for d in dd if d["trace"] == t and d["row"] == r])
    chosen += rw_stills(out)
    (out / "stills_chosen.json").write_text(json.dumps(chosen, indent=1))


def rw_stills(out: Path) -> list:
    """One still from A night and one from B night: the label row with the most near VRU boxes with a radar reading (ties: earliest); cr_tok detections at
    the fifth validation operating point drawn with their closing speed. Ego fit WITHOUT a SLAM prior (score/closing.free_fit)."""
    import cv2
    from bev.cfar_sweeps import MetaStore
    from detect.camera_labels import LabelCamera
    from detect.gt_views import box_polylines, drawn
    from eval import det_score as S
    from explore.motion_alert.closing import HALF, free_fit, reading, wrap
    from explore.motion_alert.rw_label import near_vru, cond_of
    from sbev.det_decode import load_det
    thr = pickle.load(open(D / "dets_cr_tok_fifth.pkl", "rb"))["thr"]
    nms = json.load(open(SWEEP_DATA / "realworld_bench/nms.json"))["radius_m"]["cr_tok"]
    cam = LabelCamera()
    chosen = []
    for batch, root in (("A", "realworld_v4"), ("B", "realworld_B")):
        R0 = SWEEP_DATA / root
        nv = [p for p in near_vru(batch) if cond_of(p[0]) == "night"]
        by = {}
        for t, r, rec in nv:
            by.setdefault((t, r), []).append(rec)
        best, cache = None, {}
        for (t, r) in sorted(by, key=lambda k: (k[0], k[1])):
            if t not in cache:
                st = SWEEP_DATA / "realworld_bench/cache/cfar_meta/clean" / t
                cache[t] = (MetaStore(st), np.searchsorted(np.fromfile(R0 / "iq1m" / t / "radar/ts", dtype="f8"), np.load(R0 / "cache/lidar_bev/clean" / t / "ts.npy")))
            store, ref = cache[t]
            if int(ref[r]) not in store.pos:
                continue
            pts = store.frame(int(ref[r]))
            fit = free_fit(pts, 1.7882183281949657)
            n = sum(reading(pts, b["x"], b["y"], HALF["vru"], fit, 1.7882183281949657)["n_pts"] > 0 for b in by[(t, r)])
            if best is None or n > best[0]:
                best = (n, t, r, pts, fit)
        if best is None or best[0] == 0:
            print(batch, "night: no row with a radar reading at a near VRU box: no still")
            continue
        n, t, r, pts, fit = best
        vmax = 1.7882183281949657
        th = np.arctan2(pts[:, 1], pts[:, 0])
        res = wrap(pts[:, 4] - fit[0] * np.cos(th) - fit[1] * np.sin(th), vmax)
        cfar = np.stack([pts[:, 0], pts[:, 1], -res], 1)
        stg = R0 / "cache/det3d/openbox_pilot_in" / t
        img = cv2.imread(str(stg / f"{r:05d}.jpg"))
        lh = json.load(open(stg / "rows.json"))["lidar_height_m"]
        lid = np.load(stg / f"{r:05d}.npz")["bev_xy"].astype(np.float32)
        det = load_det(SWEEP_DATA / "realworld_bench/det/cr_tok/rw_clean" / t / "det.npz")[r]
        det = S.nms([(g, s, x, y, 0.5, 0.5, 0.0) for g, s, x, y in det], nms)
        det = [d for d in det if d[1] >= thr[d[0]] and math.hypot(d[2], d[3]) < 10.0]
        items, lines, gts = [], [], []
        for b in by[(t, r)]:
            gts.append((b["x"], b["y"], b["l"], b["w"], b["yaw"]))
            lines.append((box_polylines(cam, drawn(b, lh)), (0.07, 0.07, 0.07), 1))
        for g, s, x, y, *_ in det:
            rd = reading(pts, x, y, HALF[g], fit, vmax)
            c = -rd["res_w"] if rd["n_pts"] else np.nan           # Doppler = range rate (score.py's sign check on the development folds)
            ttr, lab = label_of(c, math.hypot(x, y))
            sz = (0.7, 0.7, 1.7) if g == "vru" else (4.5, 1.9, 1.6)
            pb = {"source": "openbox", "x": x, "y": y, "z": -lh + sz[2] / 2, "l": sz[0], "w": sz[1], "h": sz[2], "yaw": math.atan2(y, x)}
            items.append((x, y, sz[0], sz[1], pb["yaw"], c, ttr, None, ("pedestrian " if g == "vru" else "vehicle ") + lab))
            lines.append((box_polylines(cam, pb), (ALERT_RGB if ttr else closing_colour(c)), 4))
        date = t.split("/")[1][:10]
        save_still(img, lines, lid, cfar, items, gts,
                   f"Po-Lin's own night capture ({date}): C+R-GRT detections with a one-sweep radar closing speed",
                   f"batch {batch}, {t.split('/')[1]}, label row {r}; rule: the night label row with the most near labelled people with a radar reading ({n}); "
                   f"dotted: labelled boxes; ego speed from radar alone (no SLAM); trained on I/Q-1M only. EXPLORATORY", out / f"part1_still_rw_{batch}_night.png")
        chosen.append({"batch": batch, "trace": t, "row": r, "rule": "night label row with the most near VRU boxes with a reading", "n": n})
    return chosen


# ---------------------------------------------------------------- part 2 chart

NAMES = {"c": "C (camera)", "cr_tok": "C+R-GRT (tokens)", "cr_cfar_1": "C+R-CFAR", "cr_grt": "C+R-GRT occupancy map", "r_grt": "R-GRT head (radar only)",
         "r_cfar_5": "R-CFAR-5 head (radar only)"}
STYLE = {"c": dict(color=C_COL, ls="-", marker="s"), "cr_tok": dict(color=RC_COL, ls="-", marker="D", lw=3), "cr_cfar_1": dict(color=RC_COL, ls=(0, (5, 2)), marker="D"),
         "cr_grt": dict(color=RC_COL, ls=":", marker="d"), "r_grt": dict(color=R_COL, ls="-", marker="o"), "r_cfar_5": dict(color=R_COL, ls=":", marker="x")}


def cmd_ego(a) -> None:
    E = json.load(open(D / "egostrata.json"))
    bins = [b[0] for b in E["bins"]]
    plt, f = fig(1920, 820)
    panels = [("moving", "Moving pedestrians, near (< 10 m)"), ("stopped", "Standing pedestrians, near (< 10 m)")]
    for k, (st, title) in enumerate(panels):
        ax = f.add_axes([0.05 + k * 0.36, 0.17, 0.31, 0.62])
        for col in NAMES:
            src = []
            for b in bins:
                key = f"{col}|{st}|vru|{b}"
                cell = E["pooled"].get(key)
                where = "+".join(cell["folds"]) if cell else None
                if cell is None:
                    folds = [fo for fo in E["folds"] if key in E["folds"][fo]["cells"]]
                    if not folds:
                        cell = None
                    else:
                        cell, where = E["folds"][folds[0]]["cells"][key], folds[0]
                src.append((cell, where))
            if all(c is None for c, _ in src):
                continue
            xs, ys, lo, hi, small, ns = [], [], [], [], [], []
            for i, (c, w) in enumerate(src):
                if c is None or "recall" not in c or c["n"] < 10:
                    continue
                xs.append(i)
                ys.append(c["recall"][0])
                lo.append(c["recall"][1])
                hi.append(c["recall"][2])
                small.append(c["small"])
                ns.append(c["n"])
            sty = STYLE[col]
            folds = sorted({f for c, w in src if c is not None for f in w.split("+")})
            if not xs:
                continue
            ax.plot(xs, ys, color=sty["color"], ls=sty["ls"], lw=sty.get("lw", 1.6), label=f"{NAMES[col]} ({', '.join(folds)})")
            for x, y, l, h, s, n in zip(xs, ys, lo, hi, small, ns):
                ax.errorbar(x, y, yerr=[[y - l], [h - y]] if not s else None, color=sty["color"], capsize=3, lw=1)
                ax.scatter([x], [y], marker=sty["marker"], s=60, facecolors="none" if s else sty["color"], edgecolors=sty["color"], zorder=4)
                ax.annotate(f"n {n}", (x, y), xytext=(7, -3), textcoords="offset points", fontsize=8.5, color=sty["color"])
        ax.set_xticks(range(len(bins)))
        ax.set_xticklabels([f"ego speed {b} m/s" for b in bins])
        ax.set_ylim(-0.02, 1.02)
        ax.set_xlim(-0.3, len(bins) - 0.7)
        ax.set_ylabel("recall at 0.1 false positives per frame")
        ax.set_title(title, loc="left", fontsize=13)
        ax.grid(True, axis="y", color=GRID)
        if k == 1:
            ax.legend(loc="upper left", bbox_to_anchor=(1.03, 1.0), fontsize=10, frameon=False)
            pt = E["folds"]["ptbreeze"]["cells"]
            txt = ["Bike fold ptbreeze alone (the only still-rig frames),", "moving people, recall:"]
            for col in ("r_grt", "r_cfar_5"):
                vs = [pt.get(f"{col}|moving|vru|{b}", {}).get("recall") for b in bins]
                txt.append(f"{NAMES[col].split(' (')[0]}: " + ", ".join(f"{b} m/s {v[0]:.2f}" for b, v in zip(bins, vs) if v))
            ax.text(1.05, 0.30, "\n".join(txt), transform=ax.transAxes, fontsize=10, va="top", color=INK)
    # support table text
    lines = []
    for fo, F in E["folds"].items():
        lines.append(f"{fo}: frames per bin " + ", ".join(f"{b} {F['frames_per_bin'][b]}" for b in bins))
    f.text(0.05, 0.035, "Hollow marker, no interval: fewer than 40 boxes or 15 ten-second blocks (n too small); cells under 10 boxes are not drawn.\n" + " | ".join(lines),
           fontsize=9.5, color=MUTED, va="bottom")
    f.suptitle("No labelled person is ever seen from a still rig on the handheld folds: fusion at a stop cannot be tested here",
               x=0.05, ha="left", fontsize=16, y=0.975)
    f.text(0.05, 0.875, "Recall of near pedestrians by the rig's own speed (SLAM). Lines pool the folds where the column exists (named in the legend).\nEvery box in the "
           "< 0.3 m/s bin is from the bike fold ptbreeze, where only the radar-only heads have forwards. " + TAG, fontsize=10.5, color=MUTED)
    f.savefig(Path(a.out) / "part2_egospeed.png")
    print("wrote part2_egospeed.png")


# ---------------------------------------------------------------- part 3 chart

def cmd_rw(a) -> None:
    Rr = json.load(open(D / "rw_scores.json"))
    cols = ["c", "cr_tok", "cr_cfar_1"]
    names = {"c": "C (camera)", "cr_tok": "C+R-GRT (tokens)", "cr_cfar_1": "C+R-CFAR"}
    colors = {"c": C_COL, "cr_tok": RC_COL, "cr_cfar_1": RC_COL}
    hatch = {"c": None, "cr_tok": None, "cr_cfar_1": "//"}
    cells = [("day", "moving"), ("day", "stopped"), ("night", "moving"), ("night", "stopped")]
    plt, f = fig(1920, 820)
    ax = f.add_axes([0.05, 0.16, 0.72, 0.64])
    w = 0.26
    for j, (cond, st) in enumerate(cells):
        for i, col in enumerate(cols):
            c = Rr["cells"].get(f"{cond} pooled|{st}|{col}") if cond == "night" else Rr["cells"].get(f"A day|{st}|{col}")
            if not c or c["n"] == 0:
                continue
            x = j + (i - 1) * w
            v = c["recall"]
            fc = "none" if c["small"] else (colors[col] if hatch[col] is None else "#D9C7EC")
            ax.bar(x, v[0], width=w * 0.92, color=fc, edgecolor=colors[col], hatch=hatch[col], lw=1.4)
            if not c["small"]:
                ax.errorbar(x, v[0], yerr=[[v[0] - v[1]], [v[2] - v[0]]], color=INK, capsize=3, lw=1)
            ax.text(x, v[0] + 0.03 if c["small"] else v[2] + 0.02, f"{v[0]:.2f}", ha="center", fontsize=10)
        c0 = Rr["cells"].get(f"{cond} pooled|{st}|c") if cond == "night" else Rr["cells"].get(f"A day|{st}|c")
        if c0:
            ax.text(j, -0.13, f"{c0['n']} boxes, {c0['blocks']} blocks" + ("  (n too small)" if c0["small"] else ""), ha="center", fontsize=10, color=MUTED,
                    transform=ax.get_xaxis_transform())
    ax.set_xticks(range(len(cells)))
    ax.set_xticklabels([f"{cond}, {st}" for cond, st in cells], fontsize=12)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("recall at the fifth-validation operating point")
    ax.grid(True, axis="y", color=GRID)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(facecolor=colors[c] if hatch[c] is None else "#D9C7EC", edgecolor=colors[c], hatch=hatch[c], label=names[c]) for c in cols],
              loc="upper left", bbox_to_anchor=(1.01, 1.0),
              frameon=False, fontsize=11)
    # night split text
    lines = []
    for nm in ("A night", "B night"):
        for st in ("moving", "stopped"):
            c0 = Rr["cells"].get(f"{nm}|{st}|c")
            c1 = Rr["cells"].get(f"{nm}|{st}|cr_tok")
            if c0 and c1 and c0["n"]:
                lines.append(f"{nm}, {st}: C {c0['recall'][0]:.2f}, C+R-GRT {c1['recall'][0]:.2f} (n {c0['n']})")
    f.text(0.79, 0.45, "Night, per batch:\n" + "\n".join(lines), fontsize=10.5, color=INK, va="top")
    nm, ns = Rr["cells"]["night pooled|moving|c"], Rr["cells"]["night pooled|stopped|c"]
    f.suptitle(f"At night the camera finds {nm['recall'][0]:.2f} of moving people and C+R-GRT {Rr['cells']['night pooled|moving|cr_tok']['recall'][0]:.2f}; "
               f"standing people at night are too few to call ({ns['n']} boxes, {ns['blocks']} blocks)", x=0.05, ha="left", fontsize=15, y=0.975)
    f.text(0.05, 0.905, "Po-Lin's red-rover captures (batch A 10/29 day, 11/05 night; batch B 11/15 night). Motion labels: two-model Claude pass, consensus only, "
           "exploratory, no human audit. Models trained on I/Q-1M fifth, seed 0. Hollow bars: n too small.", fontsize=10.5, color=MUTED)
    f.savefig(Path(a.out) / "part3_rw_2x2.png")
    print("wrote part3_rw_2x2.png")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=["error", "stills", "ego", "rw"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    {"error": cmd_error, "stills": cmd_stills, "ego": cmd_ego, "rw": cmd_rw}[a.cmd](a)


if __name__ == "__main__":
    main()
