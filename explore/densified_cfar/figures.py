"""Poster figures for the densified-CFAR probe (EXPLORATORY, CPU only; frame rule in docs/explore/densified-cfar-prereg.md).

  python -m explore.densified_cfar.figures select                 # frames by the pre-registered rule -> OUT/figures/selection.json
  python -m explore.densified_cfar.figures frames --variant d5_all  # one 1920 px PNG per I/Q-1M frame
  python -m explore.densified_cfar.figures realworld --variant d5_all   # zero-shot real-world frames (densifier on CPU), no score
  python -m explore.densified_cfar.figures summary                # Chamfer by row with gap closed
  python -m explore.densified_cfar.figures latency                # Chamfer against end-to-end latency (after explore.densified_cfar.latency)
"""
import argparse
import json
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from explore.densified_cfar.common import OUT, REPO, SRC, V4, VARIANTS, Points, occupancy, raster, select, unpack_gt  # noqa: E402
from eval.style import INK, MUTED, SENSORS, apply  # noqa: E402
from scoreboard.defs import FOV_COLS, N_AZ, N_RNG, RES, threshold_level, to_full  # noqa: E402
from scoreboard.metrics import COL  # noqa: E402

FIG = OUT / "figures"
RED = SENSORS["R"]
NAMES = {"cfar": "CFAR", "dens": "CFAR + densifier", "grt": "GRT", "gt": "LiDAR ground truth", "cam": "Camera"}
INPUT_NAME = {"d1_all": "1 frame, all points", "d5_all": "5 sweeps, all points", "d1_n100": "1 frame, 100 points", "d1_n200": "1 frame, 200 points",
              "d1_n300": "1 frame, 300 points"}
AZ0, AZ1 = -56.3, 56.3
XMAX, YMAX, PX = 19.0, N_RNG * RES, 0.06
DET = SRC / "labels/det_gt/det-gt-v1-dev/boxes.json"
RW = {"A": (SRC / "realworld_v4", "det-gt-rw-A-v1"), "B": (SRC / "realworld_B", "det-gt-rw-B-v1")}


def lookup():
    xs = np.arange(-XMAX, XMAX, PX) + PX / 2
    ys = np.arange(YMAX, 0, -PX) - PX / 2
    X, Y = np.meshgrid(xs, ys)
    r, a = np.hypot(X, Y), np.degrees(np.arctan2(X, Y))         # x right, y forward; negative azimuth = left
    j = np.clip(np.rint((a + 90) / 180 * (N_AZ - 1)).astype(int), 0, N_AZ - 1)
    ir = np.clip(np.floor(r / RES).astype(int), 0, N_RNG - 1)
    fov = np.zeros(N_AZ, bool)
    fov[FOV_COLS] = True
    return j, ir, (r < YMAX) & fov[j]


_L = None


def fan(mask: np.ndarray, grow: int = 2) -> np.ndarray:
    global _L
    _L = _L or lookup()
    j, ir, ok = _L
    img = (mask[j, ir] & ok).astype(np.uint8)
    return cv2.dilate(img, np.ones((grow, grow), np.uint8)) > 0 if grow else img > 0


def hex2rgb(h):
    return tuple(int(h[k:k + 2], 16) / 255 for k in (1, 3, 5))


def bev_tile(ax, pred, gt, title, sub, boxes, colour=RED, show_gt=True):
    _L_ = _L or lookup()
    ok = _L_[2]
    rgb = np.ones(ok.shape + (3,))
    rgb[~ok] = 0.95
    if pred is not None:
        rgb[fan(pred, grow=3)] = hex2rgb(colour)
    if show_gt and gt is not None:                                # LiDAR on top, thin and dark, so coverage is visible
        rgb[fan(gt, grow=0)] = (0.25, 0.25, 0.25)
    ax.imshow(rgb, extent=(-XMAX, XMAX, 0, YMAX), interpolation="nearest")
    t = np.radians(np.linspace(AZ0, AZ1, 90))
    for rr in (5, 10, 15, 20):
        ax.plot(rr * np.sin(t), rr * np.cos(t), color="0.82", lw=0.6, zorder=1)
        ax.text(rr * np.sin(t[-1]) + 0.3, rr * np.cos(t[-1]), f"{rr} m", fontsize=8, color=MUTED["light"], va="center")
    for b in boxes:
        c, s = np.cos(b["yaw"]), np.sin(b["yaw"])
        u = np.array([[1, 1], [1, -1], [-1, -1], [-1, 1], [1, 1]]) * [b["l"] / 2, b["w"] / 2]
        x = b["x"] + c * u[:, 0] - s * u[:, 1]
        y = b["y"] + s * u[:, 0] + c * u[:, 1]
        ax.plot(-y, x, color=INK["light"], lw=1.1, ls="-" if b["final"] == "pedestrian" else (0, (3, 2)), zorder=3)
    ax.plot(0, 0, marker="^", color=INK["light"], ms=6)
    ax.set_xlim(-XMAX, XMAX)
    ax.set_ylim(-0.3, YMAX)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, fontsize=15, color=INK["light"], pad=4)
    if sub:
        ax.text(0.5, -0.04, sub, transform=ax.transAxes, ha="center", va="top", fontsize=12, color=INK["light"])


def figure(cam, maps, subs, boxes, header, footer, out: Path, gt_scored=True):
    apply("light")
    fig = plt.figure(figsize=(19.2, 3.95), dpi=100)
    gs = fig.add_gridspec(1, 5, left=0.01, right=0.99, top=0.80, bottom=0.15, wspace=0.04, width_ratios=[1.12, 1, 1, 1, 1])
    ax = fig.add_subplot(gs[0])
    ax.imshow(cam)
    ax.axis("off")
    ax.set_title(NAMES["cam"], fontsize=15, pad=4)
    for k, key in enumerate(("cfar", "dens", "grt", "gt")):
        a = fig.add_subplot(gs[k + 1])
        if key == "gt":
            bev_tile(a, maps["gt"], None, NAMES["gt"] + ("" if gt_scored else " (not scored)"), subs.get("gt", ""), boxes, colour=INK["light"], show_gt=False)
        else:
            bev_tile(a, maps[key], maps["gt"], NAMES[key], subs.get(key, ""), boxes)
    fig.text(0.01, 0.94, header, fontsize=17, weight="bold", color=INK["light"], va="center")
    fig.text(0.01, 0.035, footer, fontsize=11, color=MUTED["light"], va="center")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=100, facecolor="white")
    plt.close(fig)
    print(out, flush=True)


# ---------------------------------------------------------------- selection (pre-registered rule)

def near(b, cls):
    return b["final"] == cls and np.hypot(b["x"], b["y"]) <= 10.0


def cmd_select(a) -> None:
    rows = list(np.load(V4 / "cache/rows/test/outdoor/fifth.npy"))
    ts = np.load(SRC / "cache/lidar_bev/clean/outdoor/fifth/ts.npy")
    boxes = [b for b in json.load(open(DET)) if b["trace"] == "outdoor/fifth"]
    rs = set(int(r) for r in rows)
    cnt = {c: {} for c in ("pedestrian", "vehicle")}
    for b in boxes:
        if b["row"] in rs:
            for c in cnt:
                if near(b, c):
                    cnt[c][b["row"]] = cnt[c].get(b["row"], 0) + 1
    picks = []

    def far_enough(r):
        return all(abs(ts[r] - ts[p["row"]]) >= 10.0 for p in picks)

    def best(c, cond):
        order = sorted(cnt[c].items(), key=lambda kv: (-kv[1], kv[0]))
        for r, n in order:
            if far_enough(r):
                return {"row": int(r), "cond": cond, "rule": f"most near {c} boxes ({n})"}
        raise SystemExit("no row left")

    picks.append(best("pedestrian", "clean"))
    picks.append(best("vehicle", "clean"))
    for q in (0.25, 0.5, 0.75):
        r = int(rows[int(round(q * (len(rows) - 1)))])
        picks.append({"row": r, "cond": "clean", "rule": f"test row at {int(q * 100)} %"})
    picks.append(best("pedestrian", "night_s3"))
    picks.append(best("pedestrian", "rain_s3"))
    rw = []
    for batch, (root, ver) in RW.items():
        bx = [b for b in json.load(open(root / "labels/det_gt" / ver / "boxes.json")) if near(b, "pedestrian")]
        if batch == "A":
            bx = [b for b in bx if b["trace"] == "realworld/2026-11-05.19-11-08"]
        c = {}
        for b in bx:
            c[(b["trace"], b["row"])] = c.get((b["trace"], b["row"]), 0) + 1
        order = sorted(c.items(), key=lambda kv: (-kv[1], kv[0][0], kv[0][1]))
        got = []
        for (t, r), n in order:
            if not cached(root, t, r):
                continue
            if batch == "B" and got and t == got[0]["trace"]:
                continue
            got.append({"batch": batch, "trace": t, "row": int(r), "rule": f"most near pedestrian boxes ({n})"})
            if len(got) == (1 if batch == "A" else 2):
                break
        rw += got
    FIG.mkdir(parents=True, exist_ok=True)
    json.dump({"iq1m": picks, "realworld": rw}, open(FIG / "selection.json", "w"), indent=1)
    print(json.dumps({"iq1m": picks, "realworld": rw}, indent=1))


def cached(root, trace, row) -> bool:
    try:
        cr = np.load(root / "scoreboard_v4/cache/cfar_meta/clean" / trace / "rows.npy")
        fr = np.load(root / "scoreboard_v4/cache/frames/clean" / trace / "rows.npy")
    except FileNotFoundError:
        return False
    return row in set(cr.tolist()) and row in set(fr.tolist()) and (root / "cache/radar_bev/clean" / trace / "prob.npy").exists()


# ---------------------------------------------------------------- I/Q-1M frames

def records(name):
    z = np.load(OUT / "records" / f"{name}.npz")
    return {int(r): z["rec"][k] for k, r in enumerate(z["row"])}


def cmd_frames(a) -> None:
    from sbev.forward import prob_levels
    sel = json.load(open(FIG / "selection.json"))["iq1m"]
    v = a.variant
    thr = json.load(open(OUT / "runs" / v / "threshold.json"))["cdmin"]
    gthr = json.load(open(V4 / "opoints.json"))["fifth"]["s0"]["rgrt_CR"]["cdmin"]
    boxes = [b for b in json.load(open(DET)) if b["trace"] == "outdoor/fifth" and b["final"] in ("pedestrian", "vehicle")]
    gt_all = np.load(SRC / "cache/lidar_bev/clean/outdoor/fifth/occ.npy", mmap_mode="r")
    for k, p in enumerate(sel):
        r, cond = p["row"], p["cond"]
        radar = "clean" if cond in ("clean", "night_s3") else cond
        set_name = "test_fifth" if radar == "clean" else f"test_fifth__{radar}"
        tag = "fifth" if radar == "clean" else f"fifth__{radar}"
        P = Points(set_name)
        i = [x[1] for x in P.items].index(r)
        cf = to_full(occupancy(select(P.get(i), *VARIANTS[v])))
        dn = to_full(unpack_gt(np.load(OUT / "runs" / v / f"{set_name}.thr{thr:+.1f}.npy", mmap_mode="r")[i]))
        pdir = SRC / "cache/radar_bev/clean" if radar == "clean" else V4 / "cache/radar_bev" / radar
        gr = to_full(prob_levels(np.asarray(np.load(pdir / "outdoor/fifth/prob.npy", mmap_mode="r")[r:r + 1]), FOV_COLS)[0] >= threshold_level(gthr))
        g = to_full(np.unpackbits(gt_all[r], axis=-1, count=N_RNG).astype(bool)[FOV_COLS])
        cdir = V4 / "cache/frames" / cond / "outdoor/fifth"
        cam = np.load(cdir / "rgb.npy", mmap_mode="r")[list(np.load(cdir / "rows.npy")).index(r)]
        rc, rd = records(f"cfar_{v}__{tag}")[r], records(f"dens_{v}__{tag}")[r]
        gz = np.load(V4 / f"records/test/fifth/s0/rgrt_CR__cdmin/r-{radar}__outdoor_fifth.npz")
        rg = gz["rec"][list(gz["row"]).index(r), COL["chamfer_m"]]
        subs = {"cfar": f"Chamfer {rc[COL['chamfer_m']]:.2f} m", "dens": f"Chamfer {rd[COL['chamfer_m']]:.2f} m", "grt": f"Chamfer {rg:.2f} m",
                "gt": f"{int(g.sum())} occupied cells"}
        bx = [b for b in boxes if b["row"] == r and np.hypot(b["x"], b["y"]) <= 22.4]
        cond_txt = {"clean": "clean", "night_s3": "night (camera S3; radar unchanged at night)", "rain_s3": "rain S3 (radar and camera)"}[cond]
        header = f"I/Q-1M fifth (held-out trace), {cond_txt}, row {r}"
        footer = (f"Input to CFAR and the densifier: {INPUT_NAME[v]}. Black dots: LiDAR ground truth. Boxes: det-v1 labels (solid pedestrian, dashed vehicle). "
                  f"Frame chosen by a fixed rule: {p['rule']}. Exploratory.")
        figure(cam, {"cfar": cf, "dens": dn, "grt": gr, "gt": g}, subs, bx, header, footer, FIG / f"iq1m_{k + 1}_{cond}_row{r}.png")


# ---------------------------------------------------------------- real world (zero-shot, no score)

def cmd_realworld(a) -> None:
    import torch
    from bev.cfar_sweeps import MetaStore, Pose, accumulate
    from explore.densified_cfar.train import UNet
    from sbev.forward import prob_levels
    sel = json.load(open(FIG / "selection.json"))["realworld"]
    v = a.variant
    sweeps, cap = VARIANTS[v]
    thr = json.load(open(OUT / "runs" / v / "threshold.json"))["cdmin"]
    gthr = json.load(open(V4 / "opoints.json"))["fifth"]["s0"]["rgrt_CR"]["cdmin"]
    model = UNet()
    model.load_state_dict(torch.load(OUT / "runs" / v / "model.pt", map_location="cpu"))
    model.eval()
    for k, p in enumerate(sel):
        root, ver = RW[p["batch"]]
        t, r = p["trace"], p["row"]
        store = MetaStore(root / "scoreboard_v4/cache/cfar_meta/clean" / t)
        rts = np.fromfile(root / "iq1m" / t / "radar/ts", dtype="f8")
        pose = Pose(root / "iq1m" / t / "_radar/pose.npz", rts)
        gts = np.load(root / "cache/lidar_bev/clean" / t / "ts.npy")
        idx = np.searchsorted(rts, gts)
        pts = accumulate(store, pose, idx[r], 5)[:, [0, 1, 3, 4, 5, 6]]
        sp = select(pts, sweeps, cap)
        with torch.no_grad():
            lg = model(torch.from_numpy(raster(sp, sweeps))[None])[0, :len(FOV_COLS)].numpy()
        dn = to_full(lg > thr)
        cf = to_full(occupancy(sp))
        gr = to_full(prob_levels(np.asarray(np.load(root / "cache/radar_bev/clean" / t / "prob.npy", mmap_mode="r")[r:r + 1]), FOV_COLS)[0] >= threshold_level(gthr))
        g = to_full(np.unpackbits(np.load(root / "cache/lidar_bev/clean" / t / "occ.npy", mmap_mode="r")[r], axis=-1, count=N_RNG).astype(bool)[FOV_COLS])
        cdir = root / "scoreboard_v4/cache/frames/clean" / t
        cam = np.load(cdir / "rgb.npy", mmap_mode="r")[list(np.load(cdir / "rows.npy")).index(r)]
        bx = [b for b in json.load(open(root / "labels/det_gt" / ver / "boxes.json")) if b["trace"] == t and b["row"] == r and b["final"] in ("pedestrian", "vehicle")]
        header = f"Real world, our own capture (batch {p['batch']}, night), {t.split('/')[-1]}, row {r}: zero-shot, no ground-truth score"
        footer = (f"Densifier and GRT unchanged from I/Q-1M (fold fifth); no training on this capture. Input: {INPUT_NAME[v]}. LiDAR shown for reference only; black dots on the radar tiles. "
                  f"Frame chosen by a fixed rule: {p['rule']}. Exploratory.")
        figure(cam, {"cfar": cf, "dens": dn, "grt": gr, "gt": g}, {}, bx, header, footer, FIG / f"realworld_{k + 1}_batch{p['batch']}_{t.split('/')[-1]}_row{r}.png", gt_scored=False)


# ---------------------------------------------------------------- summary chart

def cmd_summary(a) -> None:
    full = json.load(open(OUT / "report.json"))
    rep = full["fifth"]
    others = "; ".join(f"{f} {100 * full[f]['primary']['gap_closed']:.0f} %" for f in ("central", "ptbreeze") if full.get(f, {}).get("primary"))
    apply("light")
    vs = [v for v in ("d1_all", "d1_n300", "d1_n200", "d1_n100", "d5_all") if v in rep["clean"] and "chamfer" in rep["clean"][v]]
    fig, ax = plt.subplots(figsize=(19.2, 2.2 + 1.05 * len(vs)), dpi=100)
    fig.subplots_adjust(left=0.13, right=0.80, top=0.84, bottom=0.14)
    grt = rep["grt"]["chamfer_m"]
    for k, v in enumerate(vs):
        c = rep["clean"][v]["chamfer"]
        y = len(vs) - 1 - k
        for off, key, kw in ((0.2, "cfar", dict(facecolor="white", edgecolor=RED, hatch="///", lw=1.5)), (-0.2, "dens", dict(facecolor=RED, edgecolor=RED))):
            m, (lo, hi) = c[key], c[f"{key}_ci"]
            ax.barh(y + off, m, height=0.36, **kw)
            ax.errorbar(m, y + off, xerr=[[m - lo], [hi - m]], color=INK["light"], lw=1.2, capsize=3)
            ax.text(hi + 0.02, y + off, f"{m:.2f} m", va="center", fontsize=13)
        g, (glo, ghi) = c["gap_closed"], c["gap_closed_ci"]
        ax.text(1.02, y, f"gap closed {100 * g:.0f} %\n95 % CI [{100 * glo:.0f}, {100 * ghi:.0f}] %", transform=ax.get_yaxis_transform(), va="center", fontsize=13)
    ax.set_yticks(range(len(vs)))
    prim_v = rep.get("primary", {}).get("variant")
    ax.set_yticklabels([INPUT_NAME[v] + ("\n(primary)" if v == prim_v else "") for v in reversed(vs)], fontsize=13)
    ax.axvline(grt, color=INK["light"], lw=2)
    ax.text(grt, len(vs) - 0.45, f" GRT {grt:.2f} m", fontsize=13, va="bottom")
    if rep.get("prior"):
        pm = rep["prior"]["chamfer_m"]
        ax.axvline(pm, color=MUTED["light"], lw=1.5, ls=(0, (4, 3)))
        ax.text(pm, len(vs) - 0.45, f" no radar\n (prior map)\n {pm:.2f} m", fontsize=12, color=MUTED["light"], va="bottom")
    ax.set_xlim(0, max([rep["clean"][v]["chamfer"]["cfar_ci"][1] for v in vs] + [rep["prior"]["chamfer_m"] if rep.get("prior") else 0]) * 1.12)
    ax.set_ylim(-0.8, len(vs) + 0.25)
    ax.set_xlabel("BEV Chamfer distance (m), lower is better. I/Q-1M fifth, 2,727 held-out frames, common FOV, up to 22.4 m", fontsize=13)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(facecolor="white", edgecolor=RED, hatch="///", label="CFAR"), Patch(facecolor=RED, label="CFAR + densifier")],
              loc="upper center", bbox_to_anchor=(0.6, 1.0), ncol=2, fontsize=13, frameon=False)   # clear of the bars and of the no-radar line
    prim = rep.get("primary", {})
    fig.text(0.01, 0.955, "How much of the CFAR to GRT gap does a learned densifier close?", fontsize=18, weight="bold", va="center")
    fig.text(0.01, 0.905, f"Primary input ({INPUT_NAME.get(prim.get('variant'), '')}): {100 * prim.get('gap_closed', np.nan):.0f} % on fifth"
             + (f"; other folds: {others}" if others else "") + ". GRT is still better on every fold.", fontsize=14, va="center")
    fig.text(0.01, 0.03, "gap closed = (CFAR minus densifier) / (CFAR minus GRT); 95 % intervals from a 10 s block bootstrap. Densifier: U-Net trained on other traces against LiDAR. Exploratory.",
             fontsize=11, color=MUTED["light"], va="center")
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "summary_chamfer_gap.png", dpi=100, facecolor="white")
    print(FIG / "summary_chamfer_gap.png")


def cmd_conditions(a) -> None:
    """Chamfer by radar condition and severity on fifth (zero-shot), CFAR / CFAR + densifier / GRT, one panel per condition."""
    rep = json.load(open(OUT / "report.json"))["fifth"]
    v = a.variant
    apply("light")
    conds = ("rain", "snow", "smoke", "mud")
    fig, axs = plt.subplots(1, 4, figsize=(19.2, 4.6), dpi=100, sharey=False)
    fig.subplots_adjust(left=0.05, right=0.99, top=0.78, bottom=0.2, wspace=0.22)
    clean = rep["clean"][v]["chamfer"]
    styles = {"cfar": dict(color=RED, lw=1.6, ls=(0, (2, 2)), marker="x", ms=8, mfc="none"), "dens": dict(color=RED, lw=3.0, marker="o", ms=7),
              "grt": dict(color=INK["light"], lw=2.0, marker="s", ms=6, mfc="white")}
    for ax, c in zip(axs, conds):
        xs = [0, 1, 2, 3, 4]
        for key in ("cfar", "dens", "grt"):
            ys = [clean[key]] + [rep["degraded"][v][f"{c}_s{s}"][key] for s in (1, 2, 3, 4)]
            ax.plot(xs, ys, label=NAMES[key], **styles[key])
        ax.set_xticks(xs)
        ax.set_xticklabels(["clean", "S1", "S2", "S3", "S4"], fontsize=12)
        ax.set_title(c, fontsize=15)
        ax.grid(axis="y", color="0.9")
        ax.tick_params(axis="y", labelsize=11)
    axs[0].set_ylabel("Chamfer (m), lower is better", fontsize=12)
    axs[0].legend(fontsize=12, frameon=False, loc="upper left")
    fig.text(0.01, 0.93, "Radar degradation on I/Q-1M fifth (simulated, v3.2): densifier and GRT never saw a degraded frame", fontsize=17, weight="bold", va="center")
    fig.text(0.01, 0.05, f"Input to CFAR and the densifier: {INPUT_NAME[v]}. 2,727 held-out frames per point; night is not shown (radar is unchanged at night). "
             "Mud S3 and S4 leave almost no radar returns, so every map is near empty (Chamfer of an empty map is 5.6 m). Exploratory.", fontsize=11, color=MUTED["light"], va="center")
    fig.savefig(FIG / "conditions_chamfer.png", dpi=100, facecolor="white")
    print(FIG / "conditions_chamfer.png")


def latency_rows(prec_dens: str = "fp16", prec_grt: str = "fp32") -> list:
    """Median latency per method and stage (ms), from OUT/latency/{gpu,cpu}.json (explore/densified_cfar/latency.py). Stages after CFAR: 5-sweep
    accumulation and raster (CPU, 1 core), host to GPU copy, forward (GPU, batch 1), threshold + copy back. GRT: its numpy FFT spectrum (CPU, 1 core) +
    the same GPU stages. CFAR + angle FFT itself is not in these rows (host_cfar_ms gives it). Disk reads are left out. -> [(key, label, chamfer, ci, {stage: ms})]"""
    lat = OUT / "latency"
    g, c = (json.load(open(lat / f"{n}.json")) for n in ("gpu", "cpu"))
    rep = json.load(open(OUT / "report.json"))["fifth"]
    m = g["models"]
    acc = c["accumulate_5sweep"]["median_ms"]

    def gpu(k, prec):
        return {"host to GPU copy": m[k]["h2d_ms"]["median_ms"], f"forward ({prec})": m[k][prec]["median_ms"], "threshold + copy back": m[k]["post_ms"]["median_ms"]}
    ch = {v: rep["clean"][v]["chamfer"] for v in ("d1_all", "d5_all")}
    return [
        ("cfar1", "CFAR, 1 frame", ch["d1_all"]["cfar"], ch["d1_all"]["cfar_ci"], {"raster": c["occupancy_d1"]["median_ms"]}),
        ("cfar5", "CFAR, 5 sweeps", ch["d5_all"]["cfar"], ch["d5_all"]["cfar_ci"], {"5-sweep accumulation": acc, "raster": c["occupancy_d5"]["median_ms"]}),
        ("dens1", "CFAR + densifier, 1 frame", ch["d1_all"]["dens"], ch["d1_all"]["dens_ci"], {"raster": c["raster_d1"]["median_ms"], **gpu("dens_d1_all", prec_dens)}),
        ("dens5", "CFAR + densifier, 5 sweeps", ch["d5_all"]["dens"], ch["d5_all"]["dens_ci"],
         {"5-sweep accumulation": acc, "raster": c["raster_d5"]["median_ms"], **gpu("dens_d5_all", prec_dens)}),
        ("grt", "GRT", rep["grt"]["chamfer_m"], rep["grt"]["ci"], {"FFT spectrum (CPU)": c["grt_spectrum"]["median_ms"], **gpu("grt", prec_grt)}),
    ]


def host_cfar_ms(threads: int = 8) -> float:
    """CFAR + angle FFT per frame on the host CPU (the scored detector, JAX CPU), median ms."""
    return json.load(open(OUT / "latency" / ("cfar.json" if threads == 1 else f"cfar_t{threads}.json")))["cfar_angle_fft"]["median_ms"]


def cmd_latency(a) -> None:
    """Chamfer on fifth against latency (left, log axis: CFAR points given vs CFAR on the host) and the latency by stage after CFAR (right); one 1920 px PNG."""
    rows = latency_rows()
    cf = json.load(open(OUT / "latency/cfar.json"))
    period, det1 = cf["radar_frame_period_ms"], cf["rd_fft_cfar_only"]["median_ms"]
    hc8, hc1 = host_cfar_ms(8), host_cfar_ms(1)
    gpu_name = json.load(open(OUT / "latency/gpu.json"))["gpu"]
    apply("light")
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(19.2, 7.6), dpi=100, gridspec_kw={"width_ratios": [1.1, 1.0]})
    fig.subplots_adjust(left=0.05, right=0.975, top=0.80, bottom=0.22, wspace=0.36)
    mk = {"cfar1": "x", "cfar5": "x", "dens1": "o", "dens5": "o", "grt": "s"}
    for k, lab, chm, (lo, hi), st in rows:
        t = sum(st.values())
        col = INK["light"] if k == "grt" else RED
        ax.errorbar(t, chm, yerr=[[chm - lo], [hi - chm]], ls="none", ecolor=MUTED["light"], lw=1.2, capsize=3, zorder=1)
        ax.plot([t], [chm], ls="none", marker=mk[k], color=col, ms=12, mew=2.5, zorder=3)
        if k == "grt":
            ax.annotate(f"GRT\n{t:.0f} ms, {chm:.2f} m", (t, chm), xytext=(-12, 0), textcoords="offset points", fontsize=12, va="center", ha="right")
            continue
        th = t + hc8
        ax.plot([t, th], [chm, chm], color=RED, lw=1, ls=(0, (2, 2)), zorder=2)
        ax.plot([th], [chm], ls="none", marker=mk[k], color=RED, mfc="white", ms=12, mew=2, zorder=3)
        ax.annotate(f"{lab}: {t:.1f} ms, {chm:.2f} m", (t, chm), xytext=(-8, 13 if k.endswith("1") else -15), textcoords="offset points", fontsize=11.5,
                    va="center", ha="left" if t > 3 else "left")
    ax.set_xscale("log")
    ax.axvline(period, color=MUTED["light"], lw=1.5, ls=(0, (4, 3)))
    ax.text(period * 1.07, 0.97, f"radar frame\nperiod {period:.0f} ms", transform=ax.get_xaxis_transform(), fontsize=11, color=MUTED["light"], va="top")
    from matplotlib.ticker import FuncFormatter
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_xlim(0.05, 2000)
    ax.set_ylim(0.3, max(r[3][1] for r in rows) * 1.12)
    ax.set_xlabel("Latency per frame (ms, median, log scale), lower is better", fontsize=13)
    ax.set_ylabel("BEV Chamfer on fifth (m), lower is better", fontsize=13)
    ax.grid(color="0.92", which="both")
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], ls="none", marker="o", color=RED, ms=10, label="CFAR points given (CFAR time not counted)"),
                       Line2D([], [], ls="none", marker="o", color=RED, mfc="white", ms=10, mew=2, label=f"plus CFAR + angle FFT on the host CPU, 8 cores ({hc8:.0f} ms)"),
                       Line2D([], [], ls="none", marker="s", color=INK["light"], ms=10, label="GRT, raw cube in (FFT included)")],
              fontsize=11, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=1)
    stages = ["FFT spectrum (CPU)", "5-sweep accumulation", "raster", "host to GPU copy"]
    fw = sorted({s_ for r in rows for s_ in r[4] if s_.startswith("forward")})
    stages += fw + ["threshold + copy back"]
    shades = {"FFT spectrum (CPU)": "#9EA3AD", "5-sweep accumulation": "#F7A8AD", "raster": "#FBD3D6", "host to GPU copy": "#E3E5E8", "threshold + copy back": "#C4C8CE"}
    ys = np.arange(len(rows))[::-1]
    tmax = max(sum(r[4].values()) for r in rows)
    for y, (k, lab, *_r, st) in zip(ys, rows):
        left = 0.0
        for s_ in stages:
            if s_ in st:
                colr = (INK["light"] if k == "grt" else RED) if s_.startswith("forward") else shades[s_]
                bx.barh(y, st[s_], left=left, height=0.6, color=colr, edgecolor="white", lw=0.8)
                left += st[s_]
        bx.text(left + 0.01 * tmax * 1.3, y, f"{left:.1f} ms", va="center", fontsize=12)
    bx.set_yticks(ys)
    bx.set_yticklabels([r[1] for r in rows], fontsize=12)
    bx.set_xlim(0, tmax * 1.3)
    bx.set_xlabel("Latency by stage after CFAR (ms, median of each stage)", fontsize=13)
    bx.axvline(period, color=MUTED["light"], lw=1.5, ls=(0, (4, 3))) if period < tmax * 1.3 else None
    from matplotlib.patches import Patch
    seen = [s_ for s_ in stages if any(s_ in r[4] for r in rows if r[0] != "grt" or not s_.startswith("forward"))]
    bx.legend(handles=[Patch(color=shades[s_] if not s_.startswith("forward") else RED, label=s_ if not s_.startswith("forward") else f"densifier {s_}") for s_ in seen]
              + [Patch(color=INK["light"], label="GRT forward (fp32)")], fontsize=11, frameon=False, loc="upper center", bbox_to_anchor=(0.45, -0.12), ncol=3)
    d5 = next(r for r in rows if r[0] == "dens5")
    gr = next(r for r in rows if r[0] == "grt")
    fig.text(0.01, 0.955, f"Given CFAR points, CFAR + densifier recovers about two thirds of the gap in {sum(d5[4].values()):.0f} ms; GRT gets all of it in {sum(gr[4].values()):.0f} ms",
             fontsize=18, weight="bold", va="center")
    fig.text(0.01, 0.905, f"Our CFAR (range Doppler FFT + CFAR {det1:.0f} ms on 1 core) runs a dense angle FFT over every range Doppler cell: {hc1:.0f} ms on 1 core, {hc8:.0f} ms on 8. "
             "That step, not the densifier, is the cost.", fontsize=13, va="center")
    fig.text(0.01, 0.865, f"Batch 1 on one {gpu_name}; densifier fp16, GRT fp32 (as scored). Desktop numbers for a relative comparison, not automotive hardware.", fontsize=13, va="center")
    fig.text(0.01, 0.025, "Chamfer: I/Q-1M fifth, 2,727 held-out frames, 95 % block bootstrap intervals. Latency: 100 real fifth frames cycled, disk reads left out. Exploratory.",
             fontsize=11, color=MUTED["light"], va="center")
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "latency_vs_chamfer.png", dpi=100, facecolor="white")
    print(FIG / "latency_vs_chamfer.png")
    for k, lab, chm, ci_, st in rows:
        print(f"| {lab} | {chm:.2f} | " + " + ".join(f"{s_} {v:.2f}" for s_, v in st.items()) + f" | {sum(st.values()):.1f} |")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("what", choices=["select", "frames", "realworld", "summary", "conditions", "latency"])
    ap.add_argument("--variant", default="d5_all")
    a = ap.parse_args()
    {"select": cmd_select, "frames": cmd_frames, "realworld": cmd_realworld, "summary": cmd_summary, "conditions": cmd_conditions, "latency": cmd_latency}[a.what](a)


if __name__ == "__main__":
    main()
