"""Deck figures regenerated from stored data in the design system's colours (How Fusion Fails: error-mode BEV maps, scoreboard gate table).

  python -m eval.deck_figures --out <new folder> [--only read dense rain mudraw same withcam t1gate stripes latest_lines modes examples]

'examples' needs IQ1M_DATA set to the scoreboard's data root (the camera degrader reads it): IQ1M_DATA=<sweep root> python -m eval.deck_figures ...

Reads the scoreboard store (data_s4/scoreboard), the stored caches and the camera video; no GPU, no network. Writes only under --out,
never over a stored figure: pass a new folder. Every panel title prints the frame's Chamfer (m), F@0.5 and cell count (thousands, rounded down, as the first version of these figures printed it),
computed with scoreboard.metrics; numbers.json beside the figures holds the unrounded values.

Error mode (docs/design-system.md): predicted cell with GT within 0.5 m = TP (grey-teal), without = FP (orange), GT in ink on top.
Source mode (the stripes demo, and the default of the example slides, Po-Lin 11/06): cells in the colour of the sensors that made them, recipe stripes for mixes.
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
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

from eval.style import FP, GATE_STATE, GOOD, GRID, INK, MUTED, SENSORS, SURFACE, TP, UNRESOLVED, apply, bev_colours, ink, line_kwargs, mix_patches, stripe_period_m  # noqa: E402
from scoreboard.baselines import map_of  # noqa: E402
from scoreboard.defs import DATA, FOV_COLS, N_AZ, RES, ROOT, SCEN, gt_frame, input_key, threshold_level, to_full  # noqa: E402
from scoreboard.metrics import COL, frame_record  # noqa: E402
from scoreboard.store import LogitReader  # noqa: E402
from scoreboard.tier1 import SingleSource  # noqa: E402

TRACE = {"fifth": "outdoor/fifth"}
RMAX, AZ_LIM = 22.4, 56.0
ANG = np.linspace(-np.pi / 2, np.pi / 2, N_AZ)
MODE = "light"
_OP = None


def op() -> dict:
    global _OP
    if _OP is None:
        _OP = json.load(open(ROOT / "opoints.json"))
    return _OP


def lidar_ts(trace: str) -> np.ndarray:
    return np.load(DATA / "cache/lidar_bev/clean" / trace / "lidar_ts.npy")


def camera_image(trace: str, row: int) -> np.ndarray:
    from eval.figures import camera_frame      # imports roverd; kept lazy
    return camera_frame(trace, float(lidar_ts(trace)[row]))


def single(sensor: str, scen: str, trace: str, row: int) -> np.ndarray:
    """R (prob >= 3) or C map [1024, 256] of one row under a scenario row's inputs."""
    return SingleSource(sensor, SCEN[scen], trace).frame(row)


def head_map(scen: str, mode: str, fold: str, trace: str, row: int, method: str = "raa_rc", seed: int = 0) -> np.ndarray:
    """A fusion head's binary map at its R1 operating point, from the stored logits (every 2nd GT row)."""
    r = LogitReader(ROOT / "logits/test" / fold / f"s{seed}" / f"{method}_{mode}" / input_key(scen, mode) / trace.replace("/", "_"))
    try:
        i = int(np.flatnonzero(np.asarray(r.rows) == row)[0])
        return to_full(r.frame(i) >= threshold_level(op()[fold][f"s{seed}"][f"{method}_{mode}"]["r1"]))
    finally:
        r.close()


def fixed_map(fold: str, n: int) -> np.ndarray:
    order = np.load(ROOT / "baselines" / fold / "orders" / "fixed.npy")
    return map_of(order, n)


def score(pred: np.ndarray, gt: np.ndarray) -> dict:
    rec = frame_record(pred, gt)
    return {"cd": float(rec[COL["chamfer_m"]]), "f": float(rec[COL["f05"]]), "cells": int(rec[COL["cells_pred"]])}


def title(t: str, s: dict | None) -> str:
    return t if s is None else f"{t}\nCD {s['cd']:.2f} m   F {s['f']:.2f}   {s['cells'] // 1000}k cells"


def fan(ax) -> None:
    ax.set_facecolor(SURFACE[MODE])
    t = np.radians(np.linspace(-AZ_LIM, AZ_LIM, 80))
    ax.plot(np.r_[0, RMAX * np.sin(t), 0], np.r_[0, RMAX * np.cos(t), 0], color=GRID[MODE], lw=1)
    ax.set_xlim(-20.5, 20.5), ax.set_ylim(-0.7, 23), ax.set_aspect("equal"), ax.set_xticks([]), ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)


def xy(mask: np.ndarray) -> tuple:
    az, rg = np.nonzero(mask)
    return np.sin(ANG[az]) * rg * RES, np.cos(ANG[az]) * rg * RES


def error_map(ax, pred: np.ndarray | None, gt: np.ndarray, size: float = 1.4) -> None:
    """Predicted cells TP / FP against GT (0.5 m), GT in ink on top and smaller than the cell so the TP rim shows."""
    fan(ax)
    if pred is not None and pred.any():
        gaz, grg = np.nonzero(gt)
        gp = np.c_[np.sin(ANG[gaz]) * grg, np.cos(ANG[gaz]) * grg]
        az, rg = np.nonzero(pred)
        pp = np.c_[np.sin(ANG[az]) * rg, np.cos(ANG[az]) * rg]
        d, _ = cKDTree(gp).query(pp) if len(gp) else (np.full(len(pp), np.inf), None)
        tp = d < 0.5 / RES
        ax.scatter(pp[~tp, 0] * RES, pp[~tp, 1] * RES, s=size, c=FP[MODE], linewidths=0, rasterized=True, zorder=2)
        ax.scatter(pp[tp, 0] * RES, pp[tp, 1] * RES, s=size, c=TP[MODE], linewidths=0, rasterized=True, zorder=2)
    x, y = xy(gt)
    ax.scatter(x, y, s=0.6, c=ink(MODE), linewidths=0, rasterized=True, zorder=3)


def photo(ax, img: np.ndarray, label: str = "Camera") -> None:
    ax.imshow(img)
    ax.axis("off")
    ax.set_title(label, fontsize=14, pad=6)


def save(fig, out: Path, name: str) -> Path:
    p = out / f"{name}.png"
    if p.exists():
        raise FileExistsError(f"{p} exists: pass a new --out folder, a stored figure is never overwritten")
    fig.savefig(p, dpi=130, bbox_inches="tight", pad_inches=0.1, facecolor=SURFACE[MODE])
    plt.close(fig)
    return p


def panel_row(out: Path, name: str, panels: list, width_ratios=None, h: float = 3.0) -> tuple:
    """panels: (title, kind, payload, score) with kind 'photo' or 'map'; returns (path, {title: score})."""
    n = len(panels)
    fig, ax = plt.subplots(1, n, figsize=(sum(width_ratios) * 4.0 if width_ratios else 4.1 * n, h), gridspec_kw={"width_ratios": width_ratios} if width_ratios else None)
    ax = np.atleast_1d(ax)
    shown = {}
    for a, (t, kind, payload, sc, gt) in zip(ax, panels):
        if kind == "photo":
            photo(a, payload, t)
        else:
            error_map(a, payload, gt)
            a.set_title(title(t, sc), fontsize=13.5, pad=4)
            if sc:
                shown[t] = sc
    return save(fig, out, name), shown


# -- the figures ------------------------------------------------------------------------------------------------------
def fig_read(out: Path) -> tuple:
    gt, row = gt_frame(TRACE["fifth"], 5880), 5880
    grt, cap = single("R", "clean", TRACE["fifth"], row), head_map("clean", "CR", "fifth", TRACE["fifth"], row)
    return panel_row(out, "hff_read", [("Camera", "photo", camera_image(TRACE["fifth"], row), None, None), ("LiDAR ground truth", "map", None, None, gt),
                                       ("GRT radar, clean", "map", grt, score(grt, gt), gt), ("CAPRA R+C, clean", "map", cap, score(cap, gt), gt)],
                     width_ratios=[1.0, 1.0, 1.0, 1.0], h=2.9)


def fig_dense(out: Path, n_fixed: int = 80000) -> tuple:
    gt = gt_frame(TRACE["fifth"], 5880)
    grt, fx = single("R", "clean", TRACE["fifth"], 5880), fixed_map("fifth", n_fixed)
    return panel_row(out, "hff_dense", [("GRT radar, clean", "map", grt, score(grt, gt), gt), ("Fixed map, no sensor", "map", fx, score(fx, gt), gt)], h=3.2)


def fig_rain(out: Path) -> tuple:
    t, row = TRACE["fifth"], 672
    gt = gt_frame(t, row)
    a, b, c = single("R", "clean", t, row), single("R", "rain_s3", t, row), head_map("rain_s3", "R", "fifth", t, row)
    return panel_row(out, "hff_rain", [("Camera", "photo", camera_image(t, row), None, None), ("GRT, clean", "map", a, score(a, gt), gt),
                                       ("GRT, rain S3", "map", b, score(b, gt), gt), ("CAPRA no camera, rain S3", "map", c, score(c, gt), gt)], h=2.9)


def fig_mudraw(out: Path) -> tuple:
    t, row = TRACE["fifth"], 5880
    gt = gt_frame(t, row)
    clean, mud = single("R", "clean", t, row), single("R", "mud_s3", t, row)
    src = SingleSource("R", SCEN["mud_s3"], t)
    prob = np.asarray(src.arr[row]).astype(np.float32)          # GRT probability under mud S3, [1024, 256]
    fov = np.zeros_like(prob, bool)
    fov[FOV_COLS] = True
    n = int(clean.sum())
    top = np.zeros_like(clean)
    idx = np.argsort(np.where(fov, prob, -1).ravel())[::-1][:n]
    top.ravel()[idx] = True
    return panel_row(out, "hff_mudraw", [("LiDAR ground truth", "map", None, None, gt), ("GRT, clean", "map", clean, score(clean, gt), gt),
                                         ("GRT, mud S3", "map", mud, score(mud, gt), gt), ("GRT, mud S3, top-n cells", "map", top, score(top, gt), gt)], h=2.8)


def _scenes(out: Path, name: str, columns, lead: bool = False) -> tuple:
    """Two scenes, one row each. lead=True puts the camera photo and the GT panel before the predictions."""
    t = TRACE["fifth"]
    rows = (5880, 2368)
    ncols = len(columns) + (2 if lead else 0)
    fig, axes = plt.subplots(2, ncols, figsize=(4.15 * ncols, 6.0))
    shown = {}
    for r, row in enumerate(rows):
        gt = gt_frame(t, row)
        k = 0
        if lead:
            photo(axes[r, 0], camera_image(t, row), "Camera" if r == 0 else "")
            k = 1
            error_map(axes[r, 1], None, gt)
            axes[r, 1].set_title("LiDAR ground truth" if r == 0 else "", fontsize=13.5)
            k = 2
        for j, (label, fn) in enumerate(columns):
            pred = fn(t, row, gt)
            error_map(axes[r, k + j], pred, gt)
            sc = score(pred, gt)
            axes[r, k + j].set_title(title(label, sc), fontsize=13.5, pad=4)
            shown[f"{label} / {row}"] = sc
    return save(fig, out, name), shown


def fig_same(out: Path) -> tuple:
    def no_cam(t, row, gt):
        return head_map("mud_s3", "R", "fifth", t, row)
    return _scenes(out, "hff_same", [("CAPRA no camera, mud S3", no_cam),
                                     ("Fixed map, same cell count", lambda t, row, gt: fixed_map("fifth", int(no_cam(t, row, gt).sum())))], lead=True)


def fig_withcam(out: Path) -> tuple:
    return _scenes(out, "hff_withcam", [("CAPRA no camera", lambda t, row, gt: head_map("mud_s3", "R", "fifth", t, row)),
                                        ("CAPRA R+C", lambda t, row, gt: head_map("mud_s3", "CR", "fifth", t, row)),
                                        ("Camera alone", lambda t, row, gt: single("C", "mud_s3", t, row))])


# -- the scoreboard gate table (Tier 2, R1, seed 0; a dot where seed 1 differs) -----------------------------------------
GATE_ROWS = (["clean"] + [f"{c}_s{i}" for c in ("night", "rain", "snow", "smoke") for i in (1, 2, 3, 4)] + ["smokeplume_s4"] + [f"mud_s{i}" for i in (1, 2, 3, 4)]
             + [f"lsector_s{i}" for i in (1, 2, 3, 4)] + ["lidar_dropout", "night4_lsector3"] + [f"hsmoke_s{i}" for i in (2, 3, 4)])
GATE_COLS = [("R|R", "R"), ("C|C", "C"), ("L|L", "L"), ("ralf|CR", "GRLF\nR+C"), ("raa_rc|CR", "CAPRA\nR+C"), ("ralf|CLR", "GRLF\nR+C+L"), ("raa_rcl|CLR", "CAPRA\nR+C+L")]


def gate_label(r: str) -> str:
    if r == "night4_lsector3":
        return "night S4 + sector S3"
    if r.startswith("hsmoke"):
        return f"Hahner S{r[-1]} †"
    return r.replace("_s", " S").replace("lsector", "sector").replace("lidar_dropout", "LiDAR dropout").replace("smokeplume S4", "plume S4")


def fig_t1gate(out: Path) -> tuple:
    g = json.load(open(ROOT / "reports/gate_tier2_r1.json"))
    folds = ("fifth", "central", "ptbreeze")
    fig, ax = plt.subplots(1, 3, figsize=(21.0, 8.4), sharey=True)
    colour = {"pass": GOOD[MODE], "below": FP[MODE], "unresolved": UNRESOLVED[MODE], "reference": SURFACE[MODE]}
    counts = {}
    for a, fold in zip(ax, folds):
        a.set_facecolor(SURFACE[MODE])
        for i, r in enumerate(GATE_ROWS):
            for j, (k, _) in enumerate(GATE_COLS):
                st = g[f"{fold}|0|{k}|{r}"]["state"]
                if f"{fold}|1|{k}|{r}" not in g:
                    counts["no_seed1"] = counts.get("no_seed1", 0) + 1
                st1 = g.get(f"{fold}|1|{k}|{r}", {"state": st})["state"]
                counts[st] = counts.get(st, 0) + 1
                a.add_patch(Rectangle((j + 0.04, i + 0.06), 0.92, 0.88, facecolor=colour[st], edgecolor=MUTED[MODE] if st == "reference" else "none", lw=0.7))
                glyph = GATE_STATE[st][1]
                a.text(j + 0.5, i + 0.5, glyph, ha="center", va="center", fontsize=8, fontweight="bold", color=MUTED[MODE] if st == "reference" else SURFACE[MODE])
                if st1 != st:
                    a.plot([j + 0.84], [i + 0.2], marker="o", ms=3.2, color=ink(MODE))
        a.set_xlim(0, len(GATE_COLS)), a.set_ylim(len(GATE_ROWS), 0)
        a.set_xticks(np.arange(len(GATE_COLS)) + 0.5, [c[1] for c in GATE_COLS], fontsize=8.5, color=INK[MODE])
        a.xaxis.tick_top()
        a.tick_params(length=0)
        a.set_yticks(np.arange(len(GATE_ROWS)) + 0.5, [gate_label(r) for r in GATE_ROWS], fontsize=8.5, color=INK[MODE])
        a.set_title({"ptbreeze": "ptbreeze (bike)"}.get(fold, fold), fontsize=13, fontweight="bold", color=INK[MODE], pad=28)
        a.axvline(3, color=INK[MODE], lw=1)
        for sp in a.spines.values():
            sp.set_visible(False)
    h = [Patch(color=colour["pass"], label="✓ pass: beats the fixed map on both metrics"), Patch(color=colour["unresolved"], label="? CI touches 0"), Patch(color=colour["below"], label="× below the fixed map"),
         Patch(facecolor=colour["reference"], edgecolor=MUTED[MODE], label="R reference only (rule 1)"), Line2D([], [], marker="o", color=ink(MODE), ls="", ms=4, label="seed 1 differs")]
    fig.legend(handles=h, ncol=5, loc="lower center", frameon=False, fontsize=9.5, bbox_to_anchor=(0.5, 0.0))
    fig.text(0.5, -0.012, "† Hahner rows use CC BY-NC code (rule 11): research only, not for the Oshkosh deliverable. Seed 0, operating point R1, exploratory.", ha="center", fontsize=8.5, color=MUTED[MODE])
    if counts.get("no_seed1"):
        print(f"warning: {counts['no_seed1']} gate cells have no seed-1 entry: the 'seed 1 differs' dots do not cover them", file=sys.stderr)
    return save(fig, out, "hff_t1gate__NOT-FOR-OSHKOSH"), counts


# -- stripes: a large mixed region at slide size, solid against striped ------------------------------------------------------
def fig_stripes(out: Path) -> tuple:
    t, row = TRACE["fifth"], 2956
    gt = gt_frame(t, row)
    pred = head_map("night_s3", "CR", "fifth", t, row, "ralf")        # GRLF R+C, low light S3: a large camera blob
    fig, ax = plt.subplots(1, 3, figsize=(13.0, 3.4))
    for a, mode, lab in zip(ax, ("solid", "stripes", "zoom"), ("solid R+C (before)", "R+C as stripes", "same, zoomed")):
        fan(a)
        if mode == "solid":
            x, y = xy(pred)
            a.scatter(x, y, s=1.6, c=SENSORS["R+C"], linewidths=0, rasterized=True)
        else:
            x, y, col = bev_colours(pred, "R+C", MODE, period_m=stripe_period_m(380, 41, 14))
            a.scatter(x, y, s=1.6, c=list(col), linewidths=0, rasterized=True)
        gx, gy = xy(gt)
        a.scatter(gx, gy, s=0.5, c=ink(MODE), linewidths=0, rasterized=True, zorder=3)
        if mode == "zoom":
            a.set_xlim(-19.5, -4.5), a.set_ylim(1, 14)
        a.set_title(lab, fontsize=12)
    return save(fig, out, "stripes_demo"), {"cells": int(pred.sum())}


# -- new figures for the "latest progress" slides (no original to match: every number is read from the store) ---------------
LINE_METHODS = [("CAPRA (R+C)", "raa_rc|CR"), ("GRLF (R+C)", "ralf|CR"), ("GRT", "R|R"), ("C", "C|C")]
LINE_LIDAR = [("CAPRA (R+C+L)", "raa_rcl|CLR"), ("GRLF (R+C+L)", "ralf|CLR")]
LINE_CONDS = ("night", "rain", "snow", "smoke", "mud")
LIDAR_FAILS = ("smoke", "mud")      # rule 1: R+C+L is a claim only where LiDAR fails (smoke S3-S4, mud); elsewhere it copies the GT's own sensor


def fig_latest_lines(out: Path) -> tuple:
    g = json.load(open(ROOT / "reports/gate_tier2_r1.json"))
    cd = lambda fold, key, row: g[f"{fold}|0|{key.split('|')[0]}|{key.split('|')[1]}|{row}"]
    fold = "fifth"
    fig, ax = plt.subplots(1, 5, figsize=(14.0, 3.5), sharey=True)
    nums = {}
    fixed = cd(fold, "R|R", "clean")["cd_fixed"]
    for a, cond in zip(ax, LINE_CONDS):
        rows = ["clean"] + [f"{cond}_s{i}" for i in (1, 2, 3, 4)]
        a.axhline(fixed, color=MUTED[MODE], lw=1, ls=(0, (1, 2)))
        series = LINE_METHODS + (LINE_LIDAR if cond in LIDAR_FAILS else [])
        for name, key in reversed(series):
            ys = [cd(fold, key, r)["cd"] for r in rows]
            if key.endswith("CLR"):
                keep = 1 if cond == "mud" else 3                # R+C+L only where LiDAR actually fails: mud S1-S4, smoke S3-S4; elsewhere it copies the GT's sensor
                ys[:keep] = [np.nan] * keep
            style = line_kwargs(name, MODE)
            a.plot(range(5), ys, **style)
            nums[f"{cond}/{name}"] = [None if y != y else round(float(y), 3) for y in ys]
        a.set_title(cond, fontsize=12)
        a.set_xticks(range(5), ["clean", "S1", "S2", "S3", "S4"], fontsize=9)
        a.set_yscale("log"), a.set_ylim(0.25, 9)
        a.set_yticks([0.5, 1, 2, 5], ["0.5", "1", "2", "5"])
        a.minorticks_off(), a.grid(True)
    ax[0].set_ylabel("Chamfer (m), lower is better")
    h = [Line2D([], [], **line_kwargs(n, MODE), label=n) for n in ("CAPRA (R+C)", "GRLF (R+C)", "GRT", "C", "CAPRA (R+C+L)", "GRLF (R+C+L)")]
    h.append(Line2D([], [], color=MUTED[MODE], lw=1, ls=(0, (1, 2)), label="fixed map"))
    fig.legend(handles=h, ncol=7, loc="lower center", frameon=False, fontsize=9, bbox_to_anchor=(0.5, -0.06))
    return save(fig, out, "latest_lines"), nums


def fig_modes(out: Path) -> tuple:
    t, row = TRACE["fifth"], 2956
    gt = gt_frame(t, row)
    pred = head_map("night_s3", "CR", "fifth", t, row, "ralf")
    fig, ax = plt.subplots(1, 3, figsize=(13.0, 3.6))
    photo(ax[0], camera_image(t, row), "Camera (clean frame; low light is simulated)")
    error_map(ax[1], pred, gt)
    ax[1].set_title(title("Error mode: GRLF R+C", score(pred, gt)), fontsize=12)
    fan(ax[2])
    x, y, col = bev_colours(pred, "R+C", MODE, period_m=stripe_period_m(380, 41, 14))
    ax[2].scatter(x, y, s=1.6, c=list(col), linewidths=0, rasterized=True)
    gx, gy = xy(gt)
    ax[2].scatter(gx, gy, s=0.5, c=ink(MODE), linewidths=0, rasterized=True, zorder=3)
    ax[2].set_title("Source mode: the same cells as R+C stripes", fontsize=12)
    return save(fig, out, "latest_modes"), {"GRLF R+C": score(pred, gt)}


# -- examples: one frame per weather, every severity (fifth, seed 0, R1) ------------------------------------------------------------
EX_CONDS = ("night", "rain", "snow", "smoke", "mud")
EX_PCT = 80          # the example frame sits at this percentile of CAPRA's per-frame gain over GRLF: a typical win, not the best frame
EX_COLS = ["chamfer_m", "f05", "cells_gt"]


def pick_example(cond: str, fold: str = "fifth", seed: int = 0) -> dict:
    """One frame per weather, used at every severity so the severity ramp is visible on the same scene.

    Rule (fixed before looking at any map): per frame, gain = GRLF Chamfer - CAPRA Chamfer (R+C, R1), averaged over S1-S4;
    keep frames whose GT has at least the median cell count (no near-empty scenes); take the frame closest to the
    EX_PCT-th percentile of the gain. Also returns per-row frame statistics for the slide text."""
    from scoreboard.load import records
    cap, grlf = {}, {}
    for i in (1, 2, 3, 4):
        r = f"{cond}_s{i}"
        cap[r] = records("raa_rc", "CR", r, fold, seed=seed, columns=EX_COLS).set_index("frame")
        grlf[r] = records("ralf", "CR", r, fold, seed=seed, columns=EX_COLS).set_index("frame")
    rows = list(cap)
    gain = sum(grlf[r].chamfer_m - cap[r].chamfer_m for r in rows) / len(rows)
    gt = cap[rows[0]].cells_gt
    cand = gain[gt >= gt.median()]
    frame = int((cand - np.percentile(cand, EX_PCT)).abs().idxmin())
    stats = {}
    for r in rows:
        g = grlf[r].chamfer_m - cap[r].chamfer_m
        alone = {s: records(s, s, r, fold, columns=["chamfer_m"]).set_index("frame").chamfer_m.reindex(cap[r].index) for s in ("R", "C")}
        if g.isna().any() or any(a.isna().any() for a in alone.values()):
            raise ValueError(f"{r}: the fusion and single-sensor records do not cover the same frames")
        stats[r] = {"frames": int(len(g)), "share_better_grlf": float((g > 0).mean()), "median_gain_grlf": float(g.median()),
                    "share_better_grt": float((cap[r].chamfer_m < alone["R"]).mean()), "share_better_c": float((cap[r].chamfer_m < alone["C"]).mean()),
                    "share_better_both": float(((cap[r].chamfer_m < alone["R"]) & (cap[r].chamfer_m < alone["C"])).mean()),
                    "frame_gain_grlf": float(g[frame]), "frame_pct": float((g[cand.index] < g[frame]).mean() * 100)}      # percentile of this row's gain among the candidates
    return {"frame": frame, "gt_cells": int(gt[frame]), "gain_mean_s1_s4": float(gain[frame]), "rule": f"p{EX_PCT} of mean GRLF-CAPRA Chamfer gain over S1-S4, GT cells >= median", "rows": stats}


def camera_input(cond: str, level: int, trace: str, row: int) -> np.ndarray:
    """The pinhole image the trained camera model saw for this row: the stored clean frame through the same physics degrader."""
    import iq1m_paths
    from augment.camera_physics import Degrader
    from bev.camera_geometry import pinhole
    if Path(iq1m_paths.DATA).resolve() != Path(DATA).resolve():
        raise RuntimeError(f"the degrader reads {iq1m_paths.DATA}, the scoreboard {DATA}: run with IQ1M_DATA={DATA}")
    src = DATA / "cache/camera_frames/pinhole" / trace
    i = int(np.flatnonzero(np.load(src / "rows.npy") == row)[0])
    img = np.asarray(np.load(src / "rgb.npy", mmap_mode="r")[i])
    return Degrader(cond, level, trace, "clean", pinhole(640, 360, 113.0))(img, row)


def score_pr(pred: np.ndarray, gt: np.ndarray) -> dict:
    rec = frame_record(pred, gt)
    return {"cd": float(rec[COL["chamfer_m"]]), "f": float(rec[COL["f05"]]), "p": float(rec[COL["p05"]]), "r": float(rec[COL["r05"]]), "cells": int(rec[COL["cells_pred"]])}


EX_STRIPE = stripe_period_m(380, 41, 14)     # the panel is about 380 px wide on the slide


def source_parts(pred: np.ndarray, grt: np.ndarray, cam: np.ndarray, own: str | None = None) -> list:
    """Disjoint parts of `pred` with the sensor key they are drawn in (None = no single sensor predicts it, drawn muted)."""
    if own:
        return [(pred, own)]
    return [(pred & ~grt & ~cam, None), (pred & grt & ~cam, "R"), (pred & cam & ~grt, "C"), (pred & grt & cam, "R+C")]      # drawn in this order


def source_map(ax, pred: np.ndarray, gt: np.ndarray, grt: np.ndarray, cam: np.ndarray, own: str | None = None, size: float = 1.4) -> None:
    """Source mode (Po-Lin 11/06: the default for the example slides): a single sensor's map in its own colour (own='R' or 'C'); a fusion map
    cell by cell in the colour of the single sensors that also predict it (radar, camera, R+C stripes for both, muted for neither). GT in ink on top."""
    fan(ax)
    for part, key in source_parts(pred, grt, cam, own):
        if key is None:
            x, y = xy(part)
            ax.scatter(x, y, s=size, c=MUTED[MODE], linewidths=0, rasterized=True, zorder=2)
            continue
        x, y, col = bev_colours(part, key, MODE, period_m=EX_STRIPE)
        ax.scatter(x, y, s=size, c=list(col), linewidths=0, rasterized=True, zorder=2)
    x, y = xy(gt)
    ax.scatter(x, y, s=0.6, c=ink(MODE), linewidths=0, rasterized=True, zorder=3)


def source_legend(fig) -> None:
    h = [Patch(**mix_patches("R", MODE)[0], label="radar (GRT also predicts it)"), Patch(**mix_patches("C", MODE)[0], label="camera (camera model also predicts it)"),
         Patch(**mix_patches("R+C", MODE)[0], label="both"), Patch(color=MUTED[MODE], label="neither"),
         Line2D([], [], marker="s", color=ink(MODE), ls="", ms=5, label="LiDAR ground truth")]
    fig.legend(handles=h, ncol=5, loc="lower center", frameon=False, fontsize=11.5, bbox_to_anchor=(0.5, -0.03))


def fig_examples(out: Path) -> tuple:
    t, fold = TRACE["fifth"], "fifth"
    nums = {}
    for cond in EX_CONDS:
        pick = pick_example(cond, fold)
        row = pick["frame"]
        gt = gt_frame(t, row)
        nums[cond] = {**pick, "maps": {}}
        for level in (1, 2, 3, 4):
            r = f"{cond}_s{level}"
            maps = [("GRT radar", single("R", r, t, row)), ("Camera model", single("C", r, t, row)),
                    ("GRLF R+C", head_map(r, "CR", fold, t, row, "ralf")), ("CAPRA R+C (ours)", head_map(r, "CR", fold, t, row))]
            fig, ax = plt.subplots(2, 3, figsize=(12.6, 6.4), gridspec_kw={"hspace": 0.32, "wspace": 0.04})
            photo(ax[0, 0], camera_input(cond, level, t, row), f"Camera input, {cond} S{level} (simulated)")
            error_map(ax[0, 1], None, gt)
            ax[0, 1].set_title(f"LiDAR ground truth\n{int(gt.sum())} cells", fontsize=13.5, pad=4)
            shown = {}
            grt_map, cam_map = maps[0][1], maps[1][1]
            for a, (name, pred), own in zip([ax[0, 2], ax[1, 0], ax[1, 1], ax[1, 2]], maps, ("R", "C", None, None)):
                sc = score_pr(pred, gt)
                n = max(int(pred.sum()), 1)
                sc["in_grt"], sc["in_cam"] = float((pred & grt_map).sum() / n), float((pred & cam_map).sum() / n)     # share of its cells the single sensors also predict
                source_map(a, pred, gt, grt_map, cam_map, own)
                a.set_title(f"{name}\nCD {sc['cd']:.2f} m   F {sc['f']:.2f}   {sc['cells'] / 1000:.1f}k cells", fontsize=13.5, pad=4, fontweight="bold" if "ours" in name else "normal")
                shown[name] = sc
            nums[cond]["maps"][r] = shown
            source_legend(fig)
            save(fig, out, f"ex_{cond}_s{level}")
    return out / "ex_night_s1.png", nums


EXACT = ("read", "dense", "t1gate", "stripes")    # reproduce the numbers on the slides they replace; the others are kept out of the default run
NEW = ("latest_lines", "modes", "examples")        # no original to match: every number comes from the store
FIGS = {"read": fig_read, "dense": fig_dense, "rain": fig_rain, "mudraw": fig_mudraw, "same": fig_same, "withcam": fig_withcam, "t1gate": fig_t1gate, "stripes": fig_stripes,
        "latest_lines": fig_latest_lines, "modes": fig_modes, "examples": fig_examples}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True, help="a new folder: nothing in it is overwritten silently")
    ap.add_argument("--only", nargs="*", choices=list(FIGS), default=list(EXACT) + list(NEW),
                    help="default: the figures whose numbers equal the originals; rain, mudraw, same and withcam differ by 0.01 m in Chamfer (stored logits are quantised) and are experimental")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    apply(MODE)
    res = {}
    for k in a.only:
        if k not in EXACT and k not in NEW:
            print(f"warning: {k} does not reproduce the numbers of the figure it would replace (Chamfer differs by about 0.01 m)", file=sys.stderr)
        path, shown = FIGS[k](out)
        res[k] = {"file": path.name, "numbers": shown}
        print(k, path, json.dumps(shown) if len(json.dumps(shown)) < 700 else "...")
    (out / "numbers.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
