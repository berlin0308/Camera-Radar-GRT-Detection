"""Representative fusion samples for the oral (fifth fold, seed 0, interim): where C+R-GRT helps, where it hurts, and where C+R-CFAR wins. CPU only, dev fold only.

Stage `outcomes`: per column (C, C+R-GRT, C+R-CFAR) the VRU score threshold at 0.1 false positives per frame on the fold's v5 validation rows
(eval.det_score.threshold_at_fppf on the near-VRU validation series, after the column's validation-chosen NMS), then, on each test row, hit / miss of every
near VRU truth (counted, inside the region, 0-10 m; det-gt-v1-dev, S0) using only the detections at or above that threshold. Matching:
analysis/model_next/failure_lib.traced_match (det_score.match_frame's rules). C reads no radar, so C on `radar_absent` is C on `clean`.
Stage `figures`: the frames are picked by a fixed rule (below), then drawn: the camera frame as the model saw it, the BEV with the truth box and the three
columns' VRU detections at their thresholds, and the radar inputs (GRT occupancy map; accumulated 5-sweep CFAR points, coloured by Doppler).

Selection rule, per panel row: among the near VRU truths with the outcome, the one at the median box range (lower median), and a second one drawn at random
(numpy default_rng(0)) from the other 10 s blocks, so the two frames come from different episodes. Counts under each panel: truths with the outcome out of all
near VRU truths of that row, the frames and 10 s blocks they span, and the reverse outcome for comparison.
EXPLORATORY / INTERIM: one fold (fifth), one seed (0); descriptive only.

  source scripts/lib/paths.sh; export IQ1M_DATA=$CAPSTONE_ROOT/data_s4 IQ1M_STRIDE=4 JAXTYPING_DISABLE=1 SCOREBOARD_PROFILE=v31 \
      SCOREBOARD_ROOT=$IQ1M_DATA/scoreboard_v5 V5_ROOT=$IQ1M_DATA/scoreboard_v5
  nice -n 19 python analysis/fusion_samples/samples.py outcomes
  nice -n 19 python analysis/fusion_samples/samples.py figures --out docs/explore/fusion-samples-assets
"""
import argparse
import json
import math
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "analysis/model_next"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from iq1m_paths import DATA  # noqa: E402

WORK = DATA / "explore/fusion-samples"
FOLD, SEED, TARGET = "fifth", 0, 0.1
COLS = {"c": "C", "cr_grt": "C+R-GRT", "cr_cfar": "C+R-CFAR"}
ROWS = ["clean", "night_s4", "smoke_s3", "mud_s3", "radar_absent", "rain_s4"]
LABEL = "fifth fold, seed 0, interim"


def c_row(row: str) -> str:
    return "clean" if row == "radar_absent" else row[:-3] if row.endswith("_rc") else row


def outcomes() -> None:
    import failure_lib as FL
    from eval import det_score as S
    from eval import v5_score as V
    from fusion.dev_split import refuse_final
    from sbev.gate_v5 import val_dets, val_truth
    V.check_config()
    recs, _ = V.label_set("det-gt-v1-dev")
    F = V.Fold(FOLD, recs, "det-gt-v1-dev")
    refuse_final(list(F.traces))
    lo, hi = S.bucket_of(S.CFG, "near")
    vt, vkeys, vblocks, vnb = val_truth(FOLD, "det-gt-v1-dev")
    refuse_final(sorted({t for t, _ in vkeys}))
    thr, nms = {}, {}
    for col in COLS:
        nms[col] = F.nms(col, SEED)
        vd = val_dets(col, SEED, FOLD)
        frames = [(t, r, S.nms(V.with_box(vd[(t, r)]), nms[col])) for t, r in vkeys]
        ser = V.series_for(frames, vt, vblocks, vnb, "vru", "near")
        thr[col] = S.threshold_at_fppf(ser, TARGET)
        print(f"{col}: NMS {nms[col]}, VRU thr at {TARGET} FP/frame on validation = {thr[col]:.4f} "
              f"(val FP/frame {ser.fp_per_frame(thr[col]):.3f}, val recall {ser.recall_at(thr[col]):.3f})", flush=True)
    truth = F.truth("S0")
    rad = S.radii()
    out = []
    for row in ROWS:
        fm = {col: {(t, r): d for t, r, d in F.frames(col, SEED, c_row(row) if col == "c" else row)} for col in COLS}
        for key in F.keys:
            tl = truth[key]
            near = [i for i, t in enumerate(tl) if t.group == "vru" and t.kind == "counted" and lo <= math.hypot(t.x, t.y) < hi
                    and S.region_margin(t.x, t.y) > 0]
            if not near:
                continue
            rec = {i: dict(trace=key[0], frame=key[1], row=row, ti=i, x=tl[i].x, y=tl[i].y, range=math.hypot(tl[i].x, tl[i].y)) for i in near}
            for col in COLS:
                dets = fm[col][key]
                kept = [d for d in dets if d[1] >= thr[col]]
                m = FL.traced_match(kept, tl)
                for i in near:
                    cand = [d[1] for d in dets if d[0] == "vru" and S.distance("vru", d[2], d[3], tl[i]) < rad["vru"]]
                    rec[i][f"{col}_hit"] = i in m["truth_hit"]
                    rec[i][f"{col}_score"] = max(cand, default=0.0)
            out += rec.values()
        print(row, "done", flush=True)
    T = pd.DataFrame(out)
    T["block"] = [F.blocks[(t, r)] for t, r in zip(T.trace, T.frame)]
    WORK.mkdir(parents=True, exist_ok=True)
    T.to_pickle(WORK / "outcomes.pkl")
    json.dump({"thr": thr, "nms": nms, "target_fp_per_frame": TARGET, "fold": FOLD, "seed": SEED, "label": LABEL,
               "n_test_frames": len(F.keys)}, open(WORK / "thresholds.json", "w"), indent=1)
    for row, g in T.groupby("row", sort=False):
        print(row, len(g), {c: round(float(g[f"{c}_hit"].mean()), 3) for c in COLS})


# ----- selection -----

PANELS = [
    ("a", "GRT fusion helps under heavy camera degradation", [("night_s4", "grt_only"), ("smoke_s3", "grt_only")]),
    ("b", "GRT fusion hurts", [("mud_s3", "c_not_grt"), ("radar_absent", "c_not_grt")]),
    ("c", "CFAR fusion wins in heavy rain", [("rain_s4", "cfar_not_grt"), ("rain_s4", "cfar_not_grt")]),
]
OUTCOME = {"grt_only": ("C+R-GRT finds, C and C+R-CFAR miss", lambda g: g.cr_grt_hit & ~g.c_hit & ~g.cr_cfar_hit,
                        "C or C+R-CFAR finds, C+R-GRT misses", lambda g: ~g.cr_grt_hit & (g.c_hit | g.cr_cfar_hit)),
           "c_not_grt": ("C finds, C+R-GRT misses", lambda g: g.c_hit & ~g.cr_grt_hit,
                         "C+R-GRT finds, C misses", lambda g: g.cr_grt_hit & ~g.c_hit),
           "cfar_not_grt": ("C+R-CFAR finds, C+R-GRT misses", lambda g: g.cr_cfar_hit & ~g.cr_grt_hit,
                            "C+R-GRT finds, C+R-CFAR misses", lambda g: g.cr_grt_hit & ~g.cr_cfar_hit)}


def pick(T: pd.DataFrame, row: str, outcome: str, which: str, taken: set) -> tuple:
    """-> (selected record or None, count line). which: 'median' or 'random' (seed 0, a block other than those taken)."""
    g = T[T.row == row]
    name, f, rname, rf = OUTCOME[outcome]
    q = g[f(g)].sort_values(["range", "trace", "frame", "ti"])
    nr = int(rf(g).sum())
    line = (f"{row}: {name} for {len(q)} of {len(g)} near VRU truths ({q.frame.nunique()} frames, {q.block.nunique()} of {g.block.nunique()} 10 s blocks); "
            f"reverse ({rname}): {nr}.")
    if q.empty:
        return None, line
    if which == "median":
        r = q.iloc[(len(q) - 1) // 2]
    else:
        rest = q[~q.block.isin(taken)]
        if rest.empty:
            return None, line + " No second episode."
        r = rest.iloc[int(np.random.default_rng(0).integers(len(rest)))]
    return r, line


# ----- drawing -----

COLSTYLE = {"c": ("#0072B2", "o"), "cr_grt": ("#C2185B", "s"), "cr_cfar": ("#E69F00", "D")}
YEL, HALF = "#FFD400", 4.0


def box_corners(b: dict) -> np.ndarray:
    c, s = np.cos(b["yaw"]), np.sin(b["yaw"])
    l, w = max(b["l"], 0.4) / 2, max(b["w"], 0.4) / 2
    xy = np.array([[l, w], [l, -w], [-l, -w], [-l, w]]) @ np.array([[c, s], [-s, c]]) + [b["x"], b["y"]]
    zb, zt = b["z"] - b["h"] / 2, b["z"] + b["h"] / 2
    return np.array([[x, y, z] for z in (zb, zt) for x, y in xy])


def draw_box_bev(ax, b):
    from matplotlib.patches import Polygon
    c = box_corners(b)[:4]
    for ec, lw in (("k", 3.4), (YEL, 1.8)):
        ax.add_patch(Polygon(np.c_[-c[:, 1], c[:, 0]], closed=True, fill=False, ec=ec, lw=lw, zorder=5))


def camera(ax, img, b, title):
    import yaml
    from bev.camera_to_bev import rotation
    ext = yaml.safe_load(open(REPO / "configs/calibration/camera_lidar.yaml"))
    fov = yaml.safe_load(open(REPO / "configs/fov.yaml"))
    q = (box_corners(b) - np.array(ext["t"], dtype=np.float64)) @ rotation(ext)
    az0, az1 = float(fov["az_min"]), float(fov["az_max"])
    H, W = img.shape[:2]
    u = (np.degrees(np.arctan2(q[:, 0], q[:, 2])) - az0) / (az1 - az0) * (W - 1)
    v = (30.0 - np.degrees(np.arctan2(-q[:, 1], np.hypot(q[:, 0], q[:, 2])))) / 60.0 * (H - 1)
    ax.imshow(img)
    for i, j in [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]:
        ax.plot([u[i], u[j]], [v[i], v[j]], color="k", lw=2.6)
        ax.plot([u[i], u[j]], [v[i], v[j]], color=YEL, lw=1.2)
    ax.set_xlim(0, W - 1), ax.set_ylim(H - 1, 0), ax.set_xticks([]), ax.set_yticks([])
    ax.set_title(title, fontsize=8.5, loc="left", linespacing=1.15)


def window(ax, r):
    cx, cz = -r.y, r.x
    ax.set_xlim(cx - HALF, cx + HALF), ax.set_ylim(max(cz - HALF, 0) , max(cz - HALF, 0) + 2 * HALF)
    ax.set_aspect("equal"), ax.tick_params(labelsize=6)


def figures(out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from detect import gt_build as GB
    from eval import v5_score as V
    from fusion.dev_split import refuse_final
    from sbev.data_v5 import SourcesV5, row_spec_v5
    T = pd.read_pickle(WORK / "outcomes.pkl")
    TH = json.load(open(WORK / "thresholds.json"))
    thr, nms = TH["thr"], TH["nms"]
    refuse_final(sorted(T.trace.unique()))
    boxes = json.load(open(GB.ROOT / "det-gt-v1-dev" / "boxes.json"))
    import torch
    from sbev.model import RadarToCart
    to_cart = RadarToCart()
    sg, sc = SourcesV5("grt"), SourcesV5("cfar")
    from sbev.det_decode import load_det
    from sbev.forward_v5 import det_path
    from eval import det_score as S
    _dets = {}

    def dets(col, row, t, fr):
        rr = c_row(row) if col == "c" else row
        if (col, rr, t) not in _dets:
            _dets[(col, rr, t)] = load_det(det_path(col, SEED, rr, t))
        return [d for d in S.nms(V.with_box(_dets[(col, rr, t)][fr]), nms[col]) if d[0] == "vru" and d[1] >= thr[col]]

    out.mkdir(parents=True, exist_ok=True)
    summary = {"label": LABEL, "thr": thr, "panels": {}}
    for pid, ptitle, slots in PANELS:
        picks, lines, taken = [], [], set()
        for k, (row, oc) in enumerate(slots):
            which = "median" if (k == 0 or slots[0][0] != row) else "random"
            r, line = pick(T, row, oc, which, taken)
            if line not in lines:
                lines.append(line)
            if r is not None:
                taken.add(r.block)
                picks.append((row, oc, which, r))
        if not picks:
            print(pid, "no frames", lines)
            continue
        fig, axes = plt.subplots(len(picks), 4, figsize=(15.5, 4.1 * len(picks) + 1.2), gridspec_kw={"width_ratios": [1.75, 1, 1, 1]})
        axes = np.atleast_2d(axes)
        summary["panels"][pid] = {"title": ptitle, "counts": lines, "frames": []}
        for i, (row, oc, which, r) in enumerate(picks):
            spec = row_spec_v5(row)
            b = [x for x in boxes if x["trace"] == r.trace and x["row"] == r.frame and abs(x["x"] - r.x) < 1e-3 and abs(x["y"] - r.y) < 1e-3][0]
            cam = sg.image(r.trace, int(r.frame), spec["camera"])
            sc_txt = "   ".join(f"{COLS[c]} {r[f'{c}_score']:.2f} {'HIT' if r[f'{c}_hit'] else 'miss'}" for c in COLS)
            camera(axes[i, 0], cam, b, f"{row}  |  {r.trace} frame {r.frame}  |  VRU at {r.range:.1f} m  ({which} pick)\n"
                                       f"camera input ({'clean' if spec['camera'] == 'clean' else spec['camera']}); VRU score near the box:\n{sc_txt}")
            ax = axes[i, 1]
            draw_box_bev(ax, b)
            for c in COLS:
                col_, mk = COLSTYLE[c]
                d = dets(c, row, r.trace, int(r.frame))
                if d:
                    ax.scatter([-x[3] for x in d], [x[2] for x in d], s=60, marker=mk, facecolors="none", edgecolors=col_, linewidths=1.8, zorder=6)
            ax.plot([0], [0], marker="^", color="k", ms=6)
            window(ax, r)
            ax.set_title("BEV: truth (yellow) and VRU detections\nat each column's threshold", fontsize=8.5)
            ax = axes[i, 2]
            if spec["keep_rad"] == 0:
                ax.text(0.5, 0.5, "radar removed\n(input zeroed)", ha="center", va="center", transform=ax.transAxes, fontsize=10)
                ax.set_xticks([]), ax.set_yticks([])
                axes[i, 3].text(0.5, 0.5, "radar removed\n(input zeroed)", ha="center", va="center", transform=axes[i, 3].transAxes, fontsize=10)
                axes[i, 3].set_xticks([]), axes[i, 3].set_yticks([])
                axes[i, 2].set_title("GRT input", fontsize=8.5), axes[i, 3].set_title("CFAR input", fontsize=8.5)
                continue
            pol = torch.from_numpy(sg.prob(r.trace, int(r.frame), spec["radar"]).astype(np.float32) / 255.0)   # as forward_v5: uint8 / 255
            p = to_cart(pol[None])[0, 0].clamp(0, 1).numpy()                                                    # the model's polar -> BEV resampling
            ax.imshow(p, origin="lower", extent=(-19.2, 19.2, 0, 22.4), cmap="magma", vmin=0, vmax=1, interpolation="nearest")
            draw_box_bev(ax, b)
            window(ax, r)
            Zc, Xc = np.meshgrid((np.arange(224) + .5) * .1, (np.arange(384) + .5) * .1 - 19.2, indexing="ij")
            gmax = float(p[np.hypot(Zc - r.x, Xc + r.y) < 1.0].max())
            ax.set_title(f"GRT input ({spec['radar']} radar), occupancy prob.\nmax within 1 m of the box: {gmax:.2f}", fontsize=8.5)
            ax = axes[i, 3]
            sc.meta(r.trace, int(r.frame), spec["radar"])
            pts = sc._meta.points(spec["radar"], r.trace, int(r.frame))
            from bev.cfar_sweeps import COLS as PC
            I = {c: k for k, c in enumerate(PC)}
            ax.set_facecolor("#F2F2F2")
            if len(pts):
                h = ax.scatter(-pts[:, I["y"]], pts[:, I["x"]], c=pts[:, I["doppler"]], cmap="coolwarm", vmin=-2, vmax=2, s=9, edgecolors="none")
                cb = fig.colorbar(h, ax=ax, fraction=0.046, pad=0.02)
                cb.ax.tick_params(labelsize=6), cb.set_label("Doppler m/s", fontsize=6)
            draw_box_bev(ax, b)
            window(ax, r)
            nwin = int(((np.abs(-pts[:, I["y"]] + r.y) < HALF) & (np.abs(pts[:, I["x"]] - r.x) < HALF)).sum()) if len(pts) else 0
            ax.set_title(f"CFAR input ({spec['radar']} radar), 5 sweeps\n{nwin} points in window", fontsize=8.5)
            summary["panels"][pid]["frames"].append({"row": row, "outcome": OUTCOME[oc][0], "pick": which, "trace": r.trace, "frame": int(r.frame),
                                                     "range_m": round(float(r.range), 2),
                                                     **{f"{c}_score": round(float(r[f'{c}_score']), 3) for c in COLS},
                                                     **{f"{c}_hit": bool(r[f'{c}_hit']) for c in COLS}})
        for i, (row, oc, which, r) in enumerate(picks):          # absent-radar rows skipped the append above
            fr = summary["panels"][pid]["frames"]
            if not any(f["row"] == row and f["frame"] == int(r.frame) for f in fr):
                fr.append({"row": row, "outcome": OUTCOME[oc][0], "pick": which, "trace": r.trace, "frame": int(r.frame), "range_m": round(float(r.range), 2),
                           **{f"{c}_score": round(float(r[f'{c}_score']), 3) for c in COLS}, **{f"{c}_hit": bool(r[f'{c}_hit']) for c in COLS}})
        handles = [Line2D([], [], marker=COLSTYLE[c][1], ls="", mfc="none", mec=COLSTYLE[c][0], mew=1.8, ms=8, label=f"{COLS[c]} (thr {thr[c]:.2f})")
                   for c in COLS] + [Line2D([], [], color=YEL, lw=2, label="truth box")]
        fig.legend(handles=handles, loc="upper right", ncol=4, fontsize=8, frameon=False, bbox_to_anchor=(0.99, 0.995))
        fig.suptitle(f"({pid}) {ptitle}  —  {LABEL}", x=0.01, ha="left", fontsize=11, fontweight="bold", y=0.995)
        rule = ("Rule: among near VRU truths (counted, in region, 0-10 m) with the outcome, the one at the median box range"
                + ("; second frame drawn at random (seed 0) from a different 10 s block." if pid == "c" else ", per row."))
        thr_txt = (f"Thresholds: each column's VRU score at {TARGET} FP/frame on the fifth validation rows. "
                   "Score near box = highest VRU detection within the match radius, after NMS.")
        fig.text(0.01, 0.005, "\n".join([rule] + lines + [thr_txt]), fontsize=8, va="bottom", ha="left")
        fig.tight_layout(rect=(0, 0.035 + 0.022 * (len(lines) + 2), 1, 0.965), h_pad=2.5)
        fig.savefig(out / f"panel_{pid}.png", dpi=150)
        plt.close(fig)
        print("wrote", out / f"panel_{pid}.png", lines, flush=True)
    json.dump(summary, open(out / "samples.json", "w"), indent=1, default=float)


def grtstats(out: Path) -> None:
    """Population check behind the panels' reading: the GRT input (as C+R-GRT sees it) near every near VRU truth, by row and outcome."""
    import torch
    from fusion.dev_split import refuse_final
    from sbev.data_v5 import SourcesV5, row_spec_v5
    from sbev.model import RadarToCart
    T = pd.read_pickle(WORK / "outcomes.pkl")
    refuse_final(sorted(T.trace.unique()))
    sg, to_cart = SourcesV5("grt"), RadarToCart()
    Zc, Xc = np.meshgrid((np.arange(224) + .5) * .1, (np.arange(384) + .5) * .1 - 19.2, indexing="ij")
    T = T[T.row != "radar_absent"].copy()
    g = []
    for r in T.itertuples():
        pol = torch.from_numpy(sg.prob(r.trace, int(r.frame), row_spec_v5(r.row)["radar"]).astype(np.float32) / 255.0)
        p = to_cart(pol[None])[0, 0].clamp(0, 1).numpy()
        g.append(float(p[np.hypot(Zc - r.x, Xc + r.y) < 1.0].max()))
    T["grt_max_1m"] = g
    T.to_pickle(WORK / "outcomes_grt.pkl")
    lines = ["| Row | outcome | n | GRT max within 1 m: median [IQR] | share < 0.2 |", "|---|---|---|---|---|"]
    for row, d in T.groupby("row", sort=False):
        for name, m in (("all near VRU", np.ones(len(d), bool)), ("C finds, C+R-GRT misses", d.c_hit & ~d.cr_grt_hit),
                        ("C+R-GRT finds", d.cr_grt_hit), ("C+R-CFAR finds, C+R-GRT misses", d.cr_cfar_hit & ~d.cr_grt_hit)):
            x = d.grt_max_1m[m]
            if len(x):
                q = np.percentile(x, [25, 50, 75])
                lines.append(f"| {row} | {name} | {len(x)} | {q[1]:.2f} [{q[0]:.2f}, {q[2]:.2f}] | {(x < 0.2).mean():.2f} |")
    (out / "grt_at_box.md").write_text(f"GRT input near near-VRU truths ({LABEL}).\n\n" + "\n".join(lines) + "\n")
    print("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("stage", choices=["outcomes", "figures", "grtstats"])
    ap.add_argument("--out", default="docs/explore/fusion-samples-assets")
    a = ap.parse_args()
    {"outcomes": outcomes, "figures": lambda: figures(REPO / a.out), "grtstats": lambda: grtstats(REPO / a.out)}[a.stage]() if a.stage != "outcomes" else outcomes()


if __name__ == "__main__":
    main()
