"""Stage 2 (explore/standing-vru): does the data support "standing pedestrians need camera semantics"? Population test + camera-degraded counter-test.
CPU only, dev folds only, seed 0, clean-trained networks. Reads the stage-1 tables (build_cols.py) and explore/model-next's truth tables.

Counted truths: near VRU = VRU group, inside the evaluation region, 0-10 m, S0 labels of det-gt-v1-dev, on the 985 (fifth) / 2,563 (central) / 2,624 (ptbreeze)
det-v1 test rows of explore/model-next. Motion label = Amendment A (track speed; "stopped" <= 0.3 m/s; VoxelNeXt-only boxes are "unknown").
Operating point per column: the score that gives 0.1 false positives per frame (VRU class, all ranges) on the CLEAN row of the same test rows (descriptive, as
model-next); degraded rows are scored at that same fixed threshold (sensitivity: each row at its own 0.1 FP/frame). Intervals: paired 10 s block bootstrap, 2,000 draws.

  python analysis/standing_vru/population.py --out docs/explore/standing-vru-assets
"""
import argparse
import json
import warnings
import math
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import svru_lib as L  # noqa: E402
from detect import gt_build as GB  # noqa: E402
from eval import det_score as S  # noqa: E402

warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)
FUSION = ["c", "cr_grt", "cr_grt_5", "cr_cfar_1"]
RADAR = ["r_grt", "r_cfar_5"]
NAMES = {"c": "C", "cr_grt": "C+R-GRT", "cr_grt_5": "C+R-GRT-5", "cr_cfar_1": "C+R-CFAR-1", "r_grt": "R-GRT head", "r_cfar_5": "R-CFAR-5 head", "rtok": "R-tok"}
COL = {"c": "#2E7D32", "cr_grt": "#1565C0", "cr_grt_5": "#5C8DD6", "cr_cfar_1": "#8E6BBF", "r_grt": "#C62828", "r_cfar_5": "#E57373", "rtok": "#6D4C41"}
COND = ["clean", "night_s2", "night_s3", "night_s4", "smoke_s3_rc", "smoke_s4_rc", "camera_absent", "radar_absent"]
COND_NAME = {"clean": "clean", "night_s2": "night S2", "night_s3": "night S3", "night_s4": "night S4", "smoke_s3_rc": "smoke S3\n(radar clean)",
             "smoke_s4_rc": "smoke S4\n(radar clean)", "camera_absent": "camera\nremoved", "radar_absent": "radar\nremoved"}


def md(rows: list, header: list) -> list:
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]


def load_fold(fold: str, cols: list, rows: list) -> pd.DataFrame:
    T = L.truths(fold)
    L.rtok_tag(T)
    for c in cols:
        for r in rows:
            L.attach(T, fold, c, r)
    return T


def hit_at(T: pd.DataFrame, tag: str, thr: float) -> np.ndarray:
    return (T[f"{tag}_hit"] & (T[f"{tag}_score"] >= thr)).to_numpy()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    R, M = {}, []                                   # results json, markdown lines

    # ------------------------------------------------------------------ fifth: every column, clean
    T5 = load_fold("fifth", FUSION + RADAR, COND + ["smoke_s3", "smoke_s4", "night_s1", "smoke_s1", "smoke_s2"])
    B5 = L.Boot(T5)
    nfr5 = int(T5.groupby(["trace", "row"]).ngroups)
    thr, tags = {}, {}
    for c in FUSION + RADAR + ["rtok"]:
        row = "clean"
        thr[c] = L.op_threshold(L.det_table("fifth", c, row), nfr5)
        tags[c] = f"{c}|{row}" if c != "rtok" else "rtok|clean"
    near = T5.near_vru.to_numpy()
    strata = {"walking": near & (T5.motion == "moving").to_numpy(), "standing": near & (T5.motion == "stopped").to_numpy(),
              "motion unknown": near & (T5.motion == "unknown").to_numpy(), "all near VRU": near}
    R["fifth_counts"] = {k: int(v.sum()) for k, v in strata.items()}
    R["thresholds_clean"] = thr
    R["frames"] = {"fifth": nfr5}

    rows_, rec = [], {}
    for c in FUSION + RADAR + ["rtok"]:
        h = hit_at(T5, tags[c], thr[c])
        cells = {k: B5.rate(h, m) for k, m in strata.items()}
        cells["ratio"] = (cells["standing"][0] / cells["walking"][0] if cells["walking"][0] > 0 else float("nan"),)
        rec[c] = {k: list(v) for k, v in cells.items()}
        rows_.append([NAMES[c], f"{thr[c]:.3f}"] + [L.fmt(cells[k]) for k in ("walking", "standing", "motion unknown", "all near VRU")] + [f"{cells['ratio'][0]:.2f}"])
    n = R["fifth_counts"]
    M += ["### A. Fifth, clean: recall of near VRUs (0-10 m) by motion, at 0.1 FP/frame", "",
          *md(rows_, ["column", "score threshold", f"walking (n={n['walking']})", f"standing (n={n['standing']})", f"motion unknown (n={n['motion unknown']})",
                      f"all (n={n['all near VRU']})", "standing / walking"]), ""]
    R["A_fifth_clean_recall"] = rec

    # ---- paired differences (fusion gain)
    pairs = [("cr_grt", "c"), ("cr_grt_5", "c"), ("cr_cfar_1", "c"), ("cr_grt", "r_grt"), ("c", "r_grt"), ("c", "rtok")]
    rows_, rec = [], {}
    for a_, b_ in pairs:
        ha, hb = hit_at(T5, tags[a_], thr[a_]), hit_at(T5, tags[b_], thr[b_])
        d = {k: B5.diff(ha, hb, strata[k]) for k in ("walking", "standing", "all near VRU")}
        rec[f"{a_}-{b_}"] = {k: list(v) for k, v in d.items()}
        rows_.append([f"{NAMES[a_]} - {NAMES[b_]}"] + [L.fmtd(d[k]) for k in ("walking", "standing", "all near VRU")])
    M += ["### B. Fifth, clean: paired recall difference (each column at its own 0.1 FP/frame)", "",
          *md(rows_, ["difference", "walking", "standing", "all near VRU"]), ""]
    R["B_paired_differences"] = rec

    # ---- AP by motion stratum
    rows_, rec = [], {}
    for c in FUSION + RADAR + ["rtok"]:
        D = L.det_table("fifth", c, "clean")
        ap_ = {k: L.stratum_ap(T5, D, tags[c], strata[k]) for k in ("walking", "standing", "all near VRU")}
        rec[c] = ap_
        rows_.append([NAMES[c]] + [f"{ap_[k]:.2f}" for k in ("walking", "standing", "all near VRU")])
    M += ["### C. Fifth, clean: near-VRU AP by motion stratum (point estimates; a detection matched to a person outside the stratum is ignored, false positives are the whole frame set's)", "",
          *md(rows_, ["column", f"walking (n={n['walking']})", f"standing (n={n['standing']})", "all"]), ""]
    R["C_ap_by_motion"] = rec

    # ------------------------------------------------------------------ three folds: radar-only heads, motion x ego grid (model-next's 3x3, for the extra columns)
    Tall, thr3 = [], {}
    for f in L.FOLDS:
        t = load_fold(f, RADAR, ["clean"])
        t["fold"] = f
        Tall.append(t)
    T3 = pd.concat(Tall, ignore_index=True)
    nfr3 = sum(int(t.groupby(["trace", "row"]).ngroups) for t in Tall)
    B3 = L.Boot(T3)
    for c in RADAR + ["rtok"]:
        D = pd.concat([L.det_table(f, c, "clean").assign(fold=f) for f in L.FOLDS], ignore_index=True)
        thr3[c] = L.op_threshold(D, nfr3)
    near3 = T3.near_vru.to_numpy()
    R["radar_3fold_thresholds"] = thr3
    rows_, rec = [], {}
    for c, tag in (("rtok", "rtok|clean"), ("r_grt", "r_grt|clean"), ("r_cfar_5", "r_cfar_5|clean")):
        h = hit_at(T3, tag, thr3[c])
        for mo, lab in (("moving", "walking"), ("stopped", "standing"), ("unknown", "motion unknown")):
            cells = []
            for eb, _, _ in L.EGO_BINS:
                m = near3 & (T3.motion == mo).to_numpy() & (T3.egobin == eb).to_numpy()
                v = B3.rate(h, m)
                rec[f"{c}|{lab}|{eb}"] = list(v)
                cells.append(f"{v[0]:.2f} (n={v[3]})" if v[3] else "n/a")
            m = near3 & (T3.motion == mo).to_numpy()
            v = B3.rate(h, m)
            rec[f"{c}|{lab}|all"] = list(v)
            rows_.append([NAMES[c], lab] + cells + [L.fmt(v) + f" (n={v[3]})"])
    M += ["### D. Three dev folds pooled, clean: radar-only heads, near-VRU recall by motion x ego speed (0.1 FP/frame pooled)", "",
          *md(rows_, ["head", "pedestrian", "ego < 0.3 m/s", "ego 0.3-1.2", "ego >= 1.2", "all ego speeds [95 % CI]"]), ""]
    R["D_radar_3fold"] = rec

    # ------------------------------------------------------------------ counter-test
    rows_, rec = [], {}
    for c in FUSION:
        for cond in COND:
            tag = f"{c}|{cond}"
            if f"{tag}_hit" not in T5:
                continue
            D = L.det_table("fifth", c, cond)
            own = L.op_threshold(D, nfr5)
            fp_rate = float(((D.group == "vru") & D.out.isin(["fp", "dup"]) & (D.score >= thr[c])).sum() / nfr5)
            h, h_own = hit_at(T5, tag, thr[c]), hit_at(T5, tag, own)
            cell = {k: B5.rate(h, strata[k]) for k in ("walking", "standing", "all near VRU")}
            cell_own = {k: B5.rate(h_own, strata[k]) for k in ("walking", "standing")}
            rec[f"{c}|{cond}"] = {"fixed_threshold": {k: list(v) for k, v in cell.items()}, "own_threshold": {k: list(v) for k, v in cell_own.items()},
                                  "own_thr": own, "fp_per_frame_at_clean_thr": fp_rate}
            rows_.append([NAMES[c], cond.replace("\n", " "), f"{fp_rate:.2f}"] + [L.fmt(cell[k]) for k in ("walking", "standing", "all near VRU")] +
                         [f"{cell_own['walking'][0]:.2f} / {cell_own['standing'][0]:.2f}"])
    M += ["### E. Camera-degraded counter-test (fifth, seed 0, clean-trained, the clean-row threshold kept fixed)", "",
          *md(rows_, ["column", "row", "VRU FP / frame at that threshold", f"walking (n={n['walking']})", f"standing (n={n['standing']})", "all near VRU",
                      "walking / standing at the row's own 0.1 FP/frame"]), ""]
    R["E_counter_test"] = rec

    # radar-only heads on smoke (radar degraded) as the reference for the radar side of smoke rows
    rows_ = []
    for c in RADAR:
        for cond in ("clean", "smoke_s3", "smoke_s4"):
            tag = f"{c}|{cond}"
            h = hit_at(T5, tag, thr[c])
            cell = {k: B5.rate(h, strata[k]) for k in ("walking", "standing")}
            rows_.append([NAMES[c], cond] + [L.fmt(cell[k]) for k in ("walking", "standing")])
    M += ["### E2. Radar-only heads on the smoke rows (radar degraded), fifth", "", *md(rows_, ["head", "row", "walking", "standing"]), ""]

    # ------------------------------------------------------------------ decoys: score at person-shaped static objects
    recs = [b for b in json.load(open(GB.ROOT / "det-gt-v1-dev" / "boxes.json")) if b["trace"] == "outdoor/fifth"]
    keys = set(zip(T5.trace, T5.row))
    dec = [(b["trace"], b["row"], b["x"], b["y"]) for b in recs if (b["trace"], b["row"]) in keys and b["group"] == "vru" and b["final"] == "other"
           and math.hypot(b["x"], b["y"]) < L.NEAR]
    R["n_decoys_fifth"] = len(dec)
    rad = S.radii()["vru"]
    rows_, rec = [], {}

    def score_at(D: pd.DataFrame) -> np.ndarray:
        d = D[D.group == "vru"]
        g = {k: v for k, v in d.groupby(["trace", "row"])}
        out_ = []
        for tr, rw, x, y in dec:
            v = g.get((tr, rw))
            out_.append(0.0 if v is None else float(v[np.hypot(v.x - x, v.y - y) < rad].score.max()) if (np.hypot(v.x - x, v.y - y) < rad).any() else 0.0)
        return np.array(out_)

    def auc(p, q) -> float:
        p, q = np.asarray(p, float), np.asarray(q, float)
        return float(((p[:, None] > q[None]) + 0.5 * (p[:, None] == q[None])).mean()) if len(p) and len(q) else float("nan")

    for c in FUSION + RADAR + ["rtok"]:
        D = L.det_table("fifth", c, "clean")
        sd = score_at(D)
        tag = tags[c]
        cs = T5[f"{tag}_cand"].to_numpy()
        rec[c] = {"decoy_with_score_ge_thr": float((sd >= thr[c]).mean()), "auc_walking_vs_decoy": auc(cs[strata["walking"]], sd), "auc_standing_vs_decoy": auc(cs[strata["standing"]], sd),
                  "median_score_standing": float(np.median(cs[strata["standing"]])), "median_score_decoy": float(np.median(sd))}
        rows_.append([NAMES[c], f"{100 * rec[c]['decoy_with_score_ge_thr']:.0f} %", f"{rec[c]['auc_walking_vs_decoy']:.2f}", f"{rec[c]['auc_standing_vs_decoy']:.2f}",
                      f"{rec[c]['median_score_standing']:.2f}", f"{rec[c]['median_score_decoy']:.3f}"])
    M += [f"### F. Person-shaped static objects (poles, signs, bins: LiDAR candidates in the VRU group that the label audit called 'other', 0-10 m; n={len(dec)} on fifth)", "",
          "Score = largest VRU-class detection score within the match radius after NMS (0 if none). AUC = P(person's score > object's score).", "",
          *md(rows_, ["column", "objects scoring >= the column's threshold", "AUC walking vs object", "AUC standing vs object", "median score, standing", "median score, objects"]), ""]
    R["F_decoys"] = rec

    # ---- difference of drops: does standing lose more than walking when the camera degrades? (paired over truths, same blocks)
    rows_, rec = [], {}
    for c in FUSION:
        h0 = hit_at(T5, f"{c}|clean", thr[c])
        for cond in ("night_s2", "night_s3", "night_s4", "smoke_s3_rc", "smoke_s4_rc"):
            tag = f"{c}|{cond}"
            if f"{tag}_hit" not in T5:
                continue
            D = L.det_table("fifth", c, cond)
            own = L.op_threshold(D, nfr5)
            res = {}
            for lab, hc in (("fixed", hit_at(T5, tag, thr[c])), ("own", hit_at(T5, tag, own))):
                dw = B5.diff(h0, hc, strata["walking"])           # drop = clean - degraded
                ds = B5.diff(h0, hc, strata["standing"])
                res[lab] = {"drop_walking": list(dw), "drop_standing": list(ds)}
            # difference of the two drops: bootstrap by hand with the same weights
            for lab, hc in (("fixed", hit_at(T5, tag, thr[c])), ("own", hit_at(T5, tag, own))):
                def drop(mask):
                    num0, num1, den = B5._sums(h0 & mask), B5._sums(hc & mask), B5._sums(mask)
                    return (B5.W @ num0 - B5.W @ num1) / np.maximum(B5.W @ den, 1e-9)
                dd = drop(strata["standing"]) - drop(strata["walking"])
                pt = res[lab]["drop_standing"][0] - res[lab]["drop_walking"][0]
                res[lab]["standing_minus_walking_drop"] = [pt, *map(float, np.nanpercentile(dd, [2.5, 97.5]))]
            rec[f"{c}|{cond}"] = res
            rows_.append([NAMES[c], cond] + [f"{res[l]['drop_walking'][0]:+.2f} / {res[l]['drop_standing'][0]:+.2f} / "
                                              f"{res[l]['standing_minus_walking_drop'][0]:+.2f} [{res[l]['standing_minus_walking_drop'][1]:+.2f}, {res[l]['standing_minus_walking_drop'][2]:+.2f}]"
                                              for l in ("fixed", "own")])
    M += ["### E3. Recall lost when the camera degrades: walking drop / standing drop / (standing drop - walking drop) [95 % CI]", "",
          "A positive last number means standing people are lost more than walking ones, as 'the camera carries the standing ones' predicts.", "",
          *md(rows_, ["column", "row", "clean-row threshold kept", "row's own 0.1 FP/frame threshold"]), ""]
    R["E3_drop_difference"] = rec

    # ---- how many independent standing people? episodes = consecutive test rows (gap <= 12 rows) of stopped near VRUs
    ep = {}
    for nm, T_ in (("fifth", T5), ("three folds", T3)):
        g = T_[T_.near_vru & (T_.motion == "stopped")].sort_values(["trace", "row"])
        n_ep, last = 0, None
        for r in g.itertuples():
            if last is None or r.trace != last[0] or r.row - last[1] > 12:
                n_ep += 1
            last = (r.trace, r.row)
        gw = T_[T_.near_vru & (T_.motion == "moving")].sort_values(["trace", "row"])
        m_ep, last = 0, None
        for r in gw.itertuples():
            if last is None or r.trace != last[0] or r.row - last[1] > 12:
                m_ep += 1
            last = (r.trace, r.row)
        ep[nm] = {"standing_truths": len(g), "standing_episodes": n_ep, "walking_truths": len(gw), "walking_episodes": m_ep}
    R["episodes"] = ep
    M += ["### I. Effective sample size: consecutive test rows (gap <= 12 rows = 2.4 s) of near VRUs with one motion label, counted as one episode (about one person or group)", "",
          *md([[k, v["standing_truths"], v["standing_episodes"], v["walking_truths"], v["walking_episodes"]] for k, v in ep.items()],
              ["set", "standing truths", "standing episodes", "walking truths", "walking episodes"]), ""]

    json.dump(R, open(out / "results.json", "w"), indent=1, default=float)
    (out / "tables.md").write_text("\n".join(M))
    print("\n".join(M))

    # ------------------------------------------------------------------ figures
    cols = FUSION + RADAR + ["rtok"]
    fig, ax = plt.subplots(figsize=(11, 4.4))
    w = 0.38
    for j, mo in enumerate(("walking", "standing")):
        for i, c in enumerate(cols):
            v = rec_a = R["A_fifth_clean_recall"][c][mo]
            ax.bar(i + (j - 0.5) * w, v[0], w, color=COL[c], alpha=1.0 if mo == "walking" else 0.45, edgecolor=COL[c], hatch="" if mo == "walking" else "//")
            ax.errorbar(i + (j - 0.5) * w, v[0], yerr=[[v[0] - v[1]], [v[2] - v[0]]], color="k", lw=1, capsize=2)
            ax.text(i + (j - 0.5) * w, min(v[2], 1.0) + 0.02, f"{v[0]:.2f}", ha="center", fontsize=8)
    ax.set_xticks(range(len(cols)), [NAMES[c] for c in cols], fontsize=9)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("recall of near VRUs (0-10 m)\nat 0.1 FP / frame")
    ax.set_title(f"Fifth, clean: walking (solid, n={n['walking']}) vs standing (hatched, n={n['standing']}) pedestrians. Exploratory, dev fold, seed 0", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "figures/recall_walking_vs_standing.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    for ax, mo in zip(axes, ("walking", "standing")):
        for c in FUSION:
            xs, ys, lo, hi = [], [], [], []
            for i, cond in enumerate(COND):
                k = f"{c}|{cond}"
                if k not in R["E_counter_test"]:
                    continue
                v = R["E_counter_test"][k]["fixed_threshold"][mo]
                xs.append(i), ys.append(v[0]), lo.append(v[0] - v[1]), hi.append(v[2] - v[0])
            ax.errorbar(np.array(xs) + 0.07 * FUSION.index(c), ys, yerr=[lo, hi], marker="o", color=COL[c], label=NAMES[c], capsize=2, lw=1.4)
        ax.set_xticks(range(len(COND)), [COND_NAME[c] for c in COND], fontsize=8)
        ax.set_title(f"{mo} pedestrians (n={n[mo]})", fontsize=10)
        ax.set_ylim(0, 1.05)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("recall at the clean-row threshold")
    axes[0].legend(fontsize=8, loc="lower left")
    fig.suptitle("Camera degraded or removed: fusion recall of near pedestrians. Fifth, seed 0, exploratory", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "figures/counter_test.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
