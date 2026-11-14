"""Stage 2: aggregate the per-fold tables of build_tables.py into the failure-mode tables and figures of docs/explore/model-next.md.

Descriptive only: no outcome word, no claim. Rates carry a 95 % 10 s block-bootstrap interval (resampling the blocks of one fold, as the det-v1 scorer does).
The operating point is a score threshold per head and class that gives 0.1 false positives per frame over ALL ranges on the test rows themselves (descriptive;
Table 5's own threshold is chosen on validation rows). Output: results.json, tables.md, figures/*.png under --out.

  IQ1M_DATA=<root>/data_s4 nice -n 19 python analysis/model_next/report.py --out docs/explore/model-next-assets
"""
import argparse
import json
import math
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from eval import det_score as S  # noqa: E402
from iq1m_paths import DATA  # noqa: E402

TAB = DATA / "explore/model-next/tables"
FOLDS = ["fifth", "central", "ptbreeze"]
KINDS = ["rtok", "rmap", "rlogits"]
NAME = {"rtok": "R-tok", "rmap": "R-map", "rlogits": "R-logits"}
RBINS = [(0, 2.5), (2.5, 5), (5, 7.5), (7.5, 10), (10, 15), (15, 22.4)]
RNG = np.random.default_rng(0)


# ------------------------------------------------------------------ loading

def load(tag: str, seed: int = 0, folds=FOLDS) -> tuple:
    T = pd.concat([pd.read_pickle(TAB / f"{tag}_{f}_s{seed}_truths.pkl") for f in folds if (TAB / f"{tag}_{f}_s{seed}_truths.pkl").exists()], ignore_index=True)
    D = pd.concat([pd.read_pickle(TAB / f"{tag}_{f}_s{seed}_dets.pkl") for f in folds if (TAB / f"{tag}_{f}_s{seed}_dets.pkl").exists()], ignore_index=True)
    t0 = {}
    blk = []
    for tr, row in zip(T.trace, T.row):
        if tr not in t0:
            ts = np.load(DATA / "cache/radar_bev/clean" / tr / "ts.npy")
            t0[tr] = ts
        blk.append((tr, int(math.floor((t0[tr][row] - t0[tr][0]) / 10.0))))
    T["block"] = [hash(b) for b in blk]
    blk = []
    for tr, row in zip(D.trace, D.row):
        if tr not in t0:
            t0[tr] = np.load(DATA / "cache/radar_bev/clean" / tr / "ts.npy")
        blk.append((tr, int(math.floor((t0[tr][row] - t0[tr][0]) / 10.0))))
    D["block"] = [hash(b) for b in blk]
    return T, D


def op_thresholds(D: pd.DataFrame, nframes: dict, target: float = 0.1) -> dict:
    """{(kind, group): score} = the lowest score whose (fp + dup) count over all ranges is <= target per frame (frames of the folds present)."""
    out = {}
    for k in D.kind.unique():
        for g in S.GROUPS:
            d = D[(D.kind == k) & (D.group == g) & (D.out.isin(["fp", "dup"]))].score.sort_values(ascending=False).to_numpy()
            n = sum(nframes.values())
            allow = int(target * n)
            out[(k, g)] = float(d[allow]) + 1e-9 if len(d) > allow else 0.0           # strictly above the (allow+1)-th false positive's score
    return out


# ------------------------------------------------------------------ statistics

def rate_ci(df: pd.DataFrame, col: str, B: int = 400) -> tuple:
    """(rate, lo, hi, n) of a boolean column with a block bootstrap; df has 'block'."""
    n = len(df)
    if n == 0:
        return (float("nan"),) * 3 + (0,)
    g = df.groupby("block")[col].agg(["sum", "count"])
    w = RNG.multinomial(len(g), np.full(len(g), 1 / len(g)), size=B)
    num, den = w @ g["sum"].to_numpy(float), w @ g["count"].to_numpy(float)
    r = num / np.maximum(den, 1)
    return float(df[col].mean()), float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5)), n


def fmt(t: tuple) -> str:
    return "n/a" if t[3] == 0 else f"{t[0]:.2f} [{t[1]:.2f}, {t[2]:.2f}] (n={t[3]})"


def short(t: tuple) -> str:
    return "n/a" if t[3] == 0 else f"{t[0]:.2f} (n={t[3]})"


def md(rows: list, header: list) -> list:
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]


def rbin(r: float) -> str:
    for lo, hi in RBINS:
        if lo <= r < hi:
            return f"{lo:g}-{hi:g}"
    return "out"


RB_LABELS = [f"{lo:g}-{hi:g}" for lo, hi in RBINS]


def sub(t: pd.DataFrame, k: str) -> pd.DataFrame:
    """Rows of t on which head k has results (a head may be built for some folds only)."""
    return t[t[f"{k}_hit"].notna()] if f"{k}_hit" in t else t.iloc[0:0]


def status_cols(T: pd.DataFrame, thr: dict) -> pd.DataFrame:
    """Add {kind}_tp (matched with score >= operating threshold), {kind}_status in tp | consumed | low | absent."""
    for k in KINDS:
        if f"{k}_hit" not in T:
            continue
        t = T.group.map(lambda g: thr.get((k, g), 1.0))
        tp = (T[f"{k}_hit"].fillna(False).astype(bool)) & (T[f"{k}_score"] >= t)
        T[f"{k}_tp"] = tp
        st = np.where(tp, "tp", np.where(T[f"{k}_cand"] >= t, "consumed", np.where(T[f"{k}_cand"] > 0, "low", "absent")))
        T[f"{k}_status"] = st
    return T


def ap_entries(T: pd.DataFrame, D: pd.DataFrame, kind: str, group: str, lo: float, hi: float) -> float:
    """AP of one head, class and range bin [lo, hi): TP at the matched truth's range, FP / duplicate at the detection's range (det_score's convention)."""
    d = D[(D.kind == kind) & (D.group == group)]
    t = T[(T.group == group) & T.in_region & (T.range >= lo) & (T.range < hi) & T.fold.isin(d.fold.unique())]
    key = d.merge(T[["fold", "trace", "row", "ti", "range"]].rename(columns={"ti": "truth", "range": "trange"}), on=["fold", "trace", "row", "truth"], how="left")
    tp = key[(key.out == "tp") & (key.trange >= lo) & (key.trange < hi)]
    fp = key[key.out.isin(["fp", "dup"]) & (key.range >= lo) & (key.range < hi)]
    sc = np.r_[tp.score.to_numpy(), fp.score.to_numpy()]
    is_tp = np.r_[np.ones(len(tp), bool), np.zeros(len(fp), bool)]
    o = np.argsort(-sc, kind="stable")
    return S.ap(sc[o], is_tp[o], float(len(t)))


# ------------------------------------------------------------------ analyses

def by_range(T, D, thr, folds_present):
    rows, res = [], {}
    for g in S.GROUPS:
        for lo, hi in RBINS:
            t = T[(T.group == g) & T.in_region & (T.range >= lo) & (T.range < hi)]
            row = [g, f"{lo:g}-{hi:g}", len(t)]
            for k in ("rtok", "rmap"):
                tk = sub(t, k)
                rc = rate_ci(tk, f"{k}_tp")
                found = float((tk[f"{k}_cand"] > 0).mean()) if len(tk) else float("nan")
                apv = ap_entries(T, D, k, g, lo, hi)
                res[f"{g}|{lo:g}-{hi:g}|{k}"] = dict(n=len(tk), recall=rc[0], lo=rc[1], hi=rc[2], found=found, ap=apv)
                row += [f"{apv:.2f}", f"{rc[0]:.2f} [{rc[1]:.2f}, {rc[2]:.2f}]", f"{found:.2f}"]
            rows.append(row)
    hdr = ["class", "range m", "n GT", "R-tok AP", "R-tok recall@op [CI]", "R-tok found", "R-map AP", "R-map recall@op [CI]", "R-map found"]
    return rows, hdr, res


def by_map_response(T):
    rows, res = [], {}
    bins = [(0, 0.05), (0.05, 0.3), (0.3, 0.7), (0.7, 1.01)]
    for g in S.GROUPS:
        for lo, hi in bins:
            t = T[(T.group == g) & T.in_region & (T.range < 10) & (T.map_max >= lo) & (T.map_max < hi)]
            row = [g, f"{lo:g}-{min(hi, 1):g}", len(t)]
            for k in KINDS:
                rc = rate_ci(sub(t, k), f"{k}_tp")
                res[f"{g}|{lo:g}|{k}"] = dict(n=len(sub(t, k)), recall=rc[0], lo=rc[1], hi=rc[2])
                row.append(f"{rc[0]:.2f} [{rc[1]:.2f}, {rc[2]:.2f}]")
            rows.append(row)
    return rows, ["class", "GRT map max in box", "n GT (0-10 m)"] + [NAME[k] + " recall@op" for k in KINDS], res


def strata(T, col, edges=None, labels=None, g="vru", near=True, kinds=("rtok", "rmap")):
    t = T[(T.group == g) & T.in_region & ((T.range < 10) if near else (T.range >= 10))]
    key = t[col] if edges is None else pd.cut(t[col], edges, labels=labels, right=False)
    rows = []
    for v, part in t.groupby(key, observed=True):
        rows.append([v, len(part)] + [fmt(rate_ci(sub(part, k), f"{k}_tp")) for k in kinds])
    return rows


def fp_composition(D, T):
    """False positives (fp + dup) of one head by range bin and origin: duplicate of a TP | label-ambiguous teacher candidate | removed class | wrong class | no candidate."""
    rows, res = [], {}
    for k in [k for k in ("rtok", "rmap") if (D.kind == k).any()]:
        d = D[(D.kind == k) & D.out.isin(["fp", "dup"]) & (D.score >= D.group.map(lambda g: THR[(k, g)]))].copy()
        def origin(r):
            if r.out == "dup":
                return "duplicate of a TP"
            if r.cand_final is None or (isinstance(r.cand_final, float) and np.isnan(r.cand_final)):
                if r.cand_source is None:
                    return "no teacher candidate within 2.5 m"
                return f"candidate, unresolved ({r.cand_source})"
            if r.cand_final in ("pedestrian", "vehicle"):
                same = (r.cand_final == "pedestrian") == (r.group == "vru")
                return "labelled object, same class (offset)" if same else "labelled object, other class"
            return f"candidate labelled {r.cand_final}"
        d["origin"] = [origin(r) for r in d.itertuples()]
        d["rb"] = d["range"].map(rbin)
        for g in S.GROUPS:
            sub = d[d.group == g]
            nfr = T.groupby(["trace", "row"]).ngroups
            tab = sub.groupby("origin").size().sort_values(ascending=False)
            res[f"{k}|{g}"] = {"total": int(len(sub)), "per_frame": len(sub) / nfr, "origins": {o: int(c) for o, c in tab.items()},
                               "by_range": {rb: int(c) for rb, c in sub.groupby("rb").size().items()},
                               "map_disc_median": float(sub.map_disc.median()) if len(sub) else float("nan")}
            for o, c in tab.items():
                sel = sub[sub.origin == o]
                rows.append([NAME[k], g, o, int(c), f"{c / len(sub):.2f}", f"{sel.map_disc.median():.2f}", f"{(sel.score).median():.2f}"])
    return rows, ["head", "class", "origin of the false positive (at the operating point)", "count", "share", "median GRT map near it", "median score"], res


def localisation(T):
    t = T[(T.group == "vru") & T.rtok_hit & (T.range < 10)].copy()
    ph = ((t.range / 0.0874) % 16) / 16
    pa = (((t.az + 90) / 180 * 1024) % 16) / 16
    t["ph"], t["pa"] = ph, pa
    bins = np.linspace(0, 1, 9)
    t["phb"] = pd.cut(t.ph, bins, include_lowest=True)
    t["pab"] = pd.cut(t.pa, bins, include_lowest=True)
    res = dict(
        dr_abs_median=float(t.rtok_dr.abs().median()), dlat_abs_median=float(t.rtok_dlat.abs().median()),
        dr_abs_p90=float(t.rtok_dr.abs().quantile(.9)), dlat_abs_p90=float(t.rtok_dlat.abs().quantile(.9)), n=len(t),
        by_range_phase=t.groupby("phb", observed=True).agg(n=("rtok_dr", "size"), dr=("rtok_dr", lambda x: x.abs().median()), dlat=("rtok_dlat", lambda x: x.abs().median())).reset_index().astype({"phb": str}).to_dict("records"),
        by_az_phase=t.groupby("pab", observed=True).agg(n=("rtok_dr", "size"), dlat=("rtok_dlat", lambda x: x.abs().median())).reset_index().astype({"pab": str}).to_dict("records"))
    # recall vs phase for every counted near VRU (hit or not)
    a = T[(T.group == "vru") & T.in_region & (T.range < 10)].copy()
    a["phb"] = pd.cut(((a.range / 0.0874) % 16) / 16, bins, include_lowest=True)
    a["pab"] = pd.cut((((a.az + 90) / 180 * 1024) % 16) / 16, bins, include_lowest=True)
    res["recall_by_range_phase"] = {str(k): dict(zip(("r", "lo", "hi", "n"), rate_ci(s, "rtok_tp"))) for k, s in a.groupby("phb", observed=True)}
    res["recall_by_az_phase"] = {str(k): dict(zip(("r", "lo", "hi", "n"), rate_ci(s, "rtok_tp"))) for k, s in a.groupby("pab", observed=True)}
    # phase-error spread: first vs middle bins (seam test)
    edge = t[(t.ph < 0.125) | (t.ph >= 0.875)].rtok_dr.abs()
    mid = t[(t.ph >= 0.375) & (t.ph < 0.625)].rtok_dr.abs()
    res["dr_edge_median"], res["dr_mid_median"], res["n_edge"], res["n_mid"] = float(edge.median()), float(mid.median()), len(edge), len(mid)
    return res


def temporal(T):
    """Link truths of the same class on adjacent rows (world frame, Amendment A's gates) and ask whether a miss is isolated or persistent."""
    gate = {"vru": 0.8, "vehicle": 3.0}
    out = {}
    T = T[T.in_region & T.world_ok].reset_index(drop=True)
    idx = {}
    for i, r in enumerate(T.itertuples()):
        idx.setdefault((r.trace, r.group), {}).setdefault(r.row, []).append(i)
    wx, wy = T.wx.to_numpy(), T.wy.to_numpy()
    for k in ("rtok", "rmap"):
        if f"{k}_hit" not in T or T[f"{k}_hit"].notna().sum() < len(T):
            continue                                  # head not built on every fold
        tp = T[f"{k}_tp"].to_numpy()
        nb = [[] for _ in range(len(T))]
        for i, r in enumerate(T.itertuples()):
            for dr in (-4, 4):                # rows are radar frames; test rows are 4 apart = 0.2 s
                for j in idx.get((r.trace, r.group), {}).get(r.row + dr, []):
                    if math.hypot(wx[i] - wx[j], wy[i] - wy[j]) < gate[r.group]:
                        nb[i].append(j)
        for g in S.GROUPS:
            for near in (True, False):
                sel = (T.group == g).to_numpy() & ((T.range < 10).to_numpy() == near)
                ids = np.where(sel)[0]
                linked = [i for i in ids if nb[i]]
                miss = [i for i in linked if not tp[i]]
                hit = [i for i in linked if tp[i]]
                p_hit_given_nbhit = np.mean([tp[i] for i in linked if any(tp[j] for j in nb[i])]) if linked else float("nan")
                p_hit_given_nbmiss = np.mean([tp[i] for i in linked if all(not tp[j] for j in nb[i])]) if linked else float("nan")
                # temporal OR bound: detected if hit itself or any linked neighbour (one step) or any within two steps is hit
                cov1 = np.mean([tp[i] or any(tp[j] for j in nb[i]) for i in ids]) if len(ids) else float("nan")
                cov2 = np.mean([tp[i] or any(tp[j] or any(tp[m] for m in nb[j]) for j in nb[i]) for i in ids]) if len(ids) else float("nan")
                frac_iso = np.mean([any(tp[j] for j in nb[i]) for i in miss]) if miss else float("nan")
                out[f"{k}|{g}|{'near' if near else 'far'}"] = dict(
                    n=int(len(ids)), n_linked=len(linked), recall=float(tp[ids].mean()) if len(ids) else float("nan"), p_hit_given_nbhit=float(p_hit_given_nbhit),
                    p_hit_given_nbmiss=float(p_hit_given_nbmiss), recall_or_1=float(cov1), recall_or_2=float(cov2), miss_with_hit_neighbour=float(frac_iso), n_miss_linked=len(miss))
    return out


def v5_interim(path: Path) -> dict:
    return json.load(open(path)) if path.exists() else {}


THR: dict = {}


def main() -> None:
    global THR
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    T, D = load("clean", a.seed)
    folds = sorted(T.fold.unique())
    nframes = {f: int(D[D.fold == f].groupby(["trace", "row"]).ngroups) for f in folds}
    THR = op_thresholds(D, {f: sum(1 for _ in range(1)) * nframes[f] for f in folds})
    T = status_cols(T, THR)
    res = {"folds": folds, "frames": nframes, "operating_thresholds": {f"{k}|{g}": v for (k, g), v in THR.items()}}
    L = []

    rows, hdr, r1 = by_range(T, D, THR, folds)
    res["by_range"] = r1
    L += ["### A. Range", ""] + md(rows, hdr) + [""]
    rows, hdr, r2 = by_map_response(T)
    res["by_map_response"] = r2
    L += ["### B. GRT map response in the box (head-independent), 0-10 m", ""] + md(rows, hdr) + [""]

    # status of misses by map response (R-tok)
    rows = []
    for g in S.GROUPS:
        t = T[(T.group == g) & T.in_region & (T.range < 10)]
        miss = t[~t.rtok_tp]
        for lo, hi, nm in ((0, 0.05, "map empty (<0.05)"), (0.05, 0.5, "map weak (0.05-0.5)"), (0.5, 1.01, "map strong (>=0.5)")):
            sub = miss[(miss.map_max >= lo) & (miss.map_max < hi)]
            st = sub.rtok_status.value_counts()
            rows.append([g, nm, len(sub), f"{len(sub) / max(len(miss), 1):.2f}"] + [int(st.get(s, 0)) for s in ("absent", "low", "consumed")])
    res["misses_by_map"] = rows
    L += ["### C. Where R-tok's near misses sit (0-10 m)", ""] + md(rows, ["class", "GRT map in box", "misses", "share of misses", "absent (no detection within radius)", "low (detected, below operating score)", "consumed"]) + [""]

    # VRU near strata
    T["ext_bin"] = pd.cut(T.e, [0, 0.5, 1.0, 1.4, 1.8, 9], labels=["<0.5", "0.5-1.0", "1.0-1.4", "1.4-1.8", ">=1.8"], right=False)
    T["cfar5_bin"] = pd.cut(T.cfar5, [0, 1, 3, 8, 10 ** 6], labels=["0", "1-2", "3-7", ">=8"], right=False)
    T["ego_bin"] = pd.cut(T.ego_v, [0, 0.3, 1.2, 2.5, 99], labels=["<0.3 m/s", "0.3-1.2", "1.2-2.5", ">=2.5"], right=False)
    T["conf_s"] = T.conf.fillna("none").astype(str)
    T["cls_s"] = T.src_cls.astype(str) + np.where(T.rider.fillna(False).astype(bool), "+rider", "")
    T["area"] = T.l * T.w
    T["fold_s"] = T.fold
    strat_tabs = {}
    for g in S.GROUPS:
        for near in (True, False):
            for col, nm in (("fold_s", "fold"), ("source", "teacher source"), ("conf_s", "Claude confidence"), ("cls_s", "teacher class"), ("ext_bin", "visible extent e (m)"),
                            ("motion", "motion label (Amendment A)"), ("cfar5_bin", "CFAR points in the box, 5 sweeps"), ("ego_bin", "ego speed")):
                rows = strata(T, col, g=g, near=near)
                strat_tabs[f"{g}|{'near' if near else 'far'}|{nm}"] = rows
    res["strata"] = {k: [[str(c) for c in r] for r in v] for k, v in strat_tabs.items()}
    for key in ("vru|near", "vehicle|near", "vru|far", "vehicle|far"):
        L += [f"### D. Strata, {key.replace('|', ', ')}", ""]
        for nm in ("fold", "teacher source", "Claude confidence", "teacher class", "visible extent e (m)", "motion label (Amendment A)", "CFAR points in the box, 5 sweeps", "ego speed"):
            rows = strat_tabs[f"{key}|{nm}"]
            if rows:
                L += [f"**{nm}**", ""] + md(rows, ["value", "n GT", "R-tok recall@op [CI]", "R-map recall@op [CI]"]) + [""]

    global_thr = THR
    rows, hdr, r3 = fp_composition(D, T)
    res["fp_composition"] = r3
    L += ["### E. False positives at the operating point (all ranges)", ""] + md(rows, hdr) + [""]

    res["localisation"] = localisation(T)
    res["temporal"] = temporal(T)
    json.dump(res, open(out / "results.json", "w"), indent=1, default=str)
    (out / "tables.md").write_text("\n".join(L))

    # ---------------- figures
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
    for i, g in enumerate(S.GROUPS):
        for k, c in (("rtok", "C0"), ("rmap", "C1")):
            ys = [r1[f"{g}|{b}|{k}"]["recall"] for b in RB_LABELS]
            lo = [r1[f"{g}|{b}|{k}"]["lo"] for b in RB_LABELS]
            hi = [r1[f"{g}|{b}|{k}"]["hi"] for b in RB_LABELS]
            x = np.arange(len(RB_LABELS)) + (0.1 if k == "rmap" else -0.1)
            ax[i].errorbar(x, ys, yerr=[np.array(ys) - np.array(lo), np.array(hi) - np.array(ys)], fmt="o-", color=c, label=NAME[k], capsize=2)
        ax[i].plot(np.arange(len(RB_LABELS)), [r1[f"{g}|{b}|rtok"]["found"] for b in RB_LABELS], "k:", label="R-tok: any detection within radius")
        ax[i].set_xticks(range(len(RB_LABELS)), RB_LABELS)
        ax[i].set(title=f"{g}: recall@op by range", xlabel="GT range (m)", ylim=(0, 1.02))
    ax[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "figures/recall_by_range.png", dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
    bins = [(0, 0.05), (0.05, 0.3), (0.3, 0.7), (0.7, 1.01)]
    for i, g in enumerate(S.GROUPS):
        for j, k in enumerate(KINDS):
            ys = [r2[f"{g}|{lo:g}|{k}"]["recall"] for lo, _ in bins]
            ax[i].bar(np.arange(4) + (j - 1) * 0.27, ys, 0.27, label=NAME[k])
        ax[i].set_xticks(range(4), [f"{lo:g}-{min(hi, 1):g}\nn={r2[f'{g}|{lo:g}|rtok']['n']}" for lo, hi in bins])
        ax[i].set(title=f"{g}, 0-10 m: recall@op by GRT map response", xlabel="max GRT probability in the box", ylim=(0, 1.02))
    ax[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "figures/recall_by_map_response.png", dpi=130)
    plt.close(fig)

    loc = res["localisation"]
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.2))
    x = np.arange(8) + 0.5
    ax[0].bar(x / 8, [d["dr"] for d in loc["by_range_phase"]], 1 / 9)
    ax[0].set(title="VRU TP |range error| by range-patch phase", xlabel="range phase (0 = patch edge)", ylabel="median |dr| (m)")
    ys = [v["r"] for v in loc["recall_by_range_phase"].values()]
    ax[1].bar(np.arange(len(ys)) / 8 + 1 / 16, ys, 1 / 9)
    ax[1].set(title="VRU 0-10 m recall by range phase", xlabel="range phase", ylim=(0, 1))
    ys = [v["r"] for v in loc["recall_by_az_phase"].values()]
    ax[2].bar(np.arange(len(ys)) / 8 + 1 / 16, ys, 1 / 9)
    ax[2].set(title="VRU 0-10 m recall by azimuth phase", xlabel="azimuth phase", ylim=(0, 1))
    fig.tight_layout()
    fig.savefig(out / "figures/patch_phase.png", dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
    for i, g in enumerate(S.GROUPS):
        for k, c in (("rtok", "C0"), ("rmap", "C1")):
            if f"{k}|{g}|near" not in res["temporal"]:
                continue
            labs = ["recall", "recall OR ±0.2 s", "recall OR ±0.4 s"]
            vals = [res["temporal"][f"{k}|{g}|near"][m] for m in ("recall", "recall_or_1", "recall_or_2")]
            ax[i].plot(labs, vals, "o-", color=c, label=NAME[k])
        ax[i].set(title=f"{g} 0-10 m: recall if a linked neighbour hit counts", ylim=(0, 1.02))
    ax[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "figures/temporal_or_bound.png", dpi=130)
    plt.close(fig)
    print("wrote", out)


if __name__ == "__main__":
    main()
