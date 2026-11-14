"""Anatomy of R-tok's near-VRU (and vehicle) misses, and the motion x ego-speed interaction. Reads the tables of build_tables.py; CPU, descriptive.

Questions it answers (docs/explore/model-next.md section 3):
  1. A missed near VRU: no peak at all within the match radius (absent), a peak removed by NMS, a peak below the operating score, a wrong-class peak?
  2. Is recall a function of the object's motion, of the ego speed, or both (the two are confounded by fold)? Motion labels are Amendment A's.
  3. Does crowding (other GT of the class within 2 m) explain misses (NMS / one peak for two people)?
Output: tables_miss.md and results_miss.json under --out.

  IQ1M_DATA=<root>/data_s4 python analysis/model_next/miss_anatomy.py --out docs/explore/model-next-assets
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
import pandas as pd  # noqa: E402

import report as R  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    T, D = R.load("clean", 0)
    nfr = {f: int(D[D.fold == f].groupby(["trace", "row"]).ngroups) for f in T.fold.unique()}
    thr = R.op_thresholds(D, nfr)
    T = R.status_cols(T, thr)
    L, res = [], {}

    for g in ("vru", "vehicle"):
        t = T[(T.group == g) & T.in_region & (T.range < 10)].copy()
        miss = t[~t.rtok_tp].copy()

        def why(r):
            if r.rtok_cand >= thr[("rtok", g)]:
                return "consumed by a neighbouring GT"
            if r.rtok_cand > 0:
                return "peak survives NMS, score below the operating point"
            if r.rtok_cand_raw > 0:
                return "peak removed by NMS"
            if r.rtok_other_cls > 0:
                return "no same-class peak; other-class peak on it"
            return "no peak >= 0.01 within the match radius"
        miss["why"] = [why(r) for r in miss.itertuples()]
        tab = miss.groupby("why").size().sort_values(ascending=False)
        rows = [[k, int(v), f"{v / len(miss):.2f}"] for k, v in tab.items()]
        res[f"anatomy|{g}"] = {"n_gt": len(t), "n_miss": len(miss), "why": {k: int(v) for k, v in tab.items()}}
        L += [f"#### Misses of {g} at 0-10 m (R-tok, operating point): {len(miss)} of {len(t)}", ""] + R.md(rows, ["what the head did", "count", "share of misses"]) + [""]
        # split of the 'no peak' cases by GRT map response
        nopeak = miss[miss.why == "no peak >= 0.01 within the match radius"]
        rows = [[lab, int(((nopeak.map_max >= lo) & (nopeak.map_max < hi)).sum())] for lab, lo, hi in (("map empty <0.05", 0, .05), ("map weak 0.05-0.5", .05, .5), ("map strong >=0.5", .5, 1.01))]
        L += [f"No-peak misses of {g} by GRT map response in the box:", ""] + R.md(rows, ["GRT map", "count"]) + [""]

    # motion x ego speed (VRU near)
    t = T[(T.group == "vru") & T.in_region & (T.range < 10) & T.motion.isin(["moving", "stopped", "unknown"])].copy()
    t["ego2"] = pd.cut(t.ego_v, [0, 0.3, 1.2, 99], labels=["ego <0.3 m/s", "ego 0.3-1.2", "ego >=1.2"], right=False)
    rows = []
    for (m, e), s in t.groupby(["motion", "ego2"], observed=True):
        rows.append([m, e, len(s), R.fmt(R.rate_ci(s, "rtok_tp")), f"{s.map_max.ge(0.5).mean():.2f}", f"{s.rtok_cand.gt(0).mean():.2f}"])
    res["motion_x_ego"] = [[str(c) for c in r] for r in rows]
    L += ["#### VRU 0-10 m: motion label x ego speed", ""] + R.md(rows, ["motion", "ego speed", "n GT", "R-tok recall@op", "share with GRT map >= 0.5", "share with any peak in radius"]) + [""]
    rows = []
    for (f, m), s in t.groupby(["fold", "motion"], observed=True):
        rows.append([f, m, len(s), R.fmt(R.rate_ci(s, "rtok_tp")), f"{s.ego_v.median():.2f}"])
    L += ["#### VRU 0-10 m: fold x motion label", ""] + R.md(rows, ["fold", "motion", "n GT", "R-tok recall@op", "median ego speed (m/s)"]) + [""]
    # moving vs stopped on rows where ego moves (>= 1.2): the cleanest contrast
    rows = []
    for m in ("moving", "stopped", "unknown"):
        s = t[(t.motion == m) & (t.ego_v >= 1.2)]
        rows.append([m, len(s), R.fmt(R.rate_ci(s, "rtok_tp")), f"{s.map_max.median():.2f}"])
    L += ["#### VRU 0-10 m with ego speed >= 1.2 m/s", ""] + R.md(rows, ["motion", "n GT", "R-tok recall@op", "median GRT map in box"]) + [""]

    # crowding
    t = T[(T.group == "vru") & T.in_region & (T.range < 10)].copy()
    t["crowd_b"] = pd.cut(t.crowd, [0, 1, 2, 99], labels=["alone", "1 other within 2 m", ">=2 others"], right=False)
    rows = [[k, len(s), R.fmt(R.rate_ci(s, "rtok_tp"))] for k, s in t.groupby("crowd_b", observed=True)]
    L += ["#### VRU 0-10 m: crowding (other GT of the class within 2 m)", ""] + R.md(rows, ["crowd", "n GT", "R-tok recall@op"]) + [""]

    # range x motion for the VRU class (does range explain stopped?)
    t = T[(T.group == "vru") & T.in_region & T.motion.isin(["moving", "stopped"])].copy()
    t["rb"] = t.range.map(R.rbin)
    rows = []
    for (m, rb), s in t.groupby(["motion", "rb"]):
        rows.append([m, rb, len(s), R.fmt(R.rate_ci(s, "rtok_tp"))])
    L += ["#### VRU recall by motion label and range (labels exist for near-bucket boxes mostly)", ""] + R.md(rows, ["motion", "range m", "n GT", "R-tok recall@op"]) + [""]

    tt = T[(T.group == "vru") & T.in_region & (T.range < 10) & T.motion.isin(["moving", "stopped", "unknown"])].copy()
    tt["ego2"] = pd.cut(tt.ego_v, [0, 0.3, 1.2, 99], labels=["ego <0.3 m/s", "ego 0.3-1.2", "ego >=1.2"], right=False)
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    egos = ["ego <0.3 m/s", "ego 0.3-1.2", "ego >=1.2"]
    for j, m in enumerate(("moving", "stopped", "unknown")):
        ys, ns = [], []
        for e in egos:
            sub_ = tt[(tt.motion == m) & (tt.ego2 == e)]
            ys.append(sub_.rtok_tp.mean() if len(sub_) else 0.0)
            ns.append(len(sub_))
        ax.bar(np.arange(3) + (j - 1) * 0.27, ys, 0.27, label=m)
        for x, y, n in zip(np.arange(3) + (j - 1) * 0.27, ys, ns):
            ax.text(x, y + 0.01, f"n={n}", ha="center", fontsize=6)
    ax.set_xticks(range(3), egos)
    ax.set(ylim=(0, 1.0), ylabel="R-tok recall at the operating point", title="Near VRU: recall by motion label and ego speed", )
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "figures/motion_ego.png", dpi=130)
    plt.close(fig)

    # per fold: stationary ego vs moving ego (ptbreeze is a bike trace with stops)
    t = T[(T.group == "vru") & T.in_region & (T.range < 10)].copy()
    t["ego_s"] = np.where(t.ego_v < 0.3, "ego < 0.3 m/s", "ego >= 0.3 m/s")
    rows = [[f, e, len(s), R.fmt(R.rate_ci(s, "rtok_tp")), f"{(s.motion == 'stopped').mean():.2f}"] for (f, e), s in t.groupby(["fold", "ego_s"])]
    res["fold_x_ego"] = rows
    L += ["#### VRU 0-10 m: fold x ego speed", ""] + R.md(rows, ["fold", "ego", "n GT", "R-tok recall@op", "share labelled stopped"]) + [""]

    # false positives: radar evidence at the FP and teacher candidates
    d = D[(D.kind == "rtok") & D.out.isin(["fp", "dup"]) & (D.score >= D.group.map(lambda g: thr[("rtok", g)]))].copy()
    nfr_all = sum(nfr.values())
    rows = []
    for g in ("vru", "vehicle"):
        s = d[d.group == g]
        nc = s[s.cand_group.isna()]
        rows.append([g, len(s), f"{len(s) / nfr_all:.3f}", len(nc), f"{(nc.map_disc >= 0.5).mean():.2f}", f"{(nc.map_disc < 0.1).mean():.2f}",
                     f"{(s.range < 10).mean():.2f}"])
    res["fp_summary"] = rows
    L += ["#### False positives at the operating point (R-tok)", ""] + R.md(rows, ["class", "FPs", "FP per frame", "with no teacher candidate in 2.5 m", "... of which GRT map >= 0.5 at the FP", "... map < 0.1", "share at < 10 m"]) + [""]

    # AP if stopped / low-extent / voxelnext-only GT were not counted (what limits AP: the head or the label set)
    t = T[(T.group == "vru") & T.in_region & (T.range < 10)]
    rows = []
    for name, mask in (("all counted", np.ones(len(t), bool)), ("drop VoxelNeXt-only GT", (t.source == "openbox").to_numpy()),
                       ("drop stopped GT", (t.motion != "stopped").to_numpy()), ("keep moving GT only", (t.motion == "moving").to_numpy()),
                       ("drop ego < 0.3 m/s rows", (t.ego_v >= 0.3).to_numpy())):
        s = t[mask]
        rows.append([name, len(s), R.fmt(R.rate_ci(s, "rtok_tp"))])
    L += ["#### Recall@op on subsets of near-VRU GT (the GT other rows are not scored differently; only the denominator changes)", ""] + R.md(rows, ["GT kept", "n", "R-tok recall@op"]) + [""]

    (out / "tables_miss.md").write_text("\n".join(L))
    json.dump(res, open(out / "results_miss.json", "w"), indent=1, default=str)
    print("\n".join(L))


if __name__ == "__main__":
    main()
