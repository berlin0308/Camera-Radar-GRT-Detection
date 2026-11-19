"""explore/motion-velocity, EXPLORATORY: tables and figures from extract.py's boxes.json and probe.py's probe_<reading>.json.
Writes tables.md, physics.json and figures/{probe_auc,doppler_physics}.png under --out.

  nice -n 19 python explore/motion_velocity/report.py --data $IQ1M_DATA/explore/motion-velocity --out docs/explore/motion-velocity-assets
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

SETS = ["range+power", "range+power+ego", "GRT occupancy", "CFAR Doppler, raw", "CFAR Doppler, ego-compensated", "range+power+ego+Doppler",
        "GRT token", "GRT token, 3 patches away", "GRT token, 2 range patches away", "GRT token, 10 azimuth patches away", "GRT token + Doppler", "GRT token, shuffled labels"]


def f3(v):
    return "–" if v is None or not np.isfinite(v) else f"{v:.2f}"


def ci(x):
    return f"{f3(x[0])} [{f3(x[1])}, {f3(x[2])}]"


def counts(recs):
    rows = []
    for f in ("fifth", "central", "ptbreeze"):
        for g in ("vru", "vehicle"):
            R = [r for r in recs if r["fold"] == f and r["group"] == g]
            mv = [r for r in R if r["motion"] == "moving"]
            st = [r for r in R if r["motion"] == "stopped"]
            blk = lambda L: len({(r["trace"], int(r["t"] // 10)) for r in L})
            cons = sum(r["from"] == "consensus" for r in R)
            rows.append([f, g, len(mv), len(st), blk(mv), blk(st), cons, sum(r["ego_v"] < 0.3 for r in R)])
    return rows


def physics(recs):
    """Doppler facts at the labelled boxes: fit vs SLAM, aliasing share, |residual| by motion."""
    out = {}
    fs = np.array([r["fit_speed"] for r in recs], float)
    ev = np.array([r["ego_v"] for r in recs], float)
    ok = np.isfinite(fs)
    out["fit_vs_slam"] = {"n": int(ok.sum()), "corr": float(np.corrcoef(fs[ok], ev[ok])[0, 1]), "median_abs_diff": float(np.median(np.abs(fs[ok] - ev[ok]))),
                          "median_inlier_share": float(np.nanmedian([r["fit_inlier"] for r in recs]))}
    out["v_max"] = {"outdoor": 1.788, "bike": 7.983}
    for g in ("vru", "vehicle"):
        R = [r for r in recs if r["group"] == g]
        mv = [r for r in R if r["motion"] == "moving"]
        d = {}
        for chirp, sel in (("outdoor (v_max 1.79)", lambda r: r["v_max"] < 3), ("bike (v_max 7.98)", lambda r: r["v_max"] >= 3)):
            sp = np.array([r["speed_auto"] for r in mv if r["speed_auto"] is not None and sel(r)], float)
            vm = np.array([r["v_max"] for r in mv if r["speed_auto"] is not None and sel(r)], float)
            d[chirp] = {"moving_with_track_speed": int(len(sp)), "moving_speed_median": float(np.median(sp)) if len(sp) else None,
                        "share_speed_above_vmax": float((sp > vm).mean()) if len(sp) else None, "share_speed_above_2vmax": float((sp > 2 * vm).mean()) if len(sp) else None}
        for m in ("moving", "stopped"):
            Q = [r for r in R if r["motion"] == m]
            has = np.array([r["has_cfar"] for r in Q], bool)
            res = np.array([r["res_absmed"] for r in Q], float)[has]
            d[m] = {"n": len(Q), "share_with_cfar_point": float(has.mean()), "res_absmed_median": float(np.median(res)) if len(res) else None,
                    "share_res_absmed_gt_0.25": float((res > 0.25).mean()) if len(res) else None}
        out[g] = d
    return out


def doppler_matched(recs, D):
    """Token vs scalar probes on boxes whose CFAR Doppler looks static (|residual| median < 0.15 m/s, >= 1 point; v5 reading, out-of-fold scores of probe.py):
    a probe that still separates moving from stopped there uses something other than the CFAR Doppler at the box (finer Doppler, shape, or scene context)."""
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from probe import auc
    rng = np.random.default_rng(4)
    L = ["", "## Doppler-matched subset (v5 reading; boxes with >= 1 CFAR point and median |Doppler residual| < 0.15 m/s)", "",
         "| class | split | n moving / stopped | blocks | " + " | ".join(SETS) + " |", "|---|---|---|---|" + "---|" * len(SETS)]
    res = {}
    for g in ("vru", "vehicle"):
        R = [r for r in recs if r["group"] == g]
        y = np.array([r["motion"] == "moving" for r in R])
        m = np.array([r["has_cfar"] and r["res_absmed"] < 0.15 for r in R])
        blk = np.array([f"{r['trace']}|{int(r['t'] // 10)}" for r in R])
        for split in ("cv", "lofo"):
            f = D / f"scores_v5_{g}_{split}.npy"
            if not f.exists():
                continue
            S = np.load(f)
            idx = np.flatnonzero(m)
            ub, inv = np.unique(blk[idx], return_inverse=True)
            mem = [np.flatnonzero(inv == i) for i in range(len(ub))]
            cells = []
            for k, name in enumerate(SETS):
                pt = auc(y[idx], S[k][idx])
                dr = []
                for _ in range(2000):
                    j = np.concatenate([mem[i] for i in rng.integers(0, len(ub), len(ub))])
                    dr.append(auc(y[idx][j], S[k][idx][j]))
                cells.append([pt, *np.nanpercentile(dr, [2.5, 97.5])])
            res[f"{g}|{split}"] = {"n_moving": int(y[idx].sum()), "n_stopped": int((~y[idx]).sum()), "auc": dict(zip(SETS, cells))}
            L.append(f"| {g} | {split} | {int(y[idx].sum())} / {int((~y[idx]).sum())} | {len(ub)} | " + " | ".join(ci(c) for c in cells) + " |")
    (D / "doppler_matched.json").write_text(json.dumps(res, indent=1))
    return L


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    D, out = Path(a.data), Path(a.out)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    recs = json.load(open(D / "boxes.json"))
    P = {rd: json.load(open(out / f"probe_{rd}.json")) for rd in ("v5", "auto") if (out / f"probe_{rd}.json").exists()}
    ph = physics(recs)
    (out / "physics.json").write_text(json.dumps(ph, indent=1))
    L = ["# motion-velocity tables (EXPLORATORY, dev folds, clean)", "",
         "## Labelled boxes behind the probe (motion-v5, det-gt-v1-dev counted, in FOV, < 22.4 m)", "",
         "| fold | class | moving | stopped | blocks (moving) | blocks (stopped) | of which consensus labels | on ego < 0.3 m/s rows |", "|---|---|---|---|---|---|---|---|"]
    L += ["| " + " | ".join(str(c) for c in r) + " |" for r in counts(recs)]
    for rd, Pr in P.items():
        for split in ("cv", "lofo"):
            for g in ("vru", "vehicle"):
                G = Pr[g][split]
                L += ["", f"## AUC, {g}, reading {rd}, split {split}", ""]
                cells = [k for k in G if k != "lam"]
                L += ["| features | " + " | ".join(f"{k} (n {G[k]['n_moving']}/{G[k]['n_stopped']})" for k in cells) + " |", "|---|" + "---|" * len(cells)]
                for s in SETS:
                    L.append(f"| {s} | " + " | ".join(ci(G[k]["auc"][s]) if s in G[k]["auc"] else "" for k in cells) + " |")
                L += ["", "Paired differences (same bootstrap draws):", "", "| difference | " + " | ".join(cells) + " |", "|---|" + "---|" * len(cells)]
                for pk in G["all"]["pairs"]:
                    L.append(f"| {pk} | " + " | ".join(ci(G[k]["pairs"][pk]) if pk in G[k]["pairs"] else "" for k in cells) + " |")
    L += doppler_matched(recs, D)
    L += ["", "## Doppler physics at the boxes", "", "```", json.dumps(ph, indent=1), "```"]
    (out / "tables.md").write_text("\n".join(L) + "\n")

    if "v5" in P:                                         # figure 1: AUC per feature set, cv and lofo, both classes
        fig, axs = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
        for ax, g in zip(axs, ("vru", "vehicle")):
            for j, (split, col) in enumerate((("cv", "#1f77b4"), ("lofo", "#ff7f0e"))):
                A = P["v5"][g][split]["all"]["auc"]
                y = np.arange(len(SETS)) + (j - 0.5) * 0.3
                v = np.array([A[s] for s in SETS])
                ax.errorbar(v[:, 0], y, xerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], fmt="o", color=col, capsize=3,
                            label="grouped 5-fold CV (60 s chunks)" if split == "cv" else "leave one location out")
            ax.axvline(0.5, color="gray", lw=0.8, ls="--")
            ax.set_yticks(range(len(SETS)))
            ax.set_yticklabels(SETS)
            ax.invert_yaxis()
            n = P["v5"][g]
            ax.set_title(f"{'VRU' if g == 'vru' else 'Vehicle'}: moving {n['n_moving']} / stopped {n['n_stopped']}")
            ax.set_xlabel("AUC, moving vs stopped (95 % block bootstrap)")
            ax.set_xlim(0.35, 1.0)
        axs[0].legend(loc="lower right", fontsize=8)
        fig.suptitle("Linear probe at the labelled box, three dev folds (EXPLORATORY)")
        fig.tight_layout()
        fig.savefig(out / "figures/probe_auc.png", dpi=130)
        plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(12, 4.2))     # figure 2: ego-compensated Doppler residual at the box, moving vs stopped
    for ax, g in zip(axs, ("vru", "vehicle")):
        for m, col in (("moving", "#d62728"), ("stopped", "#2ca02c")):
            v = [r["res_absmed"] for r in recs if r["group"] == g and r["motion"] == m and r["has_cfar"]]
            ax.hist(v, bins=np.linspace(0, 2.5, 41), density=True, histtype="step", lw=2, color=col, label=f"{m} (n {len(v)})")
        ax.set_xlabel("median abs(Doppler - static line) at the box (m/s)")
        ax.set_title("VRU" if g == "vru" else "Vehicle")
        ax.legend()
    fig.suptitle("What a single sweep's Doppler shows after ego compensation (boxes with >= 1 CFAR point; wraps at +-1.79 m/s outdoor, +-7.98 bike)")
    fig.tight_layout()
    fig.savefig(out / "figures/doppler_physics.png", dpi=130)
    plt.close(fig)
    print("done")


if __name__ == "__main__":
    main()
