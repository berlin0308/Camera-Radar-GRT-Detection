"""EXPLORATORY C-lite results (design section 10), fold fifth: the C-lite records against C+R-GRT, C+R-CFAR and A's selectors, per row and per group, mCE and worst row, the gate's
weights, the per-cell check, and the pre-registered pass / kill conditions evaluated as written.

Needs SCOREBOARD_PROFILE=v31, SCOREBOARD_ROOT = the formal v4 store (read only: Track A records, paired bootstrap), IQ1M_DATA = the stride-4 root. Reads the C-lite records and gate
weights from --store (default <OUT>/clite/v4), A's decision bits from <OUT>/decisions_lofo.npz and the per-cell oracle from <OUT>/percell.json. CPU only.

  python -m explore.gate.clite_report [--store <dir>] [--out docs/results/explore-clite-fifth.md]
"""
import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402

from explore.gate.paths import OUT  # noqa: E402
from sbev.common import CONDITIONS, FAILURE_ROWS, ROWS21  # noqa: E402
from sbev.data import row_spec, shard_key  # noqa: E402
from sbev.report import Fold, ce_table, mce_boot  # noqa: E402
from sbev.report_conditions import fmt_diff  # noqa: E402
from scoreboard.metrics import COLUMNS as MCOLS  # noqa: E402

FOLD = "fifth"
ROWS = list(ROWS21) + list(FAILURE_ROWS)
CD, F05 = MCOLS.index("chamfer_m"), MCOLS.index("f05")
G, C = "sbev_grt", "sbev_cfar"
GROUPS = {"clean": ["clean"], **{c: [f"{c}_s{l}" for l in (1, 2, 3, 4)] for c in CONDITIONS}, "camera_absent": ["camera_absent"], "radar_absent": ["radar_absent"]}
PERCELL_ROWS = ["clean", "night_s3", "rain_s3", "snow_s3", "smoke_s3", "mud_s3", "camera_absent", "radar_absent"]
REF = {"G": 1.050, "C": 1.143, "S3": 0.938}      # experiment A, fold fifth (pre-registered references, section 10)


def load(store: Path, F) -> dict:
    gates = {}
    for r in ROWS:
        g = F.data[(G, r)]
        key = shard_key(row_spec(r), "grt")
        z = np.load(store / "records/test" / FOLD / "s0/clite_CR__cdmin" / f"{key}__outdoor_fifth.npz")
        assert np.array_equal(z["row"], g["rows"]), r
        F.data[("clite", r)] = {"cd": z["rec"][:, CD].astype(np.float32), "f": z["rec"][:, F05].astype(np.float32), "ts": g["ts"], "rows": g["rows"]}
        F.mean[("clite", r)] = (float(F.data[("clite", r)]["cd"].mean()), float(F.data[("clite", r)]["f"].mean()))
        gates[r] = np.load(store / "gate" / FOLD / f"{key}__outdoor_fifth.npy")
    F.cols["clite"] = 0
    return gates


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", type=Path, default=OUT / "clite/v4")
    ap.add_argument("--out", type=Path, default=REPO / "docs/results/explore-clite-fifth.md")
    a = ap.parse_args()
    from sbev.report import load_folds
    _, folds, Fs = load_folds()
    F = Fs[FOLD]
    gates = load(a.store, F)
    z = np.load(OUT / "decisions_lofo.npz")
    cur = {}
    for r in ROWS:
        g, c = F.data[(G, r)]["cd"].astype(np.float64), F.data[(C, r)]["cd"].astype(np.float64)
        gf, cf = F.data[(G, r)]["f"].astype(np.float64), F.data[(C, r)]["f"].astype(np.float64)
        for sel in ("S-ii", "S-iii"):
            b = z[f"{FOLD}/{r}/{sel}"].astype(bool)
            F.data[(sel, r)] = {"cd": np.where(b, g, c).astype(np.float32), "f": np.where(b, gf, cf).astype(np.float32), "ts": F.data[(G, r)]["ts"], "rows": F.data[(G, r)]["rows"]}
            F.mean[(sel, r)] = (float(F.data[(sel, r)]["cd"].mean()), float(F.data[(sel, r)]["f"].mean()))
            F.cols[sel] = 0
        F.data[("Of", r)] = {"cd": np.minimum(g, c).astype(np.float32), "f": np.maximum(gf, cf).astype(np.float32), "ts": F.data[(G, r)]["ts"], "rows": F.data[(G, r)]["rows"]}
        F.mean[("Of", r)] = (float(F.data[("Of", r)]["cd"].mean()), float(F.data[("Of", r)]["f"].mean()))
    cols = ["clite", G, C, "S-ii", "S-iii", "Of"]
    draws = {}
    for key in ("cd", "f"):
        vecs = [(c, r) for c in cols for r in ROWS]
        d = F.boot([F.data[k][key] for k in vecs])
        for i, k in enumerate(vecs):
            draws[(key, k)] = d[:, i]
    mean = lambda c, r, key="cd": F.mean[(c, r)][0 if key == "cd" else 1]  # noqa: E731

    def agg(c, rows, key="cd"):
        return float(np.mean([mean(c, r, key) for r in rows])), np.mean([draws[(key, (c, r))] for r in rows], axis=0)

    def diff(c1, c2, rows, key="cd"):
        a1, a2 = agg(c1, rows, key), agg(c2, rows, key)
        return a1[0] - a2[0], a1[1] - a2[1]

    L = []
    w = L.append
    allr, weather = ROWS, [r for r in ROWS if r not in ("clean", "camera_absent", "radar_absent")]
    w("# Explore C-lite (fold fifth): both radars in Simple-BEV, per-cell gate, per-stream dropout (EXPLORATORY)\n")
    w("**EXPLORATORY, not a claim.** Fold fifth only, simulated weather (radar protocol v3.2), seed 0, one run, clean-trained with per-stream dropout. Specification (committed before any C-lite training or score): "
      "`docs/designs/explore-classical-learned.md` section 10. Every Simple-BEV column starts from the nuScenes camera encoder (non-commercial terms): not for the Oshkosh deliverable. Final folds never read.\n")
    # ---- headline numbers
    m23 = {c: agg(c, allr)[0] for c in cols}
    w("## 1. Headline (mean Chamfer in m over the 23 rows, every row equal; paired 10 s block bootstrap CIs)\n")
    w("| | mean Chamfer, 23 rows | mean, 20 weather rows | clean | worst row |")
    w("|---|---:|---:|---:|---|")
    names = {"clite": "**C-lite**", G: "C+R-GRT", C: "C+R-CFAR", "S-ii": "A's S-ii selector (LOFO)", "S-iii": "A's S-iii selector (LOFO)", "Of": "per-frame oracle (C+R-GRT, C+R-CFAR)"}
    for c in cols:
        worst = max(ROWS21, key=lambda r: mean(c, r))
        w(f"| {names[c]} | {agg(c, allr)[0]:.3f} | {agg(c, weather)[0]:.3f} | {mean(c, 'clean'):.3f} | {mean(c, worst):.3f} ({worst}) |")
    w("")
    for c2, lab in ((G, "C+R-GRT"), (C, "C+R-CFAR"), ("S-iii", "A's S-iii"), ("S-ii", "A's S-ii")):
        for rows, rn in ((allr, "23 rows"), (weather, "20 weather rows")):
            d, dr = diff("clite", c2, rows)
            lo, hi = np.percentile(dr, [2.5, 97.5])
            w(f"- C-lite minus {lab}, {rn}: {d:+.3f} [{lo:+.3f}, {hi:+.3f}]" + (" *" if lo > 0 or hi < 0 else ""))
    w("")
    # ---- per row
    w("## 2. Per row: Chamfer (m) and F@0.5\n")
    w("| row | C-lite | C+R-GRT | C+R-CFAR | A's S-iii | C-lite - C+R-GRT | C-lite - C+R-CFAR | C-lite - S-iii | F@0.5 C-lite | F@0.5: C-lite - C+R-GRT | F@0.5: C-lite - C+R-CFAR | gate GRT / CFAR (mean) |")
    w("|---|---:|---:|---:|---:|---|---|---|---:|---|---|---|")
    for r in ROWS:
        def dd(c2, key="cd"):
            d, dr = diff("clite", c2, [r], key)
            return fmt_diff(d, dr)
        gm = gates[r].mean(0)
        w(f"| {r} | {mean('clite', r):.3f} | {mean(G, r):.3f} | {mean(C, r):.3f} | {mean('S-iii', r):.3f} | {dd(G)} | {dd(C)} | {dd('S-iii')} | {mean('clite', r, 'f'):.3f} | {dd(G, 'f')} | {dd(C, 'f')} | {gm[0]:.2f} / {gm[1]:.2f} |")
    w("")
    w("### Per group (mean over the group's rows)\n")
    w("| group | C-lite | C+R-GRT | C+R-CFAR | A's S-iii | per-frame oracle | C-lite - best of (C+R-GRT, C+R-CFAR) |")
    w("|---|---:|---:|---:|---:|---:|---|")
    for gname, rows in GROUPS.items():
        best = G if agg(G, rows)[0] <= agg(C, rows)[0] else C
        d, dr = diff("clite", best, rows)
        w(f"| {gname} | {agg('clite', rows)[0]:.3f} | {agg(G, rows)[0]:.3f} | {agg(C, rows)[0]:.3f} | {agg('S-iii', rows)[0]:.3f} | {agg('Of', rows)[0]:.3f} | {fmt_diff(d, dr)} |")
    w("")
    # ---- mCE
    tc, tg, tf = ce_table(F, "clite"), ce_table(F, G), ce_table(F, C)
    mce_d, dw = mce_boot(F, "clite")
    lo, hi = np.percentile(mce_d, [2.5, 97.5])
    w("## 3. mCE against C+R-CFAR (reference = 1) and worst row\n")
    w("| column | CE night | CE rain | CE snow | CE smoke | CE mud | mCE | worst row (m) |")
    w("|---|---:|---:|---:|---:|---:|---:|---|")
    for lab, t in (("C-lite", tc), ("C+R-GRT", tg), ("C+R-CFAR", tf)):
        w(f"| {lab} | " + " | ".join(f"{t['ce'][c]:.3f}" for c in CONDITIONS) + f" | {t['mce']:.3f}" + (f" [{lo:.3f}, {hi:.3f}]" if lab == "C-lite" else "") + f" | {t['worst']:.3f} ({t['worst_row']}) |")
    w("")
    # ---- gate
    rng = {s: float(np.ptp([gates[r][:, s].mean() for r in ROWS])) for s in (0, 1)}
    w("## 4. The gate\n")
    w("Mean gate weight over all cells and frames, per row (column 2 of the per-row table). Range over the 23 rows: "
      f"GRT stream {rng[0]:.3f}, CFAR stream {rng[1]:.3f} (pre-registered near-constant limit 0.10). "
      f"Clean {gates['clean'].mean(0).round(3).tolist()}; radar absent {gates['radar_absent'].mean(0).round(3).tolist()}; rain S3 {gates['rain_s3'].mean(0).round(3).tolist()}; mud S3 {gates['mud_s3'].mean(0).round(3).tolist()} (GRT, CFAR).\n")
    # ---- per-cell
    pc = json.load(open(OUT / "percell.json"))
    w("## 5. Per-cell check (the 8 rows of A section 9, every 4th scored frame)\n")
    w("B = the better of C+R-GRT and C+R-CFAR on these frames, O = the per-cell oracle of A section 9 (recomputed from the stored logits; a heuristic bound), D = C-lite's Chamfer on the same frames. share = (B - D) / (B - O).\n")
    w("| row | frames | B | O | D (C-lite) | share of the per-cell gap | share of the per-frame gap (same frames) |")
    w("|---|---:|---:|---:|---:|---:|---:|")
    shares = []
    for r in PERCELL_ROWS:
        v = pc[f"{FOLD}/{r}"]
        keep = (F.data[("clite", r)]["rows"] // 4) % 4 == 0
        D = float(F.data[("clite", r)]["cd"][keep].mean())
        Gm, Cm = float(F.data[(G, r)]["cd"][keep].mean()), float(F.data[(C, r)]["cd"][keep].mean())
        Of = float(np.minimum(F.data[(G, r)]["cd"][keep], F.data[(C, r)]["cd"][keep]).mean())
        B = min(v["G"], v["C"])
        s = (B - D) / (B - v["O"]) if abs(B - v["O"]) > 1e-9 else float("nan")
        Bs = min(Gm, Cm)
        sf = (Bs - D) / (Bs - Of) if abs(Bs - Of) > 1e-9 else float("nan")
        shares.append(s)
        w(f"| {r} | {int(keep.sum())} | {B:.3f} | {v['O']:.3f} | {D:.3f} | {100 * s:.0f}% | {100 * sf:.0f}% |")
    mshare = float(np.nanmean(shares))
    w(f"\nMean share of the per-cell oracle gap over the 8 rows: **{100 * mshare:.0f}%**.\n")
    # ---- conditions
    d_s3, dr_s3 = diff("clite", "S-iii", allr)
    d_best, dr_best = diff("clite", G, allr)
    clean = mean("clite", "clean")
    worst_c = max(ROWS21, key=lambda r: mean("clite", r))
    a_ = (d_s3 < 0 and np.percentile(dr_s3, 97.5) < 0)
    b_ = clean <= 0.468
    c_ = mean("clite", worst_c) <= mean(G, max(ROWS21, key=lambda r: mean(G, r)))
    d_ = min(rng.values()) >= 0.10 or max(rng.values()) >= 0.10
    d_strict = all(v >= 0.10 for v in rng.values())
    e_ = mshare >= 0.25
    k1 = not (d_best < 0 and np.percentile(dr_best, 97.5) < 0)
    k2 = clean > 0.498
    k3 = max(rng.values()) < 0.10
    w("## 6. Pre-registered conditions (design section 10), evaluated as written\n")
    w("| condition | value | met |")
    w("|---|---|---|")
    w(f"| (a) 23-row mean below A's S-iii (0.938 in A) with the CI of the difference excluding 0 | C-lite {agg('clite', allr)[0]:.3f}; difference {d_s3:+.3f} [{np.percentile(dr_s3, 2.5):+.3f}, {np.percentile(dr_s3, 97.5):+.3f}] | **{'yes' if a_ else 'no'}** |")
    w(f"| (b) clean Chamfer at most 0.468 (+0.05 above 0.418) | {clean:.3f} ({clean - 0.418:+.3f} above 0.418) | **{'yes' if b_ else 'no'}** |")
    w(f"| (c) worst row no worse than C+R-GRT's (4.202) | {mean('clite', worst_c):.3f} ({worst_c}) | **{'yes' if c_ else 'no'}** |")
    w(f"| (d) gate not near-constant: per-row range of the mean weight at least 0.10, each stream | GRT {rng[0]:.3f}, CFAR {rng[1]:.3f} | **{'yes' if d_strict else 'no'}** (at least one stream: {'yes' if d_ else 'no'}) |")
    w(f"| (e) mean per-cell share at least 25% | {100 * mshare:.0f}% | **{'yes' if e_ else 'no'}** |")
    w(f"| Kill (i): 23-row mean not below the best fixed column (C+R-GRT) with a CI excluding 0 | difference {d_best:+.3f} [{np.percentile(dr_best, 2.5):+.3f}, {np.percentile(dr_best, 97.5):+.3f}] | **{'KILL' if k1 else 'not met'}** |")
    w(f"| Kill (ii): clean above 0.498 | {clean:.3f} | **{'KILL' if k2 else 'not met'}** |")
    w(f"| Kill (iii): gate near-constant on both streams | max range {max(rng.values()):.3f} | **{'KILL' if k3 else 'not met'}** |")
    verdict = "PASS" if (a_ and b_ and c_ and d_strict and e_) else ("KILL" if (k1 or k2 or k3) else "PARTIAL")
    w(f"\n**Reading: {verdict}** (pass = all of a-e; kill = any of i-iii; otherwise partial). A reading rule, not a test of a claim.\n")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text("\n".join(L) + "\n")
    json.dump({"verdict": verdict, "mean23": m23, "clean": clean, "d_vs_S3": [d_s3, *np.percentile(dr_s3, [2.5, 97.5]).tolist()], "d_vs_G": [d_best, *np.percentile(dr_best, [2.5, 97.5]).tolist()],
               "gate_range": rng, "percell_share": mshare, "mce": tc["mce"], "mce_ci": [float(lo), float(hi)], "worst": [tc["worst"], tc["worst_row"]]}, open(OUT / "clite_summary.json", "w"), indent=1)
    print("written", a.out, "|", verdict)


if __name__ == "__main__":
    main()
