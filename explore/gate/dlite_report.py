"""EXPLORATORY D-lite results (design section 11), fold fifth: the records of dlite_eval against C+R-CFAR (the base), C+R-GRT and A's selectors, with the pre-registered kill / pass conditions
evaluated as written. Needs SCOREBOARD_PROFILE=v31, SCOREBOARD_ROOT = the formal v4 store, IQ1M_DATA = the stride-4 root. CPU only.

  python -m explore.gate.dlite_report --dir <OUT>/dlite [--out docs/results/explore-dlite-fifth.md]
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
from sbev.report import ce_table, load_folds, mce_boot  # noqa: E402
from sbev.report_conditions import fmt_diff  # noqa: E402

FOLD = "fifth"
ROWS = list(ROWS21) + list(FAILURE_ROWS)
G, C = "sbev_grt", "sbev_cfar"
GROUPS = {"clean": ["clean"], **{c: [f"{c}_s{l}" for l in (1, 2, 3, 4)] for c in CONDITIONS}, "camera_absent": ["camera_absent"], "radar_absent": ["radar_absent"]}
NAMES = {"dl": "**D-lite**", "dlu": "D-lite ungated", "dlh": "D-lite hard gate", C: "C+R-CFAR (base)", G: "C+R-GRT", "S-ii": "A's S-ii selector", "S-iii": "A's S-iii selector", "Of": "per-frame oracle (C+R-GRT, C+R-CFAR)"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, default=OUT / "dlite")
    ap.add_argument("--out", type=Path, default=REPO / "docs/results/explore-dlite-fifth.md")
    a = ap.parse_args()
    _, folds, Fs = load_folds()
    F = Fs[FOLD]
    z = np.load(OUT / "decisions_lofo.npz")
    gate = np.load(a.dir / "dlite_gate.npz")
    ts = lambda r: F.data[(G, r)]["ts"]  # noqa: E731
    base_checks = {}
    for r in ROWS:
        rec = np.load(a.dir / "dlite_records" / f"{r}.npz")
        assert np.array_equal(rec["rows"], F.data[(G, r)]["rows"]), r
        for col, v in (("dl", "gated"), ("dlu", "ungated"), ("dlh", "hard")):
            F.data[(col, r)] = {"cd": rec[f"cd_{v}"], "f": rec[f"f_{v}"], "ts": ts(r), "rows": rec["rows"]}
        if r in ("clean", "rain_s3"):
            k = ~np.isnan(rec["cd_base"])
            base_checks[r] = {"n": int(k.sum()), "max_abs_diff_cd": float(np.abs(rec["cd_base"][k] - F.data[(C, r)]["cd"][k]).max()), "mean_abs_diff_cd": float(np.abs(rec["cd_base"][k] - F.data[(C, r)]["cd"][k]).mean()),
                              "max_abs_diff_f": float(np.abs(rec["f_base"][k] - F.data[(C, r)]["f"][k]).max())}
        g, c = F.data[(G, r)]["cd"].astype(np.float64), F.data[(C, r)]["cd"].astype(np.float64)
        gf, cf = F.data[(G, r)]["f"].astype(np.float64), F.data[(C, r)]["f"].astype(np.float64)
        for sel in ("S-ii", "S-iii"):
            b = z[f"{FOLD}/{r}/{sel}"].astype(bool)
            F.data[(sel, r)] = {"cd": np.where(b, g, c).astype(np.float32), "f": np.where(b, gf, cf).astype(np.float32), "ts": ts(r), "rows": F.data[(G, r)]["rows"]}
        F.data[("Of", r)] = {"cd": np.minimum(g, c).astype(np.float32), "f": np.maximum(gf, cf).astype(np.float32), "ts": ts(r), "rows": F.data[(G, r)]["rows"]}
    cols = ["dl", "dlu", "dlh", C, G, "S-ii", "S-iii", "Of"]
    for c_ in cols:
        for r in ROWS:
            F.mean[(c_, r)] = (float(F.data[(c_, r)]["cd"].mean()), float(F.data[(c_, r)]["f"].mean()))
        F.cols[c_] = 0
    draws = {}
    for key in ("cd", "f"):
        vecs = [(c_, r) for c_ in cols for r in ROWS]
        d = F.boot([F.data[k][key] for k in vecs])
        for i, k in enumerate(vecs):
            draws[(key, k)] = d[:, i]
    mean = lambda c_, r, key="cd": F.mean[(c_, r)][0 if key == "cd" else 1]  # noqa: E731
    agg = lambda c_, rows, key="cd": (float(np.mean([mean(c_, r, key) for r in rows])), np.mean([draws[(key, (c_, r))] for r in rows], axis=0))  # noqa: E731

    def diff(c1, c2, rows, key="cd"):
        a1, a2 = agg(c1, rows, key), agg(c2, rows, key)
        return a1[0] - a2[0], a1[1] - a2[1]

    allr, weather = ROWS, [r for r in ROWS if r not in ("clean", "camera_absent", "radar_absent")]
    L = []
    w = L.append
    w("# Explore D-lite (fold fifth): anchored residual on C+R-CFAR, scaled by A's cue gate (EXPLORATORY)\n")
    w("**EXPLORATORY, not a claim.** Fold fifth only, simulated weather (radar protocol v3.2), seed 0, one head, CPU only, **0 GPU-h** (no forward of any network: the C+R-CFAR logits and GRT maps are the stored ones). "
      "Specification (committed before any D-lite training or score): `docs/designs/explore-classical-learned.md` section 11. Run on server5 (CPU). Every Simple-BEV column starts from the nuScenes camera encoder (non-commercial terms): not for the Oshkosh deliverable. Final folds never read.\n")
    w("## 1. Headline (mean Chamfer in m, every row equal; paired 10 s block bootstrap CIs)\n")
    w("| | 23 rows | 20 weather rows | clean | worst of the 21 rows |")
    w("|---|---:|---:|---:|---|")
    for c_ in cols:
        worst = max(ROWS21, key=lambda r: mean(c_, r))
        w(f"| {NAMES[c_]} | {agg(c_, allr)[0]:.3f} | {agg(c_, weather)[0]:.3f} | {mean(c_, 'clean'):.3f} | {mean(c_, worst):.3f} ({worst}) |")
    w("")
    for c2 in (C, G, "S-ii", "S-iii"):
        for rows, rn in ((allr, "23 rows"), (weather, "20 weather rows")):
            d, dr = diff("dl", c2, rows)
            lo, hi = np.percentile(dr, [2.5, 97.5])
            w(f"- D-lite minus {NAMES[c2].replace('**', '')}, {rn}: {d:+.3f} [{lo:+.3f}, {hi:+.3f}]" + (" *" if lo > 0 or hi < 0 else ""))
    w("")
    w("## 2. Per row: Chamfer (m) and F@0.5\n")
    w("| row | D-lite | C+R-CFAR | C+R-GRT | A's S-ii | D-lite - C+R-CFAR | D-lite - C+R-GRT | D-lite - S-ii | F@0.5 D-lite | F@0.5: D-lite - C+R-CFAR | mean gate g |")
    w("|---|---:|---:|---:|---:|---|---|---|---:|---|---:|")
    for r in ROWS:
        dd = lambda c2, key="cd": fmt_diff(*diff("dl", c2, [r], key))  # noqa: E731
        w(f"| {r} | {mean('dl', r):.3f} | {mean(C, r):.3f} | {mean(G, r):.3f} | {mean('S-ii', r):.3f} | {dd(C)} | {dd(G)} | {dd('S-ii')} | {mean('dl', r, 'f'):.3f} | {dd(C, 'f')} | {gate[r].mean():.2f} |")
    w("")
    w("### Per group\n")
    w("| group | D-lite | ungated | hard gate | C+R-CFAR | C+R-GRT | A's S-ii | per-frame oracle |")
    w("|---|---:|---:|---:|---:|---:|---:|---:|")
    for gname, rows in GROUPS.items():
        w(f"| {gname} | " + " | ".join(f"{agg(c_, rows)[0]:.3f}" for c_ in ("dl", "dlu", "dlh", C, G, "S-ii", "Of")) + " |")
    w("")
    tc, tb, tg = ce_table(F, "dl"), ce_table(F, C), ce_table(F, G)
    mce_d, _ = mce_boot(F, "dl")
    lo, hi = np.percentile(mce_d, [2.5, 97.5])
    w("## 3. mCE against C+R-CFAR (reference = 1) and worst row\n")
    w("| column | CE night | CE rain | CE snow | CE smoke | CE mud | mCE | worst row (m) |")
    w("|---|---:|---:|---:|---:|---:|---:|---|")
    for lab, t in (("D-lite", tc), ("C+R-CFAR", tb), ("C+R-GRT", tg)):
        w(f"| {lab} | " + " | ".join(f"{t['ce'][c_]:.3f}" for c_ in CONDITIONS) + f" | {t['mce']:.3f}" + (f" [{lo:.3f}, {hi:.3f}]" if lab == "D-lite" else "") + f" | {t['worst']:.3f} ({t['worst_row']}) |")
    w("")
    w("## 4. Checks\n")
    for r, v in base_checks.items():
        w(f"- Base re-created from the stored logits (`z` alone, thresholded at -3.5 on the continuous logit) against the stored C+R-CFAR records, {r}, first {v['n']} frames: max |Chamfer difference| {v['max_abs_diff_cd']:.2e} m, mean {v['mean_abs_diff_cd']:.2e}; max |F@0.5 difference| {v['max_abs_diff_f']:.2e}.")
    tj = json.load(open(a.dir / "dlite_train.json"))
    w(f"- Head: {tj['train_frames']} training frames (shadyside.central, ptbreeze.back), early stopping on ptbreeze.out ({tj['select_frames']} frames): held-out BCE base {tj['base_held_bce']:.4f} -> best {tj['best_held_bce']:.4f}; epochs run {len(tj['log'])}; {tj['seconds'] / 60:.0f} min on CPU.")
    w("")
    clean = mean("dl", "clean")
    d_s2w, dr_s2w = diff("dl", "S-ii", weather)
    d_s3, dr_s3 = diff("dl", "S-iii", allr)
    k1 = clean > 0.438
    k2 = not (d_s2w < 0 and np.percentile(dr_s2w, 97.5) < 0)
    worst = max(ROWS21, key=lambda r: mean("dl", r))
    p_worst = mean("dl", worst) <= 3.779
    p_s3 = d_s3 < 0 and np.percentile(dr_s3, 97.5) < 0
    verdict = "KILL" if (k1 or k2) else ("PASS" if (p_worst and p_s3) else "PARTIAL")
    gm = lambda rows: float(np.mean([gate[r].mean() for r in rows]))  # noqa: E731
    w("## 5. What it learned (read; numbers from the tables above)\n")
    d_clean, dr_clean = diff("dl", C, ["clean"])
    w(f"- **In distribution it helps.** On clean, D-lite is {mean('dl', 'clean'):.3f} m against 0.418 for both C+R-CFAR and C+R-GRT ({d_clean:+.3f} [{np.percentile(dr_clean, 2.5):+.3f}, {np.percentile(dr_clean, 97.5):+.3f}]), F@0.5 {mean('dl', 'clean', 'f'):.3f} against {mean(C, 'clean', 'f'):.3f}: "
      "a 3,000-parameter head fitted on 781 held-out clean frames fuses the two radar maps cell by cell and beats both finished columns, which the selector of experiment A (0.418 on clean) cannot do.")
    w(f"- **The gate protects it where the radar is the problem.** Rain rows ({agg('dl', GROUPS['rain'])[0]:.3f} against {agg(C, GROUPS['rain'])[0]:.3f} for C+R-CFAR and {agg(G, GROUPS['rain'])[0]:.3f} for C+R-GRT): the mean gate is {gm(GROUPS['rain']):.2f}, so the output stays at the classical one; "
      f"mud S3-S4 and radar absent stay within 0.06 m of C+R-CFAR (mean gate {gm(['mud_s3', 'mud_s4', 'radar_absent']):.2f}). Without the gate (`ungated`) radar absent is {agg('dlu', GROUPS['radar_absent'])[0]:.3f} against {agg(C, GROUPS['radar_absent'])[0]:.3f} and mud {agg('dlu', GROUPS['mud'])[0]:.3f} against {agg(C, GROUPS['mud'])[0]:.3f}: the gate is what keeps the fallback.")
    w(f"- **But an additive correction is not a switch.** Where the camera fails (night S3-S4, smoke, camera absent) the best action is to follow GRT (C+R-GRT {agg(G, GROUPS['smoke'])[0]:.3f} on smoke against {agg(C, GROUPS['smoke'])[0]:.3f} for C+R-CFAR), and A's hard selector does ({agg('S-ii', GROUPS['smoke'])[0]:.3f}); "
      f"D-lite only moves {agg(C, GROUPS['smoke'])[0] - agg('dl', GROUPS['smoke'])[0]:.2f} m of the {agg(C, GROUPS['smoke'])[0] - agg(G, GROUPS['smoke'])[0]:.2f} m (smoke {agg('dl', GROUPS['smoke'])[0]:.3f}), because a head trained on clean frames, where the two radars tie, learns a mild correction, and the gate scales it by about {gm(GROUPS['smoke']):.2f}. "
      f"The ungated head gets {agg('dlu', GROUPS['smoke'])[0]:.3f} on smoke and the hard gate {agg('dlh', GROUPS['smoke'])[0]:.3f}, still short of the selector. So the 23-row mean ({agg('dl', allr)[0]:.3f}) is about C+R-GRT's ({agg(G, allr)[0]:.3f}) and well above A's selector ({agg('S-ii', allr)[0]:.3f}); the hard-gate variant ({agg('dlh', allr)[0]:.3f}) is the best D-lite variant, ungated {agg('dlu', allr)[0]:.3f}.")
    w("- **Read.** D-lite as specified is killed by condition (ii): it does not beat the free selector. Its one useful finding is the clean-regime gain of a fused correction: a selector between the finished columns gains nothing on clean data, a learned fusion gains 0.04 m there. "
      "That gain is real but small next to the selection gain (the selector's 0.11-0.12 m on the 23-row mean), and it would have to be kept while following GRT where the camera fails; that is what a head trained with degraded or dropped streams (C-lite) is for, not an additive correction trained on clean frames.\n")
    w("## 6. Pre-registered conditions (design section 11), evaluated as written\n")
    w("| condition | value | met |")
    w("|---|---|---|")
    w(f"| Kill (i): clean above C+R-CFAR's clean + 0.02 (0.438) | {clean:.3f} | **{'KILL' if k1 else 'not met'}** |")
    w(f"| Kill (ii): 20-weather-row mean not below A's S-ii with a CI excluding 0 | difference {d_s2w:+.3f} [{np.percentile(dr_s2w, 2.5):+.3f}, {np.percentile(dr_s2w, 97.5):+.3f}] | **{'KILL' if k2 else 'not met'}** |")
    w(f"| Pass: worst of the 21 rows no worse than C+R-CFAR's 3.779 | {mean('dl', worst):.3f} ({worst}) | **{'yes' if p_worst else 'no'}** |")
    w(f"| Pass: 23-row mean below A's S-iii with a CI excluding 0 | difference {d_s3:+.3f} [{np.percentile(dr_s3, 2.5):+.3f}, {np.percentile(dr_s3, 97.5):+.3f}] | **{'yes' if p_s3 else 'no'}** |")
    w(f"\n**Reading: {verdict}** (kill = either kill condition; pass = no kill and both pass lines; otherwise partial). A reading rule, not a test of a claim.\n")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text("\n".join(L) + "\n")
    json.dump({"verdict": verdict, "mean23": {c_: agg(c_, allr)[0] for c_ in cols}, "weather": {c_: agg(c_, weather)[0] for c_ in cols}, "clean": clean, "d_vs_S2_weather": [d_s2w, *np.percentile(dr_s2w, [2.5, 97.5]).tolist()],
               "d_vs_S3": [d_s3, *np.percentile(dr_s3, [2.5, 97.5]).tolist()], "d_vs_C": [float(diff('dl', C, allr)[0]), *np.percentile(diff('dl', C, allr)[1], [2.5, 97.5]).tolist()], "mce": tc["mce"], "mce_ci": [float(lo), float(hi)],
               "worst": [tc["worst"], tc["worst_row"]], "base_checks": base_checks}, open(a.dir / "dlite_summary.json", "w"), indent=1)
    print("written", a.out, "|", verdict)


if __name__ == "__main__":
    main()
