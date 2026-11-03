"""Claim-1 report for a fusion run (plan 2026-10-06): C+R against both single sensors in clean + S1-S3.

  python eval/claim_report.py --run avail_resid_v1 --ref avail_gated_v1 [--ref2 avail_resid_v1]
Criteria fixed 10/06 (fifth, validation thresholds):
  1. C+R <= min(R alone, C alone) in >= 15 of the 16 clean + S1-S3 rows; C+R <= R where the camera is dark (night S1-S3)
  2. C+L+R rows of the 10/03 criterion 4 within +3% of `--ref`
  3. (with --ref2 = run A, for run B) smoke S2 / S3 C+L+R lower than run A; clean / rain / snow C+L+R within +3%
  4. reported, not targets: S4 rows; mean C+R over the 21 clean + condition x level rows vs picking the best single
     sensor per row (the "rule-based selection" bar of docs/paper-goal.md; an oracle, not a rule)
--rows (P0.1, 10/07) adds a row-set table, means and medians, with an empty-map row (nrdk on_empty = 64 bins):
  16 = clean + S1-S3 (trained), 21 = clean + S1-S4 (default, the sentence above), 21nomud = 21 without mud S3 / S4.
Single sensors: R = GRT radar at its validation threshold (t_*), C = trained camera (tc_*), from
results/sweep/single_<trace>.json. Writes results/sweep/claim_report_<run>.md.
"""
import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402

from iq1m_paths import DATA  # noqa: E402

CONDS = ["night", "rain", "snow", "smoke", "mud"]


def rows(levels):
    return [("clean", 0)] + [(c, l) for c in CONDS for l in levels]


ROW_SETS = {"16": rows([1, 2, 3]), "21": rows([1, 2, 3, 4]),
            "21nomud": [r for r in rows([1, 2, 3, 4]) if r not in (("mud", 3), ("mud", 4))]}


def scen(c, l):
    return "clean" if l == 0 else f"{c}_s{l}"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--run", required=True)
    p.add_argument("--ref", default="avail_gated_v1")
    p.add_argument("--ref2", help="run A, when --run is run B")
    p.add_argument("--fold", default="fifth")
    p.add_argument("--trace", default="outdoor/fifth")
    p.add_argument("--rows", nargs="+", default=["21"], choices=list(ROW_SETS))
    args = p.parse_args()
    load = lambda r: json.load(open(DATA / "results/fusion" / r / f"fold_{args.fold}/test_summary.json"))["test"]  # noqa: E731
    new, ref = load(args.run), load(args.ref)
    single = json.load(open(DATA / "results/sweep" / f"single_{args.trace.replace('/', '_')}.json"))
    m = lambda d, k, stat="mean_m": d[k][stat] if k in d else float("nan")  # noqa: E731

    def r_alone(c, l, stat="mean_m"):  # night leaves the radar untouched (augmented night R = clean by construction)
        return m(single, "R/t_" + ("clean" if c in ("clean", "night") else scen(c, l)), stat)

    def c_alone(c, l, stat="mean_m"):
        return m(single, "C/tc_" + scen(c, l), stat)

    out = [f"# Claim report, run `{args.run}` (reference `{args.ref}`), fold `{args.fold}`\n",
           "## 1. C+R vs both single sensors, clean + S1–S3\n",
           f"| row | R | C | C+R `{args.ref}` | **C+R `{args.run}`** | ≤ min(R, C) |", "|---|---|---|---|---|---|"]
    ok = 0
    dark_ok = True
    for c, l in rows([1, 2, 3]):
        s = scen(c, l)
        v, best = m(new, f"{s}/CR"), min(r_alone(c, l), c_alone(c, l))
        good = v <= best
        ok += good
        if c == "night":
            dark_ok &= v <= r_alone(c, l)
        out.append(f"| {s} | {r_alone(c, l):.3f} | {c_alone(c, l):.3f} | {m(ref, s + '/CR'):.3f} | {v:.3f} | "
                   f"{'yes' if good else f'**no** ({v / best - 1:+.0%})'} |")
    out.append(f"\n**{ok} of 16 rows** (criterion: ≥ 15); C+R ≤ R at night S1–S3: **{'yes' if dark_ok else 'no'}**.\n")

    out += ["## 2. C+L+R, no regression vs the reference (+3%)\n", f"| row | `{args.ref}` | `{args.run}` | pass |", "|---|---|---|---|"]
    n2 = 0
    keep = ["clean", "rain_s1", "rain_s2", "rain_s3", "snow_s1", "snow_s2", "snow_s3", "lsector_s2", "lsector_s3", "lidar_dropout"]
    for s in keep:
        a, b = m(ref, f"{s}/CLR"), m(new, f"{s}/CLR")
        good = b <= 1.03 * a
        n2 += good
        note = "" if good or b - a >= 0.005 else " (by < 5 mm, oracle-level row)"
        out.append(f"| {s} | {a:.3f} | {b:.3f} | {'yes' if good else '**no**' + note} |")
    out.append(f"\n**{n2} of {len(keep)}** (strict +3%; rows with clean LiDAR sit at ~5 mm, where a few mm exceed 3%).\n")

    if args.ref2:
        a_run = load(args.ref2)
        out += [f"## 3. Filter: `{args.run}` vs `{args.ref2}` (C+L+R)\n", f"| row | `{args.ref2}` | `{args.run}` | criterion | pass |", "|---|---|---|---|---|"]
        for s in ["smoke_s2", "smoke_s3"]:
            a, b = m(a_run, f"{s}/CLR"), m(new, f"{s}/CLR")
            out.append(f"| {s} | {a:.3f} | {b:.3f} | lower | {'yes' if b < a else '**no**'} |")
        for s in ["clean", "rain_s1", "rain_s2", "rain_s3", "snow_s1", "snow_s2", "snow_s3"]:
            a, b = m(a_run, f"{s}/CLR"), m(new, f"{s}/CLR")
            out.append(f"| {s} | {a:.3f} | {b:.3f} | +3% | {'yes' if b <= 1.03 * a else '**no**' + (' (< 5 mm)' if b - a < 0.005 else '')} |")
        out.append("")

    out += ["## 4. Reported: S4 rows and rule-based selection\n", f"| row | R | C | C+R `{args.ref}` | C+R `{args.run}` | C+L+R `{args.ref}` | C+L+R `{args.run}` |",
            "|---|---|---|---|---|---|---|"]
    for c in CONDS:
        s = scen(c, 4)
        out.append(f"| {s} | {r_alone(c, 4):.3f} | {c_alone(c, 4):.3f} | {m(ref, s + '/CR'):.3f} | {m(new, s + '/CR'):.3f} | "
                   f"{m(ref, s + '/CLR'):.3f} | {m(new, s + '/CLR'):.3f} |")
    all_rows = rows([1, 2, 3, 4])
    sel = np.mean([min(r_alone(c, l), c_alone(c, l)) for c, l in all_rows])
    out.append(f"\nMean over the {len(all_rows)} condition × level rows: C+R `{args.run}` "
               f"**{np.mean([m(new, scen(c, l) + '/CR') for c, l in all_rows]):.3f}**, `{args.ref}` "
               f"{np.mean([m(ref, scen(c, l) + '/CR') for c, l in all_rows]):.3f}; best single sensor per row {sel:.3f}; "
               f"radar always {np.mean([r_alone(c, l) for c, l in all_rows]):.3f}; camera always "
               f"{np.mean([c_alone(c, l) for c, l in all_rows]):.3f}.")
    rj = DATA / "iq1m" / args.trace / "radar/radar.json"
    if not rj.exists():  # fold-level --trace (ptbreeze): the range resolution is the same on every trace
        rj = next((DATA / "iq1m").glob("*/*/radar/radar.json"))
    empty = 64 * json.load(open(rj))["range_resolution"]
    out += ["", "### Row sets (mean over rows of the per-row frame means / of the per-row frame medians)\n",
            f"| rows | n | C+R `{args.run}` | C+R `{args.ref}` | best single per row (oracle) | radar always | camera always | empty map |",
            "|---|---|---|---|---|---|---|---|"]
    for name in args.rows:
        rs = ROW_SETS[name]
        agg = {st: [np.mean(v) for v in ([m(new, scen(c, l) + "/CR", st) for c, l in rs],
                                          [m(ref, scen(c, l) + "/CR", st) for c, l in rs],
                                          [min(r_alone(c, l, st), c_alone(c, l, st)) for c, l in rs],
                                          [r_alone(c, l, st) for c, l in rs], [c_alone(c, l, st) for c, l in rs])]
               for st in ("mean_m", "median_m")}
        out.append(f"| {name} | {len(rs)} | " + " | ".join(f"{a:.3f} / {b:.3f}" for a, b in zip(agg['mean_m'], agg['median_m']))
                   + f" | {empty:.2f} |")
    t16 = ROW_SETS["16"]
    cr16 = np.mean([m(new, scen(c, l) + "/CR") for c, l in t16])
    sel16 = np.mean([min(r_alone(c, l), c_alone(c, l)) for c, l in t16])
    hold = [(c, l) for c, l in t16 if (c, l) in (("night", 3), ("smoke", 2), ("smoke", 3))]
    hold_ok = all(m(new, scen(c, l) + "/CR") <= r_alone(c, l) for c, l in hold)
    out.append(f"\nClaim 1 of the paper bar on the 16 trained rows: mean C+R {cr16:.3f} vs per-row best single sensor "
               f"{sel16:.3f} ({cr16 / sel16 - 1:+.1%}) → below: **{'yes' if cr16 < sel16 else 'no'}**; C+R ≤ R on the trained "
               f"hold rows (night S3, smoke S2, smoke S3): **{'yes' if hold_ok else 'no'}**; "
               f"**claim 1 met on the 16 trained rows: {'yes' if cr16 < sel16 and hold_ok else 'no'}** "
               "(\"clearly\" needs the CIs of eval/bootstrap_ci.py).")
    path = DATA / "results/sweep" / f"claim_report_{args.run}.md"
    path.write_text("\n".join(out) + "\n")
    print("\n".join(out))
    print("->", path)


if __name__ == "__main__":
    main()
