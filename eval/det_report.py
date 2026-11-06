"""det-v1 report tables (CPU). Reads results/det_v1/*.json; writes markdown next to them.

  provisional   PROVISIONAL Table 5 (pre-review, pre-audit): AP in [0, 10) m per method, fold and seed on the clean row with block-
                bootstrap CIs; the ranking of methods against the legacy scorer and the A0 footprint-only rescore (Kendall tau, pairwise
                flips); the sensitivity variant with queue items accepted.

  python eval/det_report.py provisional
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from iq1m_paths import DATA  # noqa: E402

OUT = DATA / "results/det_v1"
METHODS = ["r", "c", "ralf_rc", "raa_rc", "l", "ralf_rcl", "raa_rcl"]
NAME = {"r": "R", "c": "C", "ralf_rc": "GRLF (R+C)", "raa_rc": "CAPRA (R+C)", "l": "L (ref)", "ralf_rcl": "GRLF (R+C+L) (ref)", "raa_rcl": "CAPRA (R+C+L) (ref)"}
FOLDS = ["fifth", "central", "ptbreeze"]


def kendall(a: dict, b: dict) -> tuple:
    """Kendall tau and number of discordant pairs between two {method: score} maps over their common methods."""
    ks = sorted(set(a) & set(b))
    conc = disc = 0
    flips = []
    for x, y in itertools.combinations(ks, 2):
        s = (a[x] - a[y]) * (b[x] - b[y])
        if s > 0:
            conc += 1
        elif s < 0:
            disc += 1
            flips.append(f"{x}/{y}")
    n = conc + disc
    return ((conc - disc) / n if n else None), disc, flips


def cmd_provisional(a) -> None:
    prov = json.load(open(OUT / "interim_provisional_ignore.json"))
    acc = json.load(open(OUT / "interim_provisional_accept.json"))
    a0 = {r["run"]: r for r in json.load(open(OUT / "a0_legacy_footprint.json"))["runs"]}
    pa = {f["fold"]: f for f in prov["folds"]}
    aa = {f["fold"]: f for f in acc["folds"]}
    L = ["# Table 5, PROVISIONAL (pre-review, pre-audit)", "",
         "Not a result. Working det-v1 labels before Po-Lin's queue, Yihao's second rating and the audits: Claude `high` answers accepted; "
         "the 674 queue items (non-`high` VRU within 10 m) are ignore regions; uncertain teacher boxes elsewhere are ignore regions; uncertain "
         "VoxelNeXt candidates are dropped (§2.3, S0). Heads are the stored Protocol v3 item-11 heads, trained on OpenBox: **not independent** (§3.7). "
         "Clean row, label rows only, AP in [0, 10) m, 95 % 10 s block bootstrap (2,000). `(ref)` = reference only on clean rows (rule 1).", ""]
    for g, gname in (("vru", "VRU"), ("vehicle", "Vehicle")):
        L += [f"## {gname} AP, [0, 10) m, clean", "", "| method | " + " | ".join(f"{f} s0 | {f} s1" for f in FOLDS) + " |",
              "|---|" + "---|" * (2 * len(FOLDS))]
        for m in METHODS:
            cells = []
            for f in FOLDS:
                for s in (0, 1):
                    run = pa[f]["runs"].get(f"head_{m}_{f}_s{s}")
                    v = run["rows"].get("clean") if run else None
                    if not v:
                        cells.append("–")
                        continue
                    ci = v.get(f"S0/near/{g}/ci")
                    cells.append(f"{v[f'S0/near/{g}/ap']:.3f} [{ci[0]:.2f}, {ci[1]:.2f}]" if ci else f"{v[f'S0/near/{g}/ap']:.3f}")
            L.append(f"| {NAME[m]} | " + " | ".join(cells) + " |")
        L.append("")
        n = {f: pa[f]["runs"].get(f"head_r_{f}_s0", {}).get("rows", {}).get("clean", {}).get(f"S0/near/{g}/n") for f in FOLDS}
        L += [f"Counted {gname} boxes in [0, 10) m: " + ", ".join(f"{f} {int(v) if v else '–'}" for f, v in n.items()) + ".", ""]
    L += ["## Ranking against earlier scorers (clean)", "",
          "Methods ranked by AP. Legacy = stored item-11 AP (raw OpenBox teacher, centre 1 / 2 m, every candidate, all ranges). "
          "A0 = footprint matching on the raw teacher, [0, 10) m. Provisional = this page. Accept = the 674 queue items counted with Claude's label. "
          "Kendall tau over the methods present; flips = discordant pairs.", "",
          "| class | fold | seed | provisional vs legacy | provisional vs A0 | provisional vs accept | top method: legacy → A0 → provisional |",
          "|---|---|---|---|---|---|---|"]
    for g in ("vru", "vehicle"):
        rad = {"vru": 1.0, "vehicle": 2.0}[g]
        for f in FOLDS:
            for s in (0, 1):
                P, LG, A, AC = {}, {}, {}, {}
                for m in METHODS:
                    run = f"head_{m}_{f}_s{s}"
                    if run not in pa[f]["runs"] or "clean" not in pa[f]["runs"][run]["rows"]:
                        continue
                    P[m] = pa[f]["runs"][run]["rows"]["clean"][f"S0/near/{g}/ap"]
                    AC[m] = aa[f]["runs"][run]["rows"]["clean"][f"S0/near/{g}/ap"]
                    LG[m] = json.load(open(DATA / "results/det3d" / f"{run}.json"))["test"]["clean"]["head"][g][f"AP@{rad}"]
                    A[m] = a0[run]["rows"]["clean"][f"det_v1/near/{g}"]["ap"]
                t1, d1, f1 = kendall(P, LG)
                t2, d2, _ = kendall(P, A)
                t3, d3, _ = kendall(P, AC)
                top = lambda d: NAME[max(d, key=d.get)] if d else "–"
                L.append(f"| {g} | {f} | {s} | τ {t1:.2f}, {d1} flips | τ {t2:.2f}, {d2} flips | τ {t3:.2f}, {d3} flips | {top(LG)} → {top(A)} → {top(P)} |")
    L += ["", "## Sensitivity: queue items accepted (Claude's label), VRU AP [0, 10) m, clean, point values", "",
          "| method | " + " | ".join(f"{f} s0 | {f} s1" for f in FOLDS) + " |", "|---|" + "---|" * (2 * len(FOLDS))]
    for m in METHODS:
        cells = []
        for f in FOLDS:
            for s in (0, 1):
                run = aa[f]["runs"].get(f"head_{m}_{f}_s{s}")
                v = run["rows"].get("clean") if run else None
                cells.append(f"{v['S0/near/vru/ap']:.3f}" if v else "–")
        L.append(f"| {NAME[m]} | " + " | ".join(cells) + " |")
    L += ["", "## Controls", ""]
    for f in FOLDS:
        p = pa[f]["prior"]
        L.append(f"- {f}: prior detector AP [0, 10) m VRU {p['near/vru/ap']:.3f}, vehicle {p['near/vehicle/ap']:.3f} (K {p['k']}, {p['val_frames']} validation frames); "
                 f"D7 pair check {pa[f]['pair_check']}")
    (OUT / "provisional_table5.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=["provisional"])
    a = ap.parse_args()
    {"provisional": cmd_provisional}[a.cmd](a)


if __name__ == "__main__":
    main()
