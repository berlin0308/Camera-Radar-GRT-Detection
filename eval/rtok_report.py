"""R-tok report (docs/designs/r-tok.md §5): reads results/det_v1/rtok/rtok_report_<fold>_s<seed>.json, writes rtok_report_s<seed>.md.

Every comparison is labelled by the rule pre-registered in the design: `better` if the 95 % paired block-bootstrap CI of the AP difference
is above 0, `worse` if below 0, else `unresolved` with the CI half-width (the smallest difference this fold could resolve). Unresolved is
never read as "no difference". A claim needs the label on every fold, under S0 and the three sensitivity scorings.

  python eval/rtok_report.py --seed 0
"""
import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from iq1m_paths import DATA  # noqa: E402

OUT = DATA / "results/det_v1/rtok"
FOLDS = ["fifth", "central", "ptbreeze"]
CLASSES = ["vru", "vehicle"]
COMPARISONS = [("rtok", "rlogits", "claim: the information the occupancy output drops"), ("rtok", "rmap", "kill criterion: vs the occupancy-map head"),
               ("rlogits", "rmap", "same trunk on logits vs the R head"), ("rtok", "prior", "above the no-sensor prior"),
               ("rmap", "prior", "R head above the prior")]
NAMES = {"rtok": "R-tok", "rlogits": "R-logits", "rmap": "R-map", "prior": "prior"}


def outcome(ci: list) -> str:
    """The pre-registered label of a paired difference from its 95 % CI."""
    if ci[0] > 0:
        return "better"
    if ci[1] < 0:
        return "worse"
    return f"unresolved (±{(ci[1] - ci[0]) / 2:.2f})"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    reps = {f: json.load(open(OUT / f"rtok_report_{f}_s{a.seed}.json")) for f in FOLDS}
    prov = any(r["provisional"] for r in reps.values())
    L = [f"# R-tok and controls, seed {a.seed}", "",
         "PROVISIONAL labels: not a result." if prov else "Labels: det-gt-v1-dev (frozen). AP in [0, 10) m, clean, 95 % 10 s block bootstrap. Radar only (rule 1 does not apply).",
         "", "## AP (S0)", "", "| fold | class | R-tok | R-logits | R-map | prior |", "|---|---|---|---|---|---|"]
    for f in FOLDS:
        for g in CLASSES:
            cells = []
            for m in ("rtok", "rlogits", "rmap", "prior"):
                r = reps[f]["scorings"]["S0"]["ap_near"][f"{m}/{g}"]
                cells.append(f"{r['ap']:.3f} [{r['ci'][0]:.2f}, {r['ci'][1]:.2f}]")
            L.append(f"| {f} | {g} | " + " | ".join(cells) + " |")
    L += ["", "## Paired AP difference (S0), with the pre-registered label", "", "| comparison | class | " + " | ".join(FOLDS) + " |", "|---|---|" + "---|" * len(FOLDS)]
    for x, y, why in COMPARISONS:
        for g in CLASSES:
            cells = []
            for f in FOLDS:
                d = reps[f]["scorings"]["S0"]["paired"][f"{x} - {y} / {g}"]
                cells.append(f"{d['diff']:+.3f} [{d['ci'][0]:+.2f}, {d['ci'][1]:+.2f}] {outcome(d['ci'])}")
            L.append(f"| {NAMES[x]} − {NAMES[y]} ({why}) | {g} | " + " | ".join(cells) + " |")
    L += ["", "## Labels under the sensitivity scorings (S1 occluded counted, S2 removed as ignore, S3 unresolved candidates as ignore)", "",
          "| comparison | class | fold | S0 | S1 | S2 | S3 |", "|---|---|---|---|---|---|---|"]
    for x, y, _ in COMPARISONS[:2]:
        for g in CLASSES:
            for f in FOLDS:
                cells = [outcome(reps[f]["scorings"][sc]["paired"][f"{x} - {y} / {g}"]["ci"]).split(" ")[0] for sc in ("S0", "S1", "S2", "S3")]
                L.append(f"| {NAMES[x]} − {NAMES[y]} | {g} | {f} | " + " | ".join(cells) + " |")
    L += ["", "Selected NMS radius and prior K per class are in the per-fold JSON. One seed: the bootstrap covers frame sampling, not head-training variance."]
    (OUT / f"rtok_report_s{a.seed}.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
