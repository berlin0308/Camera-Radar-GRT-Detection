"""R-tok over seeds (docs/designs/r-tok.md §5): reads rtok_report_<fold>_s<seed>.json for each seed, writes rtok_report_seeds.md.

Per seed: AP and the pre-registered label of every paired difference (eval/rtok_report.py's `outcome`). Across seeds: the mean AP and the
mean paired difference (descriptive, no CI: each seed's bootstrap covers frame sampling only), the seed spread, and whether each label is
the same on every seed. A claim needs its label on every fold, under S0 to S3, on every seed.

  IQ1M_DATA=<root>/data_s4 python eval/rtok_seeds.py --seeds 0 1    # the R-tok results live under the stride-4 root
"""
import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from eval.rtok_report import CLASSES, COMPARISONS, FOLDS, NAMES, OUT, outcome  # noqa: E402

METHODS = ["rtok", "rlogits", "rmap", "prior"]
SCORINGS = ["S0", "S1", "S2", "S3"]


def kind(label: str) -> str:
    return label.split(" ")[0]


def report(reps: dict, seeds: list) -> list:
    """reps[seed][fold] = the per-fold JSON. Returns the markdown lines."""
    if any(r["provisional"] for s in seeds for r in reps[s].values()):
        raise SystemExit("provisional labels in a seed report: not a result")
    sl = ", ".join(str(s) for s in seeds)
    L = [f"# R-tok and controls, seeds {sl}", "",
         "Labels: det-gt-v1-dev (frozen). AP in [0, 10) m, clean, 95 % 10 s block bootstrap per seed. Radar only (rule 1 does not apply). "
         "Means over seeds are descriptive (no CI); each seed's CI covers frame sampling only.", "",
         "## AP (S0) per seed, mean and spread", "",
         "| fold | class | method | " + " | ".join(f"s{s}" for s in seeds) + " | mean | max − min |", "|---|---|---|" + "---|" * (len(seeds) + 2)]
    for f in FOLDS:
        for g in CLASSES:
            for m in METHODS:
                rs = [reps[s][f]["scorings"]["S0"]["ap_near"][f"{m}/{g}"] for s in seeds]
                aps = [r["ap"] for r in rs]
                cells = [f"{r['ap']:.3f} [{r['ci'][0]:.2f}, {r['ci'][1]:.2f}]" for r in rs]
                L.append(f"| {f} | {g} | {NAMES[m]} | " + " | ".join(cells) + f" | {sum(aps) / len(aps):.3f} | {max(aps) - min(aps):.3f} |")
    L += ["", "## Paired AP difference (S0) per seed, with the pre-registered label", "",
          "| comparison | class | fold | " + " | ".join(f"s{s}" for s in seeds) + " | mean | same label on every seed |", "|---|---|---|" + "---|" * (len(seeds) + 2)]
    for x, y, why in COMPARISONS:
        for g in CLASSES:
            for f in FOLDS:
                ds = [reps[s][f]["scorings"]["S0"]["paired"][f"{x} - {y} / {g}"] for s in seeds]
                labels = [outcome(d["ci"]) for d in ds]
                cells = [f"{d['diff']:+.3f} [{d['ci'][0]:+.2f}, {d['ci'][1]:+.2f}] {lab}" for d, lab in zip(ds, labels)]
                same = len({kind(lab) for lab in labels}) == 1
                L.append(f"| {NAMES[x]} − {NAMES[y]} ({why}) | {g} | {f} | " + " | ".join(cells)
                         + f" | {sum(d['diff'] for d in ds) / len(ds):+.3f} | {'yes, ' + kind(labels[0]) if same else 'no'} |")
    L += ["", "## Claim labels on every fold, scoring and seed", "", "| comparison | class | labels (fold × S0–S3 × seed) | holds |", "|---|---|---|---|"]
    for x, y, _ in COMPARISONS[:2]:
        for g in CLASSES:
            ks = [kind(outcome(reps[s][f]["scorings"][sc]["paired"][f"{x} - {y} / {g}"]["ci"])) for s in seeds for f in FOLDS for sc in SCORINGS]
            counts = ", ".join(f"{k} {ks.count(k)}" for k in ("better", "worse", "unresolved") if ks.count(k))
            L.append(f"| {NAMES[x]} − {NAMES[y]} | {g} | {counts} (of {len(ks)}) | {'yes' if set(ks) == {'better'} else 'no'} |")
    L += ["", "## Kill criterion per seed (S0: R-tok − R-map `unresolved` or `worse` on every fold of a class)", "", "| seed | class | R-tok − R-map labels | kill criterion |", "|---|---|---|---|"]
    for s in seeds:
        for g in CLASSES:
            ks = [kind(outcome(reps[s][f]["scorings"]["S0"]["paired"][f"rtok - rmap / {g}"]["ci"])) for f in FOLDS]
            L.append(f"| {s} | {g} | {', '.join(ks)} | {'FIRED: R-tok does not beat the occupancy-map head' if 'better' not in ks else 'passed'} |")
    return L


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    a = ap.parse_args()
    reps = {s: {f: json.load(open(OUT / f"rtok_report_{f}_s{s}.json")) for f in FOLDS} for s in a.seeds}
    L = report(reps, a.seeds)
    (OUT / "rtok_report_seeds.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
