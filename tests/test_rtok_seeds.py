"""eval/rtok_seeds.py: per-seed labels, means, and the every-seed claim check, on synthetic per-fold reports."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval import rtok_seeds as RS  # noqa: E402


def fake(shift: float, ptb_rmap_ci=(0.04, 0.10)) -> dict:
    """One seed: R-tok − R-map better everywhere except a chosen CI on ptbreeze vehicle."""
    reps = {}
    for f in RS.FOLDS:
        sc = {}
        for s in RS.SCORINGS:
            ap = {f"{m}/{g}": {"ap": 0.5 + shift, "ci": [0.4, 0.6]} for m in RS.METHODS for g in RS.CLASSES}
            paired = {f"{x} - {y} / {g}": {"diff": 0.1 + shift, "ci": [0.05, 0.15]} for x, y, _ in RS.COMPARISONS for g in RS.CLASSES}
            if f == "ptbreeze":
                paired["rtok - rmap / vehicle"] = {"diff": 0.07, "ci": list(ptb_rmap_ci)}
            sc[s] = {"ap_near": ap, "paired": paired}
        reps[f] = {"provisional": False, "scorings": sc}
    return reps


class RtokSeedsTest(unittest.TestCase):
    def test_labels_hold_on_both_seeds(self):
        text = "\n".join(RS.report({0: fake(0.0), 1: fake(0.02)}, [0, 1]))
        self.assertIn("| R-tok − R-map | vehicle | better 24 (of 24) | yes |", text)
        self.assertIn("| 0.510 | 0.020 |", text)                       # mean AP and spread
        self.assertIn("yes, better", text)
        self.assertIn("| 1 | vehicle | better, better, better | passed |", text)

    def test_the_kill_criterion_fires_when_no_fold_is_better(self):
        reps = fake(0.0)
        for f in RS.FOLDS:
            reps[f]["scorings"]["S0"]["paired"]["rtok - rmap / vru"] = {"diff": 0.0, "ci": [-0.05, 0.05]}
        self.assertIn("| 0 | vru | unresolved, unresolved, unresolved | FIRED", "\n".join(RS.report({0: reps}, [0])))

    def test_one_unresolved_seed_breaks_the_claim(self):
        text = "\n".join(RS.report({0: fake(0.0), 1: fake(0.0, ptb_rmap_ci=(-0.01, 0.15))}, [0, 1]))
        self.assertIn("| R-tok − R-map | vehicle | better 20, unresolved 4 (of 24) | no |", text)
        row = [l for l in text.splitlines() if l.startswith("| R-tok − R-map (kill") and "| vehicle | ptbreeze |" in l][0]
        self.assertTrue(row.endswith("| no |"), row)

    def test_provisional_labels_refuse(self):
        reps = fake(0.0)
        reps["fifth"]["provisional"] = True
        with self.assertRaises(SystemExit):
            RS.report({0: reps}, [0])


if __name__ == "__main__":
    unittest.main()
