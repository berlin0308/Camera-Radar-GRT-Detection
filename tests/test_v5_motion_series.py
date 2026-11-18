"""scripts/v5_motion_series.py: the H_M word rule (eligible folds only, S0 to S3 must agree) and the comparison with the exploratory run, on synthetic
records. CPU only, no data."""
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

import v5_motion_series as M  # noqa: E402


def dm(words, point=0.3):
    return {"did_m": point, "ci": [point - 0.1, point + 0.1], "words": words, "eligible": words != "descriptive", "claim": False}


def pair(mov, stp, did, h_m=None):
    sc = lambda v: {s: {"diff": v, "ci": [v - 0.1, v + 0.1]} for s in M.V.SCORINGS}
    return {"moving": {"status": "scored", "scorings": sc(mov), "primary": {"statement": "unresolved"}},
            "stopped": {"status": "n too small", "scorings": sc(stp)}, "did_m": {s: dm("contradicted", did) for s in M.V.SCORINGS}, "h_m": h_m}


class HMTest(unittest.TestCase):
    def test_words_need_eligibility_and_agreement(self):
        same = {s: dm("contradicted") for s in M.V.SCORINGS}
        self.assertEqual(M.h_m(same, True), "contradicted")
        self.assertEqual(M.h_m(same, False), "descriptive (ineligible)")
        mixed = {**same, "S2": dm("unresolved")}
        self.assertEqual(M.h_m(mixed, True), "unresolved (scorings differ)")


class CompareTest(unittest.TestCase):
    def test_lists_moves_over_002_and_word_changes(self):
        cell = lambda p, el: {"eligible": el, "pairs": {"cr_grt-cr_cfar": p}}
        R, E = {}, {}
        for f in M.COLS:
            for rd, erd in (("auto", "auto"), ("motion", "v5")):
                for g in M.GROUPS:
                    R.setdefault(f, {}).setdefault(rd, {})[g] = cell(pair(0.10, -0.20, 0.30, "contradicted"), True)
                    E.setdefault(f, {}).setdefault(erd, {})[g] = {"eligible": True, "pairs": {"cr_grt-cr_cfar": {
                        "moving": [0.11, 0, 0], "stopped": [-0.20, 0, 0], "did_m": dm("contradicted", 0.31)}}}
        self.assertEqual(M.compare(R, E), [])                                         # moves of 0.01 are not listed
        E["fifth"]["v5"]["vru"]["pairs"]["cr_grt-cr_cfar"]["stopped"][0] = -0.26
        E["fifth"]["v5"]["vru"]["pairs"]["cr_grt-cr_cfar"]["did_m"]["words"] = "unresolved"
        rows = M.compare(R, E)
        self.assertEqual([r[3] for r in rows], ["cr_grt-cr_cfar stopped", "cr_grt-cr_cfar H_M words"])
        self.assertEqual(rows[0][:3], ["fifth", "motion", "vru"])


if __name__ == "__main__":
    unittest.main()
