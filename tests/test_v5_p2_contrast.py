"""scripts/v5_p2_contrast.py combine: the D3 cross-check over the three dev folds from per-fold records, and the markdown (synthetic records, no data)."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

import v5_p2_contrast as P  # noqa: E402
from sbev.common import ROWS21  # noqa: E402


def cell(x: float) -> dict:
    return {sc: {"diff": x, "ci": [x - 0.02, x + 0.02], "a": 0.5 + x, "b": 0.5} for sc in ("S0", "S1", "S2", "S3")}


def record(fold: str, n_worse: int) -> dict:
    rows = {r: ("worse" if i < n_worse else "ok") for i, r in enumerate(ROWS21)}
    d3 = {rule: {r: {"row": v, "scorings": {}} for r, v in rows.items()} for rule in ("max", "min")}
    ap = {col: {"S0": 0.6} for col in ("c", "cr_grt", "cr_cfar", "r_grt", "r_cfar_5")}
    return {"fold": fold, "prior_ap_s0": 0.003, "n_blocks": 10, "d3": d3,
            "rows": {"clean": {"regime": "clean", "ap": ap, "cr_grt-c": cell(0.1), "cr_grt-max(c,r_grt)": cell(0.05), "cr_cfar-c": cell(0.08),
                               "cr_cfar-max(c,r_cfar_5)": cell(0.03), "cr_grt-cr_cfar": cell(0.02)},
                     "camera_absent": {"regime": "one sensor absent", "ap": {"cr_grt": {"S0": 0.3}, "r_grt": {"S0": 0.2}}, "cr_grt-r_grt": cell(0.1)}}}


class Combine(unittest.TestCase):
    def run_with(self, worse: dict) -> dict:
        with tempfile.TemporaryDirectory() as t:
            for f, n in worse.items():
                (Path(t) / f"fold_{f}_s0.json").write_text(json.dumps(record(f, n)))
            res = P.combine(Path(t))
            md = (Path(t) / "phase2_s0.md").read_text()
            self.assertIn("| clean | clean | 0.600 | 0.600 | 0.600 | 0.600 | 0.600 | +0.050 [+0.030, +0.070] (+0.050..+0.050) | +0.030", md)
            self.assertRegex(md, r"\+0\.020 \[\+0\.000, \+0\.040\] \(\+0\.020\.\.\+0\.020\) \| (ok|worse) \|")
            self.assertIn("camera_absent", md)
            return res

    def test_pass_kill_and_incomplete(self):
        self.assertEqual(self.run_with({"fifth": 0, "central": 2, "ptbreeze": 1})["d3"]["verdict"]["verdict"], "PASS")
        self.assertEqual(self.run_with({"fifth": 3, "central": 4, "ptbreeze": 3})["d3"]["verdict"]["verdict"], "KILL")
        self.assertEqual(self.run_with({"fifth": 0, "central": 0})["d3"]["verdict"]["verdict"], "NOT DECIDED")


def cmp_cell(x: float, statement: str) -> dict:
    return {"scorings": cell(x), "primary": {"margin": 0.02, "statement": statement}, "sens_0.01": {"margin": 0.01, "statement": statement},
            "skill": {"ok": True}}


class Registered(unittest.TestCase):
    def test_render(self):
        folds = P.FOLDS
        r = {"d1": {f: {"cell": cmp_cell(0.01, "unresolved"), "radar_used": {"by_column": {"cr_grt": True, "cr_cfar": True}},
                        "gt_source": {"openbox": "unresolved", "voxelnext": "n too small"}} for f in folds},
             "d2": {f: {fam: cmp_cell(0.03, "grt_needed") for fam in P.V.FAMILIES} for f in folds},
             "d3": {"verdict": {"verdict": "NOT DECIDED", "ok_rows": {"fifth": 12}, "worse_rows": {"fifth": 0}}, "sensitivity_min": {"verdict": "NOT DECIDED"}},
             "table_a": {f: {"vru_near": cmp_cell(0.01, "unresolved"), "vehicle_far": cmp_cell(-0.05, "good_enough")} for f in folds}}
        r["d1"]["verdict"] = {"verdict": "NOT DECIDED", "reasons": ["fifth seed 1 missing"]}
        r["d1"]["controls"] = {}
        r["d2"]["verdict"] = {"verdict": "PASS", "grt_needed_families": list(P.V.FAMILIES), "good_enough_families": []}
        with tempfile.TemporaryDirectory() as t:
            (Path(t) / "s.json").write_text(json.dumps(r))
            md = P.registered(Path(t) / "s.json", Path(t) / "s.md")
        self.assertIn("| fifth | +0.010 [-0.010, +0.030] (+0.010..+0.010) | **unresolved** (margin 0.01: unresolved) | True, True | unresolved, n too small |", md)
        self.assertIn("D1 verdict: **NOT DECIDED**; reasons: fifth seed 1 missing. Controls scored: none.", md)
        self.assertIn("D2 verdict: **PASS**", md)
        self.assertIn("| vehicle_far | -0.050", md)
        self.assertEqual(md.count("| night |"), 1)


class Estimate(unittest.TestCase):
    def test_fold_mean(self):
        import numpy as np
        per = {f: {"S0": {"diff": d, "draws": list(np.full(100, d) + np.linspace(-0.01, 0.01, 100))}} for f, d in
               (("fifth", 0.00), ("central", 0.045), ("ptbreeze", 0.03))}
        res = P.estimate_combine(per)
        self.assertAlmostEqual(res["mean"]["S0"]["diff"], 0.025)
        lo, hi = res["mean"]["S0"]["ci"]
        self.assertTrue(0.015 < lo < 0.025 < hi < 0.035)
        self.assertAlmostEqual(res["folds"]["central"]["S0"]["diff"], 0.045)
        md = P.estimate_md(res)
        self.assertIn("| **mean of the folds** | +0.025 [", md)
        self.assertIn("No seed term", md)


if __name__ == "__main__":
    unittest.main()
