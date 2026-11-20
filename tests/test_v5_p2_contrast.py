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


if __name__ == "__main__":
    unittest.main()
