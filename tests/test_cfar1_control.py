"""sbev.cfar1_control on a stub fold (no store, no GPU): signs, the share of the edge, mCE against a reference, the n/a share."""
import unittest

import numpy as np

from sbev.cfar1_control import compute, markdown
from sbev.common import FAILURE_ROWS, ROWS21


class Stub:
    """Stands in for sbev.report.Fold: constant per-frame Chamfer / F per (column, row), 4 blocks, fixed resampling weights."""

    def __init__(self, level: dict) -> None:
        self.cols = {c: 0 for c in level}
        n = 8
        self.data = {(c, r): {"cd": np.full(n, v), "f": np.full(n, 1.0 - v)} for c, v in level.items() for r in list(ROWS21) + list(FAILURE_ROWS)}
        self.W = np.random.default_rng(0).multinomial(4, [0.25] * 4, size=50)
        self.bid = np.repeat(np.arange(4), 2)

    def boot(self, series: list) -> np.ndarray:
        vals = np.stack(series)
        s = np.stack([np.bincount(self.bid, v, 4) for v in vals])
        return (self.W @ s.T) / (self.W @ np.bincount(self.bid, None, 4))[:, None]

    def ci(self, d):
        return tuple(np.percentile(d, [2.5, 97.5]))

    def cd(self, c, r):
        return float(self.data[(c, r)]["cd"].mean())

    def f(self, c, r):
        return float(self.data[(c, r)]["f"].mean())


class Cfar1Test(unittest.TestCase):
    def setUp(self):
        self.F = Stub({"sbev_cfar": 0.50, "sbev_cfar1": 0.55, "sbev_grt": 0.60})
        self.res = compute(self.F)

    def test_signs_and_values(self):
        d = self.res["rows"]["clean"]
        self.assertAlmostEqual(d["cfar1_minus_cfar5"]["cd"]["diff"], 0.05)       # CFAR-1 worse than CFAR-5
        self.assertAlmostEqual(d["cfar1_minus_grt"]["cd"]["diff"], -0.05)         # but better than GRT
        self.assertAlmostEqual(d["cfar1_minus_cfar5"]["f"]["diff"], -0.05)        # F@0.5 is lower where Chamfer is higher
        self.assertIn("camera_absent", self.res["rows"])

    def test_share_is_half_when_cfar1_is_midway(self):
        s = self.res["share"]["rain"]
        self.assertAlmostEqual(s["share"], 0.5)
        self.assertAlmostEqual(s["edge"], 0.10)

    def test_share_is_none_when_grt_is_better(self):
        for r in ROWS21:
            self.F.data[("sbev_grt", r)]["cd"] = np.full(8, 0.4)
        self.assertIsNone(compute(self.F)["share"]["night"]["share"])

    def test_share_is_none_when_the_edge_has_no_sign(self):
        for r in ROWS21:                      # GRT equals CFAR-5 on the frames' mean, differently in two blocks each way
            self.F.data[("sbev_grt", r)]["cd"] = np.array([0.4] * 4 + [0.6] * 4)
        res = compute(self.F)
        self.assertIsNone(res["share"]["clean"]["share"])
        self.assertIn("no CFAR edge", markdown(res, "fifth"))

    def test_mce_against_reference(self):
        m = self.res["mce"]
        self.assertAlmostEqual(m["cfar1_vs_cfar5"]["mce"], 1.1)
        self.assertAlmostEqual(m["grt_vs_cfar5"]["mce"], 1.2)
        self.assertAlmostEqual(m["cfar1_vs_grt"]["mce"], 0.55 / 0.60)


if __name__ == "__main__":
    unittest.main()
