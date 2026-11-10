"""sbev.report_conditions: cell format, n/a cells, fold mean and the seed-1 note, on stub folds (no store, no GPU)."""
import unittest

import numpy as np

from sbev.report_conditions import ROWS, conditions_section, fmt_cell


class Stub:
    """Stands in for sbev.report.Fold: constant per-frame Chamfer per column, 4 blocks, fixed resampling weights."""

    def __init__(self, level: dict) -> None:
        self.cols = {c: 0 for c in level}
        n = 8
        self.data = {(c, r): {"cd": np.full(n, v)} for c, v in level.items() for r in ROWS if not (c == "sbev_c" and r in ("camera_absent", "radar_absent"))}
        self.W = np.random.default_rng(0).multinomial(4, [0.25] * 4, size=50)
        self.bid = np.repeat(np.arange(4), 2)

    def boot(self, series: list) -> np.ndarray:
        vals = np.stack(series)
        s = np.stack([np.bincount(self.bid, v, 4) for v in vals])
        return (self.W @ s.T) / (self.W @ np.bincount(self.bid, None, 4))[:, None]

    def cd(self, c: str, r: str) -> float:
        return float(self.data[(c, r)]["cd"].mean())


class ConditionsTest(unittest.TestCase):
    def test_cell_format(self):
        self.assertEqual(fmt_cell(1.0, np.array([0.5] * 100 + [1.5] * 100)), "1.000 [0.500, 1.500]")

    def test_section(self):
        Fs = {f: Stub({"sbev_grt": 0.5, "sbev_cfar": 0.6, "sbev_c": 0.9}) for f in ("fifth", "central", "ptbreeze")}
        Fs["fifth"] = Stub({"sbev_grt": 0.5, "sbev_cfar": 0.6, "sbev_c": 0.9, "sbev_grt_md": 0.7})
        text = "\n".join(conditions_section(Fs, list(Fs), seed1=False))
        self.assertIn("### Mean over the folds (fifth, central, ptbreeze)", text)
        self.assertEqual(text.count("| clean |"), 4)                 # three folds + the mean
        self.assertIn("| camera_absent | 0.500 [0.500, 0.500] | 0.600 [0.600, 0.600] | n/a |", text)
        mean = text.split("### Mean over the folds")[1]
        self.assertNotIn("MetaBEV", mean)                              # md is not on every fold -> not in the mean table
        self.assertIn("not in this table", text)
        self.assertIn("seed check section above", "\n".join(conditions_section(Fs, list(Fs), seed1=True)))


if __name__ == "__main__":
    unittest.main()
