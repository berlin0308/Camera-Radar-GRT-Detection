"""sbev.report_conditions: cell format, n/a cells, fold mean and the seed-1 note, on stub folds (no store, no GPU)."""
import unittest

import numpy as np

from sbev.report_conditions import ROWS, agreement, conditions_section, diff_draws, fmt_cell, fmt_diff, paired_f_section, paired_section


class Stub:
    """Stands in for sbev.report.Fold: constant per-frame Chamfer per column, 4 blocks, fixed resampling weights."""

    def __init__(self, level: dict) -> None:
        self.cols = {c: 0 for c in level}
        n = 8
        self.data = {(c, r): {"cd": np.full(n, v), "f": np.full(n, 1 - v)} for c, v in level.items() for r in ROWS if not (c == "sbev_c" and r in ("camera_absent", "radar_absent"))}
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
        self.assertEqual(text.count("| clean |"), 7)                 # three folds + the mean + the paired Chamfer and F tables + the agreement table
        self.assertIn("| camera_absent | 0.500 [0.500, 0.500] | 0.600 [0.600, 0.600] | n/a |", text)
        mean = text.split("### Mean over the folds")[1]
        self.assertNotIn("MetaBEV", mean)                              # md is not on every fold -> not in the mean table
        self.assertIn("not in this table", text)
        self.assertIn("seed check section above", "\n".join(conditions_section(Fs, list(Fs), seed1=True)))


class PairedTest(unittest.TestCase):
    def folds(self):
        Fs = {f: Stub({"sbev_grt": 0.5, "sbev_cfar": 0.6, "sbev_c": 0.9}) for f in ("fifth", "central", "ptbreeze")}
        for F in Fs.values():                                            # night_s1: GRT better in two blocks, worse in the other two (mean 0)
            F.data[("sbev_grt", "night_s1")]["cd"] = np.array([0.45] * 4 + [0.65] * 4)
            F.data[("sbev_cfar", "night_s1")]["cd"] = np.full(8, 0.55)
        return Fs

    def test_cell_format_and_star(self):
        self.assertEqual(fmt_diff(-0.1, np.array([-0.2] * 50 + [-0.05] * 50)), "-0.100 [-0.200, -0.050]*")
        self.assertEqual(fmt_diff(0.0, np.array([-0.1] * 50 + [0.1] * 50)), "+0.000 [-0.100, +0.100]")

    def test_difference_is_paired_and_signed(self):
        mean, draws = diff_draws(self.folds()["fifth"], "sbev_grt", "sbev_cfar")
        self.assertAlmostEqual(mean["clean"], -0.1)
        self.assertEqual(float(draws["clean"].min()), float(draws["clean"].max()))      # constant difference: no spread, whatever the resampling
        self.assertIn("camera_absent", mean)

    def test_section_rows_columns_and_mean(self):
        Fs = self.folds()
        text = "\n".join(paired_section(Fs, list(Fs)))
        self.assertIn("| row | fifth | central | ptbreeze | mean over the folds |", text)
        self.assertIn("| clean | -0.100 [-0.100, -0.100]* | -0.100 [-0.100, -0.100]* | -0.100 [-0.100, -0.100]* | -0.100 [-0.100, -0.100]* |", text)
        self.assertEqual(text.count("| camera_absent |"), 1)
        self.assertEqual(text.count("| radar_absent |"), 1)
        night = [l for l in text.splitlines() if l.startswith("| night_s1 |")][0]
        self.assertNotIn("*", night.split("|")[2])                       # a CI that includes 0 is not starred
        self.assertIn("Cells whose CI excludes 0:", text)

    def test_in_conditions_section_only_with_both_columns_on_all_folds(self):
        Fs = self.folds()
        self.assertIn("## Paired difference", "\n".join(conditions_section(Fs, list(Fs), seed1=False)))
        del Fs["central"].cols["sbev_cfar"]
        self.assertNotIn("## Paired difference", "\n".join(conditions_section(Fs, list(Fs), seed1=False)))



class PairedFTest(unittest.TestCase):
    """F@0.5 differences and metric agreement (added after the readout, 2026-11-11)."""
    folds = PairedTest.folds

    def test_f_difference_uses_f(self):
        mean, draws = diff_draws(self.folds()["fifth"], "sbev_grt", "sbev_cfar", "f")
        self.assertAlmostEqual(mean["clean"], 0.1)                       # stub F = 1 - Chamfer: GRT 0.5, CFAR 0.4

    def test_agreement_kinds(self):
        lo, hi, zero = np.full(10, -0.1), np.full(10, 0.1), np.array([-0.1] * 5 + [0.1] * 5)
        self.assertEqual(agreement(lo, hi), "agree")                     # Chamfer a - b < 0 and F a - b > 0: both favour a
        self.assertEqual(agreement(lo, lo), "disagree")
        self.assertEqual(agreement(lo, zero), "Chamfer only")
        self.assertEqual(agreement(zero, hi), "F only")
        self.assertEqual(agreement(zero, zero), "neither")

    def test_f_section(self):
        Fs = self.folds()
        F = Fs["fifth"]
        F.data[("sbev_grt", "rain_s1")]["f"] = np.full(8, 0.3)            # F favours CFAR (0.4), Chamfer favours GRT (0.5 < 0.6): a disagreement
        text = "\n".join(paired_f_section(Fs, list(Fs)))
        self.assertIn("added after readout (2026-11-11)", text)
        self.assertIn("| clean | +0.100 [+0.100, +0.100]* |", text)
        self.assertIn("**disagree** (Chamfer: C+R-GRT, F: C+R-CFAR)", text)
        self.assertIn("Fold cells where the metrics disagree: fifth rain_s1.", text)
        self.assertIn("disagree 1,", text)
        self.assertIn("Chamfer lower is better, F@0.5 higher is better", text)

if __name__ == "__main__":
    unittest.main()
