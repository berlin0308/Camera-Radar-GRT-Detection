"""Pure helpers of eval/deck_figures.py (the figures themselves need the stored data and are checked against the numbers on the slides)."""
import unittest

from eval import deck_figures as D


class LabelTest(unittest.TestCase):
    def test_cell_counts_round_down_like_the_first_version_of_the_figures(self):
        self.assertEqual(D.title("GRT", {"cd": 0.3326, "f": 0.873, "cells": 12659}), "GRT\nCD 0.33 m   F 0.87   12k cells")
        self.assertEqual(D.title("GT", None), "GT")

    def test_gate_table_has_the_31_scored_rows_once(self):
        self.assertEqual(len(D.GATE_ROWS), 31)
        self.assertEqual(len(set(D.GATE_ROWS)), 31)

    def test_hahner_rows_carry_the_rule_11_mark(self):
        self.assertEqual(D.gate_label("hsmoke_s3"), "Hahner S3 †")
        self.assertEqual(D.gate_label("night4_lsector3"), "night S4 + sector S3")
        self.assertTrue(all("†" in D.gate_label(r) for r in D.GATE_ROWS if r.startswith("hsmoke")))

    def test_gate_columns_are_the_seven_of_the_scoreboard(self):
        self.assertEqual([c[0] for c in D.GATE_COLS], ["R|R", "C|C", "L|L", "ralf|CR", "raa_rc|CR", "ralf|CLR", "raa_rcl|CLR"])

    def test_default_run_has_only_figures_that_match_their_originals_or_are_new(self):
        self.assertEqual(set(D.EXACT), {"read", "dense", "t1gate", "stripes"})
        self.assertTrue({"rain", "mudraw", "same", "withcam"}.isdisjoint(set(D.EXACT) | set(D.NEW)))
        self.assertEqual(set(D.NEW), {"latest_lines", "modes", "examples"})

    def test_every_figure_name_is_registered(self):
        self.assertEqual(set(D.FIGS), {"read", "dense", "rain", "mudraw", "same", "withcam", "t1gate", "stripes", "latest_lines", "modes", "examples"})


if __name__ == "__main__":
    unittest.main()
