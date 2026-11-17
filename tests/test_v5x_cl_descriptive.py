"""scripts/v5x_cl_descriptive.py: the table layout on a synthetic result (CPU only, no data)."""
import unittest

from scripts import v5x_cl_descriptive as D
from scripts.v5x_lidar_contrast import GROUPS, rows_in_order


def fake() -> dict:
    refs = ["c", "cr_tok"]
    rows = {g: {b: {} for b in D.BUCKETS} for g in GROUPS}
    for g in GROUPS:
        for b in D.BUCKETS:
            for kind, row in rows_in_order():
                ap = {"c_l": 0.5, "cr_tok": 0.4}
                if row != "camera_absent":
                    ap["c"] = 0.3
                rows[g][b][row] = {"kind": kind, "ap": ap, "c_l_range": [0.49, 0.5, 0.51, 0.52] if b == "near" else [0.5]}
    return {"fold": "fifth", "seed": 0, "provenance": {"labels": {"version": "det-gt-v1-dev"}}, "reference_columns": refs,
            "prior_ap_s0": {g: {b: 0.01 for b in D.BUCKETS} for g in GROUPS}, "rows": rows}


class RenderTest(unittest.TestCase):
    def test_one_table_per_class_and_bucket_with_every_row(self):
        md = D.render(fake())
        self.assertEqual(md.count("\n### "), len(GROUPS) * len(D.BUCKETS))
        n = len(rows_in_order())
        self.assertEqual(sum(1 for line in md.splitlines() if line.startswith("| claim") or line.startswith("| descriptive") or line.startswith("| reference")),
                         n * len(GROUPS) * len(D.BUCKETS))
        self.assertIn("| AP C+L | AP C | AP C+R-tok |", md)

    def test_near_shows_the_scoring_range_and_far_does_not(self):
        md = D.render(fake())
        near = md.split("### vru near")[1].split("###")[0]
        far = md.split("### vru far")[1].split("###")[0]
        self.assertIn("0.500 (0.490..0.520)", near)
        self.assertNotIn("(0.", far.split("|---")[1])

    def test_missing_column_renders_a_dash(self):
        d = fake()
        d["rows"]["vru"]["near"]["clean"]["ap"].pop("c")
        self.assertIn("| clean | 0.500 (0.490..0.520) | - | 0.400 |", D.render(d))


if __name__ == "__main__":
    unittest.main()
