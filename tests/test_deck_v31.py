"""v3.1 Notebook slides and figures on a small fake extract: CI states, counts, rule-1 / rule-11 row filter, slide ids, text sizes, escaping."""
import re
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval import deck_v31 as F  # noqa: E402
from scripts import deck_v31_slides as D  # noqa: E402
from scripts.deck_latest import CURRENT  # noqa: E402

FOLDS = ["fifth", "central", "ptbreeze"]
ROWS = F.WEATHER + ["lsector_s3", "lidar_dropout", "hsmoke_s3"]
COLS = ["CAPRA (R+C)", "GRLF (R+C)", "R (GRT)", "C", "U-Net (R+C)", "CAPRA (R+C+L)", "GRLF (R+C+L)", "U-Net (R+C+L)",
        "Our port of entropy-steered fusion (R+C+L)", "Our port of RAF-style reliability (R+C+L)", "C+L, no radar"]


def fake() -> dict:
    long, paired = {}, {}
    for fold in FOLDS:
        for r in ROWS:
            for i, c in enumerate(COLS):
                cd = 0.5 + 0.1 * i + (5.0 if r == "hsmoke_s3" else 0.0)     # a Hahner row would be the worst if it were not filtered
                for op in ("cdmin", "fmax", "r1"):
                    long[f"{c}|{r}|{fold}|{op}"] = {"cd": cd, "cd_lo": cd, "cd_hi": cd, "f05": 0.9 - 0.05 * i, "f05_lo": 0, "f05_hi": 1, "gate": "pass",
                                                    "reference_only": False, "nc_derived": r.startswith("hsmoke"), "frames": 100.0, "blocks": 10.0}
            for s in ("R+C", "R+C+L"):
                # CAPRA better on Chamfer on the first 10 rows, worse on the next 5, unresolved after; F the other way round
                k = F.WEATHER.index(r) if r in F.WEATHER else 99
                cdd = (-0.1, -0.2, -0.01) if k < 10 else (0.1, 0.01, 0.2) if k < 15 else (0.0, -0.1, 0.1)
                fd = (-0.01, -0.02, -0.005) if k < 10 else (0.01, 0.005, 0.02) if k < 15 else (0.0, -0.01, 0.01)
                paired[f"{s}|{r}|{fold}|cd"] = {"capra": 0.5, "grlf": 0.5 - cdd[0], "d": cdd[0], "lo": cdd[1], "hi": cdd[2], "frames": 100, "blocks": 10}
                paired[f"{s}|{r}|{fold}|f"] = {"capra": 0.8, "grlf": 0.8 - fd[0], "d": fd[0], "lo": fd[1], "hi": fd[2], "frames": 100, "blocks": 10}
    ovn = [{"fold": f, "method": m, "mode": "CR", "row": r, "d_cd": 0.01} for f in FOLDS for m in ("raa_rc", "ralf") for r in ROWS]
    return {"commit": "abc1234", "rows": ROWS, "folds": FOLDS, "long": long, "paired": paired, "old_vs_new": ovn,
            "fixed": {f: {"cd": 1.8, "f05": 0.3} for f in FOLDS}}


BLOBS = {k: "0" * 32 for k in ("v31_lines_fifth", "v31_lines_central", "v31_lines_ptbreeze", "v31_paired")}


class StateTest(unittest.TestCase):
    def test_direction_per_metric(self):
        self.assertEqual(F.state({"lo": -0.2, "hi": -0.01}, "cd"), "✓")     # lower Chamfer: CAPRA better
        self.assertEqual(F.state({"lo": 0.01, "hi": 0.2}, "cd"), "×")
        self.assertEqual(F.state({"lo": -0.1, "hi": 0.1}, "cd"), "?")
        self.assertEqual(F.state({"lo": 0.01, "hi": 0.2}, "f"), "✓")       # higher F: CAPRA better
        self.assertEqual(F.state({"lo": -0.2, "hi": -0.01}, "f"), "×")


class SlidesTest(unittest.TestCase):
    def setUp(self):
        self.d = fake()
        self.s = D.build(self.d, BLOBS)

    def test_ids_and_tag(self):
        self.assertEqual(list(self.s), ["v31-intro", "v31-fold-fifth", "v31-fold-central", "v31-fold-ptbreeze", "v31-paired", "v31-rcl", "v31-takeaways"])
        for sid, h in self.s.items():
            self.assertTrue(sid.startswith(CURRENT), sid)          # no OLD / background version line from deck_latest.py
            self.assertIn(f'id="{sid}"', h)
            self.assertIn("v3.1 · as of", h)
            self.assertIn("@ abc1234", h)

    def test_counts_from_ci(self):
        c = D.counts(self.d, "fifth", "cd")
        self.assertEqual((len(c["✓"]), len(c["×"]), len(c["?"])), (10, 5, 6))
        self.assertIn("Chamfer 10 行較好、5 行較差", self.s["v31-fold-fifth"])
        self.assertIn("F 5 行較好、10 行較差", self.s["v31-fold-fifth"])

    def test_rcl_rows_follow_rules_1_and_11(self):
        rows = D.rcl_rows(self.d)
        self.assertNotIn("clean", rows)
        self.assertNotIn("night_s3", rows)
        self.assertNotIn("hsmoke_s3", rows)
        self.assertIn("lidar_dropout", rows)
        (cd, r), _ = D.worst(self.d, "CAPRA (R+C+L)", "fifth")
        self.assertLess(cd, 5.0)                                   # the Hahner row never sets the worst case

    def test_text_sizes_and_escaping(self):
        for sid, h in self.s.items():
            sizes = [int(x) for x in re.findall(r"font-size:(\d+)px", h)]
            self.assertGreaterEqual(min(sizes), 24, sid)
            text = re.sub(r"<[^>]*>", "", re.sub(r"<aside>.*?</aside>", "", h, flags=re.S))
            self.assertNotIn("<", text, sid)

    def test_figures_write_and_refuse_overwrite(self):
        with tempfile.TemporaryDirectory() as t:
            out = Path(t)
            F.apply(F.MODE)
            p, nums = F.fig_lines(out, self.d, "fifth")
            self.assertTrue(p.exists())
            self.assertEqual(nums["cd/rain/CAPRA (R+C)"], [0.5] * 5)
            p2, counts = F.fig_paired(out, self.d)
            self.assertEqual(counts["fifth|cd"], {"✓": 10, "×": 5, "?": 6})
            with self.assertRaises(FileExistsError):
                F.fig_paired(out, self.d)


if __name__ == "__main__":
    unittest.main()
