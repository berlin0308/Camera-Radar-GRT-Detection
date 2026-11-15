"""detect/rtok_weather.py: the pre-registered 6-label rule, the reading over levels, the report and the row lookup. Synthetic data only."""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from detect import rtok as R  # noqa: E402
from detect import rtok_weather as W  # noqa: E402

B, U, X = [0.05, 0.15], [-0.05, 0.10], [-0.20, -0.02]          # CIs: better, unresolved, worse


def rep(ci_of, shift=0.0) -> dict:
    """One report: every paired difference gets ci_of(x, y, g) (default better), APs 0.5 + shift."""
    sc = {}
    for s in W.SCORINGS:
        ap = {f"{m}/{g}": {"ap": 0.5 + shift, "ci": [0.4, 0.6]} for m in ("rtok", "rlogits", "rmap", "prior") for g in W.CLASSES}
        paired = {f"{x} - {y} / {g}": {"diff": 0.1, "ci": list(ci_of(x, y, g, s))} for x, y in R.PAIRS for g in W.CLASSES}
        sc[s] = {"ap_near": ap, "paired": paired}
    return {"provisional": False, "scorings": sc, "check": {t: {"max_levels_to_v5": 1.0} for t in W.TRACES}}


class Rule(unittest.TestCase):
    def test_the_six_label_rule(self):
        self.assertEqual(W.verdict(["better"] * 6), "holds")
        self.assertEqual(W.verdict(["better"] * 5 + ["unresolved (±0.07)"]), "partial")
        self.assertEqual(W.verdict(["unresolved (±0.07)"] * 5 + ["worse"]), "lost, worse on 1")
        self.assertEqual(W.verdict(["better"] * 4 + ["worse", "unresolved (±0.1)"]), "partial, worse on 1")
        self.assertEqual(W.verdict(["unresolved (±0.1)"] * 6), "lost")

    def test_levels_are_read_without_smoothing(self):
        self.assertEqual(W.level_reading(["holds", "holds", "partial", "lost"]), "highest level held: S2; monotone")
        self.assertEqual(W.level_reading(["partial", "lost", "holds", "lost"]), "highest level held: S3; NOT monotone")
        self.assertEqual(W.level_reading(["lost"] * 4), "highest level held: none; monotone")
        self.assertEqual(W.level_reading(["holds", "lost, worse on 2", "lost", "lost"]), "highest level held: S1; monotone")


class Report(unittest.TestCase):
    def reports(self, ci_of):
        reps = {(c, f, s): rep(lambda x, y, g, sc, c=c, f=f, s=s: ci_of(c, f, s, x, y, g, sc), shift=-0.1)
                for c in W.CONDS for f in W.FOLDS for s in W.SEEDS}
        clean = {(f, s): rep(lambda *a: B) for f in W.FOLDS for s in W.SEEDS}
        return reps, clean

    def test_the_outcome_table(self):
        def ci_of(c, f, s, x, y, g, sc):
            if (x, y) == ("rtok", "rmap") and c.startswith("rain") and int(c[-1]) >= 3 and g == "vehicle":
                return U if f != "ptbreeze" else X                  # rain S3-S4 vehicle: lost, worse on ptbreeze
            if (x, y) == ("rtok", "rmap") and c == "snow_s2" and f == "central" and s == 1:
                return U                                            # one unresolved label: partial
            return B
        text = "\n".join(W.report(*self.reports(ci_of)))
        self.assertIn("| rain_s1 | vehicle | B B · B B · B B | holds |", text)
        self.assertIn("| rain_s3 | vehicle | u u · u u · W W | lost, worse on 2 |", text)
        self.assertIn("| snow_s2 | vru | B B · B u · B B | partial |", text)
        self.assertIn("| rain | vehicle | R-tok − R-map | holds | holds | lost, worse on 2 | lost, worse on 2 | highest level held: S2; monotone |", text)
        self.assertIn("| snow | vru | R-tok − R-map | holds | partial | holds | holds | highest level held: S4; NOT monotone |", text)
        self.assertIn("| rain_s1 | vru | fifth | 0.400 | 0.400 | 0.400 | 0.400 | -0.100 | -0.100 |", text)   # the drop from clean

    def test_provisional_reports_are_refused(self):
        reps, clean = self.reports(lambda *a: B)
        reps[(W.CONDS[0], "fifth", 0)]["provisional"] = True
        with self.assertRaises(SystemExit):
            W.report(reps, clean)


class Inputs(unittest.TestCase):
    def test_tokens_are_found_through_rows_and_the_map_by_radar_row(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            t = "outdoor/fifth"
            (d / "tok" / t).mkdir(parents=True)
            (d / "map" / t).mkdir(parents=True)
            rows = np.array([3, 7, 11])
            tok = np.random.default_rng(0).standard_normal((3, 1024, 512)).astype(np.float16)
            np.save(d / "tok" / t / "tokens.npy", tok)
            np.save(d / "tok" / t / "rows.npy", rows)
            prob = np.random.default_rng(1).integers(0, 255, (12, 1024, 256), dtype=np.uint8)
            np.save(d / "map" / t / "prob.npy", prob)
            inp = W.WeatherInputs("rain_s1", d / "tok", lambda tr: d / "map" / tr)
            got = inp("rtok", t, 7)
            self.assertEqual(got.shape, (512, R.NPA, R.NPR))
            self.assertTrue(np.array_equal(got[:, 2, 5], tok[1, 2 * R.NPR + 5]))       # token index a * 16 + r, of the row's position in rows.npy
            self.assertTrue(np.array_equal(inp("rmap", t, 11), prob[11].reshape(R.NA, R.POOL, R.NR).max(1)))
            with self.assertRaises(KeyError):
                inp("rlogits", t, 4)                                                     # a row that was not exported

    def test_the_logits_layout_is_check_alignments(self):
        w, b = torch.randn(256, 512), torch.randn(256)
        tok = np.random.default_rng(2).standard_normal((512, R.NPA, R.NPR)).astype(np.float16)
        p = W.logits_prob(tok, w, b)
        self.assertEqual(p.shape, (R.NA * R.POOL, R.NR))
        a, r, caz, crng = 5, 3, 7, 9                                                     # token a*16+r, logit caz*16+crng -> az a*16+caz, range r*16+crng
        ref = torch.sigmoid(torch.from_numpy(tok[:, a, r].astype(np.float32)) @ w.T + b)[caz * 16 + crng]
        self.assertAlmostEqual(float(p[a * 16 + caz, r * 16 + crng]), float(ref), places=5)


if __name__ == "__main__":
    unittest.main()
