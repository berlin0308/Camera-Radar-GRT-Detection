"""explore/radar_reflection/features.py: wrap, azimuth bins, static-Doppler compensation, ROI scores, matched-pair AUC, block bootstrap."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from explore.radar_reflection import features as F  # noqa: E402

DRES = 0.24946072982009918


class Features(unittest.TestCase):
    def test_wrap(self):
        self.assertAlmostEqual(float(F.wrap(9.0, 16.0)), -7.0)
        self.assertAlmostEqual(float(F.wrap(-9.0, 16.0)), 7.0)
        self.assertAlmostEqual(float(F.wrap(0.3, 16.0)), 0.3)

    def test_az_bin(self):
        self.assertEqual(F.az_bin(-90.0), 0)
        self.assertEqual((F.az_bin(-1.0), F.az_bin(1.0)), (3, 4))
        self.assertEqual(F.az_bin(90.0), 7)
        self.assertEqual([F.az_bin(F.az_bin_centre(b)) for b in range(8)], list(range(8)))

    def test_static_line_is_static(self):
        vax = F.v_axis(DRES)
        vs = F.v_static(6.0, 30.0, +1)
        self.assertAlmostEqual(vs, 6.0 * np.cos(np.deg2rad(30.0)))
        X = np.zeros((64, 13))
        X[int(round(vs / DRES)) + 32, 6] = 1.0                  # all power on the static line
        self.assertLess(F.s2_nonstatic(X, F.residual(vax, vs), F.tau(6.0)), 1e-9)
        X2 = X.copy()
        X2[int(round((vs + 2.0) / DRES)) + 32, 6] = 1.0         # half the power 2 m/s off the line
        self.assertAlmostEqual(F.s2_nonstatic(X2, F.residual(vax, vs), F.tau(6.0)), 0.5, places=6)

    def test_spread_and_empty(self):
        vres = F.residual(F.v_axis(DRES), 0.0)
        X = np.zeros((64, 3))
        self.assertTrue(np.isnan(F.s2_nonstatic(X, vres, 0.5)))
        X[32, 1] = 1.0
        self.assertAlmostEqual(F.s3_spread(X, vres), 0.0)

    def test_contrast_and_points(self):
        P = np.ones((64, 8, 256)) * 1e-3
        P[:, 3, 100] = 1.0
        self.assertGreater(F.s1_contrast(P, 3, 100), 20.0)
        self.assertAlmostEqual(F.s1_contrast(P, 3, 200), 10 * np.log10(1e-3 * 64 / (1e-3 * 64)), places=6)
        X = F.window(P, 3, 100)
        self.assertEqual(F.s4_points(X, P), 64)

    def test_sign_votes_pick_the_true_sign(self):
        vax = F.v_axis(DRES)
        P = np.full((64, 8, 256), 1e-6)
        for b in range(8):
            P[int(round(F.v_static(5.0, F.az_bin_centre(b), -1) / DRES)) + 32, b, 40:200] = 1.0
        self.assertGreater(F.sign_votes(P, 5.0, DRES, -1), F.sign_votes(P, 5.0, DRES, +1) + 0.3)
        self.assertEqual(len(vax), 64)

    def test_pair_auc(self):
        A = F.pair_matrix([5.0, 5.0], ["a", "a"], [5.2, 9.0, 5.5], ["a", "a", "b"], tol=1.0)
        self.assertEqual(A.tolist(), [[True, False, False], [True, False, False]])
        self.assertEqual(F.pair_auc([0.0, 0.0], [1.0, 0.0, 0.0], A), 1.0)
        self.assertEqual(F.pair_auc([1.0, 1.0], [1.0, 0.0, 0.0], A), 0.5)
        self.assertTrue(np.isnan(F.pair_auc([1.0], [1.0], np.zeros((1, 1), bool))))
        self.assertEqual(F.pair_auc([0.0, 2.0], [1.0, 0.0, 0.0], A, wn=np.array([1.0, 0.0])), 1.0)

    def test_bootstrap_separates_and_nulls(self):
        rng = np.random.default_rng(1)
        n, p = 60, 120
        blk_n, blk_p = rng.integers(0, 12, n), rng.integers(0, 12, p)
        A = np.ones((n, p), bool)
        auc, lo, hi = F.block_bootstrap_auc(rng.normal(0, 1, n), rng.normal(3, 1, p), A, blk_n, blk_p, n_boot=300)
        self.assertGreater(lo, 0.9)
        auc, lo, hi = F.block_bootstrap_auc(rng.normal(0, 1, n), rng.normal(0, 1, p), A, blk_n, blk_p, n_boot=300)
        self.assertLess(abs(auc - 0.5), 0.12)
        self.assertLess(lo, hi)

    def test_dc_mask_and_logistic(self):
        P = np.ones((64, 8, 256))
        Q = F.dc_mask(P)
        self.assertEqual(float(Q[31:34].sum()), 0.0)
        self.assertEqual(float(Q.sum()), 61 * 8 * 256)
        rng = np.random.default_rng(0)
        y = (rng.random(300) < 0.5).astype(float)
        X = np.c_[rng.normal(y * 2.0, 1.0), rng.normal(0, 1, 300)]
        s = F.logistic_cv_scores(X, y, rng.integers(0, 20, 300))
        A = np.ones(((y == 0).sum(), (y == 1).sum()), bool)
        self.assertGreater(F.pair_auc(s[y == 0], s[y == 1], A), 0.8)


if __name__ == "__main__":
    unittest.main()
