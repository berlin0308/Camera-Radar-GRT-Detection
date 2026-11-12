"""Explore reliability selection (explore/gate): selector fitting, oracle and cue helpers on synthetic arrays. No data, no GPU."""
import sys
import unittest
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from explore.gate import oracle, selector  # noqa: E402


class TestSelector(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.n = 4000
        self.x = rng.normal(size=(self.n, 3))
        self.y = (self.x[:, 1] + 0.3 * rng.normal(size=self.n) > 0.4).astype(float)

    def test_target_ties_and_direction(self):
        a, b = np.array([0.1, 0.5, 0.3]), np.array([0.2, 0.5, 0.1])
        y, w = selector.target(a, b)
        self.assertEqual(y.tolist(), [1, 0, 0])
        self.assertEqual(w.tolist(), [1, 0, 1])
        y2, _ = selector.target(a, b, higher_better=True)       # F: higher is better
        self.assertEqual(y2.tolist(), [0, 0, 1])

    def test_threshold_rule_finds_the_cue_and_direction(self):
        r = selector.ThresholdRule(["u", "v", "w"]).fit(self.x, self.y)
        self.assertEqual(r.col, 1)
        self.assertEqual(r.sign, 1)
        self.assertAlmostEqual(r.thr, 0.4, delta=0.25)
        self.assertGreater((r.choose(self.x) == (self.y > 0.5)).mean(), 0.85)
        r2 = selector.ThresholdRule().fit(-self.x, self.y)       # flipped cue: direction flips
        self.assertEqual((r2.col, r2.sign), (1, -1))

    def test_threshold_rule_weights_zero_frames_are_ignored(self):
        w = np.ones(self.n)
        y = self.y.copy()
        y[:200] = 1 - y[:200]                                    # corrupt labels ...
        w[:200] = 0                                              # ... with weight 0
        a = selector.ThresholdRule().fit(self.x, y, w)
        b = selector.ThresholdRule().fit(self.x[200:], y[200:])
        self.assertEqual((a.col, a.sign), (b.col, b.sign))
        self.assertAlmostEqual(a.thr, b.thr, delta=0.1)

    def test_logistic_recovers_signal_and_probabilities(self):
        z = selector.Preproc().fit(self.x)
        m = selector.Logistic().fit(z(self.x), self.y)
        self.assertTrue(m.converged)
        self.assertGreater(abs(m.beta[1]), 5 * max(abs(m.beta[0]), abs(m.beta[2])))
        self.assertGreater((m.choose(z(self.x)) == (self.y > 0.5)).mean(), 0.85)
        p = m.proba(z(self.x))
        self.assertTrue(((p > 0) & (p < 1)).all())

    def test_logistic_gradient_matches_finite_difference(self):
        from scipy.optimize import check_grad
        z = selector.Preproc().fit(self.x)(self.x)[:500]
        y = self.y[:500]
        A = np.hstack([z, np.ones((len(z), 1))])

        def f(b):
            zz = A @ b
            return (np.logaddexp(0, zz) - y * zz).sum() + 0.5 * (b[:-1] @ b[:-1])

        def g(b):
            zz = A @ b
            r = b.copy()
            r[-1] = 0
            return A.T @ (1 / (1 + np.exp(-zz)) - y) + r

        self.assertLess(check_grad(f, g, np.array([0.3, -0.2, 0.1, 0.05])), 1e-4)
        m = selector.Logistic().fit(z, y)                        # the fit reaches a point with a tiny gradient of the same objective
        self.assertLess(np.abs(g(m.beta)).max(), 1e-2 * len(y))

    def test_logistic_weights_move_the_fit(self):
        z = selector.Preproc().fit(self.x)(self.x)
        w = np.where(self.x[:, 1] > 1.5, 20.0, 1.0)
        a = selector.Logistic().fit(z, self.y)
        b = selector.Logistic().fit(z, self.y, w)
        self.assertGreater(np.abs(a.beta - b.beta).max(), 1e-3)

    def test_preproc_uses_training_statistics_only(self):
        tr, te = self.x[:3000], self.x[3000:] + 100.0
        p = selector.Preproc().fit(tr)
        self.assertLess(abs(p(tr).mean()), 0.05)
        z = p(te)
        self.assertTrue(np.allclose(z, p(tr).max(0)))            # a shifted test set is not re-centred: it is clipped to the training range

    def test_auc(self):
        s = np.array([0.1, 0.4, 0.35, 0.8])
        y = np.array([0, 0, 1, 1.0])
        self.assertAlmostEqual(selector.auc(s, y), 0.75)
        self.assertAlmostEqual(selector.auc(-s, y), 0.25)
        self.assertAlmostEqual(selector.auc(np.zeros(4), y), 0.5)
        self.assertTrue(np.isnan(selector.auc(s, np.zeros(4))))
        self.assertAlmostEqual(selector.auc(s, y, np.array([1, 1, 0, 1.0])), 1.0)   # the weight-0 positive is dropped


class TestOracle(unittest.TestCase):
    def test_oracles_and_select(self):
        a, b = np.array([1.0, 3.0, 2.0]), np.array([2.0, 1.0, 2.0])
        self.assertEqual(oracle.frame_oracle(a, b).tolist(), [1, 1, 2])
        self.assertEqual(oracle.frame_oracle(a, b, higher_better=True).tolist(), [2, 3, 2])
        self.assertEqual(oracle.row_oracle_mean(a.mean(), b.mean()), min(2.0, 5 / 3))
        self.assertEqual(oracle.select(a, b, np.array([True, False, True])).tolist(), [1, 1, 2])

    def test_oracle_never_worse_than_a_selector_or_a_column(self):
        rng = np.random.default_rng(1)
        a, b = rng.gamma(2, 1, 500), rng.gamma(2, 1, 500)
        o = oracle.frame_oracle(a, b).mean()
        for c in (np.ones(500, bool), np.zeros(500, bool), rng.random(500) > 0.5):
            self.assertLessEqual(o, oracle.select(a, b, c).mean() + 1e-12)
        self.assertLessEqual(o, oracle.row_oracle_mean(a.mean(), b.mean()) + 1e-12)

    def test_share_recovered(self):
        self.assertAlmostEqual(oracle.share_recovered(1.0, 0.8, 0.6), 0.5)
        self.assertAlmostEqual(oracle.share_recovered(1.0, 0.6, 0.6), 1.0)
        self.assertAlmostEqual(oracle.share_recovered(1.0, 1.0, 0.6), 0.0)
        self.assertLess(oracle.share_recovered(1.0, 1.2, 0.6), 0)
        self.assertTrue(np.isnan(oracle.share_recovered(1.0, 1.0, 1.0)))
        d = oracle.share_recovered(np.array([1.0, 1.0]), np.array([0.8, 1.0]), np.array([0.6, 1.0]))
        self.assertAlmostEqual(d[0], 0.5)
        self.assertTrue(np.isnan(d[1]))


class TestCues(unittest.TestCase):
    def test_grt_cues(self):
        from explore.gate import cues_other as c
        p = np.zeros((2, 1024, 256), np.uint8)
        p[1][c.FOV_COLS[0], :] = 255                              # one FOV column fully occupied: mass 256, entropy 0
        p[0][c.FOV_COLS[:10], :] = 128                            # p ~ 0.5: entropy ~ 1 bit on 10 columns
        x = c.grt_cues(p)
        self.assertAlmostEqual(x[1, 0], np.log1p(256.0), places=4)
        self.assertAlmostEqual(x[1, 1], 0.0, places=6)
        self.assertAlmostEqual(x[0, 1], 10 / len(c.FOV_COLS), delta=0.003)
        p[1][0, :] = 255                                          # a column outside the FOV changes nothing
        self.assertTrue(np.allclose(c.grt_cues(p), x))

    def test_cam_cues_zero_image_and_brightness(self):
        from explore.gate import cues_other as c
        dark, bright = np.zeros((1, 32, 48, 3), np.uint8), np.full((1, 32, 48, 3), 200, np.uint8)
        self.assertEqual(c.cam_cues(dark)[0, 0], 0.0)
        self.assertAlmostEqual(c.cam_cues(bright)[0, 0], 200.0, delta=1.0)
        self.assertAlmostEqual(c.cam_cues(bright)[0, 2], np.log(1e-3), delta=1e-3)   # flat image: no Laplacian variance
        rng = np.random.default_rng(0)
        noisy = rng.integers(0, 255, (1, 32, 48, 3)).astype(np.uint8)
        self.assertGreater(c.cam_cues(noisy)[0, 2], c.cam_cues(bright)[0, 2] + 5)

    def test_cfar_counts_window_lookup(self):
        from explore.gate import cues_other as c
        # rows 0, 4 (test) and 2 (another phase): reference frame = 4 r + 21; windows hold the 5 frames ending there
        have = np.array([0, 2, 4])
        frames = np.concatenate([np.arange(17, 22), np.arange(25, 30), np.arange(33, 38)])
        offs = np.concatenate([[0], np.cumsum(np.arange(1, 16))])   # frame k has k + 1 detections
        got = c.cfar_counts(frames, offs, have, np.array([0, 4]))
        self.assertEqual(got.tolist(), [sum(range(1, 6)), sum(range(11, 16))])
        with self.assertRaises(ValueError):
            c.cfar_counts(frames, offs, have, np.array([1]))      # not a stored row

    def test_cue_builder_takes_no_label_or_score(self):
        import inspect
        from explore.gate import table
        names = " ".join(inspect.signature(table.row_cues).parameters)
        for bad in ("gt", "lidar", "chamfer", "cd", "score", "level"):
            self.assertNotIn(bad, names)


class TestB1(unittest.TestCase):
    """B1 pieces that need no data: the gate cue and the per-bin normaliser (explore/gate/normaliser.py, b1_gate.py)."""

    @staticmethod
    def frame(profile: np.ndarray, seed: int = 0) -> np.ndarray:
        """Complex I/Q [chirps 64, tx 3, rx 4, n] whose range spectra are white noise with power `profile[b]` per range bin."""
        rng = np.random.default_rng(seed)
        n = len(profile)
        x = (rng.standard_normal((64, 3, 4, n)) + 1j * rng.standard_normal((64, 3, 4, n))) * np.sqrt(profile / 2)
        return np.fft.ifft(x, axis=-1).astype(np.complex64)

    def test_g_near_is_the_mean_db_excess_over_bins_8_to_63(self):
        from explore.gate import b1_gate
        ref = np.full(256, 100.0)
        self.assertAlmostEqual(b1_gate.g_near(ref, ref), 0.0)
        up = ref.copy()
        up[8:64] *= 10                                       # +10 dB inside the near bins
        self.assertAlmostEqual(b1_gate.g_near(up, ref), 10.0, places=6)
        up2 = ref.copy()
        up2[64:] *= 100                                      # outside them: no effect
        up2[:8] *= 100
        self.assertAlmostEqual(b1_gate.g_near(up2, ref), 0.0)

    def test_bin_normaliser_whitens_to_the_reference(self):
        from explore.gate.normaliser import Normaliser, floor_profile
        n = 256
        ref_profile = 50.0 * np.ones(n)
        ref = {"floor_bin": ref_profile, "floor": 50.0, "signal": 1.0}
        clutter = 50.0 * (1 + 30.0 / (1 + np.arange(n) / 8.0) ** 2)    # a 1/r^2-like excess near the radar
        iq = self.frame(clutter)
        before = floor_profile(np.fft.fft(iq, axis=-1))
        out = Normaliser("bin", ref)(iq)
        after = floor_profile(np.fft.fft(out, axis=-1))
        self.assertGreater(np.median(before[8:64] / ref_profile[8:64]), 2.0)
        self.assertLess(abs(np.median(after[8:64] / ref_profile[8:64]) - 1.0), 0.02)    # the gain is the exact inverse of the measured floor
        self.assertLess(abs(np.median(after / ref_profile) - 1.0), 0.02)

    def test_gate_is_off_on_a_clean_profile_and_on_under_clutter(self):
        from explore.gate import b1_gate
        from explore.gate.normaliser import floor_profile
        ref = np.full(256, 50.0)
        tau = 3.0
        clean = b1_gate.g_near(floor_profile(np.fft.fft(self.frame(ref, 1), axis=-1)), ref)
        rain = b1_gate.g_near(floor_profile(np.fft.fft(self.frame(ref * np.where(np.arange(256) < 64, 8.0, 1.0), 2), axis=-1)), ref)
        self.assertLess(clean, tau)
        self.assertGreater(rain, tau)


class TestDLite(unittest.TestCase):
    def test_head_is_the_base_until_trained_and_gate_zero_is_the_base(self):
        import torch
        from explore.gate.dlite import Head, grt_logit
        net = Head()
        zc, zg = torch.randn(2, 638, 256) * 3, torch.randn(2, 638, 256) * 3
        self.assertTrue(torch.equal(net(zc, zg), zc))                       # zero-initialised last layer: Delta = 0
        net.c3.weight.data.normal_(0, 0.1)
        d = net.delta(zc, zg)
        self.assertGreater(float(d.abs().max()), 0)
        self.assertTrue(torch.allclose(net(zc, zg, torch.zeros(2)), zc))    # g = 0: exactly the base
        self.assertTrue(torch.allclose(net(zc, zg, torch.ones(2)), zc + d))  # g = 1: the full correction
        p = grt_logit(np.zeros((1, 1024, 256), np.uint8))
        self.assertAlmostEqual(float(p[0, 0, 0]), float(np.log((0.5 / 256) / (1 - 0.5 / 256))), places=5)


if __name__ == "__main__":
    unittest.main()
