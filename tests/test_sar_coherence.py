"""explore/sar_coherence: the synthetic sanity checks of the SAR coherence gate (no data root needed)."""
import os
import sys
import unittest
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "8")
import numpy as np  # noqa: E402
import yaml  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from explore.sar_coherence import core  # noqa: E402

RADAR = core.Radar(yaml.safe_load((REPO / "explore/sar_coherence/synth_radar.yaml").read_text()))
F = 11


def walk(t):
    return np.stack([0.1 * t, 1.0 * t, 0.01 * np.sin(2 * np.pi * 1.9 * t)], -1)


def rot(t):
    return Rotation.from_euler("z", 0.05 * np.sin(2 * np.pi * t)).as_matrix()


def segment(frame_phase=None, pts=np.array([[3.5, 0.8, 0.3]])):
    ft = np.arange(F) * RADAR.frame_period
    Ptx, Prx = core.element_positions(walk, rot, core.chirp_times(ft, RADAR), RADAR, lever=(0.05, 0.0, -0.1))
    iq = core.synth_iq(pts, np.ones(len(pts)), Ptx, Prx, RADAR, snr_db=0.0, frame_phase=frame_phase)
    seg = core.Segment(core.range_spectra(iq, RADAR), Ptx, Prx, RADAR)
    return seg, (lambda fr: Ptx[fr].reshape(-1, 3).mean(axis=0))


class SarCoherenceTest(unittest.TestCase):
    def test_radar_constants(self):
        self.assertAlmostEqual(RADAR.range_res, 0.04369, places=4)     # radar/radar.json of the indoor traces
        self.assertAlmostEqual(RADAR.t_loop, 777e-6)                    # GRT Table 7, indoor Tc
        self.assertAlmostEqual(RADAR.lam * 1e3, 3.79, places=2)

    def test_point_target_is_coherent_and_found(self):
        p_true = np.array([3.5, 0.8, 0.3])
        seg, origin = segment(pts=p_true[None])
        fits = core.grow_fit(seg, p_true + np.array([0.02, 0.15, -0.1]), origin, stops=(1, 3, 5), last=F)
        p = fits[F]
        self.assertLess(np.linalg.norm(p - p_true), 1e-3)
        z = seg.z(p)[0]
        for L in (1, 5, 10):
            self.assertGreater(core.coherence(z, L), 0.99)
        self.assertGreater(core.chirp_coherence(seg.y(p)[0], 32), 0.99)

    def test_decoherent_control_stays_low(self):
        rng = np.random.default_rng(3)
        p_true = np.array([3.5, 0.8, 0.3])
        seg, origin = segment(frame_phase=rng.uniform(-np.pi, np.pi, (F, 1)), pts=p_true[None])
        fits = core.grow_fit(seg, p_true + np.array([0.02, 0.15, -0.1]), origin, stops=(1, 3, 5), last=F)
        z = seg.z(fits[F])[0]
        self.assertLess(np.median([core.coherence(z, L) for L in range(2, 8)]), 0.6)

    def test_position_autofocus_removes_a_common_pose_walk(self):
        rng = np.random.default_rng(1)
        n_f, lam = 31, RADAR.lam
        d = np.cumsum(rng.standard_normal((n_f, 3)) * 0.15e-3, axis=0)          # rig position error, random walk (steps < pi in phase)
        U = [np.tile(u / np.linalg.norm(u), (n_f, 1)) for u in rng.standard_normal((8, 3)) * [1, 1, 0.4] + [2, 0, 0]]
        Z = [np.exp(-1j * (-4 * np.pi / lam) * (u @ d.T))[:, None] * np.ones((1, 12)) * np.exp(1j * rng.uniform(0, 6.3))
             for u in [u[0] for u in U]]
        raw = np.median([core.coherence(z, 5) for z in Z])
        fixed = np.median([core.coherence(core.autofocus_pos(Z, U, k, lam, ridge=1e-6), 5) for k in range(len(Z))])
        self.assertLess(raw, 0.8)
        self.assertGreater(fixed, 0.95)

    def test_iiqq_matches_xwr(self):
        try:
            from xwr.rsp import iq_from_iiqq
        except ImportError:
            self.skipTest("xwr not installed")
        raw = np.random.default_rng(0).integers(-3000, 3000, (2, 3, 4, 512)).astype(np.int16)
        np.testing.assert_allclose(core.iq_from_iiqq(raw), iq_from_iiqq(raw))

    def test_only_indoor_traces(self):
        try:
            from explore.sar_coherence import run
        except FileNotFoundError:
            self.skipTest("no data root here")
        run.check_trace("indoor/gates/gates.3.lat")
        for bad in ("outdoor/fifth", "bike/edgewood.back", "outdoor/shadyside.west", "indoor/tartan/x", "indoor/gates"):
            with self.assertRaises(ValueError):
                run.check_trace(bad)


if __name__ == "__main__":
    unittest.main()
