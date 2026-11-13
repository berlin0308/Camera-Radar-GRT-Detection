"""Radar degradation protocol v3.2 (augment/radar_degrade.py, docs/experiments.md 2026-11-07): the thermal
noise floor comes from the range-Doppler map, not from the mean range profile. Needs no GPU or data."""
import sys
import unittest
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from augment.radar_degrade import (RadarDegradation, load_config, mean_profile_floor,  # noqa: E402
                                   thermal_noise_floor)

SHAPE = (64, 3, 4, 256)   # chirps, tx, rx, samples (I/Q-1M)
SIGMA2 = 1.0              # complex noise variance per time sample -> E|X|^2 = 256 per range bin


def frame(seed: int, scene_db: float = 60.0) -> np.ndarray:
    """Thermal noise of known power plus a strong, mostly static scene: off-grid point targets whose
    range sidelobes cover every bin (no window), most at zero Doppler, two slow movers (on Doppler bins
    1-3, so the movers' own Doppler sidelobes do not decide the test)."""
    rng = np.random.default_rng(seed)
    n_c, _, _, n = SHAPE
    noise = (rng.standard_normal(SHAPE) + 1j * rng.standard_normal(SHAPE)) * np.sqrt(SIGMA2 / 2)
    t, c = np.arange(n), np.arange(n_c)[:, None, None, None]
    scene = np.zeros(SHAPE, np.complex128)
    amp = np.sqrt(SIGMA2) * 10 ** (scene_db / 20) / n   # per-target peak = scene_db above the floor
    for k, f_bin in enumerate(rng.uniform(5, 250, 30)):
        doppler = 0.0 if k < 28 else int(rng.integers(1, 4)) / n_c        # cycles per chirp
        ch = np.exp(1j * rng.uniform(0, 2 * np.pi, SHAPE[1:3]))[None, :, :, None]
        scene += amp * rng.uniform(0.2, 1) * ch * np.exp(2j * np.pi * (f_bin * t / n + doppler * c))
    return (noise + scene).astype(np.complex64)


def db(a: float, b: float) -> float:
    return 10 * np.log10(a / b)


class NoiseFloorTest(unittest.TestCase):
    TRUE = SIGMA2 * SHAPE[-1]

    def test_noise_only_both_agree(self):
        x = np.fft.fft(frame(0, scene_db=-np.inf), axis=-1)
        self.assertLess(abs(db(thermal_noise_floor(x), self.TRUE)), 0.1)
        self.assertLess(abs(db(mean_profile_floor(x), self.TRUE)), 0.3)

    def test_recovers_floor_under_strong_scene(self):
        """The v3.2 estimator recovers the known floor; the v3.1 one is biased high by the scene."""
        for seed in range(3):
            x = np.fft.fft(frame(seed), axis=-1)
            new, old = thermal_noise_floor(x), mean_profile_floor(x)
            self.assertLess(abs(db(new, self.TRUE)), 0.3, (seed, db(new, self.TRUE)))  # movers fill a few Doppler bins
            self.assertGreater(db(old, self.TRUE), 2.0, (seed, db(old, self.TRUE)))

    def test_deterministic(self):
        x = np.fft.fft(frame(1), axis=-1)
        self.assertEqual(thermal_noise_floor(x), thermal_noise_floor(x.copy()))
        d = RadarDegradation("rain", 2)
        iq = frame(1)
        self.assertTrue(np.array_equal(d(iq, 0.0874, 1712345678.1), d(iq, 0.0874, 1712345678.1)))

    def test_restored_floor_stays_at_thermal(self):
        """Mud S4 scales the echoes by 60 dB and restores the noise: the output floor must be the input's
        thermal floor, not the scene-biased one."""
        iq = frame(2)
        out = RadarDegradation("mud", 4)(iq, 0.0874, 1712345678.1)
        floor = thermal_noise_floor(np.fft.fft(out, axis=-1))
        self.assertLess(abs(db(floor, self.TRUE)), 0.3, db(floor, self.TRUE))


class ConfigLabelTest(unittest.TestCase):
    def test_mud_column_and_labels(self):
        """Mud follows Kang et al. 2025 at 77-78 GHz (the I/Q-1M chirp band); S4 is labelled extrapolated."""
        text = (REPO / "configs/degradation.yaml").read_text()
        mud = load_config()["radar"]["mud"]
        self.assertEqual(mud["cover_two_way_db"], [2.0, 12.0, 30.0, 60.0])
        self.assertIn("EXTRAPOLATED: beyond any measurement (largest sourced ≈ 33 dB two-way)", text)
        self.assertNotIn("one way back", (REPO / "augment/radar_degrade.py").read_text())
        self.assertNotIn("move faster than", (REPO / "augment/radar_degrade.py").read_text())
        rain = yaml.safe_load(text)["radar"]["rain"]
        self.assertEqual(rain["cover_two_way_db"], [0.5, 2.0, 4.0, 8.0])   # labelled, not changed


if __name__ == "__main__":
    unittest.main()
