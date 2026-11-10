"""bev/ra_to_bev.py: quantisation, the polar resample (orientation, mass, range bin 0) and the frozen constants. Pure numpy; no jax."""
import sys
import unittest
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
import importlib.util  # noqa: E402

spec = importlib.util.spec_from_file_location("ra_to_bev", REPO / "bev/ra_to_bev.py")
R = importlib.util.module_from_spec(spec)
spec.loader.exec_module(R)
CFG = yaml.safe_load((REPO / "configs/ra_freeze.yaml").read_text())


class RaTest(unittest.TestCase):
    def test_constants_frozen(self):
        self.assertEqual((CFG["db_lo"], CFG["db_hi"], CFG["db_offset"]), (103.0, 151.0, 1.0))
        self.assertEqual(CFG["fft"], {"elevation": 8, "azimuth": 128})

    def test_quantise_clips_and_scales(self):
        p = np.array([[10 ** (103 / 10) - 1, 10 ** (127 / 10) - 1, 10 ** (151 / 10) - 1, 10 ** (160 / 10), 0.0]])
        self.assertEqual(R.quantise(p, CFG).tolist(), [[0, 128, 255, 255, 0]])

    def test_polar_orientation_and_range_bin_zero(self):
        ra = np.zeros((128, 256), np.uint8)
        ra[127, 100] = 255                                        # last azimuth bin = +90 degrees = the right edge of the polar grid (index 1023)
        m = R.to_polar(ra)
        self.assertEqual(m.shape, (1024, 256))
        self.assertEqual(int(np.argmax(m[:, 100])), 1023)
        self.assertEqual(float(m[:, 0].max()), 0.0)
        ra[:, 0] = 255
        self.assertEqual(float(R.to_polar(ra)[:, 0].max()), 0.0)

    def test_boresight_bin_maps_to_the_middle(self):
        ra = np.zeros((128, 256), np.uint8)
        ra[63:65, 50] = 255                                       # bins 63 and 64 straddle u = 0
        m = R.to_polar(ra)
        self.assertLess(abs(int(np.argmax(m[:, 50])) - 511.5), 8)


if __name__ == "__main__":
    unittest.main()
