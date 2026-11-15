"""v5 extra 2, C+L and C+L+R (docs/designs/v5-extra-lidar.md): row specs, shard keys, LiDAR inputs and sectors, packing, height bins, the front-end rule.
CPU only, synthetic data (the model test needs a GPU and is opt-in)."""
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))


class RowSpecTest(unittest.TestCase):
    def test_lidar_variant_of_every_row(self):
        from sbev.data_v5xl import row_spec_v5xl
        self.assertEqual(row_spec_v5xl("clean")["lidar"], "u_clean")
        self.assertEqual(row_spec_v5xl("night_s3")["lidar"], "u_clean")
        self.assertEqual(row_spec_v5xl("camera_absent")["lidar"], "u_clean")
        self.assertEqual(row_spec_v5xl("rain_s2")["lidar"], "u_rain_s2")
        s = row_spec_v5xl("mud_s4_rc")
        self.assertEqual((s["lidar"], s["radar"]), ("u_mud_s4", "clean"))         # radar-clean: camera and LiDAR still degraded
        for r in ("full_dropout", "sector30", "sector60"):
            s = row_spec_v5xl(r)
            self.assertEqual((s["lidar"], s["camera"], s["radar"]), (r, "clean", "clean"))

    def test_c_l_shares_a_pass_between_a_row_and_its_radar_clean_variant(self):
        from sbev.data_v5xl import row_spec_v5xl, shard_key_v5xl
        a, b = row_spec_v5xl("snow_s3"), row_spec_v5xl("snow_s3_rc")
        self.assertEqual(shard_key_v5xl(a, "l"), shard_key_v5xl(b, "l"))
        self.assertNotEqual(shard_key_v5xl(a, "lgrt"), shard_key_v5xl(b, "lgrt"))
        self.assertEqual(shard_key_v5xl(row_spec_v5xl("radar_absent"), "l"), shard_key_v5xl(row_spec_v5xl("clean"), "l"))


class LidarInputTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: __import__("shutil").rmtree(self.tmp))
        d = self.tmp / "cache/lidar_bev/u_clean/outdoor/dev"
        d.mkdir(parents=True)
        occ = np.zeros((3, 1024, 256), bool)
        occ[:, :, 10] = True                                   # one return per azimuth column
        np.save(d / "occ.npy", np.packbits(occ, axis=2))
        np.save(d / "ts.npy", np.array([0.0, 5.0, 25.0]))
        import iq1m_paths
        p = mock.patch.object(iq1m_paths, "DATA", self.tmp)
        p.start()
        self.addCleanup(p.stop)

    def test_sector_rows_empty_the_sector_mask_columns_and_dropout_is_empty(self):
        from augment.lidar_corrupt import sector_mask
        from sbev.data_v5xl import SourcesV5xl
        s = SourcesV5xl("l")
        full = s.lidar("outdoor/dev", 2, "u_clean")
        self.assertEqual(int(full.sum()), 1024)
        sec = s.lidar("outdoor/dev", 2, "sector60")
        m = sector_mask(25.0, 60.0)
        self.assertEqual(int(sec[m].sum()), 0)
        self.assertEqual(int(sec[~m].sum()), int((~m).sum()))
        self.assertEqual(int(s.lidar("outdoor/dev", 2, "full_dropout").sum()), 0)

    def test_packed_layouts(self):
        from sbev.data_v5xl import TRAIN_SPEC, SourcesV5xl
        s = SourcesV5xl("lgrt")
        with mock.patch.object(SourcesV5xl, "prob", lambda self, t, r, v: np.full((1024, 256), 200, np.uint8)):
            x = s.packed("outdoor/dev", 0, TRAIN_SPEC)
        self.assertEqual(tuple(x.shape), (2, 1024, 256))
        self.assertEqual((int(x[0].sum()), int(x[1, 0, 0])), (1024, 200))
        s = SourcesV5xl("ltok")
        with mock.patch.object(s.tokens.__class__, "__call__", lambda self, v, t, r: np.ones((1024, 512), np.float16)):
            x = s.packed("outdoor/dev", 0, TRAIN_SPEC)
            y = s.packed("outdoor/dev", 0, {**TRAIN_SPEC, "keep_rad": 0.0})
        self.assertEqual(tuple(x.shape), (1024, 768))
        self.assertEqual((float(x[:, :512].float().sum()), float(x[:, 512:].float().sum())), (1024 * 512, 1024))
        self.assertEqual(float(y[:, :512].float().sum()), 0.0)                                       # radar absent: no tokens read
        self.assertEqual(int(SourcesV5xl("l").packed("outdoor/dev", 0, TRAIN_SPEC).sum()), 1024)

    def test_final_traces_are_refused(self):
        from sbev.data_v5xl import SourcesV5xl
        with self.assertRaises(ValueError):
            SourcesV5xl("l").lidar("outdoor/shadyside.west", 0, "u_clean")


class ModelLayoutTest(unittest.TestCase):
    def test_lidar_band_covers_height_bins_2_to_4(self):
        from sbev.model_v5xl import LIDAR_CH, LIDAR_Y
        self.assertEqual(LIDAR_Y, [2, 3, 4])
        self.assertEqual(LIDAR_CH, 15)

    def test_v5xl_files_are_outside_the_registered_sets(self):
        from sbev.common_v5 import V4_DEPENDENCIES, V5_FILES
        from sbev.train_v5x import V5X_FILES
        from sbev.train_v5xl import V5XL_FILES
        new = {"sbev/model_v5xl.py", "sbev/data_v5xl.py", "sbev/train_v5xl.py"}
        self.assertFalse(new & set(V5_FILES + V4_DEPENDENCIES + V5X_FILES))
        self.assertTrue(new <= set(V5XL_FILES))

    def test_wrapper_refuses_other_columns_and_folds(self):
        from sbev.train_v5xl import main
        for argv in (["--column", "cr_tok", "--fold", "fifth"], ["--column", "c_l", "--fold", "central"], ["--column"]):
            with self.assertRaises(SystemExit):
                main(argv)


class FrontEndRuleTest(unittest.TestCase):
    def test_rule(self):
        from v5x_frontend import decide
        self.assertEqual(decide(None, 0.854)[0], "cl_r_tok")             # C+R-tok not scored yet: tokens by default
        self.assertEqual(decide(0.855, 0.854)[0], "cl_r_tok")
        self.assertEqual(decide(0.854, 0.854)[0], "cl_r_grt")            # equal is not above
        self.assertEqual(decide(0.80, 0.854)[0], "cl_r_grt")

    def test_contrast_rows(self):
        from v5x_lidar_contrast import row_for, rows_in_order
        self.assertEqual(row_for("c", "sector30"), "clean")
        self.assertEqual(row_for("c", "rain_s1_rc"), "rain_s1")
        self.assertEqual(row_for("cr_grt", "rain_s1_rc"), "rain_s1_rc")
        self.assertEqual(row_for("c_l", "sector30"), "sector30")
        kinds = {k for k, _ in rows_in_order()}
        self.assertEqual(sum(k.startswith("claim") for k, _ in rows_in_order()), 19)
        self.assertEqual(len(kinds), 3)


@unittest.skipUnless(os.environ.get("V5X_MODEL_TEST") and torch.cuda.is_available(), "builds Segnet on a GPU; set V5X_MODEL_TEST=1")
class ModelTest(unittest.TestCase):
    def test_each_column_runs_and_absent_radar_ignores_it(self):
        from sbev.model_v5xl import SimpleBEVDetL
        dev = "cuda:0"
        img = torch.randint(0, 255, (1, 3, 240, 448), dtype=torch.uint8, device=dev)
        one, zero = torch.ones(1, device=dev), torch.zeros(1, device=dev)
        lid = (torch.rand(1, 1024, 256, device=dev) > 0.9).to(torch.uint8)
        for radar, make in (("none", lambda: lid), ("grt", lambda: torch.stack([lid[0], torch.randint(0, 255, (1024, 256), device=dev, dtype=torch.uint8)])[None]),
                            ("tok", lambda: torch.cat([torch.randn(1, 1024, 512, device=dev).half(), lid.half()], 2))):
            m = SimpleBEVDetL(radar).to(dev).eval()
            with torch.no_grad():
                a, b = m(img, make(), None, one, zero)["seg"], m(img, make(), None, one, zero)["seg"]
            self.assertEqual(tuple(a.shape)[1], 3)
            if radar != "none":                      # LiDAR is the same in both calls; radar absent -> the random radar part does not matter
                self.assertTrue(torch.equal(a, b), radar)


if __name__ == "__main__":
    unittest.main()
