"""v5 extra 1, C+R-tok (docs/designs/v5-extra-rtok.md): adapter geometry and layout, the token store, the wrapper's name swap, the guard. CPU only, synthetic data."""
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

from sbev import model as M
from sbev import model_v5x as MX


class AdapterGeometryTest(unittest.TestCase):
    def test_256_column_warp_matches_the_native_warp_on_a_smooth_map(self):
        """A map linear in azimuth and range, pooled x 4 over azimuth (mean), read through the 256-column grid equals the native map read through C+R-GRT's
        RadarToCart: the pooled grid's coordinates are the native ones."""
        az = np.arange(M.N_AZ, dtype=np.float32)[:, None]
        rng = np.arange(M.N_RNG, dtype=np.float32)[None]
        native = torch.from_numpy((0.01 * az + 0.02 * rng)[None])                       # [1, 1024, 256]
        pooled = native.view(1, 256, 4, 256).mean(2)[:, None]                           # [1, 1, 256, 256]
        a = M.RadarToCart()(native)[0, 0]
        b = torch.nn.functional.grid_sample(pooled, MX.polar256_grid_for_cart(), align_corners=True)[0, 0]
        g = M.polar_grid_for_cart()[0]                                                   # [Z, X, (range, azimuth)] normalised
        inside = (g[..., 0].abs() < 1) & (g[..., 1].abs() < 0.985)                      # inside the polar grid, |az| < ~88.7 deg: the pooled grid's outer
        #                                                                                  1.5 native columns at +-90 deg fall outside it (zero padding there)
        self.assertGreater(int(inside.sum()), 50000)
        self.assertLess(float((a - b)[inside].abs().max()), 1e-3)

    def test_depth_to_space_layout(self):
        """Output channel k of sub-cell (sa, sr) of token (a, r) lands at polar [k, a * 4 + sa, r * 16 + sr]."""
        t = MX.TokToCart(ch=2)
        with torch.no_grad():
            t.proj.weight.zero_()
            t.proj.bias.copy_(torch.arange(2 * MX.SA * MX.SR, dtype=torch.float32))       # channel ((k * 4) + sa) * 16 + sr
        p = t.polar(torch.randn(1, MX.N_TOK, MX.D_TOK))[0]
        self.assertEqual(tuple(p.shape), (2, 256, 256))
        for k, a, r, sa, sr in ((0, 0, 0, 0, 0), (1, 63, 15, 3, 15), (0, 10, 7, 2, 5), (1, 31, 0, 1, 9)):
            self.assertEqual(float(p[k, a * 4 + sa, r * 16 + sr].detach()), float((k * 4 + sa) * 16 + sr))

    def test_adapter_output_shape_and_layernorm_scale_invariance(self):
        t = MX.TokToCart()
        tok = torch.randn(2, MX.N_TOK, MX.D_TOK)
        y = t(tok)
        self.assertEqual(tuple(y.shape), (2, M.META_CH, M.Z, M.X))
        self.assertTrue(torch.allclose(y, t(tok * 7.0), atol=1e-4))          # per-token LayerNorm: the token's scale does not matter


class TokStoreTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: __import__("shutil").rmtree(self.tmp))
        from sbev import data_v5x as DX
        self.DX = DX
        root = self.tmp / "occ2d_small"
        full = root / "clean/outdoor/devtrace"
        full.mkdir(parents=True)
        np.save(full / "tokens.npy", np.arange(3 * 4, dtype=np.float16).reshape(3, 2, 2))
        sc = root / "scale/clean/bike/train"
        sc.mkdir(parents=True)
        np.save(sc / "tokens.npy", np.full((2, 2, 2), 5, np.float16))
        np.save(sc / "rows.npy", np.array([10, 40]))
        for fam in ("v5/rain_s1", "v5x/smoke_s2"):
            d = root / fam / "outdoor/devtrace"
            d.mkdir(parents=True)
            np.save(d / "tokens.npy", np.full((1, 2, 2), 9, np.float16))
            np.save(d / "rows.npy", np.array([2]))
        (root / "v5/rain_s1/outdoor/devtrace/v5_degradation.json").write_text(json.dumps({"sha256": "good"}))
        def refuse_final(traces):
            if any("final" in t for t in traces):
                raise SystemExit("final fold")
            return list(traces)

        patches = [mock.patch.object(DX, "tok_root", lambda: root), mock.patch.object(DX, "degradation_sha", lambda: "good"),
                   mock.patch("fusion.dev_split.refuse_final", refuse_final)]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)

    def test_full_cache_rows_are_radar_rows_and_scale_rows_are_looked_up(self):
        s = self.DX.TokStore()
        self.assertEqual(s("clean", "outdoor/devtrace", 1).tolist(), [[4, 5], [6, 7]])
        self.assertEqual(s("clean", "bike/train", 40).tolist(), [[5, 5], [5, 5]])
        self.assertTrue(s.has("clean", "bike/train", 10) and not s.has("clean", "bike/train", 11))
        with self.assertRaises(KeyError):
            s("clean", "bike/train", 11)

    def test_degraded_folders_need_the_v5_stamp_and_smoke_reads_v5x(self):
        s = self.DX.TokStore()
        self.assertEqual(float(s("rain_s1", "outdoor/devtrace", 2)[0, 0]), 9.0)
        with self.assertRaises(SystemExit):
            s("smoke_s2", "outdoor/devtrace", 2)                 # v5x/smoke_s2 exists but carries no stamp
        self.assertIn("v5x/smoke_s2", str(s.folder("smoke_s2", "outdoor/devtrace")[0]))
        with self.assertRaises(KeyError):
            s.folder("night_s1", "outdoor/devtrace")              # night radar is clean: no night tokens exist or are read

    def test_final_traces_are_refused(self):
        with self.assertRaises(SystemExit):
            self.DX.TokStore()("clean", "outdoor/shadyside.final", 0)


class WrapperTest(unittest.TestCase):
    def test_names_are_swapped_and_restored(self):
        import sbev.data_v5 as D
        import sbev.model_v5 as M5
        import sbev.train_v5 as T
        from sbev.train_v5x import v5x_names, weight_hashes_v5x
        before = (T.COLUMNS_V5, M5.SimpleBEVDet, D.RowSetV5, D.model_kind_v5, T.weight_hashes_v5, T.NC_DERIVED_V5)
        with v5x_names():
            self.assertEqual(T.COLUMNS_V5["cr_tok"][1], "tok")
            self.assertIn("cr_grt", T.COLUMNS_V5)
            self.assertIn("cr_tok", T.NC_DERIVED_V5)
            self.assertEqual(D.model_kind_v5("tok"), "tok")
            self.assertEqual(D.model_kind_v5("grt"), before[3]("grt"))
            self.assertIs(T.weight_hashes_v5, weight_hashes_v5x)
        self.assertEqual(before, (T.COLUMNS_V5, M5.SimpleBEVDet, D.RowSetV5, D.model_kind_v5, T.weight_hashes_v5, T.NC_DERIVED_V5))

    def test_weight_hashes_cover_the_v5_set_and_the_v5x_files(self):
        from sbev.common_v5 import weight_hashes_v5
        from sbev.train_v5x import V5X_FILES, weight_hashes_v5x
        h = weight_hashes_v5x()
        self.assertTrue(set(weight_hashes_v5()) <= set(h))
        self.assertTrue(set(V5X_FILES) <= set(h))

    def test_other_columns_and_folds_are_refused(self):
        from sbev.train_v5x import main
        with self.assertRaises(SystemExit):
            main(["--column", "cr_grt", "--fold", "fifth"])
        with self.assertRaises(SystemExit):
            main(["--column", "cr_tok", "--fold", "central"])

    def test_the_registered_v5_files_are_untouched(self):
        """C+R-tok adds files only: no v5 file lists a v5x file, so the running v5 columns' weight hashes do not depend on this addendum."""
        from sbev.common_v5 import V4_DEPENDENCIES, V5_FILES
        from sbev.train_v5x import V5X_FILES
        self.assertFalse(set(V5X_FILES) & set(V5_FILES + V4_DEPENDENCIES))


class GuardTest(unittest.TestCase):
    def test_rate_is_measured_on_wall_time_after_a_window(self):
        from sbev.v5x_guard import verdict
        v = lambda step0, step, ref, now, booked=0.1: verdict(step0, step, ref, now, 0.0, booked, 200, 600, 0.55, 20, 25000)   # noqa: E731
        self.assertEqual(v(0, 150, None, 300), ("wait", None))                     # fewer than 200 steps since this attempt started
        text, ref = v(0, 210, None, 400)
        self.assertEqual((text, ref), ("wait", (400, 210)))                       # first reference
        self.assertEqual(v(0, 300, ref, 700)[0], "wait")                          # window not over
        self.assertTrue(v(0, 210 + 360, ref, 1000)[0].startswith("ok"))           # 360 steps in 600 s = 0.60 steps/s
        self.assertIn("rate below", v(0, 210 + 300, ref, 1000)[0])                # 0.50 steps/s
        self.assertIn("passes the stop", v(0, 210 + 340, ref, 1000, booked=8.0)[0])
        self.assertEqual(v(3000, 3100, None, 50)[0], "wait")                      # a resumed attempt counts its own steps

    def test_trailing_flag_is_a_usage_error(self):
        from sbev.train_v5x import main
        with self.assertRaises(SystemExit):
            main(["--column"])


@unittest.skipUnless(os.environ.get("V5X_MODEL_TEST") and torch.cuda.is_available(), "builds Segnet res101 on a GPU (Segnet needs CUDA); set V5X_MODEL_TEST=1")
class ModelTest(unittest.TestCase):
    def test_absent_radar_ignores_the_tokens(self):
        dev = "cuda:0"
        m = MX.SimpleBEVDetTok().to(dev).eval()
        img = torch.randint(0, 255, (1, 3, 240, 448), dtype=torch.uint8, device=dev)
        kr, kc = torch.zeros(1, device=dev), torch.ones(1, device=dev)
        with torch.no_grad():
            a = m(img, torch.randn(1, MX.N_TOK, MX.D_TOK, device=dev), None, kc, kr)["seg"]
            b = m(img, torch.randn(1, MX.N_TOK, MX.D_TOK, device=dev), None, kc, kr)["seg"]
            c = m(img, torch.randn(1, MX.N_TOK, MX.D_TOK, device=dev), None, kc, torch.ones(1, device=dev))["seg"]
        self.assertEqual(tuple(a.shape), (1, 3, M.Z, M.X))
        self.assertTrue(torch.equal(a, b))
        self.assertFalse(torch.equal(a, c))                   # with the radar present, the tokens reach the output


if __name__ == "__main__":
    unittest.main()
