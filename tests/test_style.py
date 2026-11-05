"""The design tokens exist, named colours do not drift, and the palette keeps the properties it was picked for (docs/design-system.md)."""
import re
import unittest

from eval import style as S

# A change here is a deliberate edit of the design system: update docs/design-system.md and the Notion record with it.
PINNED_SENSORS = {"R": "#F0505A", "C": "#1D68FF", "L": "#009E81", "R+C": "#8B4DC3", "C+L": "#5996D6", "R+C+L": "#A84168"}
PINNED_INK = {"light": "#111111", "dark": "#F4F3EE"}
PINNED_FP = {"light": "#E8590C", "dark": "#FF8A3D"}
PINNED_FP_TEXT = {"light": "#C2410C", "dark": "#FF8A3D"}
HEX = re.compile(r"^#[0-9A-F]{6}$")
MODES = ("light", "dark")


class TokenTest(unittest.TestCase):
    def test_sensor_colours_do_not_drift(self):
        self.assertEqual(S.SENSORS, PINNED_SENSORS)

    def test_gt_is_black_on_light_and_white_on_dark(self):
        self.assertEqual(S.INK, PINNED_INK)

    def test_error_orange_does_not_drift(self):
        self.assertEqual(S.FP, PINNED_FP)
        self.assertEqual(S.BAD, S.FP)
        self.assertEqual(S.FP_TEXT, PINNED_FP_TEXT)
        self.assertGreaterEqual(S.contrast(S.FP_TEXT["light"], "#FFFFFF"), 4.5)   # text-safe on white
        self.assertGreaterEqual(S.contrast(S.FP_TEXT["dark"], S.SURFACE["dark"]), 4.5)

    def test_every_token_is_a_hex_colour_in_both_modes(self):
        for m in MODES:
            flat = [S.SURFACE[m], S.INK[m], S.MUTED[m], S.GRID[m], S.TP[m], S.FP[m], S.GOOD[m], S.UNRESOLVED[m], *S.SEVERITY[m], *S.CONDITION[m].values()]
            for c in flat:
                self.assertRegex(c, HEX, (m, c))
        for c in S.SENSORS.values():
            self.assertRegex(c, HEX)

    def test_roles_are_complete(self):
        self.assertEqual(tuple(S.SENSORS), S.ORDER)
        self.assertEqual(set(S.RECIPE), {"R+C", "C+L", "R+C+L"})
        for m in MODES:
            self.assertEqual(len(S.SEVERITY[m]), 4)
            self.assertEqual(set(S.CONDITION[m]), {"clean", "night", "rain", "snow", "smoke", "mud"})
        self.assertEqual(set(S.CONDITION_MARKER), set(S.CONDITION["light"]))
        self.assertEqual(set(S.GATE_STATE), {"pass", "below", "unresolved", "reference"})
        for name in ("CAPRA (R+C)", "CAPRA (R+C+L)", "GRLF (R+C)", "GRLF (R+C+L)", "GRT", "CFAR", "fixed map", "U-Net", "reliability", "entropy-steered"):
            self.assertIn(name, S.METHODS)

    def test_aliases_and_line_kwargs(self):
        self.assertEqual(S.canon("C+L+R"), "R+C+L")
        self.assertEqual(S.canon("L+R"), "R+L")
        self.assertEqual(S.sensor_color("C+R"), S.SENSORS["R+C"])
        ours, base = S.line_kwargs("CAPRA (R+C)", "light"), S.line_kwargs("GRLF (R+C)", "light")
        self.assertEqual(ours["color"], base["color"])          # same sensors, same hue
        self.assertGreaterEqual(ours["lw"], 2 * base["lw"])     # ours is at least twice as heavy, and filled
        self.assertEqual(ours["mfc"], ours["color"])
        self.assertEqual(base["mfc"], S.SURFACE["light"])
        self.assertEqual(S.line_kwargs("fixed map", "dark")["color"], S.MUTED["dark"])   # no sensor, no colour

    def test_ours_stands_out_and_baselines_recede(self):
        lw = {k: v["lw"] for k, v in S.METHODS.items()}
        for k, v in S.METHODS.items():
            if v["role"] == "ours":
                self.assertTrue(all(lw[k] > lw[o] for o, w in S.METHODS.items() if w["role"] != "ours"), k)


class MixTest(unittest.TestCase):
    def test_recipe_stripes_carry_one_colour_per_sensor(self):
        for mix, sensors in S.RECIPE.items():
            layers = S.mix_patches(mix, "light")
            colours = {layers[0]["facecolor"], *[p["edgecolor"] for p in layers]}
            self.assertEqual(colours, {S.SENSORS[k] for k in sensors}, mix)

    def test_single_sensor_is_solid(self):
        self.assertEqual(S.mix_patches("R", "dark"), [dict(facecolor=S.SENSORS["R"], edgecolor="none")])

    def test_mix_without_token_says_so(self):
        with self.assertRaises(KeyError) as cm:
            S.sensor_color("L+R")
        self.assertIn("no colour token", str(cm.exception))

    def test_apply_changes_colours_only(self):
        import matplotlib as mpl
        before = {k: mpl.rcParams[k] for k in ("font.size", "savefig.dpi", "hatch.linewidth", "axes.titleweight")}
        with mpl.rc_context():
            S.apply("dark")
            self.assertEqual(mpl.rcParams["figure.facecolor"], S.SURFACE["dark"])
            self.assertEqual({k: mpl.rcParams[k] for k in before}, before)


class StripeTest(unittest.TestCase):
    def mask(self):
        import numpy as np
        m = np.zeros((1024, 256), bool)
        m[500:560, 100:180] = True          # a large region
        m[300:303, 50:52] = True            # a thin blob of 6 cells, apart from the large region
        return m

    def test_large_region_is_striped_with_the_recipe_colours(self):
        x, y, c = S.bev_colours(self.mask(), "R+C", "light", period_m=1.0)
        big = c[6:]                                      # nonzero order is by azimuth: the 6 thin cells (az 300-302) come first
        self.assertEqual(set(big), {S.SENSORS["R"], S.SENSORS["C"], S.SENSORS["R+C"]})   # stripes inside, a solid rim in the mix colour
        striped = [v for v in big if v != S.SENSORS["R+C"]]
        self.assertGreater(len(striped), len(big) // 3)
        share = sum(v == S.SENSORS["R"] for v in striped) / len(striped)
        self.assertTrue(0.35 < share < 0.65, share)      # about half and half

    def test_three_sensor_mix_cycles_three_colours(self):
        _, _, c = S.bev_colours(self.mask(), "R+C+L", "light", period_m=1.0)
        self.assertTrue({S.SENSORS["R"], S.SENSORS["C"], S.SENSORS["L"]} <= set(c[6:]))

    def test_thin_region_and_single_sensor_stay_solid(self):
        _, _, c = S.bev_colours(self.mask(), "R+C", "light", period_m=1.0)
        self.assertEqual(set(c[:6]), {S.SENSORS["R+C"]})
        _, _, c = S.bev_colours(self.mask(), "R", "light")
        self.assertEqual(set(c), {S.SENSORS["R"]})

    def test_stripes_are_deterministic_and_follow_the_period(self):
        import numpy as np
        a = S.bev_colours(self.mask(), "R+C", "light", period_m=1.0)[2]
        b = S.bev_colours(self.mask(), "R+C", "light", period_m=1.0)[2]
        self.assertTrue((a == b).all())
        wide = S.bev_colours(self.mask(), "R+C", "light", period_m=4.0)[2]
        self.assertGreater(int((a[1:] != a[:-1]).sum()), int((wide[1:] != wide[:-1]).sum()))   # a finer period changes colour more often
        self.assertEqual(set(S.bev_colours(self.mask(), "R+C", "light", period_m=40.0)[2]), {S.SENSORS["R+C"]})   # no region is a period wide: all solid
        self.assertAlmostEqual(S.stripe_period_m(820, 41, 12), 0.6, delta=0.01)


class GridTest(unittest.TestCase):
    def test_stripe_grid_is_the_scoreboard_grid(self):
        from scoreboard import defs
        self.assertEqual((S.BEV_AZ, S.BEV_RES_M), (defs.N_AZ, defs.RES))


class PaletteTest(unittest.TestCase):
    """The properties it was validated for, with the dataviz validator's thresholds (all pairs, Machado 2009, OKLab x 100)."""

    def test_marks_are_readable_on_both_backgrounds(self):
        for m in MODES:
            for k, c in S.SENSORS.items():
                self.assertGreaterEqual(S.contrast(c, S.SURFACE[m]), 3.0, (m, k))

    def test_gt_ink_is_readable_on_its_background(self):
        for m in MODES:
            self.assertGreaterEqual(S.contrast(S.INK[m], S.SURFACE[m]), 12)
        self.assertLess(S.contrast(S.INK["light"], S.SURFACE["dark"]), 1.5)   # why black GT flips on a dark background

    def test_every_pair_is_distinct_with_normal_vision_and_cvd(self):
        self.assertGreaterEqual(S.worst_pair(S.SENSORS, "normal")[0], 15.0)
        self.assertGreaterEqual(S.worst_pair(S.SENSORS, "protan")[0], 8.0)
        self.assertGreaterEqual(S.worst_pair(S.SENSORS, "deutan")[0], 8.0)

    def test_error_orange_is_distinct_from_radar_red_with_normal_vision(self):
        for m in MODES:
            self.assertGreaterEqual(S.delta_e(S.FP[m], S.SENSORS["R"]), 7.0, m)

    def test_severity_is_monotone_in_lightness(self):
        for m in MODES:
            y = [S.contrast(c, "#000000") for c in S.SEVERITY[m]]
            self.assertEqual(y, sorted(y) if m == "dark" else sorted(y, reverse=True))


if __name__ == "__main__":
    unittest.main()
