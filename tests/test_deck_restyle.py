"""The deck restyle changes colours only: text, notes and layout stay, and the rules of docs/design-system.md hold."""
import importlib.util
import unittest
from pathlib import Path

from eval import style as S

REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("deck_restyle", REPO / "scripts" / "deck_restyle.py")
R = importlib.util.module_from_spec(spec)
spec.loader.exec_module(R)

LIGHT = '<section id="x" style="background:#F6F4EF;color:#1B2430">%s<aside>Notes #A84F17 stay.</aside></section>'
DARK = '<section id="x" style="background:#1B2430;color:#F6F4EF">%s<aside>n</aside></section>'


class RestyleTest(unittest.TestCase):
    def test_eyebrow_orange_becomes_neutral(self):
        out = R.restyle(LIGHT % '<p style="letter-spacing:2px;color:#A84F17">Results</p>', "notebook", "x")
        self.assertIn(f"color:{R.SLATE}", out)
        self.assertNotIn("#A84F17", out.split("<aside>")[0])

    def test_our_row_gets_the_rc_tint_and_a_card_a_neutral_tint(self):
        out = R.restyle(LIGHT % '<table><tr style="background:#FBE3CF"><td>CAPRA</td></tr></table><div style="background:#FBE3CF;border:2px solid #E07A2E">k</div>', "notebook", "x")
        self.assertIn(f"tr style=\"background:{R.OURS_TINT}", out)
        self.assertIn(f"background:{R.NEUTRAL_TINT};border:2px solid {R.SLATE}", out)

    def test_on_a_dark_slide_accents_turn_light(self):
        out = R.restyle(DARK % '<h3 style="color:#F0A35E">Why</h3><div style="border:2px solid #E07A2E">x</div>', "notebook", "x")
        self.assertIn(f"color:{R.INK_ON_DARK}", out)
        self.assertIn(f"solid {R.SLATE_ON_DARK}", out)

    def test_text_tied_orange_stays_so_the_sentence_stays_true(self):
        html = LIGHT % '<tr style="background:#FBE3CF"><td>橘色兩列</td></tr>'
        self.assertIn("#FBE3CF", R.restyle(html, "notebook", "r-scoreboard"))
        self.assertNotIn("#FBE3CF", R.restyle(html, "notebook", "other"))

    def test_figure_tied_colours_stay(self):
        html = LIGHT % '<td style="color:#E07A2E">A</td><p style="color:#A84F17">eyebrow</p>'
        out = R.restyle(html, "notebook", "t2-camera")
        self.assertIn("#E07A2E", out)            # names a box in the unchanged figure
        self.assertNotIn("#A84F17", out.split("<aside>")[0])

    def test_sensor_charts_use_tokens_and_marker_shapes(self):
        svg = ('<svg aria-label="a"><polygon points="0,0" fill="#2563EB"/><circle cx="10" cy="20" r="5.5" fill="#2563EB"/><circle cx="30" cy="40" r="5.5" fill="#16A34A"/>'
               '<circle cx="50" cy="60" r="5.5" fill="#E07A2E"/></svg>')
        legend = "".join(f'<span style="display:inline-flex;align-items:center;gap:10px;font-size:28px;font-weight:600"><span style="display:inline-block;width:34px;height:8px;border-radius:4px;background:{c}"></span>{n}</span>'
                         for c, n in (("#2563EB", "Camera"), ("#16A34A", "LiDAR"), ("#E07A2E", "Radar")))
        out = R.dt_sensors(svg + legend)
        self.assertIn(f'<rect x="4.5" y="14.5" width="11" height="11" fill="{S.SENSORS["C"]}"/>', out)    # camera: square
        self.assertIn(f'fill="{S.SENSORS["L"]}"/>', out)
        self.assertIn(f'<circle cx="50" cy="60" r="5.5" fill="{S.SENSORS["R"]}"/>', out)                    # radar: circle
        for old in ("#2563EB", "#16A34A", "#E07A2E"):
            self.assertNotIn(old, out)

    def test_speed_curve_series_follow_the_legend(self):
        svg = ('<polyline points="1,1" fill="none" stroke="#E07A2E" stroke-width="5" stroke-dasharray=""/><circle cx="1" cy="1" r="8" fill="#E07A2E"/>'
               '<polyline points="1,1" fill="none" stroke="#5B8C5A" stroke-width="5" stroke-dasharray="8 6"/><circle cx="1" cy="1" r="8" fill="#5B8C5A"/>')
        out = R.sf_curve(svg)
        self.assertIn(f'stroke="{S.SENSORS["R"]}"', out)
        self.assertIn(f'stroke="{S.SENSORS["R+C+L"]}"', out)
        self.assertIn('stroke-dasharray="8 6"', out)         # the dash stays: a second encoding

    def test_figure_swaps_apply_only_to_their_deck(self):
        old, new = next(iter(R.FIGURE_SWAPS["hff"].items()))
        html = LIGHT % f'<img src="{old}" alt="a">'
        self.assertIn(new, R.restyle(html, "hff", "x"))
        self.assertIn(old, R.restyle(html, "notebook", "x"))


class LoudFailureTest(unittest.TestCase):
    def test_handler_that_matches_nothing_raises(self):
        with self.assertRaises(ValueError):
            R.sf_curve("<svg><polyline points='1,1' stroke='#E07A2E'/></svg>")
        with self.assertRaises(ValueError):
            R.dt_sensors("<svg></svg>")

    def test_alt_text_and_layout_changes_are_refused(self):
        old = LIGHT % '<img src="/_blob/a" alt="map" style="width:100px;height:50px">'
        with self.assertRaises(ValueError):
            R.check_unchanged(old, old.replace('alt="map"', 'alt="other"'), "x")
        with self.assertRaises(ValueError):
            R.check_unchanged(old, old.replace("width:100px", "width:120px"), "x")
        R.check_unchanged(old, R.restyle(old, "notebook", "x"), "x")


class InvariantTest(unittest.TestCase):
    def test_changed_text_or_notes_are_refused(self):
        old = LIGHT % "<p>0.569</p>"
        R.check_unchanged(old, R.restyle(old, "notebook", "x"), "x")
        with self.assertRaises(ValueError):
            R.check_unchanged(old, old.replace("0.569", "0.570"), "x")
        with self.assertRaises(ValueError):
            R.check_unchanged(old, old.replace("Notes #A84F17 stay.", "Notes changed."), "x")

    def test_restyle_never_touches_notes(self):
        html = LIGHT % '<p style="color:#A84F17">a</p>'
        self.assertEqual(R.notes(html), R.notes(R.restyle(html, "notebook", "x")))

    def test_every_mapped_colour_is_a_token_or_a_listed_neutral(self):
        keep = R.NEUTRAL | set(S.SENSORS.values()) | {S.TP["light"], S.FP["light"], S.FP_TEXT["light"], S.GOOD["light"], R.OURS_TINT, R.BAD_TINT, R.GOOD_TINT, R.GOOD_BORDER, R.GOOD_DARK, R.SLATE_TEXT}
        for c in (R.SLATE, R.SLATE_ON_DARK, R.INK_ON_DARK, R.OURS_TINT, R.NEUTRAL_TINT, R.BAD, R.BAD_TEXT, R.GOOD_C):
            self.assertIn(c.upper(), {k.upper() for k in keep}, c)


if __name__ == "__main__":
    unittest.main()
