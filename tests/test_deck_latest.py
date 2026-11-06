"""Version lines on the Notebook slides: which slides are OLD, as of when, with which protocol and commit."""
import importlib.util
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("deck_latest", REPO / "scripts" / "deck_latest.py")
L = importlib.util.module_from_spec(spec)
spec.loader.exec_module(L)


class TagTest(unittest.TestCase):
    def test_commit_is_the_first_master_commit_that_contains_the_state(self):
        self.assertEqual(L.commit_for("9/24".replace("9", "09")), "bac1b1a")
        self.assertEqual(L.commit_for("10/10"), "b4f218b")
        self.assertEqual(L.commit_for("10/16"), "85acfd6")
        self.assertEqual(L.commit_for("10/18"), "e52c60a")      # formal protocol work, committed 11/03
        self.assertEqual(L.commit_for("11/04"), "706f852")

    def test_protocol_follows_the_date(self):
        self.assertEqual(L.protocol_for("10/12"), "none (before v1)")
        self.assertEqual(L.protocol_for("10/17"), "v1 (superseded)")
        self.assertIn("v3", L.protocol_for("10/18"))

    def test_result_slides_are_old_and_explainers_are_background(self):
        old, text = L.tag_text("r-scoreboard", "lab")
        self.assertTrue(old)
        self.assertTrue(text.startswith("OLD · as of 10/10 · protocol none (before v1) · commit b4f218b"))
        old, text = L.tag_text("ld-q", "learn-doppler")
        self.assertFalse(old)
        self.assertTrue(text.startswith("background · as of 10/13"))
        self.assertTrue(L.tag_text("status", "intro")[0])        # the 10/12 status snapshot is old although its section is not
        self.assertTrue(L.tag_text("t2-result", "learn-t2")[0])   # a result slide inside an explainer section

    def test_final_trace_note_only_on_result_slides_from_10_15(self):
        self.assertIn("final-trace", L.tag_text("res-main", "results")[1])
        self.assertNotIn("final-trace", L.tag_text("r-table0", "lab")[1])
        self.assertNotIn("final-trace", L.tag_text("m-cover", "matt")[1])

    def test_every_section_has_a_date(self):
        for sec in L.OLD_SECTIONS | L.RESULT_SECTIONS:
            self.assertIn(sec, L.SECTION_DATE)

    def test_add_tag_twice_leaves_one_line(self):
        html = '<section id="x"><aside>n</aside></section>'
        once = L.add_tag(html, "OLD · a", True, False)
        self.assertEqual(L.add_tag(once, "OLD · b", True, False).count("bottom:6px"), 1)
        self.assertIn("OLD · b", L.add_tag(once, "OLD · b", True, False))

    def test_slide_with_a_date_does_not_need_its_section_in_the_table(self):
        self.assertEqual(L.tag_text("status", "no-such-section")[1][:21], "OLD · as of 10/12 · p")

    def test_add_tag_goes_before_the_notes_and_changes_nothing_else(self):
        html = '<section id="x"><p>text</p><aside>notes</aside></section>'
        out = L.add_tag(html, "OLD · as of 10/10", True, False)
        self.assertEqual(out.replace(out[out.index("<p style=\"position:absolute;left:128px;bottom:6px"):out.index("<aside>")], ""), html)
        self.assertIn("#C2410C", out)
        self.assertIn("#FF8A3D", L.add_tag(html, "x", True, True))      # on a dark slide the orange is the light one


if __name__ == "__main__":
    unittest.main()
