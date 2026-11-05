"""The det-v1 decision-record slide: builds, carries the decision tag and its source, no text under 24 px, numbers as in the design doc."""
import re
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import deck_detv1_slide as D  # noqa: E402
from scripts.deck_latest import CURRENT  # noqa: E402


class DetV1SlideTest(unittest.TestCase):
    def setUp(self):
        self.html = D.slide()

    def test_one_section_with_its_id(self):
        self.assertEqual(self.html.count("<section "), 1)
        self.assertIn('id="det-v1-decision"', self.html)
        self.assertTrue(D.SID.startswith(CURRENT))      # deck_latest.py leaves it without an OLD / background line

    def test_decision_record_and_source(self):
        self.assertIn("decision record · as of 11/06", self.html)
        self.assertIn("PR #10 @ 6a9aed0", self.html)
        self.assertIn("docs/designs/detection-protocol.md", self.html)

    def test_no_text_under_24px(self):
        sizes = [int(s) for s in re.findall(r"font-size:(\d+)px", self.html)]
        self.assertTrue(sizes)
        self.assertGreaterEqual(min(sizes), 24)

    def test_numbers_from_the_doc(self):
        for s in ("0.86（κ 0.77）", "0.71（κ 0.39）", "&lt; 1.0 m", "&lt; 2.5 m", "≈ 540", "180 框", "60 幀", "≈ 5 GPU-h", "15 台"):
            self.assertIn(s, self.html)

    def test_no_raw_less_than_in_text(self):
        text = re.sub(r"<[^>]*>", "", self.html)
        self.assertNotIn("<", text)

    def test_flow_has_five_steps(self):
        self.assertEqual(self.html.count("<svg "), 4)    # four arrows between five columns


if __name__ == "__main__":
    unittest.main()
