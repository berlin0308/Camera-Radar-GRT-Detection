"""sbev.budget: the Track A line excludes ledger files that have their own line (amend, explore, realworld, v5)."""
import json
import tempfile
import unittest
from pathlib import Path

from sbev.budget import OWN_LINES, ledger_rows


def book(d: Path, name: str, secs: float) -> None:
    with open(d / f"{name}.jsonl", "a") as f:
        f.write(json.dumps({"stage": "x", "gpu_s": secs, "time": "t"}) + "\n")


class Lines(unittest.TestCase):
    def test_default_is_track_a_only(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            book(d, "driver", 3600)
            book(d, "extra", 7200)           # any other file still counts for Track A
            book(d, "amend", 36000)
            book(d, "explore", 2160)
            book(d, "realworld", 2556)
            book(d, "v5", 4000)
            self.assertEqual(sum(r["gpu_s"] for r in ledger_rows(d)), 10800)
            for name, secs in (("amend", 36000), ("explore", 2160), ("realworld", 2556), ("v5", 4000)):
                self.assertEqual(sum(r["gpu_s"] for r in ledger_rows(d, name)), secs)

    def test_own_lines_are_exactly_these(self):
        self.assertEqual(OWN_LINES, {"amend", "explore", "realworld", "v5"})

    def test_missing_files_and_dirs(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            self.assertEqual(ledger_rows(d, "amend"), [])
            self.assertEqual(ledger_rows(d / "none"), [])


if __name__ == "__main__":
    unittest.main()
