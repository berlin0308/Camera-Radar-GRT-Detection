"""sbev.budget: the Track A line excludes ledger files that have their own line (amend)."""
import json
import tempfile
import unittest
from pathlib import Path

from sbev.budget import ledger_rows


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
            self.assertEqual(sum(r["gpu_s"] for r in ledger_rows(d)), 10800)
            self.assertEqual(sum(r["gpu_s"] for r in ledger_rows(d, "amend")), 36000)

    def test_missing_files_and_dirs(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            self.assertEqual(ledger_rows(d, "amend"), [])
            self.assertEqual(ledger_rows(d / "none"), [])


if __name__ == "__main__":
    unittest.main()
