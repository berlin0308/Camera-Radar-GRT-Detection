"""sbev.budget: the Track A line excludes ledger files that have their own line (amend, explore, realworld, v5)."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from sbev.budget import OWN_LINES, book as add_booking, ledger_rows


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
        self.assertEqual(OWN_LINES, {"amend", "explore", "realworld", "v5", "v5x", "v5r", "v5rcr"})

    def test_missing_files_and_dirs(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            self.assertEqual(ledger_rows(d, "amend"), [])
            self.assertEqual(ledger_rows(d / "none"), [])

    def test_book_records_host_and_keeps_the_line(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t) / "ledger"
            add_booking(d, "explore", "smoke", 90)
            add_booking(d, None, "stage", 10)
            (r,) = ledger_rows(d, "explore")
            self.assertEqual((r["stage"], r["gpu_s"]), ("smoke", 90))
            self.assertTrue(r["host"])
            self.assertEqual([x["gpu_s"] for x in ledger_rows(d)], [10])       # explore stays off Track A

    def test_parallel_bookings_keep_every_line(self):
        code = "import sys; from pathlib import Path; from sbev.budget import book\nfor i in range(40): book(Path(sys.argv[1]), 'explore', 'p' + sys.argv[2], 1)"
        with tempfile.TemporaryDirectory() as t:
            ps = [subprocess.Popen([sys.executable, "-c", code, t, str(k)], cwd=Path(__file__).resolve().parents[1]) for k in range(6)]
            self.assertEqual([p.wait() for p in ps], [0] * 6)
            self.assertEqual(len(ledger_rows(Path(t), "explore")), 240)        # json.loads would raise on an interleaved line


if __name__ == "__main__":
    unittest.main()
