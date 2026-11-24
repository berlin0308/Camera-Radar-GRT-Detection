"""scripts/v5r_cr_waiter.sh (docs/designs/v5-robust-train.md section 0b, item 5) with a stub driver: it reruns the driver after a
contention stop only, and passes any other exit through."""
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
STUB = """#!/usr/bin/env bash
n=$(cat "$CALLS" 2>/dev/null || echo 0); n=$((n + 1)); echo $n > "$CALLS"
code=$(sed -n "${n}p" "$PLAN")
case "$code" in
  contention) touch "$L/contention_cr_grt_v5r.stopped"; echo "===== cr_grt_v5r stopped by the contention watchdog on GPU 3" >> "$L/pair.log"; exit 1 ;;
  *) rm -f "$L/contention_cr_grt_v5r.stopped"; exit "$code" ;;
esac
"""


class Waiter(unittest.TestCase):
    def run_plan(self, plan):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "scripts/lib").mkdir(parents=True)
            shutil.copy(REPO / "scripts/v5r_cr_waiter.sh", d / "scripts")
            shutil.copy(REPO / "scripts/lib/paths.sh", d / "scripts/lib")
            (d / "scripts/run_v5r_cr.sh").write_text(STUB)
            root = d / "root"
            logs = root / "data_s4/scoreboard_v5/v5r/cr/logs"
            logs.mkdir(parents=True)
            (d / "plan").write_text("\n".join(plan) + "\n")
            env = {k: v for k, v in os.environ.items() if k not in ("V5_ROOT", "IQ1M_DATA")}
            env.update(CAPSTONE_ROOT=str(root), CALLS=str(d / "calls"), PLAN=str(d / "plan"), L=str(logs), V5RCR_WAITER_PAUSE="0")
            p = subprocess.run(["bash", str(d / "scripts/v5r_cr_waiter.sh")], env=env, capture_output=True, text=True, timeout=60)
            return p.returncode, int((d / "calls").read_text()), p.stdout

    def test_reruns_after_contention_then_finishes(self):
        rc, calls, out = self.run_plan(["contention", "contention", "0"])
        self.assertEqual((rc, calls), (0, 3))
        self.assertIn("pair finished", out)
        self.assertNotIn("third contention stop", out)

    def test_third_contention_stop_is_reported_and_waiting_goes_on(self):
        rc, calls, out = self.run_plan(["contention"] * 3 + ["0"])
        self.assertEqual((rc, calls), (0, 4))
        self.assertIn("third contention stop on cr_grt_v5r: tell main", out)

    def test_other_stop_ends_the_waiter_with_its_code(self):
        rc, calls, out = self.run_plan(["5"])
        self.assertEqual((rc, calls), (5, 1))
        self.assertIn("not a contention stop", out)


if __name__ == "__main__":
    unittest.main()
