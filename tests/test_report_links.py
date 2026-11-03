"""scripts/protocol_v3_report.py: a dangling result link is an error, a result never computed is an empty cell."""
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
HAS_DEPS = all(importlib.util.find_spec(m) for m in ("numpy", "yaml"))

CASE = """
import json, sys
from pathlib import Path
import numpy as np
from scripts.protocol_v3_report import C, link_metrics, load
tr = ["outdoor/fifth"]
real = C / "real/outdoor/fifth"; real.mkdir(parents=True)
np.savez(real / "metrics.npz", ts=np.arange(3.0), chamfer_m=np.ones(3))
res = {"missing": load("never_computed", tr) is None}
link_metrics(C / "linked/outdoor/fifth", real)
res["relative"] = not __import__("os").readlink(C / "linked/outdoor/fifth/metrics.npz").startswith("/")
res["loaded"] = load("linked", tr) is not None
dangling = C / "dangling/outdoor/fifth"; dangling.mkdir(parents=True)
(dangling / "metrics.npz").symlink_to("/nonexistent/metrics.npz")
link_metrics(dangling, real)  # an existing link, even a dangling one, is kept and does not raise
res["kept"] = __import__("os").readlink(dangling / "metrics.npz") == "/nonexistent/metrics.npz"
try:
    load("dangling", tr)
    res["raised"] = None
except FileNotFoundError as e:
    res["raised"] = str(e)
print(json.dumps(res))
"""


@unittest.skipUnless(HAS_DEPS, "needs numpy and yaml: run with envs/grt/bin/python")
class ReportLinksTest(unittest.TestCase):
    def test_links(self):
        with tempfile.TemporaryDirectory() as tmp:
            env = {k: v for k, v in os.environ.items() if k != "IQ1M_CACHE"} | {"IQ1M_DATA": tmp}
            out = subprocess.run([sys.executable, "-B", "-c", CASE], cwd=REPO, env=env, capture_output=True, text=True)
        self.assertEqual(out.returncode, 0, out.stderr)
        res = json.loads(out.stdout.splitlines()[-1])
        self.assertTrue(res["missing"], "a result never computed gives None")
        self.assertTrue(res["relative"], "new links are relative")
        self.assertTrue(res["loaded"], "a relative link loads")
        self.assertTrue(res["kept"], "link_metrics keeps an existing link")
        self.assertIn("dangling", res["raised"] or "", "a dangling link raises")


if __name__ == "__main__":
    unittest.main()
