"""eval.latency: per-frame summary and the report table, on stub rows (no GPU, no data)."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from eval import latency as L


class Summary(unittest.TestCase):
    def test_per_frame_median_and_p95(self):
        r = L.summarise([0.016] * 95 + [0.080] * 5, 8)               # per call, batch 8
        self.assertEqual(r["calls"], 100)
        self.assertAlmostEqual(r["median_ms_per_frame"], 2.0)
        self.assertGreater(r["p95_ms_per_frame"], r["median_ms_per_frame"])

    def test_timed_runs_warmup_then_calls(self):
        n = {"k": 0, "sync": 0}

        def fn():
            n["k"] += 1

        def sync():
            n["sync"] += 1
        out = L.timed(fn, 3, 5, sync)
        self.assertEqual((len(out), n["k"]), (5, 8))
        self.assertEqual(n["sync"], 6)                               # once after warm-up, once per timed call


LOAD = {"gpus": [{"gpu": 0, "util_pct": 0, "mem_mb": 5600}], "loadavg_1min": 3.0}


class Report(unittest.TestCase):
    def test_report_lists_oom_and_cpu_rows(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            (d / "sbev.json").write_text(json.dumps({"rows": [
                {"system": "C", "device": "gpu", "precision": "bf16", "batch": 1, "median_ms_per_frame": 33.0, "p95_ms_per_frame": 40.0, "params": 5e7, "peak_gpu_mem_mb": 2100.0},
                {"system": "C", "device": "gpu", "precision": "bf16", "batch": 8, "status": "out of memory", "median_ms_per_frame": float("nan"),
                 "p95_ms_per_frame": float("nan"), "params": 5e7, "peak_gpu_mem_mb": 40000.0}],
                "load_before": LOAD, "load_after": LOAD}))
            (d / "cfar.json").write_text(json.dumps({"rows": [
                {"system": "CFAR", "device": "CPU, one core", "precision": "float32", "batch": 1, "median_ms_per_frame": 800.0, "p95_ms_per_frame": 900.0, "params": 0, "peak_gpu_mem_mb": None}],
                "load_before": LOAD, "load_after": LOAD}))
            with mock.patch.object(L, "out_dir", return_value=d):
                L.part_report(None)
            text = (d / "latency.md").read_text()
        self.assertIn("| C | gpu | bf16 | 1 | 33.0 | 40.0 | 50.0 | 2100 |", text)
        self.assertIn("out of memory | -", text)
        self.assertIn("| sbev | 0 / 0 | 5600 / 5600 | 3.0 / 3.0 |", text)
        self.assertIn("| CFAR | CPU, one core | float32 | 1 | 800.0 | 900.0 | 0.0 | n/a |", text)


if __name__ == "__main__":
    unittest.main()
