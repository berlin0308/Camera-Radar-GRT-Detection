"""realworld/rw_bench.py: the pre-registration guard, blocks, counts and the paired table, on synthetic frames only."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from eval import det_score as S
from realworld import rw_bench as B

REPO = Path(__file__).resolve().parents[1]


def T(g, x, y, kind="counted"):
    return S.Truth(g, x, y, 4.5 if g == "vehicle" else 0.6, 1.9 if g == "vehicle" else 0.6, 0.0, kind)


class Prereg(unittest.TestCase):
    def test_committed_hash(self):
        self.assertEqual(hashlib.sha256((REPO / "docs/designs/rw-benchmark.md").read_bytes()).hexdigest(), B.PREREG_SHA256)

    def test_row_sets_and_columns(self):
        self.assertEqual([n for n, _, _ in B.ROW_SETS][:5], ["A day", "A dusk", "A night", "A all", "B night"])
        self.assertEqual(B.HEADLINE, ("cr_tok", "c"))
        self.assertEqual(set(B.COLUMNS), {"c", "cr_tok", "cr_cfar_1", "cr_grt", "cr_cfar"})
        self.assertEqual(B.cond_of("realworld/2026-11-15.19-04-00"), "night")
        self.assertEqual(B.cond_of("realworld/2026-11-03.17-11-37"), "dusk")


class Blocks(unittest.TestCase):
    def test_per_trace_offsets(self):
        lts = {"t/a": np.arange(0, 30, 1.0), "t/b": np.arange(100, 115, 1.0)}
        keys = [("t/a", 0), ("t/a", 12), ("t/a", 25), ("t/b", 0), ("t/b", 11)]
        bl, off = B.blocks_for(keys, lts, offset=5)
        self.assertEqual([bl[k] for k in keys], [5, 6, 7, 8, 9])
        self.assertEqual(off, 10)


class Table(unittest.TestCase):
    def setUp(self):
        self.keys = [("t/a", r) for r in range(20)]
        self.blocks = {k: k[1] // 5 for k in self.keys}
        self.truth = {k: [T("vru", 5.0, 0.0), T("vehicle", 15.0, 2.0), T("vru", 3.0, 3.0, "ignore")] for k in self.keys}
        perfect = [(t, r, [("vru", 0.9, 5.0, 0.0, 0.5, 0.5, 0.0), ("vehicle", 0.9, 15.0, 2.0, 0.5, 0.5, 0.0)]) for t, r in self.keys]
        miss_half = [(t, r, [("vru", 0.9, 5.0, 0.0, 0.5, 0.5, 0.0)] if r % 2 else [("vru", 0.9, 9.0, 4.0, 0.5, 0.5, 0.0)]) for t, r in self.keys]
        self.frames = {"c": miss_half, "cr_tok": perfect}

    def test_ap_and_paired_diff(self):
        W = S.boot_weights(4, n=200, seed=0)
        out = B.table(self.frames, self.truth, self.blocks, W, self.keys)
        self.assertAlmostEqual(out["ap"]["cr_tok"]["vru"]["near"]["ap"], 1.0)
        self.assertLess(out["ap"]["c"]["vru"]["near"]["ap"], 0.75)
        d = out["diff_vs_c"]["cr_tok"]
        self.assertGreater(d["diff"], 0.25)
        self.assertLessEqual(d["ci"][0], d["diff"])
        self.assertGreaterEqual(d["ci"][1], d["diff"])
        self.assertAlmostEqual(out["ap"]["cr_tok"]["vehicle"]["far"]["ap"], 1.0)

    def test_subset_keys(self):
        W = S.boot_weights(4, n=50, seed=0)
        odd = [k for k in self.keys if k[1] % 2]
        out = B.table(self.frames, self.truth, self.blocks, W, odd)
        self.assertAlmostEqual(out["ap"]["c"]["vru"]["near"]["ap"], 1.0)

    def test_no_gt_is_none(self):
        W = S.boot_weights(4, n=20, seed=0)
        truth = {k: [T("vru", 5.0, 0.0)] for k in self.keys}
        out = B.table(self.frames, truth, self.blocks, W, self.keys)
        self.assertIsNone(out["ap"]["c"]["vehicle"]["near"]["ap"])
        self.assertEqual(out["ap"]["c"]["vru"]["near"]["n_gt"], 20)

    def test_counts(self):
        c = B.counts(self.truth, self.keys[:10], self.blocks)
        self.assertEqual((c["frames"], c["blocks"], c["vru_near"], c["vehicle_far"], c["ignore"]), (10, 2, 10, 10, 10))


class Verify(unittest.TestCase):
    def test_manifest_per_file_config(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "boxes.json").write_text("[]")
            man = {"outputs": {"boxes.json": B.sha(d / "boxes.json")}, "config_sha256": {"configs/det_protocol.yaml": B.sha(REPO / "configs/det_protocol.yaml")}}
            (d / "MANIFEST.json").write_text(json.dumps(man))
            self.assertEqual(B.verify_set(d), [])
            (d / "boxes.json").write_text("[1]")
            self.assertEqual(B.verify_set(d), ["boxes.json"])


if __name__ == "__main__":
    unittest.main()
