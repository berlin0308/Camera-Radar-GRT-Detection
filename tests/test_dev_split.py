"""Protocol v3.1: a final-fold trace cannot enter a development run (docs/designs/baselines-clean-split.md).

Row lists are metadata and may be read. The real-data tests read only development traces' lists and skip if the caches are not there.
"""
import ast
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
os.environ.pop("IQ1M_FINAL_RUN", None)

import numpy as np  # noqa: E402
import yaml  # noqa: E402

from fusion.dev_split import FINAL_LOCATIONS, FINAL_TRACES, dev_train_traces, refuse_final  # noqa: E402
from iq1m_paths import SWEEP_DATA  # noqa: E402

FOLDS = yaml.safe_load(open(REPO / "configs/fusion/folds.yaml"))["locations"]
DEV = ("fifth", "shadyside.central", "ptbreeze")
REAL = (SWEEP_DATA / "cache/t2_scale/assign/outdoor/fifth.npz").exists()
SOURCE_DIRS = ("fusion", "eval", "scoreboard", "detect", "camnet", "scripts", "bev", "calib", "augment", "realworld", "sbev")
# A file may name a final trace or a held-out list only if it is routed through fusion.dev_split, or is listed here with its reason.
ALLOWED = {
    "fusion/dev_split.py": "defines the guard",
    "scripts/deck_detsem_slides.py": "slide text only (the 4,177 final-trace frames finding); reads deck JSON and extracts, no trace data",
    "scripts/deck_latest.py": "slide text only (the 11/04 split finding); reads deck JSON, figures and a scoreboard report, no trace data",
    "scripts/deck_v31_slides.py": "slide text only (what protocol v3.1 changed); reads deck JSON and extracts, no trace data",
    "scripts/t2_scale_assign.py": "builds the row lists; HELD is filtered by fold_items, and TraceCache refuses a final trace",
    "scripts/download_iq1m_bike_test.sh": "downloads",
    "scripts/download_iq1m_outdoor_test.sh": "downloads",
    "scripts/make_subset_root.py": "builds the data root; no training or scoring",
    "scripts/run_lidar_u.sh": "exports caches; no training or scoring",
    "scripts/run_t2_scale.sh": "exports tokens; no training or scoring",
    "scripts/sweep_jobs.py": "generator of the 9/30 queue, not rerun: every fusion step it names goes through fusion/train.py, which filters",
    "augment/filter_check.py": "the LiDAR filter behind f_* and g_*, not used here (u_* has no filter); finding in the design",
    "bev/export_lidar_bev.py": "docstring example",
    "bev/lidar_ground_height.py": "docstring note",
    "eval/chamfer_eval.py": "docstring example",
    "eval/figures.py": "kick-off figures of 9/25, not a development run",
    "eval/lidar_clutter_cues.py": "--calib-trace default, a CPU check of 10/15 through TraceCache-free arrays; not used by this protocol",
    "scripts/t2_scale_summary.py": "old summary",
    "detect/bev_box_head.py": "pilot of 10/18, west void and disclosed",
    "detect/head_v3.py": "NEVER, shares the guard through has_teacher; heads use fold_items",
    "scoreboard/check.py": "checks that no final path is in the store",
    "scoreboard/status.py": "text of a known problem",
}
NAMES = ("shadyside.west", "edgewood", "HELD")


class GuardTest(unittest.TestCase):
    def test_refuse_final(self):
        for t in FINAL_TRACES:
            with self.assertRaises(ValueError):
                refuse_final(t)
        self.assertEqual(refuse_final(["outdoor/fifth"]), ["outdoor/fifth"])

    def test_final_run_is_explicit(self):
        with mock.patch.dict(os.environ, {"IQ1M_FINAL_RUN": "1"}):
            self.assertEqual(refuse_final("bike/edgewood.back"), ["bike/edgewood.back"])
        for bad in ("", "0", "true"):
            with mock.patch.dict(os.environ, {"IQ1M_FINAL_RUN": bad}), self.assertRaises(ValueError):
                refuse_final("bike/edgewood.back")

    def test_dev_train_traces(self):
        for fold in DEV:
            got = dev_train_traces(FOLDS, fold)
            self.assertFalse(set(got) & FINAL_TRACES, fold)
            self.assertFalse(set(got) & set(FOLDS[fold]), fold)
            self.assertTrue(got, fold)

    def test_final_fold_is_refused(self):
        for fold in FINAL_LOCATIONS:
            with self.assertRaises(ValueError):
                dev_train_traces(FOLDS, fold)

    def test_final_set_matches_the_folds_file(self):
        self.assertEqual(FINAL_TRACES, {t for loc in FINAL_LOCATIONS for t in FOLDS[loc]})

    def test_trace_cache_refuses(self):
        from fusion.dataset import TraceCache
        for t in FINAL_TRACES:
            with self.assertRaises(ValueError):
                TraceCache(SWEEP_DATA / "cache", t)

    def test_token_source_refuses(self):
        from fusion.token_adapter_scale import Src
        for t in FINAL_TRACES:
            with self.assertRaises(ValueError):
                Src(t)

    def test_grt_rows_loader_refuses(self):
        from bev.grt_tokens_rows import rows_loader
        for t in FINAL_TRACES:
            with self.assertRaises(ValueError):
                rows_loader({}, t, np.arange(2))

    def test_driver_never_opts_in(self):
        for f in (REPO / "scripts").glob("run_*.sh"):
            self.assertNotIn("IQ1M_FINAL_RUN=1", f.read_text(), f.name)

    def test_v31_driver_clears_the_opt_in(self):
        self.assertIn("unset IQ1M_FINAL_RUN", (REPO / "scripts/run_v31.sh").read_text())


class SourceScanTest(unittest.TestCase):
    """A new path that names a final trace or a held-out list has to come through dev_split, or justify itself here."""

    def _files(self):
        for d in SOURCE_DIRS:
            yield from (REPO / d).rglob("*.py")
            yield from (REPO / d).rglob("*.sh")

    def test_every_mention_is_routed_or_allowed(self):
        bad = []
        for f in self._files():
            rel = str(f.relative_to(REPO))
            text = f.read_text(errors="ignore")
            if rel in ALLOWED or not any(n in text for n in NAMES):
                continue
            if "dev_split" not in text and "FINAL_TRACES" not in text:
                bad.append(rel)
        self.assertEqual(bad, [], "these name a final trace or the held-out list without going through fusion.dev_split")

    def test_every_locations_consumer_is_routed(self):
        """Any code that walks `locations` to build training traces has to use dev_train_traces."""
        bad = []
        for f in self._files():
            if f.suffix != ".py":
                continue
            rel = str(f.relative_to(REPO))
            text = f.read_text(errors="ignore")
            if "dev_split.py" in rel:
                continue
            for node in ast.walk(ast.parse(text)):
                if isinstance(node, ast.ListComp) and "locations" in ast.unparse(node) and "loc != " in ast.unparse(node):
                    bad.append(f"{rel}:{node.lineno}")
        self.assertEqual(bad, [], "these build training traces from `locations` by hand; use dev_train_traces")

    def test_allowlist_has_no_dead_entry(self):
        for rel in ALLOWED:
            if (REPO / rel).exists():
                self.assertTrue(any(n in (REPO / rel).read_text(errors="ignore") for n in NAMES), rel)


@unittest.skipUnless(REAL, "stride-4 row lists not found")
class FoldItemsTest(unittest.TestCase):
    """fold_items on the real row lists. np.load is patched: opening a final trace's list during the call fails the test."""

    def _fold_items(self, fold):
        from fusion import token_adapter_scale as TS
        real = np.load

        def guarded(path, *a, **k):
            if any(str(path).endswith(f"{t}.npz") for t in FINAL_TRACES):
                raise AssertionError(f"fold_items opened {path}")
            return real(path, *a, **k)

        with mock.patch.object(TS, "DATA", SWEEP_DATA), mock.patch.object(TS.np, "load", guarded):
            return TS.fold_items(fold)

    def test_no_final_trace(self):
        for fold in DEV:
            train, val, test = self._fold_items(fold)
            traces = {x[0] for x in train + val}
            self.assertFalse(traces & FINAL_TRACES, fold)
            self.assertFalse(traces & set(test), fold)

    def test_counts_after_the_cut(self):
        want = {"fifth": (43680, 1113), "shadyside.central": (43364, 1057), "ptbreeze": (42341, 874)}
        for fold, (ntr, nva) in want.items():
            train, val, _ = self._fold_items(fold)
            self.assertEqual((len(train), len(val)), (ntr, nva), fold)

    def test_same_frames_as_the_scoreboard(self):
        from scoreboard import defs as D
        for fold, short in (("fifth", "fifth"), ("shadyside.central", "central"), ("ptbreeze", "ptbreeze")):
            train, val, _ = self._fold_items(fold)
            with mock.patch.object(D, "DATA", SWEEP_DATA):
                self.assertEqual(set(train), set(D.assign_rows(short, "train")), fold)
                self.assertEqual(set(val), set(D.assign_rows(short, "val")), fold)

    def test_train_and_validation_rows_are_disjoint(self):
        for fold in DEV:
            train, val, _ = self._fold_items(fold)
            self.assertFalse({(t, r) for t, r, _ in train} & {(t, r) for t, r, _ in val}, fold)

    def test_sampler_keeps_the_mix(self):
        from fusion import token_adapter_scale as TS
        for fold in DEV:
            train, _, _ = self._fold_items(fold)
            draws = np.fromiter(TS.scenario_sampler(train, 16000, 0), np.int64)
            scen = np.array([train[k][2] for k in draws])
            self.assertAlmostEqual((scen == "clean").mean(), 0.25, delta=0.02)
            self.assertAlmostEqual((scen == "rain_s2").mean(), 0.075, delta=0.015)


if __name__ == "__main__":
    unittest.main()
