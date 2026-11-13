"""Protocol v3.1 (docs/designs/baselines-clean-split.md): recipes, floors, gates, guards on what a run consumes. Needs no GPU."""
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
_TMP = tempfile.TemporaryDirectory()
os.environ.setdefault("SCOREBOARD_ROOT", _TMP.name)   # test_scoreboard.py may have set it first: defs reads it once

import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

from fusion.dataset import DoneRows, N_INPUTS, TraceCache  # noqa: E402
from scoreboard import defs as D, store as S  # noqa: E402

C = REPO / "configs/fusion"


def load(name):
    return yaml.safe_load(open(C / f"{name}.yaml"))


class RecipeTest(unittest.TestCase):
    """What protocol v3.1 may change in a recipe: rows, LiDAR prefix, predict_drops, train.seed. Everything else must equal the source."""
    PAIRS = {"v31_entropy": "pp_b1_mix", "v31_raf": "pp_b2_raf_v2", "v31_unet": "avail_unet"}
    KEPT = ("inputs", "modality_dropout", "model", "augment")

    def test_kept_keys_equal_the_source(self):
        for new, old in self.PAIRS.items():
            a, b = load(new), load(old)
            for k in self.KEPT:
                self.assertEqual(a[k], b[k], (new, k))
            ta, tb = dict(a["train"]), dict(b["train"])
            ta.pop("seed", None), tb.pop("seed", None)
            self.assertEqual(ta, tb, new)
            self.assertFalse(set(a) - set(self.KEPT) - {"train"}, new)

    def test_the_gated_recipe_is_not_copied(self):
        self.assertFalse((C / "v31_ralf.yaml").exists())

    def test_cl_is_the_unet_without_radar(self):
        a, b = load("v31_cl"), load("avail_unet")
        self.assertTrue(a["no_radar"])
        self.assertEqual(a["model"], b["model"])
        self.assertEqual(a["inputs"], b["inputs"])
        self.assertEqual(a["augment"], b["augment"])
        want = {k: v for k, v in b["modality_dropout"].items() if k != "radar"}
        self.assertEqual(a["modality_dropout"], want)

    def test_built_models(self):
        from fusion.model import EntropyFusion, FusionUNet, RafFusion, build
        m = build(load("v31_entropy")["model"], "entropy")
        self.assertIsInstance(m, EntropyFusion)
        r = build(load("v31_raf")["model"], "base")
        self.assertIsInstance(r, RafFusion)
        self.assertEqual((r.alpha, r.rel_weight), (0.2, 0.25))
        self.assertAlmostEqual(r.radar_tau, 0.0137)
        self.assertIsInstance(build(load("v31_unet")["model"], "availability"), FusionUNet)
        self.assertEqual(sum(p.numel() for p in build(load("v31_cl")["model"], "availability").parameters()), sum(p.numel() for p in build(load("v31_unet")["model"], "availability").parameters()))


class FloorTest(unittest.TestCase):
    def setUp(self):
        from scoreboard import v31
        self.V = v31

    def test_threshold_is_exact_for_one_two_three_sensors(self):
        lv = D.threshold_level(self.V.FLOOR_R1)
        for den, k_min in ((255, 3), (510, 6), (765, 9)):
            for k in range(0, 40):
                s = np.full((D.N_AZ, D.N_RNG), k / den)
                self.assertEqual(bool((self.V.score_levels(s) >= lv).all()), k >= k_min, (den, k))

    def test_mean_and_max_with_absent_sensor(self):
        r = np.full((D.N_AZ, D.N_RNG), 0.2, np.float32)
        c = np.zeros((D.N_AZ, D.N_RNG), np.float32)
        c[:, 7] = 1
        on, off = np.ones(D.N_AZ, bool), np.zeros(D.N_AZ, bool)
        m = self.V.floor_score("floor_mean", [(r, on), (c, on)])
        self.assertAlmostEqual(float(m[0, 0]), 0.1, places=6)
        self.assertAlmostEqual(float(m[0, 7]), 0.6, places=6)
        x = self.V.floor_score("floor_max", [(r, on), (c, on)])
        self.assertAlmostEqual(float(x[0, 7]), 1.0)
        self.assertAlmostEqual(float(x[0, 0]), 0.2, places=6)
        a = self.V.floor_score("floor_mean", [(r, on), (c, off)])    # camera absent: the mean is over radar alone
        self.assertAlmostEqual(float(a[0, 7]), 0.2, places=6)

    def test_presence_is_per_column(self):
        r = np.full((D.N_AZ, D.N_RNG), 0.2, np.float32)
        c = np.ones((D.N_AZ, D.N_RNG), np.float32)
        half = np.arange(D.N_AZ) < 512
        m = self.V.floor_score("floor_mean", [(r, np.ones(D.N_AZ, bool)), (c, half)])
        self.assertAlmostEqual(float(m[0, 0]), 0.6, places=6)
        self.assertAlmostEqual(float(m[600, 0]), 0.2, places=6)

    def test_radar_alone_at_r1_is_r(self):
        p = np.random.default_rng(0).integers(0, 255, (D.N_AZ, D.N_RNG)).astype(np.float32) / 255
        lv = D.threshold_level(self.V.FLOOR_R1)
        mine = D.to_full(self.V.score_levels(self.V.floor_score("floor_mean", [(p, np.ones(D.N_AZ, bool))])) >= lv)
        self.assertTrue(np.array_equal(mine, (np.rint(p * 255) >= 3) & D.FOVM[:, None]))


class KeyTest(unittest.TestCase):
    def test_cl_key_has_no_radar(self):
        k = {D.input_key(r, "CL") for r in ("clean", "night_s1")}
        self.assertTrue(all("r-" not in x for x in k))
        self.assertEqual(D.input_key("rain_s3", "CL"), "c-tc_rain_s3__l-u_rain_s3")

    def test_old_keys_did_not_change(self):
        self.assertEqual(D.input_key("mud_s3", "CR"), "r-mud_s3__c-tc_mud_s3")
        self.assertEqual(D.input_key("mud_s3", "R"), "r-mud_s3")

    def test_reference_only_covers_cl(self):
        self.assertTrue(D.reference_only("cl", "CL", "clean"))
        self.assertTrue(D.reference_only("cl", "CL", "night_s4"))
        self.assertFalse(D.reference_only("cl", "CL", "mud_s3"))

    def test_rcfar_key_is_the_radar_variant(self):
        self.assertEqual(D.single_key("rcfar", "night_s3"), "clean")
        self.assertEqual(D.single_key("rcfar", "mud_s2"), "mud_s2")


class ProfileTest(unittest.TestCase):
    def _run(self, code, **env):
        out = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True, env={**os.environ, "SCOREBOARD_PROFILE": "v31", "SCOREBOARD_ROOT": _TMP.name, **env})
        self.assertEqual(out.returncode, 0, out.stderr[-800:])
        return out.stdout

    def test_budgets_reach_every_importer(self):
        self.assertIn("95.0 385.0", self._run("from scoreboard import forward, store; print(store.GPU_STOP_H, store.DISK_STOP_GB)"))

    def test_runs_are_under_the_store(self):
        self.assertIn(f"{_TMP.name}/runs/ralf_central_s0", self._run("from scoreboard.defs import run_dir; print(run_dir('ralf', 'central', 0))"))

    def test_seeds_from_the_environment(self):
        self.assertIn("(1,)", self._run("from scoreboard.defs import SEEDS; print(SEEDS)", SCOREBOARD_SEEDS="1"))

    def test_v3_unchanged_without_the_profile(self):
        self.assertIn("g1r_central_s0", subprocess.run([sys.executable, "-c", "from scoreboard.defs import run_dir; print(run_dir('ralf', 'central', 0))"], cwd=REPO, capture_output=True, text=True, env={k: v for k, v in os.environ.items() if k != "SCOREBOARD_PROFILE"}).stdout)


class ParentTest(unittest.TestCase):
    def test_parent_comes_from_the_run_root_or_raises(self):
        from fusion import raa_protocol as RP
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(FileNotFoundError):
                RP.parent_of(Path(d), "shadyside.central", 0)
            p = Path(d) / "raa_rc_central_s0"
            p.mkdir()
            (p / "adapter.pt").touch()
            self.assertEqual(RP.parent_of(Path(d), "shadyside.central", 0), p / "adapter.pt")

    def test_run_root_is_required(self):
        for f in ("fusion/raa_protocol.py", "fusion/g1_protocol.py"):
            self.assertIn('"--run-root", required=True', (REPO / f).read_text(), f)

    def test_run_config_refuses_a_final_trace(self):
        from fusion.dev_split import write_run_config
        with tempfile.TemporaryDirectory() as d:
            write_run_config(d, [("outdoor/fifth", 1, "clean")], [("outdoor/fifth", 2, "clean")], ["bike/ptbreeze.back"])
            self.assertTrue(json.load(open(Path(d) / "run_config.json"))["final_free"])
            with self.assertRaises(ValueError):
                write_run_config(d, [("outdoor/shadyside.west", 1, "clean")], [], ["bike/ptbreeze.back"])


class GateComparatorTest(unittest.TestCase):
    """The comparator of gate 1 has to fail on the bugs it is there to catch."""

    def _shard(self, root, levels, rows):
        f = Path(root) / "x"
        w = S.LogitWriter(f, rows, rows * 0.2, {"method": "m"})
        w.add(levels)
        w.close()
        return f

    def setUp(self):
        from scoreboard import v31
        self.V, self.tmp = v31, tempfile.TemporaryDirectory(dir=S.ROOT)   # a shard's manifest line is relative to the store
        self.addCleanup(self.tmp.cleanup)
        rng = np.random.default_rng(0)
        self.lv = rng.integers(0, 255, (4, D.N_FOV, D.N_RNG)).astype(np.uint8)
        self.rows = np.arange(0, 320, 80)
        self.a = self._shard(Path(self.tmp.name) / "a", self.lv, self.rows)

    def test_identical_passes(self):
        b = self._shard(Path(self.tmp.name) / "b", self.lv, self.rows)
        r = self.V.compare_shards(b, self.a)
        self.assertTrue(r["ok"])
        self.assertEqual(r["cells_diff"], 0)

    def test_rows_shift_fails(self):
        b = self._shard(Path(self.tmp.name) / "b", self.lv, self.rows + 1)
        self.assertFalse(self.V.compare_shards(b, self.a)["ok"])

    def test_frames_shifted_by_one_fail(self):
        b = self._shard(Path(self.tmp.name) / "b", np.roll(self.lv, 1, axis=0), self.rows)
        self.assertFalse(self.V.compare_shards(b, self.a)["ok"])

    def test_other_run_fails(self):
        o = np.random.default_rng(1).integers(0, 255, self.lv.shape).astype(np.uint8)
        b = self._shard(Path(self.tmp.name) / "b", o, self.rows)
        self.assertFalse(self.V.compare_shards(b, self.a)["ok"])

    def test_one_level_rounding_passes(self):
        o = self.lv.copy()
        o[0, 0, :5] = np.where(o[0, 0, :5] < 255, o[0, 0, :5] + 1, o[0, 0, :5])
        b = self._shard(Path(self.tmp.name) / "b", o, self.rows)
        self.assertTrue(self.V.compare_shards(b, self.a)["ok"])

    def test_gate1_refuses_the_old_store_as_new_root(self):
        with self.assertRaises(SystemExit):
            self.V.gate1(Path(self.tmp.name), Path(self.tmp.name))


class CodeCheckTest(unittest.TestCase):
    def test_a_change_after_the_gates_stops_a_stage(self):
        p = {"code": S.code_hashes()}
        S.check_code(p)
        k = next(iter(p["code"]))
        with self.assertRaises(SystemExit):
            S.check_code({"code": {**p["code"], k: "other"}})
        S.check_code({"gate": True})

    def test_files_that_decide_logits_are_covered(self):
        h = S.code_hashes()
        for f in ("fusion/g1_protocol.py", "fusion/raa_protocol.py", "fusion/model.py", "fusion/dataset.py", "scoreboard/forward.py", "bev/grt_tokens_rows.py"):
            self.assertIn(f, h)


class ChannelTest(unittest.TestCase):
    def test_entropy_layout(self):
        from fusion import g1_protocol as G1
        x = torch.full((1, N_INPUTS["entropy"], 4, 4), 7, dtype=torch.uint8)
        o = G1.drop_channels(x, ("lidar",))
        self.assertEqual(o[0, 1].max().item() + o[0, 7].max().item() + o[0, 4].max().item(), 0)
        self.assertEqual(o[0, 8].min().item(), 7)
        o = G1.drop_channels(x, ("camera",))
        self.assertEqual(o[0, 2].max().item() + o[0, 8].max().item() + o[0, 5].max().item(), 0)
        self.assertEqual(o[0, 7].min().item(), 7)

    def test_other_layouts_unchanged(self):
        from fusion import g1_protocol as G1
        x = torch.full((1, 17, 4, 4), 7, dtype=torch.uint8)
        o = G1.drop_channels(x, ("lidar",))
        for c in (1, 7, 8, 9, 10, 4):
            self.assertEqual(o[0, c].max().item(), 0, c)
        x = torch.full((1, 7, 4, 4), 7, dtype=torch.uint8)
        self.assertEqual(G1.drop_channels(x, ("camera",))[0, 2].max().item(), 0)


class NoRadarTest(unittest.TestCase):
    def setUp(self):
        from fusion import g1_protocol as G1
        self.G1 = G1
        self.saved = (G1.CFG, G1.INPUTS)
        self.addCleanup(lambda: (setattr(G1, "CFG", self.saved[0]), setattr(G1, "INPUTS", self.saved[1])))
        G1.use_recipe(C / "v31_cl.yaml")

    def test_spec_has_no_radar(self):
        self.assertIsNone(self.G1.spec_of("rain_s2")["radar"])
        self.assertEqual(self.G1.spec_of("rain_s2")["lidar"], "u_rain_s2")

    def test_train_never_drops_both(self):
        G1, seen = self.G1, []

        class Mem:
            spec = [G1.spec_of("clean")]

            def target(self, k):
                return np.zeros((4, 4), bool)

        def build(cache, k, spec, fov, drop, inputs, t=None):
            seen.append(drop)
            return np.zeros((17, 4, 4), np.float32)

        ds = G1.TrainSet(Mem(), {}, [("outdoor/x", 0, "clean")], np.zeros(800, int), None, 0, set())
        with mock.patch.object(G1, "build_input", build), mock.patch.dict(G1.CFG["augment"], {"mix_p": 0.0}):
            for j in range(800):
                ds[j]
        self.assertFalse([d for d in seen if {"camera", "lidar"} <= d])
        self.assertTrue(any("lidar" in d for d in seen) and any("camera" in d for d in seen))
        self.assertFalse([d for d in seen if "radar" in d])

    def test_frame_memory_needs_no_radar_or_aux(self):
        src = (REPO / "fusion/g1_protocol.py").read_text()
        self.assertIn('if v is None:', src)
        self.assertIn('INPUTS in AUX_BY_INPUTS', src)


class EntropyOverlayTest(unittest.TestCase):
    def test_a_row_not_computed_raises(self):
        arr, done = np.arange(40, dtype=np.uint8).reshape(10, 4), np.zeros(10, bool)
        done[[1, 3]] = True
        a = DoneRows(arr, done, "here")
        self.assertEqual(a.shape, (10, 4))
        self.assertTrue(np.array_equal(a[1], arr[1]))
        self.assertTrue(np.array_equal(a[np.array([1, 3])], arr[[1, 3]]))
        with self.assertRaises(ValueError):
            a[2]
        with self.assertRaises(ValueError):
            a[np.array([1, 2])]    # FrameMemory's bulk copy

    def test_overlay_only_for_lidar_entropy(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            o = d / "ov/u_clean/outdoor/fifth"
            o.mkdir(parents=True)
            np.save(o / "entropy.npy", np.zeros((3, 256), np.uint8))
            np.save(o / "done.npy", np.array([True, False, True]))
            cache = d / "cache"
            cache.mkdir()
            c = object.__new__(TraceCache)
            c.trace = "outdoor/fifth"
            cam = d / "cam"
            cam.mkdir()
            np.save(cam / "entropy.npy", np.ones((3, 256), np.uint8))
            with mock.patch.dict(os.environ, {"IQ1M_ENTROPY_OVERLAY": str(d / "ov")}):
                a = c._aux_file(d, "lidar", "u_clean", "entropy")
                self.assertIsInstance(a, DoneRows)
                b = c._aux_file(cam, "camera", "tc_clean", "entropy")
                self.assertNotIsInstance(b, DoneRows)
                with self.assertRaises(ValueError):
                    a[1]


class CfarDegradeTest(unittest.TestCase):
    def test_same_as_grt_path(self):
        """degrade_frame with the double from radar.json = what bev.radar_degraded gives GRT with float32 from the dataloader."""
        from augment.radar_degrade import RadarDegradation, degrade_frame, degradation_of
        rng = np.random.default_rng(0)
        iq = (rng.normal(size=(64, 3, 4, 256)) + 1j * rng.normal(size=(64, 3, 4, 256))).astype(np.complex64)
        res, ts = 0.08737720774357578, 1712345678.123
        for v in ("rain_s2", "snow_s3", "smoke_s4", "mud_s3"):
            cond, lvl = v.rsplit("_s", 1)
            ref = RadarDegradation(cond, int(lvl))(iq, float(np.asarray([res], np.float32)[0]), float(ts))
            self.assertTrue(np.array_equal(degrade_frame(degradation_of(v), iq, res, ts), ref), v)
            self.assertFalse(np.array_equal(ref, iq), v)
        self.assertIsNone(degradation_of("clean"))
        self.assertIsNone(degradation_of(None))

    def test_options_reach_the_workers(self):
        src = (REPO / "bev/cfar_to_bev.py").read_text()
        self.assertIn('"--every", str(args.every), *(["--degrade", args.degrade]', src)

    def test_formal_cache_is_refused(self):
        src = (REPO / "bev/cfar_to_bev.py").read_text()
        self.assertIn("--degrade / --every need --out outside the formal caches", src)


class GpuOrderTest(unittest.TestCase):
    def test_gpu_pick_numbers_gpus_as_nvidia_smi(self):
        self.assertIn("export CUDA_DEVICE_ORDER=PCI_BUS_ID", (REPO / "scripts/gpu_pick.sh").read_text())


class GpuPicksPerHostTest(unittest.TestCase):
    """Two machines share the NAS: a pick on one must not hide a GPU on the other; the original host keeps the old file name."""

    def pick(self, root, host):
        import os, subprocess, tempfile
        with tempfile.TemporaryDirectory() as b:
            for name, body in (("nvidia-smi", "echo '0, 0, 0'; echo '1, 0, 0'"), ("hostname", f"echo {host}")):
                (Path(b) / name).write_text("#!/bin/bash\n" + body + "\n")
                (Path(b) / name).chmod(0o755)
            env = {**os.environ, "PATH": f"{b}:{os.environ['PATH']}", "CAPSTONE_ROOT": str(root)}
            r = subprocess.run(["bash", "-ec", f"source {REPO}/scripts/gpu_pick.sh; gpu"], env=env, capture_output=True, text=True, check=True)
            return r.stdout.strip()

    def test_picks_file_per_host(self):
        import tempfile
        with tempfile.TemporaryDirectory() as t:
            (Path(t) / "data_s4/logs/jobs").mkdir(parents=True)
            jobs = Path(t) / "data_s4/logs/jobs"
            self.assertEqual(self.pick(t, "berlin-capstone"), "0")
            self.assertEqual(self.pick(t, "berlin-capstone"), "1")             # GPU 0 was picked in the last 15 min on this host
            self.assertEqual(self.pick(t, "berlin-berlin-2"), "0")             # the other host's GPU 0 is not skipped
            self.assertTrue((jobs / "gpu_picks").exists() and (jobs / "gpu_picks.berlin-berlin-2").exists())
            self.assertEqual(len((jobs / "gpu_picks").read_text().split("\n")) - 1, 2)


class SeedStrideTest(unittest.TestCase):
    """Seed 1 keeps a coarser multiple of the test stride, so its rows are a subset of seed 0's; one call cannot mix strides."""

    def test_stride_per_seed(self):
        from scoreboard.forward import test_stride
        p = {"stride": 4, "seed_stride": {"1": 16}}
        self.assertEqual([test_stride(p, s) for s in (0, 1, None)], [4, 16, 4])
        self.assertEqual(test_stride({"stride": 4}, 1), 4)
        self.assertTrue(set(range(0, 999, 16)) <= set(range(0, 999, 4)))

    def test_not_a_multiple_is_refused(self):
        from scoreboard.forward import test_stride
        with self.assertRaises(SystemExit):
            test_stride({"stride": 4, "seed_stride": {"1": 6}}, 1)

    def test_plan_argument(self):
        from scoreboard.v31 import parse_seed_stride
        self.assertEqual(parse_seed_stride("1=16"), {"1": 16})
        self.assertEqual(parse_seed_stride(None), {})

    def test_driver_writes_the_seed_stride_and_tags_gate_roots(self):
        text = (REPO / "scripts/run_v31.sh").read_text()
        self.assertIn("plan --stride 4 --seed-stride 1=16", text)
        self.assertIn("SCOREBOARD_ROOT=$R/repro$TAG", text)
        self.assertIn("R31=$R/repro31$TAG", text)

    def test_mixed_strides_in_one_call_are_refused(self):
        root = Path(_TMP.name) / "mixed"
        root.mkdir(exist_ok=True)
        (root / "plan.json").write_text(json.dumps({"stride": 4, "seed_stride": {"1": 16}, "skip": [], "code": S.code_hashes()}))
        env = {**os.environ, "SCOREBOARD_ROOT": str(root), "SCOREBOARD_PROFILE": "v31", "SCOREBOARD_SEEDS": "0,1", "IQ1M_STRIDE": "4", "IQ1M_DATA": str(D.DATA)}
        r = subprocess.run([sys.executable, "-m", "scoreboard.forward", "--stage", "raa", "--split", "test", "--fold", "fifth"], cwd=REPO, env=env, capture_output=True, text=True)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("different test strides", r.stderr)


class ReportTest(unittest.TestCase):
    def test_tiers_are_the_protocols(self):
        os.environ.setdefault("SCOREBOARD_PROFILE", "v3")
        from scoreboard import v31_report as R
        from scripts.protocol_v3_report import TIERS
        self.assertEqual(R.TIERS["0 clean"], TIERS["0 clean"])
        self.assertEqual(sorted(sum(R.TIERS.values(), [])), sorted(sum(TIERS.values(), [])))
        self.assertEqual(sorted(sum(R.TIERS.values(), [])), sorted(D.SCEN))


class CheckShardsTest(unittest.TestCase):
    """check_shards on a fake trained shard: the weights path must not replace the plan between items (offline all, 2026-11-06)."""

    def test_two_trained_items(self):
        from scoreboard import v31_check as V
        root = Path(tempfile.mkdtemp(dir=_TMP.name))
        w = root / "runs/x/model.pt"
        w.parent.mkdir(parents=True)
        w.write_bytes(b"w")
        meta = {"frames": 3, "weights_path": str(w), "weights_sha256": S.sha256_file(w)}
        (root / "meta.json").write_text(json.dumps(meta))
        p = {"stride": 4, "seed_stride": {"1": 16}}
        want = [("ralf", "CR", "clean", "clean", "fifth", 1, "outdoor/fifth")] * 2
        with mock.patch.object(V, "ROOT", root), mock.patch.object(V.store, "logit_done", return_value=True), \
                mock.patch.object(V, "Out") as out, mock.patch.object(V.np, "load", return_value=np.zeros(48)):
            out.return_value.folder.return_value = root
            problems = []
            self.assertEqual(V.check_shards(want, p, problems), {"shards": 2})
        self.assertEqual(problems, [])


    def test_after_gates_sees_a_change(self):
        """A plan older than this branch's recipes: the unhashed files differ, so v31_check reports it; now, nothing differs but comments."""
        from scoreboard import v31_check as V
        old = []
        V.check_after_gates({"time": "2026-11-01 00:00:00"}, old)
        self.assertTrue(old and "changed since the gates" in old[0])
        now = []
        V.check_after_gates({"time": time.strftime("%Y-%m-%d %H:%M:%S")}, now)
        self.assertEqual(now, [])

if __name__ == "__main__":
    unittest.main()
