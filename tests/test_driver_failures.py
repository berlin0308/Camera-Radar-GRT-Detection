"""run_*.sh drivers with stub interpreters: a failed step gives a non-zero exit and no done line, a clean run gives both.

Each driver runs for real against a temporary project root whose environments are a stub python that records its arguments and
fails when they match STUB_FAIL. Nothing touches a GPU, data or the real root.
"""
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

STUB_PYTHON = """#!/bin/bash
echo "$*" >> "$STUB_CALLS"
if [ -n "${STUB_FAIL:-}" ] && [[ "$*" =~ $STUB_FAIL ]]; then echo "stub failing: $*"; exit 3; fi
[ "$1" = "-" ] && cat > /dev/null
if [ "$1" = "-c" ]; then echo "bike/a bike/b"; exit 0; fi
echo "${STUB_OUTPUT:-warn: only noise}"
"""
STUB_NVIDIA_SMI = ('#!/bin/bash\n[ -n "${STUB_NO_GPU:-}" ] && exit 9\n'
                   'if [[ "$*" == *compute_cap* ]]; then echo "0, 8.6, 10, 0"; echo "2, 12.0, 10, 0"; exit 0; fi\n'
                   'echo "0, 10, 0"\necho "1, 10, 0"\necho "2, 10, 0"\n')

# driver -> (arguments, done line, a step to fail)
DRIVERS = {
    "run_dstar": ([], "D* done", "selector.py"),
    "run_dstar2": ([], "D* done", "selector.py"),
    "run_dstar3": ([], "D*-v3 done", "selector.py"),
    "run_dstar2_pick": ([], "pick done", "evidential.py"),
    "run_fill_clean": ([], "MILESTONE fill merged", "fill_clean_rows.py merge"),
    "run_g1r_v1": ([], "G1R V1 ALL DONE", "fold ptbreeze --seed 1 --stage train"),
    "run_heads_v3": (["0"], "HEADS V3 SEED 0 ALL DONE", "head_v3.py --method r --fold ptbreeze"),
    "run_raa_v3": (["0"], "RAA V3 SEED 0 ALL DONE", "raa_protocol.py --kind rcl --fold ptbreeze"),
    "run_l2u_after_export": ([], "L2U_EXIT", "token_adapter_lidar.py"),
    "run_lidar_u": ([], "MILESTONE LIDAR_U ALL DONE", "lidar_clutter.py"),
    "run_openbox_assign": (["LIST", "cuda:0", "unused.log"], "OBASSIGN_DONE", "run --trace bike/b"),
    "run_openbox_trace": (["bike/a", "name_a"], "MILESTONE teacher name_a done", "openbox_pilot.py run"),
    "run_t2_scale": ([], "T2SCALE ALL DONE", "t2_scale_summary.py"),
    "run_t2lu_scale": (["A"], "CHAIN A EXIT", "token_adapter_lidar_scale.py --summary"),
    "run_c_fifth": ([], "ALL DONE", "chamfer_eval.py"),
    "run_cosmos_q3": (["refs"], "refs: DONE", "self_calibrate.py"),
    "run_scoreboard_tier1": ([], "SB1 ALL DONE", "scoreboard.gate"),
    "run_scoreboard_tier2": (["A"], "SB2 A DONE", "scoreboard.forward --stage ralf --split test --fold ptbreeze"),
    "run_det_v1_vxn": ([], "DETV1 VXN DONE", "run_lidar_detector.py --trace bike/ptbreeze.out"),
    "run_det_v1_b2": ([], "DETV1 B2 DONE", "b2_coupling.py train --method raa_rc"),
    "run_rtok": (["0"], "RTOK SEED 0 DONE", "rtok.py train --kind rmap --fold ptbreeze"),
    "run_rtok_weather": (["lane", "1", "rain_s1", "mud_s4"], "RTOK WEATHER lane 1 DONE", "rtok_weather.py infer --cond mud_s4"),
    "run_v31": (["head", "ralf", "0"], "V31 head ralf 0 DONE", "g1_protocol.py --fold ptbreeze"),
    "run_v4_trackA": (["run", "sbev_grt", "fifth", "0", "2"], "V4 run sbev_grt_fifth_s0 DONE", "sbev.forward --column sbev_grt --fold fifth --seed 0 --split test"),
    "run_v4_cache": (["rows"], "V4 rows DONE", "sbev.v4_rows"),
    "run_v5_phase0": (["grt", "0", "rain"], "V5 grt 0 DONE", "grt_to_bev.py --variant rain_s2 --degrade rain:2 --traces bike/ptbreeze.back"),
    "run_v5_s5": (["tail", "cfar", "fifth", "ptbreeze"], "V5 S5 tail cfar DONE", "cfar_to_bev.py .*--degrade rain_s1 .*--traces outdoor/fifth"),
    "run_v5_phase1": (["phase", "1a", "2"], "V5 phase 1a DONE", "sbev.forward_v5 --column cr_grt --fold fifth --seed 0 --split test"),
    "run_v5x_tok": (["all", "2"], "V5X all DONE", "sbev.forward_v5x --column cr_tok --fold fifth --seed 0 --split test"),
    "run_v5x_lidar": (["cl", "2"], "V5X cl DONE", "sbev.forward_v5xl --column c_l --fold fifth --seed 0 --split test"),
    "run_v5r": (["plan"], "V5R plan DONE", "sbev.v5r_build plan"),
    "run_v5r_cr": (["plan"], "V5RCR plan DONE", "sbev.v5r_cr_build plan"),
}


class DriverCase(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.root = self.tmp / "root"
        self.repo = self.tmp / "checkout"
        self.s4 = self.root / "data_s4"
        self.logs = self.s4 / "logs/jobs"
        self.logs.mkdir(parents=True)
        (self.root / "data").mkdir()
        (self.repo / "configs").mkdir(parents=True)
        (self.repo / "configs/paths.env").write_text(f"CAPSTONE_ROOT={self.root}\n")
        shutil.copytree(REPO / "scripts/lib", self.repo / "scripts/lib")
        for f in REPO.glob("scripts/*.sh"):
            shutil.copy(f, self.repo / "scripts")
        self.calls = self.tmp / "calls.txt"
        self.calls.touch()
        for env in ("grt", "pcdet", "openbox", "depth", "cfar"):
            self._stub(self.root / "envs" / env / "bin/python", STUB_PYTHON)
        self._stub(self.tmp / "bin/nvidia-smi", STUB_NVIDIA_SMI)
        self._upstream_finished()

    def _stub(self, path: Path, text: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        path.chmod(0o755)

    def _upstream_finished(self) -> None:
        """What the waiting drivers wait for, and files the drivers expect from earlier steps."""
        (self.s4 / "labels/det_gt/det-gt-v1-dev").mkdir(parents=True)     # run_rtok.sh waits for the label freeze
        (self.s4 / "labels/det_gt/det-gt-v1-dev/MANIFEST.json").write_text("{}")
        (self.logs / "g1r_v1.log").write_text("===== G1R V1 ALL DONE\n")
        (self.logs / "fill_clean.log").write_text("===== MILESTONE fill merged\n")
        (self.logs / "lidar_u.log").write_text("===== MILESTONE held-out done\n")
        (self.logs / "cube_stats_all.log").write_text("CUBE_ALL_DONE\n")
        (self.s4 / "cache/t2_scale/fill").mkdir(parents=True)
        (self.s4 / "cache/t2_scale/fill/MERGED").touch()
        for run in ("pp_dstar", "pp_dstar2", "pp_dstar3"):
            d = self.s4 / "results/fusion" / run / "fold_fifth"
            d.mkdir(parents=True)
            for f in ("best.pt", "trained.ok", "thresholds.json"):
                (d / f).touch()
        for src, fold in (("avail_resid_g1", "fifth"), ("pp_g1_ptb", "ptbreeze"), ("pp_g1_cen", "shadyside.central")):
            d = self.s4 / "results/fusion" / src / f"fold_{fold}"
            d.mkdir(parents=True)
            (d / "best.pt").touch()
        for run in ("t2s2_fifth", "t2s2_ptbreeze", "t2s2_central"):   # run_t2lu_scale.sh seed 1 waits for these
            d = self.s4 / "results/fusion" / run
            d.mkdir(parents=True)
            (d / "adapter.pt").touch()
        for t in ("bike/ptbreeze.back", "bike/ptbreeze.out", "outdoor/shadyside.central"):
            for v in ("night", "rain", "snow", "smoke", "mud"):
                for level in (1, 4):
                    d = self.s4 / f"cache/camera_bev/tc_{v}_s{level}" / t
                    d.mkdir(parents=True)
                    (d / "entropy.npy").touch()
        (self.repo / "LIST").write_text("bike/a\nbike/b\nbike/c\n")
        (self.s4 / "scoreboard_v5").mkdir(parents=True, exist_ok=True)   # run_v5_phase1.sh starts only after main's go
        (self.s4 / "scoreboard_v5/phase1_go").touch()
        (self.s4 / "scoreboard_v5/v5x/runs/cr_tok_fifth_s0").mkdir(parents=True)   # run_v5x_tok.sh all: the training stage was run before
        (self.s4 / "scoreboard_v5/v5x/runs/cr_tok_fifth_s0/trained.ok").touch()
        (self.s4 / "scoreboard_v5/v5x/runs/c_l_fifth_s0").mkdir(parents=True)        # run_v5x_lidar.sh cl: likewise
        (self.s4 / "scoreboard_v5/v5x/runs/c_l_fifth_s0/trained.ok").touch()
        self.memstat = self.tmp / "memory.stat"   # run_cosmos_q3.sh waits on real memory use otherwise
        self.memstat.write_text("anon 0\n")

    def run_driver(self, name, args=(), fail="", timeout=60, **env):
        full = {k: v for k, v in os.environ.items() if k not in ("IQ1M_DATA", "IQ1M_CACHE", "CAPSTONE_ROOT")} | {
            "PATH": f"{self.tmp / 'bin'}:{os.environ['PATH']}", "STUB_CALLS": str(self.calls), "STUB_FAIL": fail,
            "CHAIN_POLL_S": "0.05", "QUIET_S": "0", "CGROUP_MEMSTAT": str(self.memstat), **env}
        driver = self.repo / "scripts" / f"{name}.sh"
        out = subprocess.run(["bash", str(driver), *[str(self.repo / a) if a == "LIST" else a for a in args]],
                             cwd=self.tmp, env=full, capture_output=True, text=True, timeout=timeout)
        return out

    def called(self) -> str:
        return self.calls.read_text()


class EveryDriverTest(DriverCase):
    def test_every_driver_is_covered_and_strict(self):
        drivers = sorted(f.stem for f in REPO.glob("scripts/run_*.sh"))
        self.assertEqual(drivers, sorted(DRIVERS))
        for name in drivers:
            self.assertIn("set -euo pipefail", (REPO / "scripts" / f"{name}.sh").read_text().splitlines(), name)

    def test_a_clean_run_exits_zero_and_prints_its_done_line(self):
        for name, (args, done, _) in DRIVERS.items():
            with self.subTest(driver=name):
                self.reset_state()
                out = self.run_driver(name, args)
                text = out.stdout + self._driver_log(name)
                self.assertEqual(out.returncode, 0, text[-800:] + out.stderr[-800:])
                self.assertIn(done, text)

    def test_a_failed_step_exits_nonzero_and_prints_no_done_line(self):
        for name, (args, done, step) in DRIVERS.items():
            with self.subTest(driver=name):
                self.reset_state()
                out = self.run_driver(name, args, fail=step)
                text = out.stdout + self._driver_log(name)
                self.assertNotEqual(out.returncode, 0, f"{name} exited 0 after {step} failed")
                self.assertIn(step.split()[0], self.called(), "the failing step did not run")
                self.assertNotIn(done, text)

    def test_a_broken_interpreter_stops_every_driver(self):
        for env in ("grt", "pcdet", "openbox", "depth"):
            (self.root / "envs" / env / "bin/python").unlink()
        for name, (args, done, _) in DRIVERS.items():
            with self.subTest(driver=name):
                self.reset_state()
                out = self.run_driver(name, args)
                self.assertNotEqual(out.returncode, 0)
                self.assertNotIn(done, out.stdout + self._driver_log(name))

    def test_a_missing_gpu_query_stops_drivers_that_pick_a_gpu(self):
        for name in ("run_g1r_v1", "run_fill_clean", "run_heads_v3", "run_raa_v3", "run_t2lu_scale", "run_l2u_after_export", "run_scoreboard_tier2"):
            with self.subTest(driver=name):
                self.reset_state()
                args, done, _ = DRIVERS[name]
                out = self.run_driver(name, args, STUB_NO_GPU="1")
                self.assertNotEqual(out.returncode, 0)
                self.assertNotIn(done, out.stdout)

    def reset_state(self):
        """Drivers skip finished work, so every run starts from the same files."""
        self.calls.write_text("")
        for done in (self.s4 / "cache/t2_scale").glob("*.done"):
            done.unlink()
        (self.logs / "dstar2_pick.log").unlink(missing_ok=True)
        (self.logs / "dstar3_eval.log").unlink(missing_ok=True)
        (self.s4 / "cache/t2_scale/fill/MERGED").touch()

    def _driver_log(self, name):
        logs = {"run_dstar2_pick": "dstar2_pick.log", "run_dstar3": "dstar3_eval.log"}
        f = self.logs / logs.get(name, "")
        return f.read_text() if name in logs and f.exists() else ""


class SpecificCasesTest(DriverCase):
    def test_t2_scale_failed_background_job_fails_the_stage(self):
        out = self.run_driver("run_t2_scale", fail="camera_quality.py --entropy --traces bike/ptbreeze.out")
        self.assertNotEqual(out.returncode, 0)
        self.assertNotIn("MILESTONE entropy_s14 done", out.stdout)

    def test_waiters_stop_on_an_old_merged_line_without_the_file(self):
        (self.s4 / "cache/t2_scale/fill/MERGED").unlink()
        for name in ("run_heads_v3", "run_raa_v3"):
            with self.subTest(driver=name):
                out = self.run_driver(name, ["0"], timeout=20)
                self.assertNotEqual(out.returncode, 0)
                self.assertIn("MERGED is missing", out.stdout)

    def test_g1r_failed_background_eval_fails_the_chain(self):
        out = self.run_driver("run_g1r_v1", fail="--fold fifth --seed 0 --stage eval")
        self.assertNotEqual(out.returncode, 0)
        self.assertIn("FAILED g1r_fifth_s0 eval", out.stdout)
        self.assertNotIn("G1R V1 ALL DONE", out.stdout)
        self.assertIn("G1R V1 FAILED", out.stdout)

    def test_g1r_failed_summary_gives_a_failed_line_a_waiter_can_see(self):
        out = self.run_driver("run_g1r_v1", fail="t2_scale_summary.py")
        self.assertNotEqual(out.returncode, 0)
        self.assertNotIn("G1R V1 ALL DONE", out.stdout)
        self.assertIn("G1R V1 FAILED", out.stdout)

    def test_waiters_stop_when_g1r_failed(self):
        (self.logs / "g1r_v1.log").write_text("===== G1R V1 ALL DONE\n===== G1R V1 START\n===== G1R V1 FAILED (exit 1)\n")
        for name, args in (("run_fill_clean", []), ("run_heads_v3", ["0"]), ("run_raa_v3", ["0"])):
            with self.subTest(driver=name):
                out = self.run_driver(name, args, timeout=20)
                self.assertNotEqual(out.returncode, 0)
                self.assertIn("G1R V1 failed", out.stdout)

    def test_waiters_stop_when_fill_clean_failed(self):
        (self.s4 / "cache/t2_scale/fill/MERGED").unlink()
        (self.logs / "fill_clean.log").write_text("===== FILL_CLEAN START\n===== FILL_CLEAN FAILED (exit 1)\n")
        out = self.run_driver("run_heads_v3", ["0"], timeout=20)
        self.assertNotEqual(out.returncode, 0)
        self.assertIn("FILL_CLEAN failed", out.stdout)

    def test_l2u_stops_when_lidar_u_failed(self):
        (self.logs / "lidar_u.log").write_text("===== LIDAR_U START\n===== LIDAR_U FAILED (exit 123)\n")
        out = self.run_driver("run_l2u_after_export", timeout=20)
        self.assertNotEqual(out.returncode, 0)
        self.assertNotIn("L2U_EXIT", out.stdout)

    def test_lidar_u_a_python_failure_behind_the_filter_stops_it(self):
        out = self.run_driver("run_lidar_u", fail="lidar_observability.py --trace outdoor/fifth")
        self.assertNotEqual(out.returncode, 0)
        self.assertNotIn("held-out done", out.stdout)
        self.assertIn("LIDAR_U FAILED", out.stdout)

    def test_lidar_u_fully_filtered_output_is_not_a_failure(self):
        out = self.run_driver("run_lidar_u", STUB_OUTPUT="warn: everything is filtered")
        self.assertEqual(out.returncode, 0, out.stdout[-500:] + out.stderr[-500:])
        self.assertIn("MILESTONE LIDAR_U ALL DONE", out.stdout)

    def test_openbox_assign_finishes_other_traces_then_fails(self):
        out = self.run_driver("run_openbox_assign", DRIVERS["run_openbox_assign"][0], fail="stage --trace bike/a")
        self.assertNotEqual(out.returncode, 0)
        self.assertIn("OBASSIGN_FAILED: bike/a", out.stdout)
        self.assertNotIn("OBASSIGN_DONE", out.stdout)
        self.assertIn("run --trace bike/c", self.called())

    def test_scoreboard_offline_waits_for_both_forward_chains(self):
        (self.logs / "sb_tier2_A.log").write_text("===== SB2 A START\nSB2 A DONE\n")
        (self.logs / "sb_tier2_B.log").write_text("===== SB2 B START\n===== SB2 B FAILED (exit 1)\n")
        out = self.run_driver("run_scoreboard_tier2", ["C"], timeout=20)
        self.assertNotEqual(out.returncode, 0)
        self.assertIn("SB2 B failed", out.stdout)
        self.assertNotIn("scoreboard.offline", self.called())
        (self.logs / "sb_tier2_B.log").write_text("===== SB2 B START\nSB2 B DONE\n")
        out = self.run_driver("run_scoreboard_tier2", ["C"], timeout=20)
        self.assertEqual(out.returncode, 0, out.stdout[-500:])
        self.assertIn("SB2 C DONE", out.stdout)
        self.assertIn("scoreboard.report", self.called())
        out = self.run_driver("run_scoreboard_tier2", ["C"], fail="scoreboard.offline fmax", timeout=20)
        self.assertNotEqual(out.returncode, 0)
        self.assertNotIn("SB2 C DONE", out.stdout)

    def test_t2lu_stops_at_the_failed_fold(self):
        out = self.run_driver("run_t2lu_scale", ["A"], fail="train.py --run pp_g1u_fifth")
        self.assertNotEqual(out.returncode, 0)
        self.assertNotIn("G1U ALL DONE", out.stdout)
        self.assertNotIn("pp_g1u_ptb", self.called())


class AmendLedgerTest(DriverCase):
    def test_amend_columns_book_the_amend_line_and_stop_at_50_whatever_the_queue_passes(self):
        """Amendment A: C+R-RA / CFAR-1 runs check and book `ledger/amend.jsonl` against 50, even with the queue's Track A SBEV_STOP_H=150; a Track A column keeps the driver line."""
        out = self.run_driver("run_v4_trackA", ["run", "sbev_ra", "fifth", "0", "2"], SBEV_STOP_H="150")
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        calls = [c for c in self.called().splitlines() if "sbev.budget" in c]
        self.assertTrue(calls)
        for c in calls:
            self.assertIn("--file amend", c)
        self.assertTrue(any("check --stop 50" in c for c in calls), calls)
        self.calls.write_text("")
        out = self.run_driver("run_v4_trackA", ["run", "sbev_grt", "fifth", "0", "2"], SBEV_STOP_H="150")
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        calls = [c for c in self.called().splitlines() if "sbev.budget" in c]
        self.assertTrue(calls and all("--file" not in c for c in calls) and any("--stop 150" in c for c in calls), calls)


class ChainTest(DriverCase):
    def _bash(self, script, timeout=20):
        return subprocess.run(["bash", "-c", f"set -euo pipefail\nsource scripts/lib/chain.sh\n{script}"], cwd=self.repo,
                              capture_output=True, text=True, timeout=timeout, env=os.environ | {"CHAIN_POLL_S": "0.05"})

    def test_chain_begin_reports_failure_only_on_a_nonzero_exit(self):
        out = self._bash("chain_begin X; echo body")
        self.assertEqual(out.returncode, 0)
        self.assertIn("X START", out.stdout)
        self.assertNotIn("X FAILED", out.stdout)
        out = self._bash("chain_begin X; false; echo not_reached")
        self.assertNotEqual(out.returncode, 0)
        self.assertIn("X FAILED", out.stdout)
        self.assertNotIn("not_reached", out.stdout)

    def test_background_subshell_does_not_trigger_the_chain_line(self):
        out = self._bash("chain_begin X; ( exit 1 ) & wait $! || true; echo end")
        self.assertEqual(out.returncode, 0)
        self.assertNotIn("X FAILED", out.stdout)

    def test_wait_uses_only_the_last_line(self):
        log = self.tmp / "x.log"
        log.write_text("X FAILED (exit 1)\nX START\nX ALL DONE\n")
        self.assertEqual(self._bash(f"wait_for_chain {log} X 'X ALL DONE'; echo through").returncode, 0)
        log.write_text("X ALL DONE\nX START\nX FAILED (exit 1)\n")
        self.assertNotEqual(self._bash(f"wait_for_chain {log} X 'X ALL DONE'; echo through").returncode, 0)

    def test_wait_sees_a_failure_in_a_log_with_a_nul_byte(self):
        log = self.tmp / "nul.log"
        log.write_bytes(b"noise \x00 noise\nX START\nX FAILED (exit 1)\n")
        self.assertNotEqual(self._bash(f"wait_for_chain {log} X 'X ALL DONE'").returncode, 0)

    def test_wait_blocks_through_a_rerun_and_a_missing_log(self):
        log = self.tmp / "later.log"
        proc = subprocess.Popen(["bash", "-c", f"set -euo pipefail\nsource scripts/lib/chain.sh\nwait_for_chain {log} X 'X ALL DONE'\n"],
                                cwd=self.repo, env=os.environ | {"CHAIN_POLL_S": "0.05"}, stdout=subprocess.DEVNULL)
        self.addCleanup(proc.wait)
        self.addCleanup(proc.kill)
        with self.assertRaises(subprocess.TimeoutExpired):
            proc.wait(timeout=0.5)     # no log yet
        log.write_text("X FAILED (exit 1)\nX START\n")
        with self.assertRaises(subprocess.TimeoutExpired):
            proc.wait(timeout=0.5)     # a rerun has started after an old failure
        log.write_text("X FAILED (exit 1)\nX START\nX ALL DONE\n")
        self.assertEqual(proc.wait(timeout=5), 0)


if __name__ == "__main__":
    unittest.main()


class DetV1VxnTest(DriverCase):
    def test_nms_error_lines_fail_the_run(self):
        """run_det_v1_vxn.sh: a VoxelNeXt run whose log has OpenPCDet's NMS "Error!" fails, with no done line."""
        out = self.run_driver("run_det_v1_vxn", STUB_OUTPUT="Error!")
        self.assertNotEqual(out.returncode, 0)
        self.assertNotIn("DETV1 VXN DONE", out.stdout)
        self.assertIn("NMS errors", out.stdout)

    def test_only_the_pcdet_compute_capability_is_used(self):
        out = self.run_driver("run_det_v1_vxn", ["bike/a"])
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        self.assertIn("--gpu 0", self.called())
        out = self.run_driver("run_det_v1_vxn", ["bike/a"], PCDET_CC="7.5")
        self.assertNotEqual(out.returncode, 0)

    def test_final_fold_trace_is_refused(self):
        out = self.run_driver("run_det_v1_vxn", ["outdoor/shadyside.west"])
        self.assertNotEqual(out.returncode, 0)
        self.assertNotIn("run_lidar_detector", self.called())

    def test_development_trace_with_a_final_like_name_runs(self):
        """outdoor/cmu.west is a development (training) trace: only the three final-fold traces are refused."""
        out = self.run_driver("run_det_v1_vxn", ["outdoor/cmu.west"])
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        self.assertIn("run_lidar_detector", self.called())

    def test_a_too_sparse_frame_gets_no_boxes_instead_of_stopping_the_run(self):
        """Master's detector stops on such a frame unless asked (be9214f, kept as the opt-in flag): the det-v1 driver asks."""
        out = self.run_driver("run_det_v1_vxn", ["outdoor/cmu.west"])
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        self.assertIn("--empty-on-sparse", self.called())


class V5ServerFiveTailTest(DriverCase):
    """run_v5_s5.sh tail: walks backwards, skips finished items, stops V5_S5_MARGIN items before the forward chain's newest started item."""

    def test_tail_stops_before_the_forward_chain(self):
        cfar = self.s4 / "scoreboard_v5/cache/cfar_meta"
        for v in ("rain_s1", "rain_s2", "rain_s3"):            # fifth's items 0-2 started or finished by the forward chain
            (cfar / v / "outdoor/fifth").mkdir(parents=True)
        (cfar / "mud_s4/outdoor/fifth").mkdir(parents=True)     # item 11 finished by an earlier tail
        (cfar / "mud_s4/outdoor/fifth/rows.npy").touch()
        (cfar / "mud_s4/outdoor/fifth/v5_degradation.json").touch()
        out = self.run_driver("run_v5_s5", ["tail", "cfar", "fifth"])
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        ran = [ln for ln in self.called().splitlines() if "cfar_to_bev.py" in ln]
        self.assertEqual([ln.split("--degrade ")[1].split()[0] for ln in ran], ["mud_s3", "mud_s2", "mud_s1", "snow_s4", "snow_s3"])
        self.assertIn("within 3 of the forward chain (item 2)", out.stdout)

    def test_tail_runs_everything_when_the_forward_chain_has_not_started(self):
        out = self.run_driver("run_v5_s5", ["tail", "ra", "fifth"])
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        self.assertEqual(sum("ra_to_bev.py" in ln for ln in self.called().splitlines()), 12)


class V5PhaseOneTest(DriverCase):
    """run_v5_phase1.sh: waits for main's go file, refuses a non-Blackwell GPU, runs each phase's columns in order with val then test forwards."""

    def test_no_go_file_runs_nothing(self):
        (self.s4 / "scoreboard_v5/phase1_go").unlink()
        out = self.run_driver("run_v5_phase1", ["phase", "1a", "2"])
        self.assertNotEqual(out.returncode, 0)
        self.assertIn("phase1_go", out.stderr)
        self.assertNotIn("sbev.train_v5", self.called())

    def test_refuses_an_a6000(self):
        out = self.run_driver("run_v5_phase1", ["phase", "1a", "0"])
        self.assertNotEqual(out.returncode, 0)
        self.assertIn("not 12.0", out.stderr)
        self.assertNotIn("sbev.train_v5", self.called())

    def test_phase_order_and_seeds(self):
        for ph, want in (("1a", ["c 0", "cr_grt 0", "cr_cfar 0"]), ("1b", ["cr_grt_5 0", "cr_cfar_1 0"]), ("1c", ["cr_grt 1", "cr_cfar 1"])):
            with self.subTest(phase=ph):
                self.calls.write_text("")
                out = self.run_driver("run_v5_phase1", ["phase", ph, "2"])
                self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
                lines = self.called().splitlines()
                trains = [ln for ln in lines if "sbev.train_v5" in ln]
                self.assertEqual([f"{ln.split('--column ')[1].split()[0]} {ln.split('--seed ')[1].split()[0]}" for ln in trains], want)
                fwd = [ln for ln in lines if "sbev.forward_v5" in ln]
                self.assertEqual([ln.split("--split ")[1].split()[0] for ln in fwd], ["val", "test"] * len(want))
                self.assertTrue(all("--fold fifth" in ln for ln in trains + fwd))
                self.assertTrue(any("sbev.budget check --file v5 --stop 124" in ln for ln in lines))


class V5HeadsTest(DriverCase):
    """run_v5_phase1.sh heads: on an idle A6000 only (Po-Lin 2026-11-13); GRT-5 training maps first (stop past the 2 GPU-h limit), then the 17 heads in order."""

    def run_heads(self, gpu, **env):
        return self.run_driver("run_v5_phase1", ["heads", gpu], V5_IDLE_SLEEP_S="0", **env)

    def test_heads_order(self):
        out = self.run_heads("0")
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        self.assertIn("V5 heads 1a DONE", out.stdout)
        lines = self.called().splitlines()
        first_head = next(i for i, ln in enumerate(lines) if "detect.head_a3" in ln)
        self.assertTrue(all(i < first_head for i, ln in enumerate(lines) if "sbev.grt5 run --set a3_fifth_train" in ln or "sbev.grt5 combine" in ln))
        heads = [(ln.split("--method ")[1].split()[0], ln.split("--fold ")[1].split()[0]) for ln in lines if "detect.head_a3 train" in ln]
        five = ["r_grt", "r_cfar_5", "r_cfar_1", "r_cfar_occ", "r_ra"]
        self.assertEqual(heads, [(m, f) for f in ("fifth", "central", "ptbreeze") for m in five] + [("r_grt_5_mean", "fifth"), ("r_grt_5_max", "fifth")])

    def test_grt5_build_stops_past_the_limit(self):
        out = self.run_heads("0", V5_GRT5_A3_STOP_S="0")
        self.assertNotEqual(out.returncode, 0)
        self.assertIn("stop and report", out.stderr)
        self.assertNotIn("detect.head_a3", self.called())

    def test_heads_refuse_a_blackwell(self):
        out = self.run_heads("2")
        self.assertNotEqual(out.returncode, 0)
        self.assertIn("A6000s only", out.stderr)
        self.assertNotIn("sbev.grt5 run", self.called())

    def test_heads_refuse_a_busy_gpu(self):
        out = self.run_heads("0", V5_BUSY_UTIL="5")          # the stub reports 10 % utilization
        self.assertNotEqual(out.returncode, 0)
        self.assertIn("busy", out.stderr)
        self.assertNotIn("sbev.grt5 run", self.called())

    def test_fusion_columns_still_refuse_an_a6000(self):
        out = self.run_driver("run_v5_phase1", ["phase", "1a", "0"])
        self.assertNotEqual(out.returncode, 0)
        self.assertIn("Blackwell GPUs only", out.stderr)


class RtokBudgetTest(DriverCase):
    def ledger(self):
        f = self.s4 / "results/det_v1/rtok/ledger.tsv"
        return [l.split("\t") for l in f.read_text().splitlines()] if f.exists() else []

    def test_every_gpu_step_is_booked_and_rtok_gpus_limits_the_pick(self):
        out = self.run_driver("run_rtok", ["1"], RTOK_GPUS="1")
        self.assertEqual(out.returncode, 0, out.stdout[-800:])
        self.assertIn("train rtok fifth on GPU 1", out.stdout)
        self.assertNotIn("on GPU 0", out.stdout)
        rows = self.ledger()
        self.assertEqual(len(rows), 12)          # 3 folds x (3 heads + score)
        self.assertTrue(all(r[1] == "s1" for r in rows))

    def test_an_absent_gpu_in_rtok_gpus_stops_at_once(self):
        out = self.run_driver("run_rtok", ["1"], RTOK_GPUS="1, 5")
        self.assertNotEqual(out.returncode, 0)
        self.assertIn("names GPU 5", out.stderr)
        self.assertNotIn("rtok.py train", self.called())

    def test_a_failed_step_is_still_booked(self):
        out = self.run_driver("run_rtok", ["1"], fail="rtok.py train --kind rlogits --fold fifth")
        self.assertNotEqual(out.returncode, 0)
        self.assertEqual([r[2] for r in self.ledger()], ["train_rtok_fifth", "train_rlogits_fifth"])

    def test_the_stop_is_checked_before_each_step(self):
        f = self.s4 / "results/det_v1/rtok/ledger.tsv"
        f.parent.mkdir(parents=True)
        f.write_text("2026-11-14 07:00:00\ts0\tseed0\t36000\thost\n")   # 10.0 GPU-h booked: + 0.7 passes the line's stop of 10.5
        out = self.run_driver("run_rtok", ["1"])
        self.assertNotEqual(out.returncode, 0)
        self.assertIn("STOP: R-tok ledger 10.00 GPU-h", out.stdout)
        self.assertNotIn("rtok.py train", self.called())
        self.assertNotIn("RTOK SEED 1 DONE", out.stdout)


class RtokWeatherTest(DriverCase):
    def ledger(self):
        f = self.s4 / "results/det_v1/rtok/ledger.tsv"
        return [l.split("\t") for l in f.read_text().splitlines()] if f.exists() else []

    def test_a_lane_books_tokens_and_inference_per_condition_under_the_weather_tag(self):
        out = self.run_driver("run_rtok_weather", ["lane", "1", "rain_s1", "snow_s2"])
        self.assertEqual(out.returncode, 0, out.stdout[-800:] + out.stderr[-800:])
        self.assertEqual([(r[1], r[2]) for r in self.ledger()],
                         [("w", "w_tokens_rain_s1"), ("w", "w_infer_rain_s1"), ("w", "w_tokens_snow_s2"), ("w", "w_infer_snow_s2")])
        calls = self.called()
        self.assertIn("grt_tokens_rows.py --variant rain_s1 --rows-dir", calls)
        self.assertIn("--traces outdoor/fifth outdoor/shadyside.central bike/ptbreeze.back bike/ptbreeze.out", calls)
        self.assertIn("sbev.common_v5 stamp", calls)

    def test_a_finished_folder_without_a_stamp_is_refused_not_stamped(self):
        d = self.s4 / "cache/grt_tokens/occ2d_small/v5/rain_s1/outdoor/fifth"
        d.mkdir(parents=True)
        (d / "meta.json").write_text("{}")
        out = self.run_driver("run_rtok_weather", ["lane", "1", "rain_s1"])
        self.assertNotEqual(out.returncode, 0)
        self.assertIn("has meta.json but no v5 stamp", out.stderr)
        self.assertNotIn("stamp", self.called())

    def test_only_unfinished_traces_are_exported_and_stamped(self):
        d = self.s4 / "cache/grt_tokens/occ2d_small/v5/rain_s1/outdoor/fifth"
        d.mkdir(parents=True)
        (d / "meta.json").write_text("{}")
        (d / "v5_degradation.json").write_text("{}")
        out = self.run_driver("run_rtok_weather", ["lane", "1", "rain_s1"])
        self.assertEqual(out.returncode, 0, out.stdout[-800:] + out.stderr[-800:])
        self.assertIn("--traces outdoor/shadyside.central bike/ptbreeze.back bike/ptbreeze.out --device", self.called())
        self.assertNotIn("stamp " + str(d), self.called())

    def test_a_lane_refuses_a_gpu_outside_rtok_gpus(self):
        out = self.run_driver("run_rtok_weather", ["lane", "2", "rain_s1"])
        self.assertNotEqual(out.returncode, 0)
        self.assertIn("not in RTOK_GPUS=0,1", out.stderr)
        self.assertNotIn("grt_tokens_rows.py", self.called())

    def test_the_weather_tag_stops_at_its_own_limit(self):
        f = self.s4 / "results/det_v1/rtok/ledger.tsv"
        f.parent.mkdir(parents=True)
        f.write_text("2026-11-14 07:00:00\ts0\tseed0\t24000\thost\n2026-11-15 07:00:00\tw\tw_tokens_rain_s1\t11000\thost\n")
        out = self.run_driver("run_rtok_weather", ["lane", "1", "rain_s2"])
        self.assertNotEqual(out.returncode, 0)
        self.assertIn("STOP: R-tok ledger tag w 3.06 GPU-h + margin 0.5 passes its stop 3.5 GPU-h", out.stdout)
        self.assertNotIn("grt_tokens_rows.py", self.called())

    def test_a_failed_token_export_stops_the_lane_before_inference_and_is_booked(self):
        out = self.run_driver("run_rtok_weather", ["lane", "0", "rain_s1"], fail="grt_tokens_rows.py")
        self.assertNotEqual(out.returncode, 0)
        self.assertNotIn("rtok_weather.py infer", self.called())
        self.assertEqual([r[2] for r in self.ledger()], ["w_tokens_rain_s1"])

    def test_score_runs_each_missing_job_and_a_failed_one_stops_it(self):
        out = self.run_driver("run_rtok_weather", ["score", "2"], STUB_OUTPUT="rain_s1 fifth 0")
        self.assertEqual(out.returncode, 0, out.stdout[-800:] + out.stderr[-800:])
        self.assertIn("rtok_weather.py score --cond rain_s1 --fold fifth --seed 0", self.called())
        self.assertIn("RTOK WEATHER score DONE", out.stdout)
        out = self.run_driver("run_rtok_weather", ["score"], fail="rtok_weather.py score", STUB_OUTPUT="rain_s1 fifth 0")
        self.assertNotEqual(out.returncode, 0)
        self.assertNotIn("RTOK WEATHER score DONE", out.stdout)
        self.assertEqual(self.ledger(), [])                       # CPU work is not booked
