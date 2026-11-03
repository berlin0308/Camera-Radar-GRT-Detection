"""scripts/migrate_root.py on a temporary tree shaped like the project root."""
import json
import os
import re
import stat
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from scripts.migrate_root import PREFLIGHT_PATTERN, PYTHON_DIR, MigrationError, main, preflight as real_preflight  # noqa: E402

OLD = "/nonexistent/OldRoot"


class MigrateTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "root"
        self.manifest = Path(tmp.name) / "manifest"
        patcher = mock.patch("scripts.migrate_root.preflight")  # what runs on this machine must not decide these tests
        self.preflight = patcher.start()
        self.addCleanup(patcher.stop)
        r = self.root
        # raw data and result links
        (r / "data/iq1m/outdoor/x/_camera").mkdir(parents=True)
        (r / "data/iq1m/outdoor/x/_camera/video.avi").write_text("video")
        (r / "data/iq1m/outdoor/x/camera").mkdir()
        (r / "data/iq1m/outdoor/x/camera/video.avi").symlink_to(f"{OLD}/data/iq1m/outdoor/x/_camera/video.avi")
        (r / "data_s4/results/chamfer/a/t").mkdir(parents=True)
        (r / "data_s4/results/chamfer/a/t/metrics.npz").write_text("npz")
        (r / "data_s4/results/chamfer/b/t").mkdir(parents=True)
        (r / "data_s4/results/chamfer/b/t/metrics.npz").symlink_to(f"{OLD}/data_s4/results/chamfer/a/t/metrics.npz")
        (r / "data_s4/iq1m").symlink_to(f"{OLD}/data/iq1m")
        # provenance JSON stays as it is
        (r / "data_s4/cache/x").mkdir(parents=True)
        self.provenance = r / "data_s4/cache/x/meta.json"
        self.provenance.write_text(json.dumps({"ckpt": f"{OLD}/data/iq1m-checkpoints/occ2d"}))
        # main checkout
        (r / "MSCV-Capstone/GRT/nrdk/src").mkdir(parents=True)
        (r / "MSCV-Capstone/data").symlink_to(f"{OLD}/data")
        (r / "MSCV-Capstone/video/brag").mkdir(parents=True)
        (r / "MSCV-Capstone/video/brag/src").symlink_to(f"{OLD}/MSCV-Capstone/video/other")
        # environments
        self.torchrun = self._env("grt")
        sp = r / "envs/grt/lib/python3.12/site-packages"
        (sp / "_editable_impl_nrdk.pth").write_text(f"{OLD}/MSCV-Capstone/GRT/nrdk/src\n")
        (sp / "nrdk-0.2.1.dist-info").mkdir()
        (sp / "nrdk-0.2.1.dist-info/direct_url.json").write_text(json.dumps({"url": f"file://{OLD}/MSCV-Capstone/GRT/nrdk"}))
        (sp / "numpy").mkdir()
        (sp / "numpy/untouched.py").write_text(f"# {OLD}\n")
        self.binary = r / "envs/grt/bin/compiled"
        self.binary.write_bytes(b"\x7fELF\0" + OLD.encode())
        self._env("openbox", py="3.10")
        finder = r / "envs/openbox/lib/python3.10/site-packages/__editable___x_1_0_finder.py"
        finder.write_text(f"MAPPING = {{'sam2': '{OLD}/third_party/sam2'}}\n")
        self.finder = finder
        cfg = r / "envs/openbox/pyvenv.cfg"
        cfg.write_text("home = /nonexistent/andy/.local/share/uv/python/cpython-3.10/bin\nversion_info = 3.10\n")
        (r / "envs/openbox/bin/python").symlink_to("/nonexistent/andy/.local/share/uv/python/cpython-3.10/bin/python3.10")
        # not selected: video env
        (r / "envs/video/bin").mkdir(parents=True)
        self.video = r / "envs/video/bin/tool"
        self.video.write_text(f"#!{OLD}/envs/video/bin/python\n")
        # queue
        (r / "data_s4/queue/state").mkdir(parents=True)
        self.jobs = r / "data_s4/queue/jobs.jsonl"
        self.jobs.write_text("\n".join(json.dumps({"id": i, "kind": "gpu", "after": [], "cmd": f"{OLD}/envs/grt/bin/python x.py"})
                                       for i in ("a", "b", "c")) + "\n")
        (r / "data_s4/queue/state/a.done").write_text("")
        (r / "data_s4/queue/state/b.failed").write_text("")
        (r / "data_s4/queue/t5class.sh").write_text(f"cd {OLD}/MSCV-Capstone\n")

    def _env(self, name, py="3.12"):
        sp = self.root / f"envs/{name}/lib/python{py}/site-packages"
        sp.mkdir(parents=True)
        bin_dir = self.root / f"envs/{name}/bin"
        bin_dir.mkdir()
        tool = bin_dir / "torchrun"
        tool.write_text(f"#!{OLD}/envs/{name}/bin/python\nimport torch\n")
        tool.chmod(0o755)
        (bin_dir / "activate").write_text(f"VIRTUAL_ENV='{OLD}/envs/{name}'\n")
        return tool

    def _run(self, command, *extra):
        main([command, "--old", OLD, "--new", str(self.root), "--manifest-dir", str(self.manifest), *extra])

    def _apply(self):
        self._run("apply", "--skip-python")

    def _lines(self):
        f = self.manifest / "manifest.jsonl"
        return f.read_text().splitlines() if f.exists() else []

    def test_plan_changes_nothing(self):
        before = self.jobs.read_text()
        self._run("plan")
        self.assertEqual(self.jobs.read_text(), before)
        self.assertFalse(self.manifest.exists())
        self.assertTrue(os.readlink(self.root / "data_s4/iq1m").startswith(OLD))

    def test_links_become_relative_and_resolve(self):
        self._apply()
        r = self.root
        self.assertEqual(os.readlink(r / "data/iq1m/outdoor/x/camera/video.avi"), "../_camera/video.avi")
        self.assertEqual((r / "data/iq1m/outdoor/x/camera/video.avi").read_text(), "video")
        self.assertEqual(os.readlink(r / "data_s4/iq1m"), "../data/iq1m")
        self.assertEqual(os.readlink(r / "MSCV-Capstone/data"), "../data")
        self.assertEqual((r / "data_s4/results/chamfer/b/t/metrics.npz").read_text(), "npz")
        self.assertFalse(os.readlink(r / "data_s4/results/chamfer/b/t/metrics.npz").startswith("/"))

    def test_text_files_are_rewritten_and_keep_their_mode(self):
        self._apply()
        new = str(self.root)
        self.assertEqual((self.root / "envs/grt/lib/python3.12/site-packages/_editable_impl_nrdk.pth").read_text(),
                         f"{new}/MSCV-Capstone/GRT/nrdk/src\n")
        self.assertTrue(self.torchrun.read_text().startswith(f"#!{new}/envs/grt/bin/python"))
        self.assertTrue(stat.S_IMODE(self.torchrun.stat().st_mode) & stat.S_IXUSR)
        self.assertIn(new, (self.root / "envs/grt/bin/activate").read_text())
        self.assertIn(new, self.finder.read_text())
        self.assertIn(new, (self.root / "envs/grt/lib/python3.12/site-packages/nrdk-0.2.1.dist-info/direct_url.json").read_text())
        self.assertIn(new, self.jobs.read_text())
        self.assertNotIn(OLD, self.jobs.read_text())
        self.assertNotIn("$CAPSTONE_ROOT", self.jobs.read_text())
        self.assertNotIn(OLD, (self.root / "data_s4/queue/t5class.sh").read_text())

    def test_what_the_rules_do_not_select_stays(self):
        self._apply()
        self.assertIn(OLD, self.provenance.read_text())
        self.assertIn(OLD, self.video.read_text())
        self.assertTrue(os.readlink(self.root / "MSCV-Capstone/video/brag/src").startswith(OLD))
        self.assertIn(OLD, (self.root / "envs/grt/lib/python3.12/site-packages/numpy/untouched.py").read_text())
        self.assertEqual(self.binary.read_bytes(), b"\x7fELF\0" + OLD.encode())

    def test_second_apply_does_nothing(self):
        self._apply()
        lines = self._lines()
        self._apply()
        self.assertEqual(self._lines(), lines)

    def test_plan_after_apply_leaves_the_manifest_and_finds_only_the_skipped_binary(self):
        self._apply()
        lines = self._lines()
        with mock.patch("builtins.print") as printed:
            self._run("plan")
        text = "\n".join(str(c.args[0]) for c in printed.call_args_list)
        self.assertEqual(self._lines(), lines)
        self.assertRegex(text, r"symlinks\s+0")
        self.assertRegex(text, r"bin_text\s+0")
        self.assertRegex(text, r"site_packages\s+0")
        self.assertRegex(text, r"queue_text\s+0")
        self.assertRegex(text, r"binary_skipped\s+1")

    def test_manifest_records_previous_state_and_a_backup(self):
        self._apply()
        entries = [json.loads(line) for line in self._lines()]
        kinds = {e["kind"] for e in entries}
        self.assertEqual(kinds, {"symlink", "text"})
        link = next(e for e in entries if e["path"].endswith("data_s4/iq1m"))
        self.assertEqual(link["before"], f"{OLD}/data/iq1m")
        text = next(e for e in entries if e["path"].endswith("jobs.jsonl"))
        self.assertIn(OLD, Path(text["backup"]).read_text())
        self.assertNotEqual(text["sha_before"], text["sha_after"])

    def test_interrupted_apply_completes_on_rerun_and_keeps_the_original_backup(self):
        real = os.replace
        calls = []

        def fail_on_text(src, dst):
            if str(dst).endswith("t5class.sh"):
                calls.append(dst)
                raise OSError("interrupted")
            return real(src, dst)

        with mock.patch("scripts.migrate_root.os.replace", side_effect=fail_on_text):
            with self.assertRaises(OSError):
                self._apply()
        self.assertTrue(calls)
        queue_script = self.root / "data_s4/queue/t5class.sh"
        self.assertIn(OLD, queue_script.read_text())
        self._apply()
        self.assertNotIn(OLD, queue_script.read_text())
        entries = [json.loads(line) for line in self._lines() if "t5class" in line]
        self.assertEqual(len(entries), 2)  # appended, never truncated
        self.assertIn(OLD, Path(entries[-1]["backup"]).read_text())

    def test_link_with_a_missing_new_target_is_refused(self):
        (self.root / "data_s4/broken").symlink_to(f"{OLD}/data/does_not_exist")
        with self.assertRaises(MigrationError):
            self._apply()
        self.assertTrue(os.readlink(self.root / "data_s4/broken").startswith(OLD))

    def test_python_interpreter_is_relinked_and_home_replaced(self):
        interpreter = self.root / "envs/_python" / PYTHON_DIR / "bin/python3.10"
        interpreter.parent.mkdir(parents=True)
        interpreter.write_text("#!/bin/sh\n")
        self._apply()
        link = self.root / "envs/openbox/bin/python"
        self.assertEqual(os.readlink(link), f"../../_python/{PYTHON_DIR}/bin/python3.10")
        self.assertEqual(link.resolve(), interpreter.resolve())
        cfg = (self.root / "envs/openbox/pyvenv.cfg").read_text()
        self.assertIn(f"home = {interpreter.parent}", cfg)
        self.assertIn("version_info = 3.10", cfg)
        self.assertNotIn("andy", cfg)

    def test_skip_python_leaves_the_interpreter_when_none_is_installed(self):
        self._apply()
        self.assertIn("andy", os.readlink(self.root / "envs/openbox/bin/python"))

    def test_apply_refuses_while_a_runner_is_running(self):
        runner = self.root / "scripts/job_queue.py"
        runner.parent.mkdir()
        runner.write_text("import time\ntime.sleep(60)\n")
        proc = subprocess.Popen([sys.executable, str(runner), "run"])
        self.addCleanup(proc.wait)
        self.addCleanup(proc.kill)
        time.sleep(0.2)
        with self.assertRaises(MigrationError):
            real_preflight()

    def test_apply_stops_before_changing_anything_when_preflight_refuses(self):
        self.preflight.side_effect = MigrationError("a runner is running")
        with self.assertRaises(MigrationError):
            self._apply()
        self.assertFalse(self.manifest.exists())
        self.assertTrue(os.readlink(self.root / "data_s4/iq1m").startswith(OLD))

    def test_preflight_pattern_needs_an_interpreter_running_the_script(self):
        pattern = re.compile(PREFLIGHT_PATTERN.replace("[^[:space:]]", r"\S").replace("[[:space:]]", r"\s"))
        self.assertTrue(pattern.search("/envs/grt/bin/python scripts/job_queue.py run --root x"))
        self.assertTrue(pattern.search("bash /a/b/scripts/run_lidar_u.sh"))
        self.assertTrue(pattern.search("/bin/bash ./scripts/run_g1r_v1.sh"))
        self.assertFalse(pattern.search("bash -c sleep 60; echo scripts/job_queue.py"))

    def test_verify_passes_after_apply_and_reports_counts(self):
        interpreter = self.root / "envs/_python" / PYTHON_DIR / "bin/python3.10"
        interpreter.parent.mkdir(parents=True)
        interpreter.write_text("#!/bin/sh\n")
        self._apply()
        self._run("verify", "--skip-imports", "--skip-python")
        counts = json.loads((self.manifest / "queue_counts.json").read_text())
        self.assertEqual(counts, {"done": 1, "failed": 1, "pending": 1})

    def test_verify_fails_when_something_was_not_migrated(self):
        self._apply()
        (self.root / "data_s4/late").symlink_to(f"{OLD}/data")
        with self.assertRaises(SystemExit):
            self._run("verify", "--skip-imports", "--skip-python")

    def test_verify_fails_when_queue_counts_change(self):
        self._apply()
        (self.root / "data_s4/queue/state/c.done").write_text("")
        with self.assertRaises(SystemExit):
            self._run("verify", "--skip-imports", "--skip-python")


if __name__ == "__main__":
    unittest.main()
