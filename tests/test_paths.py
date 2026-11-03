"""iq1m_paths.py and scripts/lib/paths.sh: where the root comes from, and that a missing root stops a run."""
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def run_python(code: str, repo: Path = REPO, **env) -> subprocess.CompletedProcess:
    clean = {k: v for k, v in os.environ.items() if k not in ("CAPSTONE_ROOT", "IQ1M_DATA", "IQ1M_CACHE")}
    return subprocess.run([sys.executable, "-B", "-c", code], cwd=repo, env=clean | env, capture_output=True, text=True)


def run_bash(script: str, cwd: Path, **env) -> subprocess.CompletedProcess:
    clean = {k: v for k, v in os.environ.items() if k not in ("CAPSTONE_ROOT", "IQ1M_DATA", "IQ1M_CACHE")}
    return subprocess.run(["bash", "-c", script], cwd=cwd, env=clean | env, capture_output=True, text=True)


class PathsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.tmp_path = Path(self.tmp.name)
        # a project root and a copy of the repo that holds only what paths need
        self.root = self.tmp_path / "root"
        (self.root / "data").mkdir(parents=True)
        (self.root / "data_s4").mkdir()
        self.repo = self.tmp_path / "checkout"
        (self.repo / "configs").mkdir(parents=True)
        (self.repo / "scripts/lib").mkdir(parents=True)
        shutil.copy(REPO / "iq1m_paths.py", self.repo)
        shutil.copy(REPO / "scripts/lib/paths.sh", self.repo / "scripts/lib")
        (self.repo / "configs/paths.env").write_text(f"CAPSTONE_ROOT={self.root}\n")

    def test_default_root_comes_from_env_file(self):
        out = run_python("import iq1m_paths as p; print(p.ROOT, p.DATA, p.SWEEP_DATA, p.env_python('grt'))", self.repo)
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertEqual(out.stdout.split(), [str(self.root), str(self.root / "data"), str(self.root / "data_s4"),
                                              str(self.root / "envs/grt/bin/python")])

    def test_environment_overrides_root_and_data(self):
        other = self.tmp_path / "other"
        (other / "data").mkdir(parents=True)
        out = run_python("import iq1m_paths as p; print(p.ROOT, p.DATA)", self.repo, CAPSTONE_ROOT=str(other))
        self.assertEqual(out.stdout.split(), [str(other), str(other / "data")], out.stderr)
        out = run_python("import iq1m_paths as p; print(p.ROOT, p.DATA, p.FULL_DATA)", self.repo, IQ1M_DATA=str(other))
        self.assertEqual(out.stdout.split(), [str(self.root), str(other), str(self.root / "data")], out.stderr)

    def test_missing_root_raises_and_names_it(self):
        missing = str(self.tmp_path / "missing")
        out = run_python("import iq1m_paths", self.repo, CAPSTONE_ROOT=missing)
        self.assertNotEqual(out.returncode, 0)
        self.assertIn("FileNotFoundError", out.stderr)
        self.assertIn(missing, out.stderr)

    def test_missing_root_raises_even_with_valid_data(self):
        missing = str(self.tmp_path / "missing")
        out = run_python("import iq1m_paths", self.repo, CAPSTONE_ROOT=missing, IQ1M_DATA=str(self.root / "data"))
        self.assertNotEqual(out.returncode, 0)
        self.assertIn(missing, out.stderr)

    def test_missing_data_raises_and_names_it(self):
        missing = str(self.tmp_path / "missing")
        out = run_python("import iq1m_paths", self.repo, IQ1M_DATA=missing)
        self.assertNotEqual(out.returncode, 0)
        self.assertIn("IQ1M_DATA", out.stderr)
        self.assertIn(missing, out.stderr)

    def test_missing_or_malformed_env_file_raises(self):
        env_file = self.repo / "configs/paths.env"
        env_file.write_text("SOMETHING=else\n")
        out = run_python("import iq1m_paths", self.repo)
        self.assertNotEqual(out.returncode, 0)
        self.assertIn("paths.env", out.stderr)
        env_file.unlink()
        out = run_python("import iq1m_paths", self.repo)
        self.assertNotEqual(out.returncode, 0)
        self.assertIn("paths.env", out.stderr)

    def test_python_and_shell_agree_on_a_quoted_value(self):
        (self.repo / "configs/paths.env").write_text(f'CAPSTONE_ROOT="{self.root}"\n')
        py = run_python("import iq1m_paths as p; print(p.ROOT)", self.repo).stdout.strip()
        sh = run_bash('source scripts/lib/paths.sh; echo "$CAPSTONE_ROOT"', self.repo).stdout.strip()
        self.assertEqual((py, sh), (str(self.root), str(self.root)))

    def test_shell_reports_a_callers_data_root(self):
        out = run_bash('source scripts/lib/paths.sh', self.repo, IQ1M_DATA=str(self.root / "data"))
        self.assertIn(str(self.root / "data"), out.stderr)

    def test_python_and_shell_agree(self):
        py = run_python("import iq1m_paths as p; print(p.ROOT)", self.repo).stdout.strip()
        sh = run_bash('source scripts/lib/paths.sh; echo "$CAPSTONE_ROOT"', self.repo).stdout.strip()
        self.assertEqual(py, sh)
        self.assertEqual(py, str(self.root))

    def test_shell_stops_on_missing_root(self):
        missing = str(self.tmp_path / "missing")
        out = run_bash('source scripts/lib/paths.sh; echo MILESTONE', self.repo, CAPSTONE_ROOT=missing)
        self.assertNotEqual(out.returncode, 0)
        self.assertIn(missing, out.stderr)
        self.assertNotIn("MILESTONE", out.stdout)

    def test_shell_stops_on_missing_data_root(self):
        missing = str(self.tmp_path / "missing")
        out = run_bash('source scripts/lib/paths.sh; echo MILESTONE', self.repo, IQ1M_DATA=missing)
        self.assertNotEqual(out.returncode, 0)
        self.assertIn(missing, out.stderr)
        self.assertNotIn("MILESTONE", out.stdout)

    def test_require_dir_stops_a_driver_without_set_e(self):
        out = run_bash('source scripts/lib/paths.sh; require_dir /nonexistent/x; echo MILESTONE', self.repo)
        self.assertNotEqual(out.returncode, 0)
        self.assertIn("/nonexistent/x", out.stderr)
        self.assertNotIn("MILESTONE", out.stdout)

    def test_shell_stops_on_missing_or_malformed_env_file(self):
        env_file = self.repo / "configs/paths.env"
        env_file.write_text("SOMETHING=else\n")
        out = run_bash('source scripts/lib/paths.sh; echo MILESTONE', self.repo)
        self.assertNotEqual(out.returncode, 0)
        self.assertIn("paths.env", out.stderr)
        env_file.unlink()
        out = run_bash('source scripts/lib/paths.sh; echo MILESTONE', self.repo)
        self.assertNotEqual(out.returncode, 0)
        self.assertIn("paths.env", out.stderr)

    def test_shell_sets_no_options(self):
        out = run_bash('before=$-; opts=$(set -o); source scripts/lib/paths.sh; '
                       '[ "$before" = "$-" ] && [ "$opts" = "$(set -o)" ] && echo same', self.repo)
        self.assertEqual(out.stdout.strip(), "same", out.stderr)

    def test_driver_ends_up_in_its_own_checkout_from_any_directory(self):
        driver = self.repo / "scripts/run_stub.sh"
        driver.write_text('#!/bin/bash\nsource "$(dirname "${BASH_SOURCE[0]}")/lib/paths.sh"\npwd\necho "$REPO"\n')
        elsewhere = self.tmp_path / "elsewhere"
        elsewhere.mkdir()
        for cwd, path in ((elsewhere, driver), (self.repo, Path("scripts/run_stub.sh")), (self.repo / "scripts", Path("run_stub.sh"))):
            out = subprocess.run(["bash", str(path)], cwd=cwd, capture_output=True, text=True,
                                 env={k: v for k, v in os.environ.items() if k != "CAPSTONE_ROOT"})
            self.assertEqual(out.returncode, 0, out.stderr)
            lines = [str(Path(x).resolve()) for x in out.stdout.split()]
            self.assertEqual(lines, [str(self.repo.resolve())] * 2)

    def test_repo_ships_the_new_root(self):
        self.assertIn("CAPSTONE_ROOT=/", (REPO / "configs/paths.env").read_text())
        self.assertNotIn("Berlin", (REPO / "configs/paths.env").read_text())


if __name__ == "__main__":
    unittest.main()
