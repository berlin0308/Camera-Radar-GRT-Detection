"""Runtime code names no absolute root: everything goes through iq1m_paths or scripts/lib/paths.sh."""
import re
import subprocess
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CODE = ["augment", "bev", "calib", "camnet", "configs", "detect", "eval", "fusion", "realworld", "sbev", "scoreboard", "scripts", "iq1m_paths.py"]
SOURCE_LINE = re.compile(r'^\s*source\s+"\$\(dirname "\$\{BASH_SOURCE\[0\]\}"\)/(\.\./scripts/)?lib/paths\.sh"')


def drivers() -> list[Path]:
    """Shell scripts in the code folders, except libraries that are sourced after paths.sh."""
    out = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard", "scripts/*.sh", "eval/*.sh"],
                         cwd=REPO, capture_output=True, text=True, check=True).stdout.split()
    return [REPO / f for f in out if Path(f).name not in ("paths.sh", "gpu_pick.sh", "download_kradar_gdrive.sh")]


class NoAbsoluteRootTest(unittest.TestCase):
    def test_no_home_path_in_runtime_code(self):
        pathspec = [f"{d}/*{ext}" for d in CODE[:-1] for ext in (".py", ".sh", ".yaml")] + [CODE[-1]]  # * also matches "/"
        out = subprocess.run(["git", "grep", "--untracked", "-n", "-I", "-E", "/home/", "--", *pathspec],
                             cwd=REPO, capture_output=True, text=True)
        self.assertIn(out.returncode, (0, 1), out.stderr)  # 1 = no match; anything else means the scan did not run
        self.assertEqual(out.stdout, "", "runtime code names an absolute /home/ path")

    def test_no_driver_cds_to_an_absolute_path(self):
        for f in drivers():
            for line in f.read_text().splitlines():
                self.assertNotRegex(line, r"^\s*cd\s+/", f"{f.name} cd's to an absolute path")

    def test_paths_sh_comes_before_any_use_of_the_root(self):
        for f in drivers():
            text = f.read_text().splitlines()
            uses = [i for i, line in enumerate(text) if "CAPSTONE_ROOT" in line and not line.lstrip().startswith("#")]
            if not uses:
                continue
            sources = [i for i, line in enumerate(text) if SOURCE_LINE.match(line)]
            self.assertTrue(sources, f"{f.name} uses CAPSTONE_ROOT without sourcing paths.sh")
            self.assertLess(sources[0], uses[0], f"{f.name} uses CAPSTONE_ROOT before sourcing paths.sh")

    def test_no_root_variable_inside_a_quoted_heredoc(self):
        for f in drivers():
            end = None
            for line in f.read_text().splitlines():
                if end is None:
                    m = re.search(r"<<-?\s*'(\w+)'", line)
                    end = m.group(1) if m else None
                elif line.strip() == end:
                    end = None
                else:
                    self.assertNotIn("$CAPSTONE_ROOT", line, f"{f.name}: a quoted heredoc does not expand the variable")


if __name__ == "__main__":
    unittest.main()
