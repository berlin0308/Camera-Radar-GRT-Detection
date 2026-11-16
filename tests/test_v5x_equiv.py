"""v5x forwards on master (sbev/v5x_equiv.py): the audited detect/rtok.py equivalence, its AST audit against git history, and a dry run of the forward
hash check of the trained cr_tok and c_l runs (skipped where the runs are not on disk). CPU only."""
import ast
import hashlib
import json
import subprocess
import unittest
from pathlib import Path

from sbev import v5x_equiv as E

REPO = Path(__file__).resolve().parents[1]
RTOK = "detect/rtok.py"
RECORDED = "fd63575f3a1e16d734c7cbfebb4d22dac70c85407d56ae64e7d3f9485838ca5f"     # what cr_tok_fifth_s0 and c_l_fifth_s0 recorded
CHANGE = "bc055d2f"                                                                    # master #58, the commit that changed detect/rtok.py


def top_level(src: str) -> dict:
    """{statement key: ast.dump} of a module's top-level statements (line numbers excluded)."""
    out = {}
    for n in ast.parse(src).body:
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            k = n.name
        elif isinstance(n, ast.Assign):
            k = "=" + ",".join(ast.unparse(t) for t in n.targets)
        elif isinstance(n, ast.AnnAssign):
            k = "=" + ast.unparse(n.target)
        else:
            k = type(n).__name__ + ":" + ast.unparse(n)
        out[k] = ast.dump(n)
    return out


class AuditedPairTest(unittest.TestCase):
    def test_the_audited_hash_is_the_checkout_file(self):
        """A further edit of detect/rtok.py changes its hash and needs a new audit before v5x forwards accept it."""
        now = hashlib.sha256((REPO / RTOK).read_bytes()).hexdigest()
        self.assertEqual(E.AUDITED[RTOK], {now: RECORDED})

    def test_check_accepts_only_the_audited_pair(self):
        rec = {RTOK: RECORDED, "sbev/model_v5x.py": "m"}
        now = next(iter(E.AUDITED[RTOK]))
        E.check_weight_code(rec, {RTOK: now, "sbev/model_v5x.py": "m"})                 # audited: accepted
        E.check_weight_code(rec, {RTOK: RECORDED, "sbev/model_v5x.py": "m"})            # unchanged: accepted
        for bad in ({RTOK: "0" * 64, "sbev/model_v5x.py": "m"}, {RTOK: now, "sbev/model_v5x.py": "x"}, {RTOK: now}):
            with self.assertRaises(SystemExit):
                E.check_weight_code(rec, bad)


class AstAuditTest(unittest.TestCase):
    def test_only_cmd_score_changed_and_the_v5x_imports_are_identical(self):
        try:
            old = subprocess.run(["git", "-C", str(REPO), "show", f"{CHANGE}^:{RTOK}"], capture_output=True, check=True).stdout
        except (OSError, subprocess.CalledProcessError):
            self.skipTest(f"git history before {CHANGE} not available")
        self.assertEqual(hashlib.sha256(old).hexdigest(), RECORDED)
        a, b = top_level(old.decode()), top_level((REPO / RTOK).read_text())
        self.assertEqual([k for k in a if k in b and a[k] != b[k]], ["cmd_score"])
        self.assertEqual([k for k in a if k not in b], [])
        self.assertEqual(sorted(k for k in b if k not in a), ["=PAIRS", "load_head", "score_dets", "score_setup"])
        for used in ("depth_to_space", "unpatch"):                                       # what sbev/model_v5x.py and sbev/data_v5x.py import
            self.assertEqual(a[used], b[used])


class ForwardDryRunTest(unittest.TestCase):
    def test_master_forwards_accept_the_trained_runs(self):
        """The hash check sbev/forward_v5x.py and sbev/forward_v5xl.py make, on the recorded weight hashes of the trained runs."""
        from sbev.train_v5x import v5x_root, weight_hashes_v5x
        from sbev.train_v5xl import weight_hashes_v5xl
        try:
            runs = v5x_root() / "runs"
        except SystemExit:
            self.skipTest("no v5 store")
        done = 0
        for run, hashes, what in (("cr_tok_fifth_s0", weight_hashes_v5x, "v5x"), ("c_l_fifth_s0", weight_hashes_v5xl, "v5xl")):
            cfg = runs / run / "run_config.json"
            if not (runs / run / "trained.ok").exists():
                continue
            rec = json.loads(cfg.read_text())["code"]
            self.assertEqual(rec[RTOK], RECORDED)
            E.check_weight_code(rec, hashes(), what)
            done += 1
        if not done:
            self.skipTest(f"no trained cr_tok / c_l run under {runs}")


if __name__ == "__main__":
    unittest.main()
