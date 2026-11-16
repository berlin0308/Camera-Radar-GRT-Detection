"""Audited equivalences for the whole-file hashes the v5x runs recorded (V5X_FILES in sbev/train_v5x.py, V5XL_FILES in sbev/train_v5xl.py).

A v5x forward refuses a run whose recorded weight hashes differ from the checkout's. A file may change after a run trained without changing anything
the run's weights depend on; such a change is listed here once it has been audited, as {file: {sha256 now: sha256 the runs recorded}}, and the
forward compares the recorded hashes against the checkout's with these replacements. Only the exact audited pair is accepted: any further edit
of the file changes its hash and is refused again until it is audited and added here.

detect/rtok.py, master bc055d2f (#58, R-tok under v5 weather): fd63575f... (what cr_tok_fifth_s0 and c_l_fifth_s0 recorded) -> 6cdfb001... .
Audit (2026-11-17, Eng): every top-level statement of the two versions was compared with ast.dump. The only changed statement is cmd_score
(R-tok's own scoring CLI); score_setup, load_head, PAIRS and score_dets were added; nothing was removed. The v5x code imports only depth_to_space
(sbev/model_v5x.py) and unpatch (sbev/data_v5x.py) from detect/rtok.py, and those, the module constants and the imports are identical.
tests/test_v5x_equiv.py repeats the comparison from git history and dry-runs the forward hash check of both runs.
"""

AUDITED = {
    "detect/rtok.py": {"6cdfb001db5f17b7fe0b924820438aa8fe16f266284acdec90b8a36b387b7e3e": "fd63575f3a1e16d734c7cbfebb4d22dac70c85407d56ae64e7d3f9485838ca5f"},
}


def as_recorded(now: dict) -> dict:
    """The checkout's hashes with each audited hash replaced by the hash the runs recorded."""
    return {k: AUDITED.get(k, {}).get(v, v) for k, v in now.items()}


def check_weight_code(recorded: dict, now: dict, what: str = "v5x") -> None:
    """SystemExit unless the recorded weight hashes equal the checkout's, up to the audited equivalences."""
    now = as_recorded(now)
    if recorded != now:
        raise SystemExit(f"{what} weight code differs from what trained this run: "
                         + str(sorted(k for k in set(recorded) | set(now) if recorded.get(k) != now.get(k))))
