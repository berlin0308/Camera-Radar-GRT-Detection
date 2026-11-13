"""GPU-hour ledger line of the real-world package: $IQ1M root data_s4/scoreboard_v4/ledger/realworld.jsonl (sbev.budget --file realworld), the formal
v4 store's ledger folder, so the hours show next to Track A and Amendment A. Budget: 2 GPU-h (main, 2026-11-11, after Po-Lin's "Eng go"); a GPU step
checks the line plus its own estimate against the stop before it starts and books its wall time afterwards, failed steps included."""
import os
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
STOP_H = 2.0


def _budget(*args: str) -> None:
    from iq1m_paths import SWEEP_DATA, env_python
    env = dict(os.environ, V4_ROOT=str(SWEEP_DATA / "scoreboard_v4"), IQ1M_DATA=str(SWEEP_DATA))
    subprocess.run([str(env_python("grt")), "-m", "sbev.budget", *args, "--file", "realworld", "--approved", str(STOP_H)], cwd=REPO, env=env, check=True)


@contextmanager
def gpu_step(name: str, estimate_h: float):
    """Refuses to start if the line + estimate passes STOP_H; books the wall time (x 1 GPU) even when the step fails."""
    _budget("check", "--stop", str(STOP_H), "--margin", str(estimate_h))
    t0 = time.time()
    try:
        yield
    finally:
        _budget("add", "--stage-name", name, "--seconds", f"{time.time() - t0:.0f}")
        print(f"ledger realworld: booked {name}", file=sys.stderr, flush=True)
