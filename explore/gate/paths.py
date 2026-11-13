"""Where the Explore run reads and writes. Everything it writes sits under $IQ1M_DATA/explore/classical-learned (never a formal result)."""
import os
from pathlib import Path

from iq1m_paths import DATA

V4 = Path(os.environ.get("V4_ROOT") or DATA / "scoreboard_v4")
OUT = DATA / "explore/classical-learned"
FOLD_TRACES = {"fifth": ["outdoor/fifth"], "central": ["outdoor/shadyside.central"], "ptbreeze": ["bike/ptbreeze.back", "bike/ptbreeze.out"]}
FINAL = ("bike/edgewood", "outdoor/shadyside.west")


def refuse_final(trace: str) -> str:
    """The final folds are never opened."""
    if any(trace.startswith(f) for f in FINAL):
        raise ValueError(f"final-fold trace {trace} must not be read")
    return trace


def radar_variant(radar: str) -> str:
    """Variant folder of a row's radar input: night's radar is the clean one."""
    return "clean" if radar.startswith("night") else radar
