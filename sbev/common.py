"""Names shared by the Simple-BEV adapter, with no torch import (sbev/cfar_rows.py runs in envs/cfar)."""
import os
from pathlib import Path

from iq1m_paths import DATA

FOLD_LONG = {"fifth": "fifth", "central": "shadyside.central", "ptbreeze": "ptbreeze"}
COLUMNS = {"sbev_grt": "Simple-BEV (R+C), GRT radar", "sbev_cfar": "Simple-BEV (R+C), CFAR radar",
           "sbev_grt_nus": "Simple-BEV (R+C), GRT radar, nuScenes init (NC)", "sbev_cfar_nus": "Simple-BEV (R+C), CFAR radar, nuScenes init (NC)"}
RADAR = {"sbev_grt": "grt", "sbev_cfar": "cfar", "sbev_grt_nus": "grt", "sbev_cfar_nus": "cfar"}
NC_DERIVED = {"sbev_grt_nus", "sbev_cfar_nus"}     # loads nuScenes-trained weights (sbev/released_init.py)
MODE = "CR"


def sb_root() -> Path:
    """The pilot's store: $SBEV_ROOT, default $IQ1M_DATA/scoreboard_v31_sbev. Never a formal store."""
    root = Path(os.environ.get("SBEV_ROOT") or DATA / "scoreboard_v31_sbev")
    for formal in ("scoreboard", "scoreboard_v31"):
        if root.resolve() == (DATA / formal).resolve():
            raise SystemExit(f"{root} is a formal store")
    return root


def variants(scen: str) -> tuple[str, str]:
    """(camera variant, radar variant) of a training scenario, as scoreboard.defs.spec_of: night keeps the clean radar."""
    radar = "clean" if scen == "clean" or scen.startswith("night") else scen
    return scen, radar


def degrade_arg(cam: str) -> str | None:
    """camnet's CamBevSet `degrade` argument: night_s2 -> night:2; clean -> None."""
    if cam == "clean":
        return None
    cond, level = cam.rsplit("_s", 1)
    return f"{cond}:{level}"
