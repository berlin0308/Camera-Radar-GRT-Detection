"""Names shared by the Simple-BEV adapter, with no torch import."""
import os
from pathlib import Path

from iq1m_paths import DATA

FOLD_LONG = {"fifth": "fifth", "central": "shadyside.central", "ptbreeze": "ptbreeze"}
FOLD_NAMES = list(FOLD_LONG)
# protocol v4 columns (docs/experiments.md): column -> (label, radar input kind). `rgrt` has no network: GRT's own probability map thresholded (single sensor, for C2)
COLUMNS = {"sbev_c": ("C (Simple-BEV, camera only)", "none"), "sbev_cfar": ("C+R-CFAR (Simple-BEV, radar meta path, 5 sweeps)", "cfar"),
           "sbev_grt": ("C+R-GRT (Simple-BEV, GRT map)", "grt"), "sbev_grt_md": ("C+R-GRT, MetaBEV switched-modality training (secondary)", "grt"),
           "rgrt": ("R-GRT (GRT map thresholded)", "grt"),
           "sbev_cfar1": ("C+R-CFAR, 1 sweep (Amendment A control)", "cfar1"),
           "sbev_ra": ("C+R-RA (Simple-BEV, range-azimuth magnitude map; Amendment A control)", "ra")}
MODE = "CR"                      # logit-store mode name of every column (the store's folder is <column>_CR)
# the 21 rows where camera and radar are both present, in the order of the report, and the two sensor-failure rows
CONDITIONS = ("night", "rain", "snow", "smoke", "mud")
ROWS21 = ["clean"] + [f"{c}_s{l}" for c in CONDITIONS for l in (1, 2, 3, 4)]
FAILURE_ROWS = ("camera_absent", "radar_absent")
NC_DERIVED = {"sbev_c", "sbev_cfar", "sbev_grt", "sbev_grt_md", "sbev_ra", "sbev_cfar1"}   # every Simple-BEV column starts from the nuScenes camera encoder (CC BY-NC-SA terms)


def sb_root_v4() -> Path:
    """Protocol v4's store: $V4_ROOT, default $IQ1M_DATA/scoreboard_v4 (v3.2 radar caches, CFAR meta, camera images, runs, logits). Never a v3.x store."""
    root = Path(os.environ.get("V4_ROOT") or DATA / "scoreboard_v4")
    for formal in ("scoreboard", "scoreboard_v31", "scoreboard_v31_sbev"):
        if root.resolve() == (DATA / formal).resolve():
            raise SystemExit(f"{root} is not a v4 store")
    return root


def code_hashes() -> dict:
    """sha256 of every file that decides an input or a weight: the model, data and radar-meta adapter, the loader of the released checkpoint, the training script, the vendored
    Segnet and utils, the CFAR meta extension and its sweeps, and the radar degradation. Written into every run; a forward refuses a run trained with other code."""
    import hashlib
    repo = Path(__file__).resolve().parents[1]
    files = [repo / "sbev" / f"{n}.py" for n in ("model", "data", "radar_meta", "released_init", "train")] + sorted(repo.glob("third_party/simple_bev/utils/*.py")) \
        + [repo / "third_party/simple_bev/nets/segnet.py", repo / "bev/cfar_to_bev.py", repo / "bev/cfar_sweeps.py", repo / "augment/radar_degrade.py", repo / "configs/degradation.yaml",
             repo / "bev/ra_to_bev.py", repo / "configs/ra_freeze.yaml"]
    return {str(f.relative_to(repo)): hashlib.sha256(f.read_bytes()).hexdigest() for f in files}


def degrade_arg(cam: str) -> str | None:
    """camnet's CamBevSet `degrade` argument: night_s2 -> night:2; clean -> None."""
    if cam == "clean":
        return None
    cond, level = cam.rsplit("_s", 1)
    return f"{cond}:{level}"


def model_kind(kind: str) -> str:
    """The network's radar input kind for a column's data kind: C+R-RA feeds a [1024, 256] uint8 polar map into the same path as GRT's probability map; C+R-CFAR with 1 sweep is the CFAR meta path with `sweeps=1`."""
    return {"ra": "grt", "cfar1": "cfar"}.get(kind, kind)
