"""Where the data, environments and third-party code live. One place, so a pipeline can be pointed at a different root.

CAPSTONE_ROOT  project root (default from configs/paths.env, the one absolute root in runtime code): data/, data_s4/,
               envs/, third_party/. In a shell, `source configs/paths.env` sets it; drivers get it from
               scripts/lib/paths.sh.
IQ1M_DATA      data root (default $CAPSTONE_ROOT/data): iq1m/ (traces), iq1m-checkpoints/,
               cache/ (BEV caches, all frame-aligned with cache/lidar_bev/clean/<trace>/ts.npy),
               results/, figures/, logs/.
IQ1M_CACHE     optional local mirror of cache/ (scripts/stage_local_cache.py); readers only.
IQ1M_STRIDE    exporters that walk GRT's test dataloader (bev/export_lidar_bev.py, bev/grt_to_bev.py)
               keep every IQ1M_STRIDE-th frame (default 1 = every frame).

The degradation sweep (2026-09-30) runs on every 4th GT frame (5 Hz):
  IQ1M_DATA=$CAPSTONE_ROOT/data_s4 IQ1M_STRIDE=4
`data_s4/` has its own cache/ and results/ and symlinks to the raw data; its clean caches are
slices of the full ones (scripts/make_subset_root.py), so every tool works on it unchanged.

Importing this module raises FileNotFoundError if the project root or the data root is missing, so a wrong path stops a
run at its start instead of shrinking its results. Code location is separate: REPO is this checkout, wherever it is.
"""
import os
from pathlib import Path

REPO = Path(__file__).resolve().parent


def _root() -> Path:
    if os.environ.get("CAPSTONE_ROOT"):
        return Path(os.environ["CAPSTONE_ROOT"])
    env_file = REPO / "configs/paths.env"
    if not env_file.is_file():
        raise FileNotFoundError(f"{env_file} is missing and CAPSTONE_ROOT is not set")
    for line in env_file.read_text().splitlines():
        key, _, value = line.partition("=")
        value = value.strip().strip("\"'")  # as a shell would read it
        if key.strip() == "CAPSTONE_ROOT" and value:
            return Path(value)
    raise FileNotFoundError(f"{env_file} has no CAPSTONE_ROOT=<path> line")


ROOT = _root()
ENVS = ROOT / "envs"
THIRD_PARTY = ROOT / "third_party"
FULL_DATA = ROOT / "data"  # for code that means the full root whatever IQ1M_DATA says
SWEEP_DATA = ROOT / "data_s4"
DATA = Path(os.environ["IQ1M_DATA"]) if os.environ.get("IQ1M_DATA") else FULL_DATA
# IQ1M_CACHE: a local mirror of DATA/cache for the per-sensor BEV caches (scripts/stage_local_cache.py; lever F, 10/13):
# readers of radar_bev / lidar_bev / camera_bev go through CACHE, predictions are still written under DATA/cache.
CACHE = Path(os.environ["IQ1M_CACHE"]) if os.environ.get("IQ1M_CACHE") else DATA / "cache"
STRIDE = int(os.environ.get("IQ1M_STRIDE", "1"))

if not ROOT.is_dir():
    raise FileNotFoundError(f"project root {ROOT} is not a directory (from CAPSTONE_ROOT or configs/paths.env)")
if not DATA.is_dir():
    source = "IQ1M_DATA" if os.environ.get("IQ1M_DATA") else "the project root"
    raise FileNotFoundError(f"data root {DATA} is not a directory (from {source}); mkdir it for a new run")


def env_python(name: str) -> Path:
    """The interpreter of one of the shared environments, e.g. env_python("grt")."""
    return ENVS / name / "bin/python"
