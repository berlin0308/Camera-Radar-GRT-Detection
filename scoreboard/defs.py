"""Definitions shared by the scoreboard pipeline: folds, rows, columns, keys, grid, quantiser. No torch here, so CPU workers stay small."""
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import yaml  # noqa: E402

from fusion.dev_split import FINAL_TRACES  # noqa: E402,F401
from iq1m_paths import SWEEP_DATA  # noqa: E402

SWEEP_ROOT = SWEEP_DATA
DATA = Path(os.environ.get("IQ1M_DATA") or SWEEP_DATA)  # the stride-4 root by default, so a reader needs no environment
DEFINITION = "sb1"  # bump when a metric definition changes; log the change in docs/experiments.md
ROOT = Path(os.environ.get("SCOREBOARD_ROOT") or DATA / "scoreboard")
PROFILE = os.environ.get("SCOREBOARD_PROFILE", "v3")  # "v31": protocol v3.1, docs/designs/baselines-clean-split.md
N_AZ, N_RNG = 1024, 256
RES = 0.08737720774357578  # outdoor and bike range bin (radar.json), same value as fusion.token_adapter.RES
ON_EMPTY = 64.0            # nrdk PolarChamfer2D's on_empty, in bins
_FOV = yaml.safe_load(open(REPO / "configs/fov.yaml"))
AZ_DEG = np.linspace(-90.0, 90.0, N_AZ)
FOVM = (AZ_DEG >= _FOV["az_min"]) & (AZ_DEG <= _FOV["az_max"])
FOV_COLS = np.flatnonzero(FOVM)
N_FOV = len(FOV_COLS)
TAUS_M = (0.25, 0.5, 1.0, 2.0)
BUCKETS = {"b0_10": (0.0, 10.0), "b10_22": (10.0, float("inf"))}
SEEDS = tuple(int(s) for s in os.environ.get("SCOREBOARD_SEEDS", "0,1").split(","))
FOLDS = {"fifth": ["outdoor/fifth"], "central": ["outdoor/shadyside.central"], "ptbreeze": ["bike/ptbreeze.back", "bike/ptbreeze.out"]}
FOLD_LONG = {"fifth": "fifth", "central": "shadyside.central", "ptbreeze": "ptbreeze"}
_CFG = yaml.safe_load(open(REPO / "configs/fusion/g1r_v1.yaml"))
SCEN = _CFG["scenarios"] | _CFG["eval_scenarios"]  # the 31 scored rows; same dict as the report and both protocols
ORACLE_ROWS = frozenset(["clean", "night_s1", "night_s2", "night_s3", "night_s4"])  # LiDAR not degraded (rule 1)
TEST_STRIDE = 2      # logits and logit-derived test records: every 2nd GT row of the data root
CURVE_STRIDE = 8     # threshold curves, swap control and attribution on test: every 8th GT row
GATE_STRIDE = 40     # GRLF gate maps: every 40th GT row
OFFSET, SCALE = 10.0, 10    # level = clamp(ceil((logit + OFFSET) * SCALE) - 1, 0, 255): level >= L is exactly logit > L / SCALE - OFFSET
GRID = np.arange(-8.0, 3.01, 0.5)   # = the grid of fusion/raa_protocol.py and fusion/g1_protocol.py
# (method, mode) -> label; R, C, L have no seed and are not in the logit store unless stated
COLUMNS = {("R", "R"): "R", ("C", "C"): "C", ("L", "L"): "L", ("ralf", "CR"): "RALF (R+C)", ("raa_rc", "CR"): "RAA (R+C)",
           ("ralf", "CLR"): "RALF (R+C+L)", ("raa_rcl", "CLR"): "RAA (R+C+L)"}
MODE_DROP = {"CLR": (), "CR": ("lidar",), "R": ("camera", "lidar"), "CL": ("radar",)}
if PROFILE == "v31":
    COLUMNS = {("R", "R"): "R (GRT)", ("rcfar", "rcfar"): "R (CFAR)", ("C", "C"): "C", ("L", "L"): "L",
               ("floor_mean", "CR"): "Floor mean (R, C)", ("floor_max", "CR"): "Floor max (R, C)", ("raa_rc", "CR"): "CAPRA (R+C)", ("ralf", "CR"): "GRLF (R+C)",
               ("floor_mean", "CLR"): "Floor mean (R, C, L)", ("floor_max", "CLR"): "Floor max (R, C, L)", ("raa_rcl", "CLR"): "CAPRA (R+C+L)", ("ralf", "CLR"): "GRLF (R+C+L)",
               ("cl", "CL"): "C+L, no radar",
               ("entropy", "CR"): "Our port of entropy-steered fusion (R+C)", ("entropy", "CLR"): "Our port of entropy-steered fusion (R+C+L)",
               ("raf", "CR"): "Our port of RAF-style reliability (R+C)", ("raf", "CLR"): "Our port of RAF-style reliability (R+C+L)",
               ("unet", "CR"): "U-Net (R+C)", ("unet", "CLR"): "U-Net (R+C+L)"}


def dev_only(traces):
    """Stop if a final-fold trace reaches any computation (Boundaries in docs/designs/scoreboard-data.md)."""
    traces = list(traces)
    bad = FINAL_TRACES & set(traces)
    if bad:
        raise ValueError(f"final-fold traces must not be read: {sorted(bad)}")
    return traces


def normal_fold(fold: str) -> str:
    return "central" if fold == "shadyside.central" else fold


def radar_key(key: str) -> str:
    """The GRT logit shard an input key sits on (RAA / RALF key r-<variant>__... -> r-<variant>)."""
    return key.split("__")[0]


def reference_only(method: str, mode: str, row: str) -> bool:
    """Rule 1: L and C+L+R are near-oracle where LiDAR is not degraded."""
    return (method == "L" or mode in ("CLR", "CL")) and row in ORACLE_ROWS


def nc_derived(row: str) -> bool:
    """Hahner rows: the LiDAR variant comes from CC BY-NC code (rule 11); not for the Oshkosh deliverable."""
    return bool(row) and row.startswith("hsmoke")


def input_key(row: str, mode: str) -> str:
    """What a mode's input depends on, as a path-safe string (same dedupe as fusion.raa_protocol.mode_key)."""
    spec, drop = SCEN[row], MODE_DROP[mode]
    mix = spec.get("mix") or {}
    parts = [] if "radar" in drop else ["r-" + spec["radar"]]
    for m, tag in (("camera", "c"), ("lidar", "l")):
        if m in drop:
            continue
        parts.append(f"{tag}-{spec[m]}")
        if m in mix:
            parts.append(f"{tag}mix-{mix[m]}-{mix['sector_deg']}")
    return "__".join(parts)


SENSOR_OF = {"R": "radar", "C": "camera", "L": "lidar"}


def single_key(sensor: str, row: str) -> str:
    """What a single sensor's map depends on: its variant and the part of a sector mix that touches it."""
    spec = SCEN[row]
    k = SENSOR_OF.get(sensor, "radar")   # rcfar reads the radar variant
    mix = (spec.get("mix") or {}).get(k)
    return f"{spec[k]}" + (f"__mix-{mix}-{spec['mix']['sector_deg']}" if mix else "")


V31_MODES = {"raa_rc": ("CR", "R"), "raa_rcl": ("CLR", "CR", "R"), "ralf": ("CLR", "CR", "R"), "cl": ("CL",), "entropy": ("CLR", "CR", "R"), "raf": ("CLR", "CR", "R"), "unet": ("CLR", "CR", "R")}


def stored_columns() -> dict:
    """(method, mode) -> rows stored in the logit store on test frames (design: Methods and rows)."""
    every = list(SCEN)
    if PROFILE == "v31":
        return {(m, mode): every for m, modes in V31_MODES.items() for mode in modes}
    return {("raa_rc", "CR"): every, ("raa_rc", "R"): every, ("raa_rcl", "CLR"): every, ("raa_rcl", "CR"): ["clean"],
            ("ralf", "CLR"): every, ("ralf", "CR"): every, ("ralf", "R"): every}


def run_dir(method: str, fold: str, seed: int) -> Path:
    if PROFILE == "v31":
        return ROOT / "runs" / f"{method}_{fold}_s{seed}"
    name = f"g1r_{fold}_s{seed}" if method == "ralf" else f"{method}_{fold}_s{seed}"
    return DATA / "results/fusion" / name


def r1_threshold(method: str, fold: str, seed: int) -> float:
    import json
    return float(json.load(open(run_dir(method, fold, seed) / "threshold.json"))["chosen"])


def old_metrics_name(method: str, mode: str, row: str, fold: str, seed: int) -> str:
    """Folder under results/chamfer of the existing per-frame scores, as scripts/protocol_v3_report.name."""
    if method == "ralf":
        return f"fusion_g1r_{fold}_s{seed}_{row}_{mode}"
    if method in ("raa_rc", "raa_rcl"):
        return f"{method}_{fold}_s{seed}_{row}_{mode}"
    return f"v3_single_{method}_{row}"


def assign_rows(fold: str, split: str) -> list:
    """The fold's assigned frames (trace, row, scenario) of a split, without the fold's test traces and the final traces."""
    from scripts.t2_scale_assign import HELD, grt_train
    test = FOLDS[fold]
    out = []
    for t in grt_train() + HELD:
        if t in test or t in FINAL_TRACES:
            continue
        a = np.load(DATA / "cache/t2_scale/assign" / f"{t}.npz")
        keep = a["split"] == split
        out += [(t, int(r), str(s)) for r, s in zip(a["rows"][keep], a["scen"][keep])]
    dev_only(x[0] for x in out)
    return out


def quantise(logit: np.ndarray) -> np.ndarray:
    """Exact for "logit > t" on the 0.1 grid, ties included (autocast gives bf16 logits, so exact ties are common). Level 0 = logit <= -9.9."""
    return np.clip(np.ceil((np.asarray(logit, np.float64) + OFFSET) * SCALE) - 1, 0, 255).astype(np.uint8)


def threshold_level(thr: float) -> int:
    """logit > thr is level >= this, for thr on the 0.1 grid."""
    return int(round((thr + OFFSET) * SCALE))


def dequantise(level: np.ndarray) -> np.ndarray:
    """Mid-point of each level in logits (error at most 0.05), except levels 0 and 255, which are clipped."""
    return (np.asarray(level, np.float32) + 0.5) / SCALE - OFFSET


def unpack(packed) -> np.ndarray:
    return np.unpackbits(np.asarray(packed), axis=-1, count=N_RNG).astype(bool)


_GT: dict = {}


def gt_array(trace: str):
    """The clean-LiDAR GT of a development trace, packed. The one place GT is opened, so the final traces cannot be read."""
    if trace not in _GT:
        dev_only([trace])
        _GT[trace] = np.load(DATA / "cache/lidar_bev/clean" / trace / "occ.npy", mmap_mode="r")
    return _GT[trace]


def gt_frame(trace: str, row: int) -> np.ndarray:
    """bool [1024, 256] within the FOV."""
    return unpack(gt_array(trace)[row]) & FOVM[:, None]


def spec_of(scen: str) -> dict:
    """A training scenario's inputs, as fusion.g1_protocol.spec_of, without its torch import (CPU workers stay small)."""
    base = "clean" if scen == "clean" or scen.startswith("night") else scen
    return {"radar": base, "lidar": "u_" + base, "camera": "tc_" + scen}


def to_full(fov_map: np.ndarray) -> np.ndarray:
    """[N_FOV, N_RNG] -> [N_AZ, N_RNG] with False outside the FOV."""
    out = np.zeros((N_AZ, N_RNG), fov_map.dtype)
    out[FOV_COLS] = fov_map
    return out
