"""Protocol v4 logits on Po-Lin's red-rover captures (docs/designs/v4-realworld.md), with the fold `fifth` checkpoints, never trained or re-thresholded here.

The code-hash guard of sbev/forward.py is kept as it is: a run is forwarded only by the code that trained it. Since PR #18 master hashes more files
(bev/ra_to_bev.py, configs/ra_freeze.yaml) and a changed sbev/data.py and sbev/train.py, so a Track A run (C, C+R-CFAR, C+R-GRT, MetaBEV) matches the
Track A checkout and an Amendment A run (C+R-RA, CFAR 1 sweep) matches master. This script therefore imports `sbev`, `scoreboard` and the model code
from `--code-root` (a checkout of the commit that trained the run), checks that they really came from there, and refuses unless that checkout's
`code_hashes()` equals the run's `run_config.json["code"]`, exactly as sbev/forward.py does. Nothing in the hashed files is changed or bypassed.

Inputs come from the capture store, never from the formal v4 store: IQ1M_DATA = the capture data root (realworld/v4_prepare.py), SCOREBOARD_ROOT =
V4_ROOT = $IQ1M_DATA/scoreboard_v4, SCOREBOARD_PROFILE=v31. Rows: every 4th GT row of the capture (sbev.data.test_rows, as the development test traces).
Shards: the capture's own sensors (key c-clean__r-clean / c-clean / r-clean: "clean" = not synthetically degraded, whatever the light), plus the two
sensor-failure rows (camera absent, radar absent) for the C+R columns. Output: $SCOREBOARD_ROOT/logits/realworld/fifth/s0/<column>_CR/<key>/<trace>.

  IQ1M_DATA=$CAPSTONE_ROOT/data_s4/realworld_v4 SCOREBOARD_PROFILE=v31 SCOREBOARD_ROOT=$CAPSTONE_ROOT/data_s4/realworld_v4/scoreboard_v4 \
    python realworld/v4_forward.py --code-root $CAPSTONE_ROOT/MSCV-Capstone-simple-bev --column sbev_grt --run-root $CAPSTONE_ROOT/data_s4/scoreboard_v4/runs --device cuda:0
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parents[1]
RW_CFG = HERE / "configs/realworld_v4.yaml"
FOLD, SEED = "fifth", 0                                  # pre-registered: fold fifth checkpoints, seed 0 (docs/designs/v4-realworld.md)
COLUMNS_RW = ("sbev_c", "sbev_cfar", "sbev_grt", "sbev_grt_md", "rgrt", "sbev_ra", "sbev_cfar1")


def capture_traces(names=None) -> list:
    caps = yaml.safe_load(open(RW_CFG))["captures"]
    names = list(caps) if not names else names
    bad = [n for n in names if n not in caps]
    if bad:
        raise SystemExit(f"not a pre-registered capture: {bad}")
    return [f"realworld/{n}" for n in names]


def import_from(code_root: Path):
    """Import the scoring and model packages from `code_root` and prove where they came from."""
    code_root = code_root.resolve()
    for m in [m for m in sys.modules if m.split(".")[0] in ("sbev", "scoreboard", "iq1m_paths", "bev", "camnet", "fusion", "augment")]:
        del sys.modules[m]
    sys.path.insert(0, str(code_root))
    import sbev.common as common
    import sbev.data as data
    import sbev.forward as fwd
    from scoreboard import store
    from scoreboard.forward import Out
    for mod in (common, data, fwd, store):
        if not Path(mod.__file__).resolve().is_relative_to(code_root):
            raise SystemExit(f"{mod.__name__} imported from {mod.__file__}, not from --code-root {code_root}")
    return common, data, fwd, store, Out


def check_run(common, run_dir: Path) -> dict:
    """The guard of sbev/forward.py, unchanged in substance: a trained run whose recorded code hashes equal the code root's."""
    if not (run_dir / "trained.ok").exists():
        raise SystemExit(f"{run_dir} is not trained")
    cfg = json.load(open(run_dir / "run_config.json"))
    now = common.code_hashes()
    if cfg["code"] != now:
        diff = sorted(set(cfg["code"]) ^ set(now)) + sorted(k for k in cfg["code"] if k in now and cfg["code"][k] != now[k])
        raise SystemExit(f"code differs from what trained {run_dir.name}: {diff}; use --code-root at the commit that trained it ({cfg.get('commit')})")
    return cfg


def check_store(common, data_root: Path) -> None:
    """Capture logits never go into the formal v4 store, and inputs come from the capture root that holds that store."""
    from iq1m_paths import FULL_DATA, SWEEP_DATA
    store = common.sb_root_v4().resolve()
    if store == (SWEEP_DATA / "scoreboard_v4").resolve():
        raise SystemExit("SCOREBOARD_ROOT / V4_ROOT is the formal v4 store: capture logits go to the capture store (realworld/v4_prepare.py)")
    if Path(data_root).resolve() in (SWEEP_DATA.resolve(), FULL_DATA.resolve()) or store != (Path(data_root) / "scoreboard_v4").resolve():
        raise SystemExit(f"IQ1M_DATA={data_root} must be the capture root and V4_ROOT its scoreboard_v4 (realworld/v4_prepare.py)")


CPCAL = {"camera": "clean", "radar": "cpcal", "keep_cam": 1.0, "keep_rad": 1.0}     # secondary: GRT map moved by the CP calibration (realworld/cp_calib.py)


YAWFIX = {"camera": "clean", "radar": "yawfix", "keep_cam": 1.0, "keep_rad": 1.0}   # sensitivity: 10/29 GRT map rotated to the I/Q-1M mount


def row_names(column: str, kind: str, trace: str = "") -> list:
    cfg = yaml.safe_load(open(RW_CFG))
    extra = ["cpcal"] if column in cfg["calibration"]["secondary_columns"] else []
    if column in cfg["mount_check"]["yawfix_columns"] and trace.split("/")[-1] in cfg["mount_check"]["yawfix_captures"]:
        extra.append("yawfix")
    if column == "rgrt" or kind == "none":
        return ["clean"] + extra
    return ["clean", "camera_absent", "radar_absent"] + extra


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--code-root", type=Path, required=True, help="checkout whose sbev.common.code_hashes() equals the run's (Track A worktree or master)")
    ap.add_argument("--column", required=True, choices=COLUMNS_RW)
    ap.add_argument("--run-root", type=Path, help="runs folder of the formal v4 store (not needed for rgrt)")
    ap.add_argument("--captures", nargs="*", help="capture names (default: all of configs/realworld_v4.yaml)")
    ap.add_argument("--limit", type=int, help="first N rows per shard (smoke)")
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    traces = capture_traces(a.captures)
    common, data, fwd, store, Out = import_from(a.code_root)
    fwd.guard_root()
    from iq1m_paths import DATA
    check_store(common, DATA)
    import numpy as np
    import torch
    from scoreboard.defs import FOV_COLS, ROOT
    kind = common.COLUMNS[a.column][1]
    model_kind = getattr(common, "model_kind", lambda k: k)
    model, weights = None, {"weights_path": None}
    if a.column != "rgrt":
        run_dir = a.run_root / f"{a.column}_{FOLD}_s{SEED}"
        cfg = check_run(common, run_dir)
        from sbev import model as M
        model = M.SimpleBEVOcc(model_kind(kind)).to(a.device)
        model.load_state_dict(torch.load(run_dir / "final.pt", map_location=a.device, weights_only=True))
        model.eval()
        weights = {"weights_path": str(run_dir / "final.pt"), "weights_sha256": store.sha256_file(run_dir / "final.pt"), "trained_commit": cfg.get("commit"),
                   "gpu": torch.cuda.get_device_name(a.device), "nc_derived_weights": True}
    code_commit = subprocess.run(["git", "-C", str(a.code_root), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    fov = torch.from_numpy(FOV_COLS).to(a.device)
    skind = "radar" if a.column == "rgrt" else kind
    cfg_kind = "grt" if a.column == "rgrt" else kind
    base = {"method": a.column, "mode": common.MODE, "seed": SEED, "fold": FOLD, "protocol": "v4-realworld", "code_root": str(a.code_root.resolve()),
            "code_commit": code_commit, "realworld_cfg_sha256": store.sha256_file(RW_CFG), **weights}
    t0, n = time.time(), 0
    for t in traces:
        rows = data.test_rows(t)[:a.limit]
        ts = np.load(DATA / "cache/lidar_bev/clean" / t / "ts.npy")[rows]
        seen = set()
        for name in row_names(a.column, kind, t):
            spec = {"cpcal": CPCAL, "yawfix": YAWFIX}.get(name) or data.row_spec(name)
            key = data.shard_key(spec, skind)
            f = Out(ROOT / "logits", "realworld", FOLD, []).folder(a.column, common.MODE, SEED, key, t)
            if key in seen or store.logit_done(f):
                continue
            seen.add(key)
            w = store.LogitWriter(f, rows, ts, {**base, "key": key, "trace": t, "split": "realworld", "row_example": name, "nc_derived": False})
            try:
                fwd.run_shard(model, data.RowSet([(t, int(r), spec) for r in rows], cfg_kind, images=a.column != "rgrt"), w, a.device, fov)
            except BaseException:
                w.abort()
                raise
            w.close()
            n += len(rows)
            print(f"realworld {t} {a.column} {key}: {len(rows)} frames ({time.time() - t0:.0f}s)", flush=True)
    print(f"REALWORLD FORWARD {a.column} DONE: {n} frames in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    if os.environ.get("SCOREBOARD_PROFILE") != "v31":
        raise SystemExit("SCOREBOARD_PROFILE=v31 is required")
    sys.path.insert(1, str(HERE))                       # realworld.ledger; sbev / scoreboard still come from --code-root (inserted at 0)
    from realworld.ledger import gpu_step
    col = sys.argv[sys.argv.index("--column") + 1] if "--column" in sys.argv else "?"
    if col == "rgrt" or "--limit" in sys.argv:          # rgrt has no network; a smoke run is not booked
        main()
    else:
        with gpu_step(f"forward {col}", 0.15):
            main()
