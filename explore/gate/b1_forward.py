"""B1 forward (design section 9): the Track A C+R-GRT networks on the gated frames, with B1's GRT maps (or, with --control, with the stored unnormalised maps).

The code-hash guard of sbev/forward.py is kept in substance (as realworld/v4_forward.py does): `sbev`, `scoreboard` and the model code are imported from `--code-root`
(a checkout of the commit that trained the runs: MSCV-Capstone-trackA-code, read-only, 98b19dc), which must have `code_hashes()` equal to each run's `run_config.json["code"]`.
Nothing in a hashed file is changed. This module imports nothing else from the repository (it must not shadow the code root's modules); paths come from the environment:

  B1 forward:   IQ1M_DATA=<OUT>/b1/data V4_ROOT=SCOREBOARD_ROOT=<OUT>/b1/v4 SCOREBOARD_PROFILE=v31 IQ1M_STRIDE=4 B1_ROOT=<OUT>/b1
  control:      IQ1M_DATA=<data_s4> V4_ROOT=SCOREBOARD_ROOT=<OUT>/b1/ctl SCOREBOARD_PROFILE=v31 IQ1M_STRIDE=4 B1_ROOT=<OUT>/b1   (maps = the formal v3.2 caches; the same rows)

Rows: for each of the 22 rows with a radar input (the 21 rows and camera_absent; radar_absent is identical to C+R-GRT and is not run) and each test trace, only the frames the
gate selected for that row's radar variant (`gated_rows.npy` beside the B1 map array). One shard per distinct input key; the shard's rows are the gated rows.

  python explore/gate/b1_forward.py --code-root /home/nas/Personal/Andy/MSCV-Capstone-trackA-code --run-root $V4/runs --folds fifth central ptbreeze --device cuda:0 [--rows rain_s3 --folds fifth]
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path


def import_from(code_root: Path):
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
    if not (run_dir / "trained.ok").exists():
        raise SystemExit(f"{run_dir} is not trained")
    cfg = json.load(open(run_dir / "run_config.json"))
    now = common.code_hashes()
    if cfg["code"] != now:
        diff = sorted(set(cfg["code"]) ^ set(now)) + sorted(k for k in cfg["code"] if k in now and cfg["code"][k] != now[k])
        raise SystemExit(f"code differs from what trained {run_dir.name}: {diff}")
    return cfg


def gated_file(b1: Path, variant: str, trace: str) -> Path:
    base = b1 / "data/cache/radar_bev/clean" if variant == "clean" else b1 / "v4/cache/radar_bev" / variant
    return base / trace / "gated_rows.npy"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--code-root", type=Path, required=True)
    ap.add_argument("--run-root", type=Path, required=True)
    ap.add_argument("--folds", nargs="+", default=["fifth", "central", "ptbreeze"])
    ap.add_argument("--rows", nargs="+", help="only these rows (default: all 22 with a radar input)")
    ap.add_argument("--limit", type=int, help="first N gated frames per shard (smoke)")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--control", action="store_true", help="stored (unnormalised) maps on the same gated rows")
    ap.add_argument("--captures", nargs="+", help="real-world mode: capture names (traces realworld/<name>), the fold-fifth checkpoint, row `clean`, logits under split `realworld`")
    a = ap.parse_args()
    b1 = Path(os.environ["B1_ROOT"])
    common, data, fwd, store, Out = import_from(a.code_root)
    fwd.guard_root()
    import numpy as np
    import torch
    from iq1m_paths import DATA
    from scoreboard.defs import FOLDS, FOV_COLS, ROOT
    from sbev import model as M
    code_commit = subprocess.run(["git", "-C", str(a.code_root), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    rows_all = [r for r in list(common.ROWS21) + ["camera_absent"]]
    names = a.rows or rows_all
    bad = [r for r in names if r not in rows_all]
    if bad:
        raise SystemExit(f"rows without a radar input or unknown: {bad}")
    fov = torch.from_numpy(FOV_COLS).to(a.device)
    t0, n = time.time(), 0
    rw = bool(a.captures)
    if rw:
        a.folds, names, FOLDS = ["fifth"], ["clean"], {"fifth": [f"realworld/{c}" for c in a.captures]}
        if a.control:
            raise SystemExit("no control in real-world mode")
    for fold in a.folds:
        run_dir = a.run_root / f"sbev_grt_{fold}_s0"
        cfg = check_run(common, run_dir)
        model = M.SimpleBEVOcc(getattr(common, "model_kind", lambda k: k)("grt")).to(a.device)
        model.load_state_dict(torch.load(run_dir / "final.pt", map_location=a.device, weights_only=True))
        model.eval()
        base = {"method": "sbev_grt", "mode": common.MODE, "seed": 0, "fold": fold, "protocol": "explore-b1" + ("-control" if a.control else "") + ("-realworld" if rw else ""), "code_root": str(a.code_root.resolve()),
                "code_commit": code_commit, "weights_path": str(run_dir / "final.pt"), "weights_sha256": store.sha256_file(run_dir / "final.pt"), "trained_commit": cfg.get("commit"),
                "gpu": torch.cuda.get_device_name(a.device), "nc_derived_weights": True}
        for t in FOLDS[fold]:
            all_rows = data.test_rows(t)
            ts_all = np.load(DATA / "cache/lidar_bev/clean" / t / "ts.npy")
            seen = set()
            for name in names:
                spec = data.row_spec(name)
                variant = "clean" if spec["radar"] == "clean" else spec["radar"]
                gf = gated_file(b1, variant, t)
                rows = np.load(gf) if gf.exists() else np.array([], np.int64)
                if a.limit:
                    rows = rows[:a.limit]
                key = data.shard_key(spec, "grt")
                f = Out(ROOT / "logits", "realworld" if rw else "test", fold, []).folder("sbev_grt", common.MODE, 0, key, t)
                if len(rows) == 0 or key in seen or store.logit_done(f):
                    continue
                assert np.isin(rows, all_rows).all()
                seen.add(key)
                w = store.LogitWriter(f, rows, ts_all[rows], {**base, "key": key, "trace": t, "split": "realworld" if rw else "test", "row_example": name, "nc_derived": False, "gated_frames": int(len(rows))})
                try:
                    fwd.run_shard(model, data.RowSet([(t, int(r), spec) for r in rows], "grt", images=True), w, a.device, fov)
                except BaseException:
                    w.abort()
                    raise
                w.close()
                n += len(rows)
                print(f"b1 {fold} {t} {key}: {len(rows)} gated frames ({time.time() - t0:.0f}s)", flush=True)
    print(f"B1 FORWARD DONE: {n} frames in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    if os.environ.get("SCOREBOARD_PROFILE") != "v31":
        raise SystemExit("SCOREBOARD_PROFILE=v31 is required")
    main()
