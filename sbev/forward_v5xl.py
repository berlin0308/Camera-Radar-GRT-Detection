"""Forwards of v5 extra 2, C+L and C+L+R (docs/designs/v5-extra-lidar.md section 4): pre-NMS detections only, as sbev/forward_v5x.py.

  --split val   det-v1's labelled validation rows of the fold (sbev.gate_v5.forward_rows), row name val_clean, LiDAR u_clean
  --split test  the fold's det-v1 test label rows under the 39 v5 row names plus full_dropout, sector30 and sector60 (sbev.data_v5xl.row_spec_v5xl),
                one pass per distinct input (sbev.data_v5xl.shard_key_v5xl: C+L does not read the radar, so a row and its _rc variant share a pass)
Output: det/<column>/<row>/<trace>/det.npz. Refuses a run whose recorded weight hashes (sbev.train_v5xl.weight_hashes_v5xl) differ.

  python -m sbev.forward_v5xl --column c_l --fold fifth --split test
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch


def main(argv: list | None = None) -> None:
    from sbev.train_v5xl import COLUMNS_V5XL, RADAR_OF_KIND, weight_hashes_v5xl
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--column", required=True, choices=sorted(COLUMNS_V5XL))
    ap.add_argument("--fold", required=True, choices=["fifth"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--split", required=True, choices=["val", "test"])
    ap.add_argument("--run-root", help="default $V5_ROOT/v5x/runs ($V5_ROOT/v5x/smoke_runs with --limit)")
    ap.add_argument("--limit", type=int, help="first N rows per trace (smoke); writes under $V5_ROOT/v5x/smoke_det")
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args(argv)
    from iq1m_paths import DATA
    from sbev.common_v5 import code_hashes_v5, fingerprint
    from sbev.data_v5xl import LIDAR_ONLY_ROWS, TRAIN_SPEC, RowSetV5xl, row_spec_v5xl, shard_key_v5xl
    from sbev.det_decode import save_det
    from sbev.forward_v5 import det_path, run_pass, test_rows_of_v5
    from sbev.forward_v5x import label_rows
    from sbev.gate_v5 import forward_rows
    from sbev.model_v5xl import SimpleBEVDetL
    from sbev.train_v5x import v5x_root
    from scoreboard import store
    dev, kind = a.device, COLUMNS_V5XL[a.column][1]
    run_dir = Path(a.run_root or v5x_root() / ("runs" if a.limit is None else "smoke_runs")) / f"{a.column}_{a.fold}_s{a.seed}"
    if not (run_dir / "trained.ok").exists():
        raise SystemExit(f"{run_dir} is not trained")
    cfg = json.load(open(run_dir / "run_config.json"))
    now = weight_hashes_v5xl()
    if cfg["code"] != now:
        raise SystemExit("v5xl weight code differs from what trained this run: " + str(sorted(k for k in set(cfg["code"]) | set(now) if cfg["code"].get(k) != now.get(k))))
    if cfg.get("smoke") and a.limit is None:
        raise SystemExit(f"{run_dir} is a smoke run: forwards need --limit")
    out = (lambda c, s, r, t: v5x_root() / "smoke_det" / c / r / t / "det.npz") if a.limit is not None else det_path
    model = SimpleBEVDetL(RADAR_OF_KIND[kind]).to(dev)
    model.load_state_dict(torch.load(run_dir / "final.pt", map_location=dev, weights_only=True))
    model.eval()
    meta = {"weights_sha256": store.sha256_file(run_dir / "final.pt"), "gpu": torch.cuda.get_device_name(dev), "fingerprint_v5": fingerprint(code_hashes_v5())}
    names = [n for n, _ in test_rows_of_v5("cr_grt")] + list(LIDAR_ONLY_ROWS)
    t0, n = time.time(), 0
    if a.split == "val":
        jobs = [(t, np.array(sorted(r))[:a.limit], [("val_clean", TRAIN_SPEC)]) for t, r in sorted(forward_rows(a.fold).items())]
    else:
        jobs = []
        for t, rows in label_rows(a.fold).items():
            by_key = {}
            for name in names:
                spec = row_spec_v5xl(name)
                by_key.setdefault(shard_key_v5xl(spec, kind), []).append((name, spec))
            jobs += [(t, rows[:a.limit], group) for group in by_key.values()]
    for t, rows, group in jobs:
        paths = [out(a.column, a.seed, name, t) for name, _ in group]
        if all(p.exists() for p in paths):
            continue
        ts = np.load(DATA / "cache/lidar_bev/clean" / t / "ts.npy")[rows]
        dets = run_pass(model, RowSetV5xl([(t, int(r), group[0][1]) for r in rows], kind, targets=False), dev, None)
        for p in paths:
            save_det(p, rows, ts, dets)
        n += len(rows)
        print(f"{a.split} {t} {', '.join(nm for nm, _ in group)}: {len(rows)} frames ({time.time() - t0:.0f}s)", flush=True)
    (run_dir / f"forward_{a.split}{'_smoke' if a.limit is not None else ''}.json").write_text(json.dumps({**meta, "frames": n, "seconds": round(time.time() - t0)}))
    print(f"FORWARD V5XL {a.column} {a.split} {a.fold} s{a.seed} DONE: {n} frames in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("JAXTYPING_DISABLE", "1")
    main()
