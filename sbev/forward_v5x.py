"""Forwards of v5 extra 1, C+R-tok (docs/designs/v5-extra-rtok.md section 4): pre-NMS detections only, on the rows the scorer reads.

  --split val   det-v1's labelled validation rows of the fold (sbev.gate_v5.forward_rows), row name val_clean
  --split test  the fold's det-v1 test label rows (detect.gt_candidates.label_rows_with_teacher; fifth 2,725), under every row name a v5 radar column has
                (sbev.forward_v5.test_rows_of_v5: the 21 rows, camera_absent, radar_absent, the 16 radar-clean variants), one pass per distinct input
Output: sbev.forward_v5.det_path (det/cr_tok/<row>/<trace>/det.npz), the layout eval/v5_score.py reads. No occupancy logits (no Chamfer is reported).
A finished det file is skipped. Refuses a run whose recorded weight hashes (sbev.train_v5x.weight_hashes_v5x) differ, and a smoke run unless --limit is given
(a smoke forward writes under $V5_ROOT/v5x/smoke_det instead).

  python -m sbev.forward_v5x --column cr_tok --fold fifth --split val
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch


def label_rows(fold: str) -> dict:
    from detect.gt_candidates import label_rows_with_teacher
    from sbev.gate_v5 import FOLD_TRACES
    return {t: np.array(sorted(int(r) for r in label_rows_with_teacher(t)[0])) for t in FOLD_TRACES[fold]}


def main(argv: list | None = None) -> None:
    from sbev.train_v5x import COLUMNS_V5X, v5x_root, weight_hashes_v5x
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--column", required=True, choices=sorted(COLUMNS_V5X))
    ap.add_argument("--fold", required=True, choices=["fifth"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--split", required=True, choices=["val", "test"])
    ap.add_argument("--run-root", help="default $V5_ROOT/v5x/runs ($V5_ROOT/v5x/smoke_runs with --limit)")
    ap.add_argument("--limit", type=int, help="first N rows per trace (smoke); writes under $V5_ROOT/v5x/smoke_det")
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args(argv)
    from iq1m_paths import DATA
    from sbev.common_v5 import code_hashes_v5, fingerprint
    from sbev.data import CLEAN, shard_key
    from sbev.data_v5x import RowSetV5x
    from sbev.det_decode import save_det
    from sbev.forward_v5 import det_path, run_pass, test_rows_of_v5
    from sbev.gate_v5 import forward_rows
    from sbev.model_v5x import SimpleBEVDetTok
    from scoreboard import store
    dev, kind = a.device, COLUMNS_V5X[a.column][1]
    run_dir = Path(a.run_root or v5x_root() / ("runs" if a.limit is None else "smoke_runs")) / f"{a.column}_{a.fold}_s{a.seed}"
    if not (run_dir / "trained.ok").exists():
        raise SystemExit(f"{run_dir} is not trained")
    cfg = json.load(open(run_dir / "run_config.json"))
    now = weight_hashes_v5x()
    if cfg["code"] != now:
        raise SystemExit("v5x weight code differs from what trained this run: " + str(sorted(k for k in set(cfg["code"]) | set(now) if cfg["code"].get(k) != now.get(k))))
    if cfg.get("smoke") and a.limit is None:
        raise SystemExit(f"{run_dir} is a smoke run: forwards need --limit")
    out = (lambda c, s, r, t: v5x_root() / "smoke_det" / c / r / t / "det.npz") if a.limit is not None else det_path
    model = SimpleBEVDetTok().to(dev)
    model.load_state_dict(torch.load(run_dir / "final.pt", map_location=dev, weights_only=True))
    model.eval()
    meta = {"weights_sha256": store.sha256_file(run_dir / "final.pt"), "gpu": torch.cuda.get_device_name(dev), "fingerprint_v5": fingerprint(code_hashes_v5())}
    t0, n = time.time(), 0
    names = test_rows_of_v5("cr_grt")          # every v5 radar column has the same 39 row names; C+R-GRT's list is the one C+R-tok is compared on
    if a.split == "val":
        jobs = [(t, np.array(sorted(r))[:a.limit], [("val_clean", CLEAN)]) for t, r in sorted(forward_rows(a.fold).items())]
    else:
        jobs = []
        for t, rows in label_rows(a.fold).items():
            by_key = {}
            for name, spec in names:
                by_key.setdefault(shard_key(spec, kind), []).append((name, spec))
            jobs += [(t, rows[:a.limit], group) for group in by_key.values()]
    for t, rows, group in jobs:
        paths = [out(a.column, a.seed, name, t) for name, _ in group]
        if all(p.exists() for p in paths):
            continue
        ts = np.load(DATA / "cache/lidar_bev/clean" / t / "ts.npy")[rows]
        spec = group[0][1]
        dets = run_pass(model, RowSetV5x([(t, int(r), spec) for r in rows], kind, targets=False), dev, None)
        for p in paths:
            save_det(p, rows, ts, dets)
        n += len(rows)
        print(f"{a.split} {t} {', '.join(nm for nm, _ in group)}: {len(rows)} frames ({time.time() - t0:.0f}s)", flush=True)
    (run_dir / f"forward_{a.split}{'_smoke' if a.limit is not None else ''}.json").write_text(json.dumps({**meta, "frames": n, "seconds": round(time.time() - t0)}))
    print(f"FORWARD V5X {a.column} {a.split} {a.fold} s{a.seed} DONE: {n} frames in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("JAXTYPING_DISABLE", "1")
    main()
