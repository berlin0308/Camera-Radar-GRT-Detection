"""Forwards of the robust C+R pair (docs/designs/v5-robust-train.md section 0a), as sbev/forward_v5xl.py does for the v5r C+L columns: the test inputs
are the formal ones (sbev.data_v5.RowSetV5, unchanged), pre-NMS detections only (sbev.forward_v5.run_pass), on det-v1's labelled rows.
  val   det-v1's labelled validation shard rows of fifth (sbev.gate_v5.forward_rows), clean, row name val_clean
  test  det-v1's labelled test rows (sbev.forward_v5x.label_rows), every row a v5 radar column is forwarded on (sbev.forward_v5.test_rows_of_v5:
        the 21 rows, camera_absent, radar_absent and the 16 `_rc` rows), one pass per distinct input (sbev.data.shard_key)
Output det/<column>/<row>/<trace>/det.npz (sbev.forward_v5.det_path); with --limit (smoke) $V5_ROOT/v5r/smoke_det/... instead, so a smoke file can never
stand in for a formal one. A finished det file is skipped. Refuses a run whose recorded weight hashes differ from sbev.v5r_cr.weight_hashes_v5r_cr().

  python -m sbev.forward_v5r_cr --column cr_grt_v5r --fold fifth --seed 0 --split test
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch


def main(argv: list | None = None) -> None:
    from sbev.v5r_cr import COLUMNS_V5R_CR, weight_hashes_v5r_cr
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--column", required=True, choices=sorted(COLUMNS_V5R_CR))
    ap.add_argument("--fold", required=True, choices=["fifth"])
    ap.add_argument("--seed", type=int, default=0, choices=[0])
    ap.add_argument("--split", required=True, choices=["val", "test"])
    ap.add_argument("--run-root", help="default $V5_ROOT/v5r/runs ($V5_ROOT/v5r/smoke_runs with --limit)")
    ap.add_argument("--limit", type=int, help="first N rows per trace (smoke); writes under $V5_ROOT/v5r/smoke_det")
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args(argv)
    from iq1m_paths import DATA
    from scoreboard import store
    from sbev.common_v5 import code_hashes_v5, fingerprint
    from sbev.data import CLEAN, shard_key
    from sbev.data_v5 import RowSetV5, model_kind_v5, row_spec_v5
    from sbev.det_decode import save_det
    from sbev.forward_v5 import det_path, run_pass, test_rows_of_v5
    from sbev.forward_v5x import label_rows
    from sbev.gate_v5 import forward_rows
    from sbev.model_v5 import SimpleBEVDet
    from sbev.v5r import v5r_root
    dev, kind = a.device, COLUMNS_V5R_CR[a.column][1]
    run_dir = Path(a.run_root or v5r_root() / ("runs" if a.limit is None else "smoke_runs")) / f"{a.column}_{a.fold}_s{a.seed}"
    if not (run_dir / "trained.ok").exists():
        raise SystemExit(f"{run_dir} is not trained")
    cfg = json.load(open(run_dir / "run_config.json"))
    now = weight_hashes_v5r_cr()
    if cfg["code"] != now:
        raise SystemExit("v5r-cr weight code differs from what trained this run: " + str(sorted(k for k in set(cfg["code"]) | set(now) if cfg["code"].get(k) != now.get(k))))
    if cfg.get("smoke") and a.limit is None:
        raise SystemExit(f"{run_dir} is a smoke run: forwards need --limit")
    out = (lambda c, s, r, t: v5r_root() / "smoke_det" / c / r / t / "det.npz") if a.limit is not None else det_path
    model = SimpleBEVDet(model_kind_v5(kind)).to(dev)
    model.load_state_dict(torch.load(run_dir / "final.pt", map_location=dev, weights_only=True))
    model.eval()
    meta = {"weights_sha256": store.sha256_file(run_dir / "final.pt"), "gpu": torch.cuda.get_device_name(dev), "fingerprint_v5": fingerprint(code_hashes_v5())}
    t0, n = time.time(), 0
    if a.split == "val":
        jobs = [(t, np.array(sorted(r))[:a.limit], [("val_clean", CLEAN)]) for t, r in sorted(forward_rows(a.fold).items())]
    else:
        jobs = []
        for t, rows in label_rows(a.fold).items():
            by_key = {}
            for name, spec in test_rows_of_v5("cr_grt"):
                assert spec == row_spec_v5(name)
                by_key.setdefault(shard_key(spec, kind), []).append((name, spec))
            jobs += [(t, rows[:a.limit], group) for group in by_key.values()]
    for t, rows, group in jobs:
        paths = [out(a.column, a.seed, name, t) for name, _ in group]
        if all(p.exists() for p in paths):
            continue
        ts = np.load(DATA / "cache/lidar_bev/clean" / t / "ts.npy")[rows]
        dets = run_pass(model, RowSetV5([(t, int(r), group[0][1]) for r in rows], kind, targets=False), dev, None)
        for p in paths:
            save_det(p, rows, ts, dets)
        n += len(rows)
        print(f"{a.split} {t} {', '.join(nm for nm, _ in group)}: {len(rows)} frames ({time.time() - t0:.0f}s)", flush=True)
    (run_dir / f"forward_{a.split}{'_smoke' if a.limit is not None else ''}.json").write_text(json.dumps({**meta, "frames": n, "seconds": round(time.time() - t0)}))
    print(f"FORWARD V5R-CR {a.column} {a.split} {a.fold} s{a.seed} DONE: {n} frames in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("JAXTYPING_DISABLE", "1")
    main()
