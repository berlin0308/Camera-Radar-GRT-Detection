"""Forwards of a trained v5 column (docs/designs/v5-detection-first.md sections 3.1, 4.4, 4.5, 5.2): occupancy logits and pre-NMS detections, on the v5 store.

Outputs, under $SCOREBOARD_ROOT = $V5_ROOT (SCOREBOARD_PROFILE=v31, as Track A; refuses any other root):
  logits  the occupancy channel in the scoreboard's layout and quantiser (sbev.forward.levels, unchanged), for the auxiliary Chamfer / F@0.5, cd_min and the
          in-box response: logits/<split>/<fold>/s<seed>/<column>_CR/<key>/<trace>
  det     the object heads decoded by sbev.det_decode (centre peaks, score = centre x class mask, class = larger mask, x = Z, y = -X), before NMS (the radius is
          chosen on validation): det/<column>/<row>/<trace>/det.npz (configs/v5_detection.yaml store_layout); seed 1 writes det/<column>_s1/...
Validation (`--split val`): occupancy on every clean validation frame of the fold (the cd_min rows, as Track A). Detections only on det-v1's labelled validation
shard rows inside them (sbev.gate_v5.forward_rows: fifth 407, central 462, ptbreeze.back 316), row name `val_clean`.
Test (`--split test`): every 4th GT row of the fold's test traces (sbev.data.test_rows). Rows: the 21 rows; for radar columns also camera_absent, radar_absent and
the 16 radar-clean variants `<family>_s<k>_rc` (section 5.2). One pass per distinct input (shard key), and the detections are written under every row name
that shares it. A finished shard / det file is skipped. Refuses a run whose recorded weight hashes (sbev.common_v5.weight_hashes_v5) differ, and a smoke run unless --limit
is given; the shards record the fingerprint of every v5 file at forward time.

  SCOREBOARD_PROFILE=v31 SCOREBOARD_ROOT=$V5_ROOT python -m sbev.forward_v5 --column cr_grt --fold fifth --split val
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from sbev.common_v5 import COLUMNS_V5, RADAR_CLEAN_ROWS, code_hashes_v5, fingerprint, sb_root_v5, weight_hashes_v5

MODE = "CR"


def test_rows_of_v5(column: str) -> list:
    """[(row name, spec)] a v5 column is forwarded on."""
    from sbev.common import FAILURE_ROWS, ROWS21
    from sbev.data_v5 import row_spec_v5
    names = list(ROWS21) + ([] if COLUMNS_V5[column][1] == "none" else list(FAILURE_ROWS) + list(RADAR_CLEAN_ROWS))
    return [(r, row_spec_v5(r)) for r in names]


def det_path(column: str, seed: int, row: str, trace: str) -> Path:
    tag = column if seed == 0 else f"{column}_s{seed}"
    return sb_root_v5() / "det" / tag / row / trace / "det.npz"


def guard_root() -> None:
    from scoreboard.defs import FOV_COLS, PROFILE, ROOT
    from sbev import model as M
    if PROFILE != "v31":
        raise SystemExit("SCOREBOARD_PROFILE=v31 is required")
    if ROOT.resolve() != sb_root_v5().resolve():
        raise SystemExit(f"SCOREBOARD_ROOT={ROOT} is not the v5 store {sb_root_v5()}")
    assert np.array_equal(FOV_COLS, M.FOV_COLS)


@torch.no_grad()
def run_pass(model, ds, dev, fov, det_mask=None, writer=None) -> list:
    """One forward pass over a RowSetV5 (no targets). Writes occupancy levels to `writer` (if any); returns the decoded detections per frame (None where
    det_mask is False)."""
    from sbev.det_decode import decode_batch
    from sbev.forward import levels
    dets, j = [], 0
    for img, rad, _, kc, kr in DataLoader(ds, batch_size=16, num_workers=10):
        radar = None if model.kind == "none" else (rad.to(dev).float() / 255.0 if model.kind == "grt" else rad.to(dev).float())
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(img.to(dev), radar, None, kc.float().to(dev), kr.float().to(dev))
        if writer is not None:
            writer.add(levels(out["occ"].float(), fov))
        centre = out["centre"].float()[:, 0].cpu().numpy()
        masks = torch.sigmoid(out["seg"].float()[:, 1:3]).cpu().numpy()
        want = np.ones(len(centre), bool) if det_mask is None else det_mask[j:j + len(centre)]
        dec = decode_batch(centre[want], masks[want]) if want.any() else []
        it = iter(dec)
        dets += [next(it) if w else None for w in want]
        j += len(centre)
    return dets


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--column", required=True, choices=sorted(COLUMNS_V5))
    ap.add_argument("--fold", required=True, choices=["fifth", "central", "ptbreeze"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--split", required=True, choices=["val", "test"])
    ap.add_argument("--run-root", help="default $V5_ROOT/runs ($V5_ROOT/smoke_runs for a smoke forward with --limit)")
    ap.add_argument("--limit", type=int, help="first N frames per shard (smoke)")
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    guard_root()
    from iq1m_paths import DATA
    from scoreboard import store
    from scoreboard.defs import FOLDS, FOV_COLS, ROOT
    from scoreboard.forward import Out
    from sbev.data import CLEAN, items_of, shard_key, test_rows
    from sbev.data_v5 import RowSetV5, model_kind_v5
    from sbev.det_decode import save_det
    from sbev.gate_v5 import forward_rows
    from sbev.model_v5 import SimpleBEVDet
    from sbev.train_v5 import grt5_sets
    dev, kind = a.device, COLUMNS_V5[a.column][1]
    run_dir = Path(a.run_root or sb_root_v5() / ("runs" if a.limit is None else "smoke_runs")) / f"{a.column}_{a.fold}_s{a.seed}"
    if not (run_dir / "trained.ok").exists():
        raise SystemExit(f"{run_dir} is not trained")
    cfg = json.load(open(run_dir / "run_config.json"))
    now = weight_hashes_v5()
    if cfg["code"] != now:
        raise SystemExit("v5 weight code differs from what trained this run: " + str(sorted(k for k in set(cfg["code"]) | set(now) if cfg["code"].get(k) != now.get(k))))
    if cfg.get("smoke") and a.limit is None:
        raise SystemExit(f"{run_dir} is a smoke run: forwards need --limit")
    model = SimpleBEVDet(model_kind_v5(kind)).to(dev)
    model.load_state_dict(torch.load(run_dir / "final.pt", map_location=dev, weights_only=True))
    model.eval()
    weights = {"weights_path": str(run_dir / "final.pt"), "weights_sha256": store.sha256_file(run_dir / "final.pt"), "gpu": torch.cuda.get_device_name(dev), "nc_derived_weights": True}
    fov = torch.from_numpy(FOV_COLS).to(dev)
    _, vset = grt5_sets(kind, a.fold)
    base = {"method": a.column, "mode": MODE, "seed": a.seed, "fold": a.fold, "protocol": "v5", "fingerprint_v5": fingerprint(code_hashes_v5()), **weights}
    t0, n = time.time(), 0
    if a.split == "val":
        _, val, _ = items_of(a.fold)
        by, label_rows = {}, forward_rows(a.fold)
        for t, r, _ in val:
            by.setdefault(t, []).append(r)
        for t, rows in sorted(by.items()):
            rows = np.array(sorted(rows))[:a.limit]
            f = Out(ROOT / "logits", "val_clean", a.fold, []).folder(a.column, MODE, a.seed, "clean", t)
            dp = det_path(a.column, a.seed, "val_clean", t)
            want = np.isin(rows, label_rows.get(t, []))
            if store.logit_done(f) and (dp.exists() or not want.any()):
                continue
            ts = np.load(DATA / "cache/lidar_bev/clean" / t / "ts.npy")[rows]
            w = None if store.logit_done(f) else store.LogitWriter(f, rows, ts, {**base, "key": "clean", "trace": t, "split": "val_clean", "scen": ["clean"] * len(rows)})
            try:
                dets = run_pass(model, RowSetV5([(t, int(r), CLEAN) for r in rows], kind, targets=False, grt5_set=vset), dev, fov, want, w)
            except BaseException:
                if w is not None:
                    w.abort()
                raise
            if w is not None:
                w.close()
            if want.any():
                save_det(dp, rows[want], ts[want], [d for d in dets if d is not None])
            n += len(rows)
            print(f"val {t}: {len(rows)} frames, {int(want.sum())} with detections", flush=True)
    else:
        for t in FOLDS[a.fold]:
            rows = test_rows(t)[:a.limit]
            ts = np.load(DATA / "cache/lidar_bev/clean" / t / "ts.npy")[rows]
            by_key = {}
            for name, spec in test_rows_of_v5(a.column):
                by_key.setdefault(shard_key(spec, kind), (spec, []))[1].append(name)
            for key, (spec, names) in by_key.items():
                f = Out(ROOT / "logits", "test", a.fold, []).folder(a.column, MODE, a.seed, key, t)
                paths = [det_path(a.column, a.seed, nm, t) for nm in names]
                if store.logit_done(f) and all(p.exists() for p in paths):
                    continue
                w = None if store.logit_done(f) else store.LogitWriter(f, rows, ts, {**base, "key": key, "trace": t, "split": "test", "row_example": names[0], "nc_derived": False})
                try:
                    dets = run_pass(model, RowSetV5([(t, int(r), spec) for r in rows], kind, targets=False, grt5_set="fifth_test" if kind == "grt5" else None), dev, fov, None, w)
                except BaseException:
                    if w is not None:
                        w.abort()
                    raise
                if w is not None:
                    w.close()
                for p in paths:
                    save_det(p, rows, ts, dets)
                n += len(rows)
                print(f"test {t} {key} ({', '.join(names)}): {len(rows)} frames ({time.time() - t0:.0f}s)", flush=True)
    print(f"FORWARD V5 {a.column} {a.split} {a.fold} s{a.seed} DONE: {n} frames in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
