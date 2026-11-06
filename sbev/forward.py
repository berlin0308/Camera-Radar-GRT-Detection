"""Logit shards of a trained Simple-BEV run, in the scoreboard's layout and quantiser (docs/designs/simple-bev-baseline.md, "Scoring").

Mode CR only. Validation: every validation frame of the fold, views `assigned` (each frame's own scenario) and `clean`, keyed by view, with
`trace` and a per-frame `scen` list, as scoreboard/forward.py writes them. Test: every plan.json-stride GT row of the fold's test traces, one
shard per input_key(row, "CR") over the 31 rows. Shards go under $SCOREBOARD_ROOT/logits (the pilot root, never a formal store); a finished
shard is skipped.

  SCOREBOARD_PROFILE=v31 SCOREBOARD_ROOT=$SB python -m sbev.forward --column sbev_grt --fold fifth --seed 0 --split val --run-root $SB/runs
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from iq1m_paths import DATA
from scoreboard import store
from scoreboard.defs import FOLDS, FOV_COLS, PROFILE, ROOT, SCEN, input_key
from scoreboard.forward import Out, _levels
from sbev.common import MODE, NC_DERIVED, RADAR, sb_root
from sbev.data import ItemSet, TestSet, items_of, val_views
from sbev import model as M

RCFAR = DATA / "scoreboard_v31/cache/rcfar"      # R (CFAR)'s test maps of protocol v3.1, read only


def guard_root() -> None:
    if PROFILE != "v31":
        raise SystemExit("SCOREBOARD_PROFILE=v31 is required")
    if not ROOT.resolve().is_relative_to(sb_root().resolve()):
        raise SystemExit(f"SCOREBOARD_ROOT={ROOT} is not under the pilot root {sb_root()}")
    assert np.array_equal(FOV_COLS, M.FOV_COLS)


def levels(lg: torch.Tensor, fov: torch.Tensor) -> np.ndarray:
    """FOV logits [B, 638, 256] -> the store's uint8 levels, through scoreboard.forward._levels on the full grid."""
    full = lg.new_full((lg.shape[0], M.N_AZ, M.N_RNG), -100.0)
    full[:, fov] = lg
    return _levels(full, fov)


@torch.no_grad()
def run_shard(model, ds, writer, dev, fov) -> None:
    for img, rad, _ in DataLoader(ds, batch_size=16, num_workers=12):
        r = rad.to(dev).float()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lg = model(img.to(dev), r / 255.0 if model.radar.kind == "prob" else r).float()
        writer.add(levels(lg, fov))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--column", required=True, choices=sorted(RADAR))
    ap.add_argument("--fold", default="fifth", choices=["fifth"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--split", required=True, choices=["val", "test"])
    ap.add_argument("--run-root", required=True)
    ap.add_argument("--limit", type=int, help="first N frames per shard (smoke)")
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    guard_root()
    dev, radar = a.device, RADAR[a.column]
    run_dir = Path(a.run_root) / f"{a.column}_{a.fold}_s{a.seed}"
    wf = run_dir / "final.pt"
    if not (run_dir / "trained.ok").exists():
        raise SystemExit(f"{run_dir} is not trained")
    model = M.SimpleBEVOcc(radar).to(dev)
    model.load_state_dict(torch.load(wf, map_location=dev, weights_only=True))
    model.eval()
    weights = {"weights_path": str(wf), "weights_sha256": store.sha256_file(wf), "gpu": torch.cuda.get_device_name(dev), "nc_derived_weights": a.column in NC_DERIVED}
    fov = torch.from_numpy(FOV_COLS).to(dev)
    root = sb_root()
    t0, n = time.time(), 0
    if a.split == "val":
        _, val, _ = items_of(a.fold)
        for view, items in val_views(val).items():
            by = {}
            for x in items:
                by.setdefault(x[0], []).append(x)
            for t, frames in sorted(by.items()):
                frames = sorted(frames, key=lambda x: x[1])[:a.limit]
                f = Out(ROOT / "logits", f"val_{view}", a.fold, []).folder(a.column, MODE, a.seed, view, t)
                if store.logit_done(f):
                    continue
                rows = np.array([x[1] for x in frames])
                ts = np.load(DATA / "cache/lidar_bev/clean" / t / "ts.npy")[rows]
                w = store.LogitWriter(f, rows, ts, {"method": a.column, "mode": MODE, "seed": a.seed, "fold": a.fold, "key": view, "trace": t, "split": f"val_{view}",
                                                     "scen": [x[2] for x in frames], **weights})
                try:
                    run_shard(model, ItemSet(frames, radar, root), w, dev, fov)
                except BaseException:
                    w.abort()
                    raise
                w.close()
                n += len(rows)
                print(f"val {view} {t}: {len(rows)} frames", flush=True)
    else:
        stride = int(json.load(open(ROOT / "plan.json"))["stride"]) if (ROOT / "plan.json").exists() else 4
        for t in FOLDS[a.fold]:
            gt_ts = np.load(DATA / "cache/lidar_bev/clean" / t / "ts.npy")
            rows = np.arange(0, len(gt_ts), stride)[:a.limit]
            seen = set()
            for row, spec in SCEN.items():
                key = input_key(row, MODE)
                f = Out(ROOT / "logits", "test", a.fold, []).folder(a.column, MODE, a.seed, key, t)
                if key in seen or store.logit_done(f):
                    continue
                seen.add(key)
                w = store.LogitWriter(f, rows, gt_ts[rows], {"method": a.column, "mode": MODE, "seed": a.seed, "fold": a.fold, "key": key, "trace": t, "split": "test",
                                                              "nc_derived": False, "stride": stride, "row_example": row, **weights})
                try:
                    run_shard(model, TestSet(t, rows, spec, radar, RCFAR), w, dev, fov)
                except BaseException:
                    w.abort()
                    raise
                w.close()
                n += len(rows)
                print(f"test {t} {key}: {len(rows)} frames ({time.time() - t0:.0f}s)", flush=True)
    print(f"FORWARD {a.column} {a.split} {a.fold} DONE: {n} frames in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
