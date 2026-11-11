"""Cross-machine check of the second workspace (Explore, 11/12): one forward of a trained v4 column on a few clean dev-fold frames, and a dataloader throughput run.
Reads only; writes a small json (+ npz of logits) under --out. Final folds are never opened: items come from `items_of("fifth")` (a development fold).

  forward:  python scripts/s5_smoke.py forward --out DIR [--column sbev_grt --fold fifth --frames 48 --device cuda:0]
  loader:   python scripts/s5_smoke.py loader --out DIR --tag here_alone --chunk 0 --seconds 45 [--start-at EPOCH]
  compare:  python scripts/s5_smoke.py compare A.npz B.npz

`loader` reads disjoint chunks of the shuffled fifth training+validation frames, so no run meets a frame another run (or the page cache of the same host) has already read; --start-at lets the two machines
begin together (the wall clocks are NTP-synchronised). No GPU; set at most 8 workers and run it under `nice -n 19`.
Needs SCOREBOARD_PROFILE=v31 (the scoreboard imports) and the grt env's python.
"""
import argparse
import hashlib
import json
import os
import socket
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from sbev.common import COLUMNS, code_hashes, model_kind, sb_root_v4
from sbev.data import CLEAN, RowSet, items_of
from sbev import model as M


def code_digest() -> str:
    return hashlib.sha256(json.dumps(code_hashes(), sort_keys=True).encode()).hexdigest()[:12]


def val_items(fold: str) -> list:
    _, val, _ = items_of(fold)
    return [(t, int(r), CLEAN) for t, r, _ in sorted(val, key=lambda x: (x[0], x[1]))]


def pool_items(fold: str) -> list:
    """Training + validation frames of a development fold (clean): a pool large enough for disjoint throughput chunks."""
    train, val, _ = items_of(fold)
    return [(t, int(r), CLEAN) for t, r, _ in sorted(train + val, key=lambda x: (x[0], x[1]))]


def forward(a) -> None:
    kind = COLUMNS[a.column][1]
    run_dir = sb_root_v4() / "runs" / f"{a.column}_{a.fold}_s0"
    cfg = json.load(open(run_dir / "run_config.json"))
    if cfg["code"] != code_hashes():
        raise SystemExit("code differs from what trained this run")
    dev = a.device
    t0 = time.time()
    model = M.SimpleBEVOcc(model_kind(kind)).to(dev)
    model.load_state_dict(torch.load(run_dir / "final.pt", map_location=dev, weights_only=True))
    model.eval()
    items = val_items(a.fold)
    items = [items[i] for i in np.linspace(0, len(items) - 1, a.frames).astype(int)]      # spread over the fold's validation traces
    fov = torch.from_numpy(M.FOV_COLS).to(dev)
    out = []
    t1 = time.time()
    with torch.no_grad():
        for img, rad, _, kc, kr in DataLoader(RowSet(items, model_kind(kind)), batch_size=a.batch, num_workers=4):
            radar = None if model.kind == "none" else (rad.to(dev).float() / 255.0 if model.kind == "grt" else rad.to(dev).float())
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg = model(img.to(dev), radar, None, kc.float().to(dev), kr.float().to(dev)).float()
            out.append(lg.cpu().numpy())
    torch.cuda.synchronize(dev)
    lg = np.concatenate(out)
    wall = time.time() - t0
    props = torch.cuda.get_device_properties(dev)
    rec = {"host": socket.gethostname(), "gpu": props.name, "capability": f"{props.major}.{props.minor}", "torch": torch.__version__, "cuda": torch.version.cuda,
           "code_digest": code_digest(), "column": a.column, "fold": a.fold, "frames": len(items), "wall_s": round(wall, 1), "forward_s": round(time.time() - t1, 1),
           "logit_sha256": hashlib.sha256(lg.tobytes()).hexdigest()[:16], "logit_shape": list(lg.shape), "batch": a.batch}
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = socket.gethostname()
    np.savez_compressed(out_dir / f"forward_{tag}.npz", logits=lg, rows=np.array([(t, r) for t, r, _ in items], dtype=object))
    (out_dir / f"forward_{tag}.json").write_text(json.dumps(rec, indent=1))
    print(json.dumps(rec), flush=True)


def loader(a) -> None:
    items = pool_items(a.fold)
    rng = np.random.default_rng(0)
    order = rng.permutation(len(items))
    lo = a.chunk * a.chunk_size
    sel = [items[i] for i in order[lo:lo + a.chunk_size]]
    if len(sel) < a.chunk_size:
        raise SystemExit(f"chunk {a.chunk} is past the {len(items)} frames")
    ds = RowSet(sel, model_kind(COLUMNS[a.column][1]))
    dl = DataLoader(ds, batch_size=16, num_workers=a.workers, prefetch_factor=4)
    if a.start_at:
        time.sleep(max(0.0, a.start_at - time.time()))
    t_start = time.time()
    it = iter(dl)
    next(it)                                                     # worker start-up and the first batch are not throughput
    t0, n = time.time(), 0
    for batch in it:
        n += len(batch[0])
        if time.time() - t0 >= a.seconds:
            break
    dt = time.time() - t0
    rec = {"host": socket.gethostname(), "tag": a.tag, "first_batch_s": round(t0 - t_start, 1), "frames": n, "seconds": round(dt, 1), "frames_per_s": round(n / dt, 1), "workers": a.workers, "chunk": a.chunk,
           "started": time.strftime("%H:%M:%S", time.localtime(t0))}
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"loader_{a.tag}_{socket.gethostname()}.json").write_text(json.dumps(rec, indent=1))
    print(json.dumps(rec), flush=True)


def compare(a) -> None:
    A, B = (np.load(p, allow_pickle=True) for p in (a.a, a.b))
    la, lb = A["logits"], B["logits"]
    d = np.abs(la - lb)
    sa, sb = la > 0, lb > 0
    print(json.dumps({"same_rows": bool((A["rows"] == B["rows"]).all()), "max_abs_logit_diff": float(d.max()), "mean_abs_logit_diff": float(d.mean()),
                      "occupied_cells_a": int(sa.sum()), "occupied_cells_b": int(sb.sum()), "cells_that_flip": int((sa != sb).sum()), "flip_rate": float((sa != sb).mean())}))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("forward")
    f.add_argument("--out", required=True)
    f.add_argument("--column", default="sbev_cfar1", choices=sorted(COLUMNS))
    f.add_argument("--fold", default="fifth", choices=["fifth", "central", "ptbreeze"])
    f.add_argument("--frames", type=int, default=48)
    f.add_argument("--device", default="cuda:0")
    f.add_argument("--batch", type=int, default=16, help="sbev.forward uses 16; a 24 GB TITAN RTX runs out of memory at 16")
    f.set_defaults(fn=forward)
    l = sub.add_parser("loader")
    l.add_argument("--out", required=True)
    l.add_argument("--tag", required=True)
    l.add_argument("--column", default="sbev_cfar1", choices=sorted(COLUMNS))
    l.add_argument("--fold", default="fifth", choices=["fifth", "central", "ptbreeze"])
    l.add_argument("--chunk", type=int, required=True)
    l.add_argument("--chunk-size", type=int, default=2500)
    l.add_argument("--seconds", type=float, default=45)
    l.add_argument("--workers", type=int, default=8)
    l.add_argument("--start-at", type=float, default=0)
    l.set_defaults(fn=loader)
    c = sub.add_parser("compare")
    c.add_argument("a")
    c.add_argument("b")
    c.set_defaults(fn=compare)
    args = ap.parse_args()
    args.fn(args)
