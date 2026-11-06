"""Precompute the cylindrical camera images of the Simple-BEV baseline's training and validation items (docs/designs/simple-bev-baseline.md).

Each image comes from camnet.data.CamBevSet with the item's camera degradation, so it is the image camnet saw for that (trace, row, variant).
Clean frames that camnet's cylinder cache already holds are skipped (sbev.data.Sources reads them there). Output, per (variant, trace):
  $SB/cache/frames/<variant>/<trace>/rgb.npy  uint8 [n, 240, 448, 3]
  $SB/cache/frames/<variant>/<trace>/rows.npy GT rows, written last (= finished; a finished pair is skipped)

  python -m sbev.frames --fold fifth --jobs 16
  python -m sbev.frames --fold fifth --cfar-todo     # the radar rows for sbev/cfar_rows.py
"""
import argparse
import os
import time

import numpy as np
from torch.utils.data import DataLoader

from sbev.data import degrade_arg, items_of, needs, sb_root, val_views


def todo(fold: str) -> dict:
    """{(variant, trace): rows} still to write: training items and both validation views, minus clean rows camnet's cylinder cache has."""
    from camnet.data import TraceFrames
    train, val, _ = items_of(fold)
    v = val_views(val)
    cam, _ = needs(train + v["assigned"] + v["clean"])
    out = {}
    for (c, t), rows in sorted(cam.items()):
        if c == "clean":
            have = TraceFrames(t, need_gt=False).rows("cyl") if "cyl" in TraceFrames(t, need_gt=False).frames else np.array([], int)
            rows = np.setdiff1d(rows, have)
        if len(rows):
            out[(c, t)] = rows
    return out


def write(cam: str, t: str, rows: np.ndarray, out_root, jobs: int) -> None:
    from camnet.data import CamBevSet, TraceFrames
    d = out_root / cam / t
    if (d / "rows.npy").exists():
        assert np.array_equal(np.load(d / "rows.npy"), rows), f"{d}: finished with other rows"
        return
    d.mkdir(parents=True, exist_ok=True)
    tf = TraceFrames(t, need_gt=False)
    ds = CamBevSet({t: tf}, [(t, int(r)) for r in rows], degrade=degrade_arg(cam))
    arr = np.lib.format.open_memmap(d / "rgb.npy", "w+", np.uint8, (len(rows), 240, 448, 3))
    i, t0 = 0, time.time()
    # contiguous chunks per worker keep each worker's video reads moving forward (rows are sorted)
    for x, _ in DataLoader(ds, batch_size=32, num_workers=jobs, shuffle=False):
        arr[i:i + len(x)] = x.permute(0, 2, 3, 1).numpy()
        i += len(x)
    assert i == len(rows)
    arr.flush()
    del arr
    tmp = d / f".rows.{os.getpid()}.npy"
    np.save(tmp, rows)
    os.replace(tmp, d / "rows.npy")
    print(f"frames {cam} {t}: {len(rows)} in {time.time() - t0:.0f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--fold", default="fifth")
    ap.add_argument("--jobs", type=int, default=16)
    ap.add_argument("--list", action="store_true", help="print the work and stop")
    ap.add_argument("--cfar-todo", action="store_true", help="write the radar rows of the items for sbev/cfar_rows.py, and stop")
    a = ap.parse_args()
    if a.cfar_todo:
        train, val, _ = items_of(a.fold)
        v = val_views(val)
        _, rad = needs(train + v["assigned"] + v["clean"])
        f = sb_root() / "cache/cfar/todo.npz"
        f.parent.mkdir(parents=True, exist_ok=True)
        np.savez(f, **{f"{k[0]}|{k[1]}": r for k, r in rad.items()})
        print(f"CFAR todo: {sum(len(r) for r in rad.values())} rows in {len(rad)} groups -> {f}", flush=True)
        return
    work = todo(a.fold)
    print(f"{sum(len(r) for r in work.values())} frames in {len(work)} (variant, trace) groups", flush=True)
    if a.list:
        for (c, t), r in work.items():
            print(c, t, len(r))
        return
    out_root = sb_root() / "cache/frames"
    for (c, t), rows in work.items():
        write(c, t, rows, out_root, a.jobs)
    print("SBEV FRAMES DONE", flush=True)


if __name__ == "__main__":
    main()
