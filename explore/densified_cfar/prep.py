"""Point lists and packed FOV GT for the densified-CFAR probe (EXPLORATORY, CPU only).

Per item (trace, GT row): the 5-sweep ego-compensated CFAR detections of the protocol v4 meta cache (sbev.radar_meta.MetaSource, the
v4 C+R-CFAR input), columns common.PTS_COLS; the single-frame list is the dt == 0 subset. Writes OUT/points/<set>/{pts,offs,items,gt}.npy.

  IQ1M_DATA=$CAPSTONE_ROOT/data_s4 nice -n 19 python -m explore.densified_cfar.prep --sets train_fifth val_fifth test_fifth
  ... --sets test_fifth_deg          # the 16 degraded radar variants on fifth test rows
"""
import argparse
import json
import os
import time

import numpy as np

from explore.densified_cfar.common import DEGRADED, FOLD_LONG, FOLD_TRACES, OUT, SRC, V4
from fusion.dev_split import refuse_final
from scoreboard.defs import FOV_COLS
from sbev.radar_meta import MetaSource

KEEP = [0, 1, 3, 4, 5, 6]   # bev.cfar_sweeps.COLS without z


def item_sets(names: list) -> dict:
    out = {}
    for n in names:
        kind, _, fold = n.partition("_")
        if kind in ("train", "val") and fold in FOLD_LONG:
            from fusion.token_adapter_scale import fold_items
            tr, va, _ = fold_items(FOLD_LONG[fold])
            items = tr if kind == "train" else va
            out[n] = ("clean", [(t, r) for t, r, _ in items])
        elif kind == "test" and fold in FOLD_TRACES:
            out[n] = ("clean", [(t, int(r)) for t in FOLD_TRACES[fold] for r in np.load(V4 / f"cache/rows/test/{t}.npy")])
        elif n == "test_fifth_deg":
            rows = np.load(V4 / "cache/rows/test/outdoor/fifth.npy")
            for v in DEGRADED:
                out[f"test_fifth__{v}"] = (v, [("outdoor/fifth", int(r)) for r in rows])
        else:
            raise SystemExit(f"unknown set {n}")
    return out


def build(name: str, variant: str, items: list) -> None:
    d = OUT / "points" / name
    if (d / "items.json").exists():
        print(f"{name}: done, skipping", flush=True)
        return
    refuse_final(sorted({t for t, _ in items}))
    d.mkdir(parents=True, exist_ok=True)
    src = MetaSource(V4 / "cache/cfar_meta", SRC, sweeps=5)
    t0 = time.time()
    chunks, counts = [], []
    gt = np.lib.format.open_memmap(d / "gt.npy", "w+", np.uint8, (len(items), len(FOV_COLS), 32))
    gts = {}
    for i, (t, r) in enumerate(items):
        p = src.points(variant, t, r)[:, KEEP]
        chunks.append(p.astype(np.float32))
        counts.append(len(p))
        if t not in gts:
            gts[t] = np.load(SRC / "cache/lidar_bev/clean" / t / "occ.npy", mmap_mode="r")
        gt[i] = gts[t][r][FOV_COLS]
        if i % 5000 == 0:
            print(f"{name}: {i}/{len(items)} in {time.time() - t0:.0f}s", flush=True)
    gt.flush()
    np.save(d / "pts.npy", np.concatenate(chunks) if chunks else np.zeros((0, len(KEEP)), np.float32))
    np.save(d / "offs.npy", np.concatenate([[0], np.cumsum(counts)]).astype(np.int64))
    meta = {"variant": variant, "items": len(items), "median_points_5sweep": float(np.median(counts)), "source": str(V4 / "cache/cfar_meta"), "sweeps": 5}
    (d / "meta.json").write_text(json.dumps(meta, indent=1))
    tmp = d / f".items.{os.getpid()}.json"
    tmp.write_text(json.dumps(items))
    os.replace(tmp, d / "items.json")
    print(f"{name}: {len(items)} items in {time.time() - t0:.0f}s, median {np.median(counts):.0f} points (5 sweeps)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sets", nargs="+", required=True)
    a = ap.parse_args()
    for name, (variant, items) in item_sets(a.sets).items():
        build(name, variant, items)


if __name__ == "__main__":
    main()
