"""Measure the fusion evaluation input pipeline: cold NAS reads vs warm page cache (lever F, 10/13-14).

Builds FusionEvalSet (layout physics_p10, scenario smoke_s3: radar + LiDAR + camera + availability files) over
`--frames` frames of a trace, in evaluation order (consecutive) and in random order, at several DataLoader worker
counts, once after evicting the trace's cache files from the page cache (posix_fadvise DONTNEED; cold NAS) and once
warm. Cold ≈ warm means the loader is CPU-bound, not NAS-bound. First checks that the in-place `to_uint8` gives the
same bytes as the copying form it replaced.

10/14 finding: cold = warm (37 vs 39 fps, 1 process); 42 % of the time was `to_uint8`, not reads; block reads
(one pread per 32 frames) gave 1.0-1.2x consecutive and 0.6x random and were dropped.

  IQ1M_DATA=/home/nas/Personal/Berlin/data_s4 python scripts/bench_cache_read.py --out results/sweep/bench_cache_read.md
"""
import argparse
import os
import random
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from fusion.dataset import FusionEvalSet, Item, TraceCache, build_input, fov_columns  # noqa: E402
from iq1m_paths import DATA  # noqa: E402

SPEC = {"camera": "tc_smoke_s3", "lidar": "g_smoke_s3", "radar": "smoke_s3"}
FOV = yaml.safe_load(open(REPO / "configs/fov.yaml"))


def evict(root: Path, trace: str) -> None:
    for f in root.glob(f"*/*/{trace}/*.npy"):
        fd = os.open(f, os.O_RDONLY)
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        os.close(fd)


def loader(root: Path, trace: str, idx: list[int], workers: int) -> DataLoader:
    cache = {trace: TraceCache(root, trace)}
    ds = FusionEvalSet(cache, [Item(trace, i) for i in idx], SPEC, fov_columns(FOV["az_min"], FOV["az_max"]),
                       frozenset(), "physics_p10")
    return DataLoader(ds, batch_size=16, num_workers=workers)


def bench(root: Path, trace: str, idx: list[int], workers: int, cold: bool) -> float:
    if cold:
        evict(root, trace)
    t0 = time.perf_counter()
    k = sum(x.shape[0] for x, _, _ in loader(root, trace, idx, workers))
    return k / (time.perf_counter() - t0)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--trace", default="outdoor/fifth")
    p.add_argument("--frames", type=int, default=960)
    p.add_argument("--workers", nargs="+", type=int, default=[0, 4, 12])
    p.add_argument("--out", default=None)
    args = p.parse_args()
    root = DATA / "cache"
    total = len(np.load(root / "lidar_bev/clean" / args.trace / "ts.npy"))

    ds = loader(root, args.trace, [100, 5000], 0).dataset
    for k in range(2):
        item = ds.items[k]
        x = build_input(ds.caches[item.trace], item.index, ds.spec, ds.fov, ds.drop, ds.inputs)
        ref = torch.from_numpy(np.rint(x * 255.0).astype(np.uint8))  # the copying form before 10/14
        assert torch.equal(ds[k][0], ref), "in-place to_uint8 differs"
    print("check: in-place to_uint8 == copying form", flush=True)

    rows, rng = [], random.Random(0)
    for order in ("consecutive", "random"):
        for w in args.workers:
            start = rng.randrange(0, total - args.frames)
            idx = list(range(start, start + args.frames)) if order == "consecutive" else rng.sample(range(total), args.frames)
            cold, warm = bench(root, args.trace, idx, w, True), bench(root, args.trace, idx, w, False)
            rows.append((order, w, cold, warm))
            print(f"{order:11s} workers {w:2d}: cold {cold:7.1f} fps | warm {warm:7.1f} fps", flush=True)
    if args.out:
        lines = [f"# Fusion eval input pipeline, `{args.trace}`, {args.frames} frames, scenario smoke_s3\n",
                 "Frames / s; cold = page cache evicted before the run (NAS reads), warm = second pass.\n",
                 "| order | workers | cold | warm |", "|---|---|---|---|"]
        lines += [f"| {o} | {w} | {a:.1f} | {b:.1f} |" for o, w, a, b in rows]
        Path(args.out).write_text("\n".join(lines) + "\n")
        print("wrote", args.out)


if __name__ == "__main__":
    main()
