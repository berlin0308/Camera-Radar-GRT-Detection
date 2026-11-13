"""Camera images of protocol v4's runs, from camnet's code path (camnet.data.CamBevSet), in the 240 x 448 cylinder: written once, so every column sees the same pixels.

  clean   development traces only, rows = train + val + test rows (GRT's 35 traces are read from camnet's own cylinder cache, camera_frames/cyl)
  test    21 camera variants (clean, night / rain / snow / smoke / mud x S1-S4) on every 4th GT row of the 4 development test traces

Rain, snow and smoke degradations are not call-order independent (the ground-plane RANSAC of bev/camera_to_bev.py draws from one generator per instance), so each
(variant, trace) group is made by ONE process, in ascending row order, with a fresh CamBevSet: the images are reproducible from the row list. Output per group:
  $V4/cache/frames/<variant>/<trace>/rgb.npy  uint8 [n, 240, 448, 3];  rows.npy  written last (= finished)

  python -m sbev.frames_v4 --jobs 20
"""
import argparse
import multiprocessing as mp
import os
import time
from pathlib import Path

import numpy as np

from sbev.common import degrade_arg, sb_root_v4

DEV = ["outdoor/fifth", "outdoor/shadyside.central", "bike/ptbreeze.back", "bike/ptbreeze.out"]
CAM_VARIANTS = ["clean"] + [f"{c}_s{l}" for c in ("night", "rain", "snow", "smoke", "mud") for l in (1, 2, 3, 4)]


def groups(root: Path) -> list:
    out = []
    for t in DEV:
        clean = np.load(root / "cache/rows/clean_all" / f"{t}.npy")
        test = np.load(root / "cache/rows/test" / f"{t}.npy")
        for v in CAM_VARIANTS:
            out.append((v, t, clean if v == "clean" else test))
    return sorted(out, key=lambda g: g[0] != "clean")      # the clean groups first: a training run needs them before any test image


def write_group(args) -> str:
    v, t, rows, root = args
    import cv2
    cv2.setNumThreads(1)
    from camnet.data import CamBevSet, TraceFrames
    d = Path(root) / "cache/frames" / v / t
    if (d / "rows.npy").exists():
        assert np.array_equal(np.load(d / "rows.npy"), rows), f"{d}: finished with other rows"
        return f"{v} {t}: finished"
    d.mkdir(parents=True, exist_ok=True)
    ds = CamBevSet({t: TraceFrames(t, need_gt=False)}, [(t, int(r)) for r in rows], degrade=degrade_arg(v))
    arr = np.lib.format.open_memmap(d / "rgb.npy", "w+", np.uint8, (len(rows), 240, 448, 3))
    t0 = time.time()
    for i in range(len(rows)):          # ascending rows, one instance: reproducible
        arr[i] = ds[i][0].permute(1, 2, 0).numpy()
    arr.flush()
    del arr
    tmp = d / f".rows.{os.getpid()}.npy"
    np.save(tmp, rows)
    os.replace(tmp, d / "rows.npy")
    return f"{v} {t}: {len(rows)} in {time.time() - t0:.0f}s"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--jobs", type=int, default=20)
    a = ap.parse_args()
    root = sb_root_v4()
    work = [(v, t, r, str(root)) for v, t, r in groups(root)]
    print(f"{len(work)} groups, {sum(len(w[2]) for w in work)} images", flush=True)
    with mp.get_context("spawn").Pool(a.jobs) as pool:
        for msg in pool.imap_unordered(write_group, work):
            print(msg, flush=True)
    print("V4 FRAMES DONE", flush=True)


if __name__ == "__main__":
    main()
