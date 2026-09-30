"""Build a data root that holds every k-th GT frame of the existing caches (default k = 4).

  python scripts/make_subset_root.py --stride 4 --root /home/nas/Personal/Berlin/data_s4

Creates <root>/{cache,results,logs,figures,queue}/ and symlinks <root>/{iq1m,iq1m-checkpoints,
checkpoints,hf} to the full data root. For every cache directory listed in CACHES that exists in
the full root, arrays whose first axis is the frame axis are sliced [::k] (occ / prob / ts /
lidar_ts / depth / scale / ...); json files are copied with a "subset" note. The detector cache
(cache/det) is indexed by LiDAR frame, not by GT row, so it is symlinked as is.
Idempotent: a directory whose ts.npy already exists in the subset root is skipped.
"""
import argparse
import json
import os
import shutil
from pathlib import Path

import numpy as np

FULL = Path("/home/nas/Personal/Berlin/data")
TRACES = ["outdoor/fifth", "outdoor/shadyside.central", "outdoor/shadyside.west",
          "bike/edgewood.back", "bike/edgewood.out", "bike/ptbreeze.back", "bike/ptbreeze.out"]
# cache dir (relative to cache/) -> new name in the subset root
CACHES = {
    "lidar_bev/clean": "lidar_bev/clean",
    "lidar_bev/sector30": "lidar_bev/sector30",
    "lidar_bev/sector60": "lidar_bev/sector60",
    "lidar_bev/full_dropout": "lidar_bev/full_dropout",
    "radar_bev/clean": "radar_bev/clean",
    "radar_bev/cfar": "radar_bev/cfar",
    "camera_depth/depth_pro": "camera_depth/clean",  # the camera variant is named by condition here
    "camera_bev/depth_pro": "camera_bev/clean_assumed_extrinsics",
}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--stride", type=int, default=4)
    p.add_argument("--root", default="/home/nas/Personal/Berlin/data_s4")
    args = p.parse_args()
    root = Path(args.root)
    for d in ("cache", "results", "logs", "figures", "queue"):
        (root / d).mkdir(parents=True, exist_ok=True)
    for link in ("iq1m", "iq1m-checkpoints", "checkpoints", "hf"):
        if not (root / link).exists():
            os.symlink(FULL / link, root / link)
    if not (root / "cache/det").exists():
        os.symlink(FULL / "cache/det", root / "cache/det")

    for src_name, dst_name in CACHES.items():
        for t in TRACES:
            src, dst = FULL / "cache" / src_name / t, root / "cache" / dst_name / t
            if not (src / "ts.npy").exists() or (dst / "ts.npy").exists():
                continue
            n = len(np.load(src / "ts.npy"))
            dst.mkdir(parents=True, exist_ok=True)
            for f in sorted(src.iterdir()):
                if f.suffix == ".npy" and f.name != "ts.npy":
                    a = np.load(f, mmap_mode="r")
                    if a.shape[:1] == (n,):
                        np.save(dst / f.name, np.ascontiguousarray(a[::args.stride]))
                elif f.suffix == ".json":
                    meta = json.load(open(f))
                    meta["subset"] = {"stride": args.stride, "of": str(src)}
                    json.dump(meta, open(dst / f.name, "w"), indent=2)
            np.save(dst / "ts.npy", np.load(src / "ts.npy")[::args.stride])  # last = finished
            print(f"{src_name}/{t}: {n} -> {len(range(0, n, args.stride))} frames", flush=True)
    shutil.copy(__file__, root / "queue" / "make_subset_root.py")


if __name__ == "__main__":
    main()
