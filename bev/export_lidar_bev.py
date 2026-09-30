"""Export LiDAR polar BEV (GT or corrupted L) for I/Q-1M traces, frame-aligned with GRT eval.

Uses the GRT `occ2d` checkpoint's own hydra config and test dataloader, so frames and
timestamps line up 1:1 with `evaluate.py` outputs. Only the `occ2d` sample transform is
swapped for `bev.lidar_to_bev.CorruptedOccupancy2D`; the model is never run (CPU only).

Output per trace, under `<out>/<variant>/<trace>/`:
  occ.npy   uint8 [N, 1024, 32]  np.packbits of the bool [N, 1024 az, 256 range] map (range axis)
  ts.npy    float64 [N]          radar reference timestamps (== GRT `meta/spectrum/ts`)
  lidar_ts.npy float64 [N]       timestamp of the LiDAR scan used (within the sync margin)
  meta.json variant, corruption, config, commit

Usage:
  python bev/export_lidar_bev.py --variant clean --traces outdoor/fifth
  python bev/export_lidar_bev.py --variant beam_dropout_x2 --corruption beam_dropout --keep-every 2 \
      --traces outdoor/fifth outdoor/shadyside.central outdoor/shadyside.west
  python bev/export_lidar_bev.py --variant sector45 --corruption sector_occlusion --sector-deg 45 --traces ...
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import hydra  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402
from abstract_dataloader.generic import DatasetMeta  # noqa: E402
from nrdk.framework import Result  # noqa: E402
from torch.utils.data import Subset  # noqa: E402
from tqdm import tqdm  # noqa: E402

from iq1m_paths import DATA, STRIDE  # noqa: E402  (IQ1M_DATA / IQ1M_STRIDE, see iq1m_paths.py)


def build_loader(cfg, trace_path: str):
    transforms = hydra.utils.instantiate(cfg["transforms"])
    datamodule = hydra.utils.instantiate(cfg["datamodule"], transforms=transforms)
    dataset = hydra.utils.instantiate(cfg["datamodule"]["dataset"])(paths=[trace_path])
    if STRIDE > 1:  # every STRIDE-th frame, in order (the subset data root)
        dataset = Subset(dataset, range(0, len(dataset), STRIDE))
    dataset = DatasetMeta(dataset, meta={"train": False, "split": "test"})
    return datamodule.dataloader(dataset, mode="test")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--variant", required=True, help="output folder name, e.g. clean")
    p.add_argument("--corruption", default="none",
                   choices=["none", "beam_dropout", "full_dropout", "sector_occlusion", "weather"])
    p.add_argument("--degrade", help="condition:level from configs/degradation.yaml, e.g. rain:3 "
                   "(sets --corruption; mud = sector occlusion of that level's width)")
    p.add_argument("--keep-every", type=int, default=2)
    p.add_argument("--sector-deg", type=float, default=45.0, help="occluded sector width")
    p.add_argument("--sector-center", type=float, nargs=2, default=[-42.0, 42.0],
                   help="range for the sector centre, degrees (default: provisional FOV)")
    p.add_argument("--traces", nargs="+", required=True, help="e.g. outdoor/fifth")
    p.add_argument("--ckpt", default=str(DATA / "iq1m-checkpoints/occ2d/small"))
    p.add_argument("--data-root", default=str(DATA / "iq1m"))
    p.add_argument("--out", default=str(DATA / "cache/lidar_bev"))
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--workers", type=int, default=16)
    args = p.parse_args()
    condition, level = None, 0
    if args.degrade:
        condition, level = args.degrade.split(":")[0], int(args.degrade.split(":")[1])
        if condition == "mud":
            widths = yaml.safe_load(open(REPO / "configs/degradation.yaml"))["lidar"]["mud"]["sector_deg"]
            args.corruption, args.sector_deg = "sector_occlusion", float(widths[level - 1])
        else:
            args.corruption = "weather"

    cfg = Result(args.ckpt).config()
    cfg["meta"]["dataset"] = args.data_root
    cfg["datamodule"]["batch_size"] = args.batch
    cfg["datamodule"]["num_workers"] = args.workers
    occ = cfg["transforms"]["sample"]["occ2d"]["transform"]
    assert occ["_target_"] == "nrdk.roverd.Occupancy2D", occ["_target_"]
    occ["_target_"] = "bev.lidar_to_bev.CorruptedOccupancy2D"
    occ["corruption"] = args.corruption
    occ["keep_every"] = args.keep_every
    occ["sector_deg"] = args.sector_deg
    occ["sector_center"] = list(args.sector_center)
    occ["condition"], occ["level"] = condition, level
    commit = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"],
                            capture_output=True, text=True).stdout.strip()

    for trace in args.traces:
        out = Path(args.out) / args.variant / trace
        if (out / "ts.npy").exists() and (out / "meta.json").exists():
            print(f"{trace}: {out} is finished, skipping")
            continue
        out.mkdir(parents=True, exist_ok=True)
        start = time.perf_counter()
        loader = build_loader(cfg, os.path.join(args.data_root, trace))
        ts, lidar_ts = [], []
        with open(out / "occ.bin", "wb") as f:
            for batch in tqdm(loader, desc=f"{args.variant}:{trace}"):
                occ2d = batch["occ2d"].occupancy[:, 0].numpy()  # [B, 1024, 256] bool
                f.write(np.packbits(occ2d, axis=-1).tobytes())
                ts.append(batch["spectrum"].timestamps[:, 0].numpy())
                lidar_ts.append(batch["occ2d"].timestamps[:, 0].numpy())
        ts = np.concatenate(ts)
        packed = np.fromfile(out / "occ.bin", dtype=np.uint8).reshape(len(ts), 1024, 32)
        np.save(out / "occ.npy", packed)
        (out / "occ.bin").unlink()
        np.save(out / "ts.npy", ts)
        np.save(out / "lidar_ts.npy", np.concatenate(lidar_ts))
        json.dump({
            "variant": args.variant, "corruption": args.corruption,
            "keep_every": args.keep_every, "sector_deg": args.sector_deg,
            "sector_center": args.sector_center, "trace": trace, "frames": len(ts),
            "degrade": args.degrade, "stride": STRIDE,
            "occ2d_transform": {k: v for k, v in occ.items()},
            "ckpt": args.ckpt, "commit": commit,
        }, open(out / "meta.json", "w"), indent=2, default=str)
        print(f"{trace}: {len(ts)} frames in {time.perf_counter() - start:.0f}s -> {out}")


if __name__ == "__main__":
    main()
