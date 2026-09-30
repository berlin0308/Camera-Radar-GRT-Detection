"""Run GRT `occ2d` and export R's polar BEV occupancy (logit > 0), frame-aligned with the GT cache.

Why not reuse `evaluate.py`'s saved `bev` channel: it stores uint8(sigmoid * 255), and
thresholding that is not exactly `logit > 0`. Chamfer is sensitive to a few isolated cells,
so the quantised map is off by up to ~14 bins on single frames (0.2% on the trace mean).
Thresholding the logits here reproduces GRT's own metric exactly.

Output per trace, under `<out>/<variant>/<trace>/` (same layout as `bev/export_lidar_bev.py`):
  occ.npy   uint8 [N, 1024, 32]  packbits of (logit > 0), range axis
  prob.npy  uint8 [N, 1024, 256] sigmoid * 255 (fusion input; not used for the metric)
  ts.npy    float64 [N]          radar timestamps
  meta.json

Usage:
  python bev/grt_to_bev.py --variant clean --traces outdoor/fifth outdoor/shadyside.central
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
sys.path.insert(0, str(REPO / "GRT/nrdk/grt"))  # GRT model classes (`grt.models`)

import hydra  # noqa: E402
import numpy as np  # noqa: E402
import optree  # noqa: E402
import torch  # noqa: E402
from nrdk.framework import Result  # noqa: E402
from tqdm import tqdm  # noqa: E402

from bev.export_lidar_bev import DATA, build_loader  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--variant", required=True, help="radar input condition, e.g. clean")
    p.add_argument("--traces", nargs="+", required=True)
    p.add_argument("--ckpt", default=str(DATA / "iq1m-checkpoints/occ2d/small"))
    p.add_argument("--data-root", default=str(DATA / "iq1m"))
    p.add_argument("--out", default=str(DATA / "cache/radar_bev"))
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--degrade", help="condition:level from configs/degradation.yaml, e.g. rain:3 "
                   "(raw I/Q is degraded before GRT, bev/radar_degraded.py)")
    args = p.parse_args()

    result = Result(args.ckpt)
    cfg = result.config()
    cfg["meta"]["dataset"] = args.data_root
    cfg["datamodule"]["batch_size"] = args.batch
    cfg["datamodule"]["num_workers"] = args.workers
    degradation = None
    if args.degrade:
        rsp = cfg["transforms"]["sample"]["rsp"]["transform"]
        assert rsp["_target_"] == "nrdk.roverd.Spectrum", rsp["_target_"]
        rsp["_target_"] = "bev.radar_degraded.DegradedSpectrum"
        rsp["condition"], rsp["level"] = args.degrade.split(":")[0], int(args.degrade.split(":")[1])
        from augment.radar_degrade import RadarDegradation
        degradation = RadarDegradation(rsp["condition"], rsp["level"]).summary(0.0873772)
    transforms = hydra.utils.instantiate(cfg["transforms"])
    model = hydra.utils.instantiate(cfg["lightningmodule"], transforms=transforms)
    model.load_weights(result.best)
    model = model.to(args.device).eval()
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
        n = len(loader.dataset)
        occ = np.lib.format.open_memmap(out / "occ.npy", "w+", np.uint8, (n, 1024, 32))
        prob = np.lib.format.open_memmap(out / "prob.npy", "w+", np.uint8, (n, 1024, 256))
        ts, i = [], 0
        with torch.no_grad():
            for batch in tqdm(loader, desc=f"R:{args.variant}:{trace}"):
                batch = optree.tree_map(lambda x: x.to(args.device), batch)
                logit = model(model.transform(batch))["occ2d"][:, 0]  # [B, 1024, 256]
                b = logit.shape[0]
                occ[i:i + b] = np.packbits((logit > 0).cpu().numpy(), axis=-1)
                prob[i:i + b] = (torch.sigmoid(logit) * 255).to(torch.uint8).cpu().numpy()
                ts.append(batch["spectrum"].timestamps[:, 0].cpu().numpy())
                i += b
        assert i == n, (i, n)
        occ.flush(); prob.flush()
        ts = np.concatenate(ts)
        np.save(out / "ts.npy", ts)
        json.dump({"variant": args.variant, "trace": trace, "frames": len(ts),
                   "degrade": args.degrade, "degradation": degradation,
                   "ckpt": args.ckpt, "checkpoint_file": result.best, "commit": commit},
                  open(out / "meta.json", "w"), indent=2)
        print(f"{trace}: {len(ts)} frames in {time.perf_counter() - start:.0f}s -> {out}")


if __name__ == "__main__":
    main()
