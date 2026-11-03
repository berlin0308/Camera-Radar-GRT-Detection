"""Export GRT occ2d decoder tokens (the BEV-aligned 1024 x 512 features) with a forward hook, plus a bit-exactness check.

GRT-small occ2d: tokenizer -> encoder tokens [2049, 512] (range-Doppler grid 32 x 64 + readout) -> 1024 BEV queries
(64 azimuth patches x 16 range patches of 16 x 16 cells) -> 4 decoder layers -> decoder tokens [1024, 512] -> a linear
`Unpatch` -> logit [1024, 256]. bev/grt_to_bev.py keeps only the logit; this script keeps the decoder tokens (fp16,
1 MB / frame) next to a copy of the timestamps, and verifies that `unpatch(tokens)` reproduces the model's logit.

  python bev/grt_tokens.py --variant clean --traces outdoor/fifth                       # -> DATA/cache/grt_tokens (the pod's /tmp is wiped on restart)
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
sys.path.insert(0, str(REPO / "bev"))
sys.path.insert(0, str(REPO / "GRT/nrdk/grt"))  # `grt.models.*` targets in the hydra configs

import hydra  # noqa: E402
import numpy as np  # noqa: E402
import optree  # noqa: E402
import torch  # noqa: E402
from nrdk.framework import Result  # noqa: E402
from tqdm import tqdm  # noqa: E402

from export_lidar_bev import build_loader  # noqa: E402
from iq1m_paths import DATA  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--variant", default="clean")
    p.add_argument("--traces", nargs="+", required=True)
    p.add_argument("--ckpt", default=str(DATA / "iq1m-checkpoints/occ2d/small"))
    p.add_argument("--data-root", default=str(DATA / "iq1m"))
    p.add_argument("--out", default=str(DATA / "cache/grt_tokens"))
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--encoder", action="store_true", help="also keep the encoder tokens [2049, 512] (2.1 MB / frame)")
    args = p.parse_args()
    assert args.variant == "clean", "degraded radar variants: wire bev.radar_degraded.DegradedSpectrum as in grt_to_bev.py"

    result = Result(args.ckpt)
    cfg = result.config()
    cfg["meta"]["dataset"] = args.data_root
    cfg["datamodule"]["batch_size"] = args.batch
    cfg["datamodule"]["num_workers"] = args.workers
    transforms = hydra.utils.instantiate(cfg["transforms"])
    model = hydra.utils.instantiate(cfg["lightningmodule"], transforms=transforms)
    model.load_weights(result.best)
    model = model.to(args.device).eval()
    head = model.model.decoder["occ2d"]
    grabbed: dict[str, torch.Tensor] = {}
    head.decoder.register_forward_hook(lambda m, i, o: grabbed.__setitem__("dec", o))
    model.model.encoder.register_forward_hook(lambda m, i, o: grabbed.__setitem__("enc", o))
    commit = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()

    for trace in args.traces:
        out = Path(args.out) / "occ2d_small" / args.variant / trace
        out.mkdir(parents=True, exist_ok=True)
        loader = build_loader(cfg, os.path.join(args.data_root, trace))
        n = len(loader.dataset)
        tok = np.lib.format.open_memmap(out / "tokens.npy", "w+", np.float16, (n, 1024, 512))
        enc = np.lib.format.open_memmap(out / "encoder.npy", "w+", np.float16, (n, 2049, 512)) if args.encoder else None
        ts, i, t0, check = [], 0, time.perf_counter(), None
        with torch.no_grad():
            for batch in tqdm(loader, desc=f"tokens:{trace}"):
                batch = optree.tree_map(lambda x: x.to(args.device), batch)
                logit = model(model.transform(batch))["occ2d"][:, 0]            # [B, 1024, 256]
                d = grabbed["dec"]                                              # [B, 1024, 512]
                b = d.shape[0]
                tok[i:i + b] = d.to(torch.float16).cpu().numpy()
                if enc is not None:
                    enc[i:i + b] = grabbed["enc"].to(torch.float16).cpu().numpy()
                if check is None:  # bit-exactness of the linear unpatch on the stored (fp16) tokens
                    re = head.unpatch(d.to(torch.float16).float())[:, 0, 0, :, :, 0]
                    check = {"max_abs_diff_logit_fp16_tokens": float((re - logit).abs().max()),
                             "occupancy_bits_flipped_fp16": int(((re > 0) != (logit > 0)).sum()),
                             "cells_checked": int(logit.numel())}
                    re32 = head.unpatch(d)[:, 0, 0, :, :, 0]
                    check["max_abs_diff_logit_fp32_tokens"] = float((re32 - logit).abs().max())
                ts.append(batch["meta"]["timestamp"].cpu().numpy() if isinstance(batch, dict) and "meta" in batch else None)
                i += b
        tok.flush()
        if enc is not None:
            enc.flush()
        ts_src = DATA / "cache/radar_bev/clean" / trace / "ts.npy"
        if ts_src.exists():
            ts_arr = np.load(ts_src)
            assert len(ts_arr) == n, (len(ts_arr), n)
            np.save(out / "ts.npy", ts_arr)
        meta = {"ckpt": args.ckpt, "variant": args.variant, "frames": n, "tokens": "decoder output [1024, 512] fp16",
                "bytes_per_frame": 1024 * 512 * 2, "encoder": bool(args.encoder), "check_first_batch": check,
                "seconds": round(time.perf_counter() - t0, 1), "commit": commit}
        json.dump(meta, open(out / "meta.json", "w"), indent=2)
        print(json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()
