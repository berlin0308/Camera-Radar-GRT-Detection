"""Radar-side reliability statistics read from GRT's own input cube (lever A2 route b, 10/13): no model, no classical
chain of ours — the cube is what nrdk's `Spectrum` transform hands the tokenizer, shape
[doppler 64, elevation 2, azimuth 8, range 256, (amplitude, phase)] per frame (AWR1843 virtual array = 8 x 2).

Per frame, on P = amplitude^2 summed over elevation:
  cube_stats.npy  float16 [N, 3, 8, 256]   per (azimuth bin, range bin):
      [0] log10 power (mean over Doppler)             — echo strength, drops under radome loss / rain attenuation
      [1] Doppler entropy / log(64)                   — 1 = noise-like (no coherent return), 0 = one Doppler line
      [2] zero-Doppler fraction                       — share of the energy in the 3 central Doppler bins
  cube_frame.npy  float32 [N, 4]: noise floor (median log10 P over the cube), max log10 P, mean Doppler entropy, ego-
                  motion-free static fraction (mean of [2]); ts.npy copied from the radar cache.
The 8 azimuth bins span the array's unambiguous field of view; a consumer maps them onto the 1024-column polar grid by
broadcast (128 columns per bin). Degraded radar variants use the same I/Q degradation as bev/grt_to_bev.py.

  python bev/radar_cube_stats.py --variant clean --traces outdoor/fifth
  python bev/radar_cube_stats.py --variant mud_s3 --degrade mud:3 --traces outdoor/fifth
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "bev"))
sys.path.insert(0, str(REPO / "GRT/nrdk/grt"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from nrdk.framework import Result  # noqa: E402
from tqdm import tqdm  # noqa: E402

from export_lidar_bev import build_loader  # noqa: E402
from iq1m_paths import DATA  # noqa: E402

CENTRAL = 1  # +-1 Doppler bins around zero count as "zero Doppler"


def stats(spec: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """spec [B, 1, 64, 2, 8, 256, 2] -> ([B, 3, 8, 256] cell stats, [B, 4] frame stats)."""
    x = spec[:, 0].float()                                      # [B, 64, 2, 8, 256, 2]
    # last axis = (amplitude, phase in [0, 2 pi]) (measured 10/13: ch0 > 0, ch1 in [0, 6.283]); P = amplitude^2.
    # Guard: if ch1 ever leaves [0, 2 pi] the layout changed to (real, imag) and P = re^2 + im^2.
    if float(x[..., 1].min()) >= -1e-3 and float(x[..., 1].max()) <= 2 * math.pi + 1e-3 and bool((x[..., 0] >= 0).all()):
        p = x[..., 0] ** 2
    else:
        p = x[..., 0] ** 2 + x[..., 1] ** 2
    p = p.sum(2)                                                # elevation summed -> [B, 64, 8, 256]
    tot = p.sum(1).clamp_min(1e-12)                            # [B, 8, 256]
    logp = torch.log10(tot / p.shape[1] + 1e-12)
    q = p / tot[:, None]
    ent = -(q * torch.log(q.clamp_min(1e-12))).sum(1) / math.log(p.shape[1])
    c = p.shape[1] // 2
    zero = p[:, c - CENTRAL:c + CENTRAL + 1].sum(1) / tot
    cell = torch.stack([logp, ent, zero], 1)
    flat = logp.flatten(1)
    frame = torch.stack([flat.median(1).values, flat.max(1).values, ent.flatten(1).mean(1), zero.flatten(1).mean(1)], 1)
    return cell, frame


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--variant", required=True)
    p.add_argument("--traces", nargs="+", required=True)
    p.add_argument("--degrade", help="condition:level as in bev/grt_to_bev.py (I/Q degraded before the spectrum)")
    p.add_argument("--ckpt", default=str(DATA / "iq1m-checkpoints/occ2d/small"))
    p.add_argument("--data-root", default=str(DATA / "iq1m"))
    p.add_argument("--out", default=str(DATA / "cache/radar_bev"))
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    cfg = Result(args.ckpt).config()
    cfg["meta"]["dataset"] = args.data_root
    cfg["datamodule"]["batch_size"] = args.batch
    cfg["datamodule"]["num_workers"] = args.workers
    if args.degrade:
        rsp = cfg["transforms"]["sample"]["rsp"]["transform"]
        assert rsp["_target_"] == "nrdk.roverd.Spectrum", rsp["_target_"]
        rsp["_target_"] = "bev.radar_degraded.DegradedSpectrum"
        rsp["condition"], rsp["level"] = args.degrade.split(":")[0], int(args.degrade.split(":")[1])
    for trace in args.traces:
        out = Path(args.out) / args.variant / trace
        out.mkdir(parents=True, exist_ok=True)
        if (out / "cube_stats.npy").exists() and (out / "cube_frame.npy").exists():
            print(f"{trace}: done already, skipping")
            continue
        loader = build_loader(cfg, os.path.join(args.data_root, trace))
        n = len(loader.dataset)
        cell = np.lib.format.open_memmap(out / "cube_stats.tmp.npy", "w+", np.float16, (n, 3, 8, 256))
        frame = np.zeros((n, 4), np.float32)
        i, t0, checked = 0, time.perf_counter(), False
        for b in tqdm(loader, desc=f"cube:{args.variant}:{trace}"):
            spec = b["spectrum"].spectrum
            if not checked:
                a, ph = spec[..., 0], spec[..., 1]
                print("last axis:", "(amplitude, phase)" if float(a.min()) >= 0 and float(ph.min()) >= -1e-3 and float(ph.max()) <= 2 * math.pi + 1e-3 else "(real, imag)",
                      "| ch0 min/max", float(a.min()), float(a.max()), "| ch1 min/max", float(ph.min()), float(ph.max()), flush=True)
                checked = True
            c, f = stats(spec)
            k = c.shape[0]
            cell[i:i + k] = c.to(torch.float16).numpy()
            frame[i:i + k] = f.numpy()
            i += k
        cell.flush()
        del cell
        (out / "cube_stats.tmp.npy").replace(out / "cube_stats.npy")
        np.save(out / "cube_frame.npy", frame)
        ts = DATA / "cache/radar_bev/clean" / trace / "ts.npy"
        if ts.exists() and not (out / "ts.npy").exists():
            np.save(out / "ts.npy", np.load(ts))
        meta = {"variant": args.variant, "degrade": args.degrade, "frames": n, "seconds": round(time.perf_counter() - t0),
                "frame_stats_mean": frame.mean(0).round(4).tolist(), "layout": "cube_stats [N,3,8,256]: log10 power, Doppler entropy, zero-Doppler fraction"}
        json.dump(meta, open(out / "cube_meta.json", "w"), indent=2)
        print(json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
