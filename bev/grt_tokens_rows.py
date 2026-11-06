"""GRT occ2d decoder tokens for chosen rows of a trace, under a radar degradation (T2 scale-up, 10/15).

Like bev/grt_tokens.py, but (1) only the rows listed in `<rows-dir>/<trace>/<variant>.npy` (row = index into the
data root's GT frames, i.e. cache/lidar_bev/clean/<trace>/ts.npy), (2) the raw I/Q is degraded before GRT exactly as
bev/grt_to_bev.py --degrade does, (3) the output is compact: tokens.npy [len(rows), 1024, 512] fp16 + rows.npy, and
(4) GRT's own per-frame Chamfer at logit 0 vs the clean LiDAR GT (chamfer0.npy, metres, ±56°) is kept: on GRT's
training traces vs its held-out traces this measures how much better GRT looks on data it was trained on.
Output: DATA/cache/grt_tokens/occ2d_small/scale/<variant>/<trace>/. Finished outputs (meta.json) are skipped.

  python bev/grt_tokens_rows.py --variant rain_s2 --rows-dir DATA/cache/t2_scale/rows --traces outdoor/baum ...
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "bev"))
sys.path.insert(0, str(REPO / "GRT/nrdk/grt"))

import hydra  # noqa: E402
import numpy as np  # noqa: E402
import optree  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402
from abstract_dataloader.generic import DatasetMeta  # noqa: E402
from nrdk.framework import Result  # noqa: E402
from torch.utils.data import Subset  # noqa: E402

from fusion.dev_split import refuse_final  # noqa: E402
from iq1m_paths import DATA, STRIDE  # noqa: E402

RES = 0.08737720774357578
FOV = yaml.safe_load(open(REPO / "configs/fov.yaml"))
FOVM = torch.from_numpy((np.linspace(-90, 90, 1024) >= FOV["az_min"]) & (np.linspace(-90, 90, 1024) <= FOV["az_max"]))


def load_grt(variant: str, device: str, batch: int, workers: int):
    """GRT-small occ2d with the I/Q degradation of `variant` ("clean", "rain_s2", ...) and a hook on the decoder."""
    r = Result(str(DATA / "iq1m-checkpoints/occ2d/small"))
    cfg = r.config()
    cfg["meta"]["dataset"] = str(DATA / "iq1m")
    cfg["datamodule"]["batch_size"] = batch
    cfg["datamodule"]["num_workers"] = workers
    if variant != "clean":
        rsp = cfg["transforms"]["sample"]["rsp"]["transform"]
        assert rsp["_target_"] == "nrdk.roverd.Spectrum", rsp["_target_"]
        cond, lvl = variant.rsplit("_s", 1)
        rsp["_target_"] = "bev.radar_degraded.DegradedSpectrum"
        rsp["condition"], rsp["level"] = cond, int(lvl)
    transforms = hydra.utils.instantiate(cfg["transforms"])
    model = hydra.utils.instantiate(cfg["lightningmodule"], transforms=transforms)
    model.load_weights(r.best)
    model = model.to(device).eval()
    grabbed: dict = {}
    model.model.decoder["occ2d"].decoder.register_forward_hook(lambda m, i, o: grabbed.__setitem__("dec", o))
    return cfg, model, grabbed


def rows_loader(cfg, trace: str, rows: np.ndarray):
    """GRT's test loader over the given GT rows of `trace` (rows index the STRIDE-subsampled dataset)."""
    refuse_final(trace)
    transforms = hydra.utils.instantiate(cfg["transforms"])
    datamodule = hydra.utils.instantiate(cfg["datamodule"], transforms=transforms)
    ds = hydra.utils.instantiate(cfg["datamodule"]["dataset"])(paths=[os.path.join(cfg["meta"]["dataset"], trace)])
    n = len(range(0, len(ds), STRIDE))
    ds = Subset(ds, [int(i) * STRIDE for i in rows])
    return datamodule.dataloader(DatasetMeta(ds, meta={"train": False, "split": "test"}), mode="test"), n


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--variant", required=True, help="clean or <condition>_s<level>")
    p.add_argument("--rows-dir", required=True)
    p.add_argument("--out", default=None, help="token cache root (default DATA/cache/grt_tokens/occ2d_small/scale)")
    p.add_argument("--traces", nargs="+", required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    from eval.polar_chamfer import PolarChamfer2D
    metric = PolarChamfer2D(mode="chamfer")
    cfg, model, grabbed = load_grt(args.variant, args.device, args.batch, args.workers)
    for trace in args.traces:
        rf = Path(args.rows_dir) / trace / f"{args.variant}.npy"
        out = Path(args.out or DATA / "cache/grt_tokens/occ2d_small/scale") / args.variant / trace
        if not rf.exists() or (out / "meta.json").exists():
            continue
        rows = np.load(rf)
        gt_all = np.load(DATA / "cache/lidar_bev/clean" / trace / "occ.npy", mmap_mode="r")
        loader, n = rows_loader(cfg, trace, rows)
        assert n == len(gt_all), (trace, n, len(gt_all))
        out.mkdir(parents=True, exist_ok=True)
        tok = np.lib.format.open_memmap(out / "tokens.npy", "w+", np.float16, (len(rows), 1024, 512))
        ch = np.zeros(len(rows), np.float32)
        i, t0 = 0, time.perf_counter()
        with torch.no_grad():
            for batch in loader:
                batch = optree.tree_map(lambda x: x.to(args.device), batch)
                logit = model(model.transform(batch))["occ2d"][:, 0]
                d = grabbed["dec"]
                b = d.shape[0]
                tok[i:i + b] = d.to(torch.float16).cpu().numpy()
                g = torch.from_numpy(np.unpackbits(np.asarray(gt_all[rows[i:i + b]]), axis=-1, count=256).astype(bool)).to(args.device)
                fov = FOVM.to(args.device)[None, :, None]
                ch[i:i + b] = metric((logit > 0) & fov, g & fov).cpu().numpy() * RES
                i += b
        assert i == len(rows), (trace, i, len(rows))
        tok.flush()
        np.save(out / "rows.npy", rows)
        np.save(out / "chamfer0.npy", ch)
        json.dump({"variant": args.variant, "trace": trace, "frames": int(len(rows)), "grt_chamfer0_mean_m": float(ch.mean()),
                   "seconds": round(time.perf_counter() - t0, 1)}, open(out / "meta.json", "w"), indent=2)
        print(f"{args.variant} {trace}: {len(rows)} rows, GRT chamfer@0 {ch.mean():.3f} m, {time.perf_counter() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
