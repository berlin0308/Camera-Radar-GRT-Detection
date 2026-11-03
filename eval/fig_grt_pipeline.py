"""One frame through GRT occ2d-small, stage by stage, as small images for the Notebook deck (10/14).

Hooks: tokenizer (SpectrumTokenizer) -> encoder -> head.query (BasisChange: readout token tiled + sinusoid) ->
head.decoder (4 cross-attention layers) -> unpatch -> logit. Each stage is drawn as an image: the range-Doppler
magnitude of the input cube, the range-azimuth power from the antenna array alone, PCA-1 of the encoder tokens on the
32 x 64 (Doppler x range) patch grid, PCA-1 of the 1024 BEV queries and of the decoder tokens on the 64 x 16
(azimuth x range) grid, the probability map, and for the same frame the camera BEV and the LiDAR GT. Writes
figures/sweep/grt_pipeline/<trace>_<frame>/*.png and a stats.json (shapes, speed, PCA variance).

  CUDA_VISIBLE_DEVICES=0 JAXTYPING_DISABLE=1 python eval/fig_grt_pipeline.py --trace outdoor/fifth --frame 2000
"""
import argparse
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "bev"))
sys.path.insert(0, str(REPO / "GRT/nrdk/grt"))

import hydra  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import optree  # noqa: E402
import torch  # noqa: E402
from nrdk.framework import Result  # noqa: E402

from export_lidar_bev import build_loader  # noqa: E402
from iq1m_paths import DATA  # noqa: E402


def pca1(x: np.ndarray) -> tuple[np.ndarray, float]:
    """First principal component scores of rows of x, and its share of variance."""
    x = x.astype(np.float64) - x.mean(0)
    u, s, _ = np.linalg.svd(x, full_matrices=False)
    return u[:, 0] * s[0], float(s[0] ** 2 / (s ** 2).sum())


def save(img: np.ndarray, path: Path, cmap: str, extent=None, aspect="auto", vmin=None, vmax=None) -> None:
    h, w = img.shape
    fig = plt.figure(figsize=(4.0, 3.0), dpi=120)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(img, cmap=cmap, aspect=aspect, origin="lower", interpolation="nearest", vmin=vmin, vmax=vmax)
    ax.set_axis_off()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--trace", default="outdoor/fifth")
    p.add_argument("--frame", type=int, default=2000)
    p.add_argument("--ckpt", default=str(DATA / "iq1m-checkpoints/occ2d/small"))
    p.add_argument("--out", default=str(DATA / "figures/sweep/grt_pipeline"))
    args = p.parse_args()
    out = Path(args.out) / f"{args.trace.replace('/', '_')}_{args.frame}"
    out.mkdir(parents=True, exist_ok=True)

    result = Result(args.ckpt)
    cfg = result.config()
    cfg["meta"]["dataset"] = str(DATA / "iq1m")
    cfg["datamodule"]["batch_size"] = 32
    cfg["datamodule"]["num_workers"] = 8
    model = hydra.utils.instantiate(cfg["lightningmodule"], transforms=hydra.utils.instantiate(cfg["transforms"]))
    model.load_weights(result.best)
    model = model.to("cuda:0").eval()
    head = model.model.decoder["occ2d"]
    tokenizer = next(m for m in model.modules() if type(m).__name__ == "SpectrumTokenizer")
    g: dict[str, torch.Tensor] = {}
    tokenizer.register_forward_hook(lambda m, i, o: g.__setitem__("tok", o))
    model.model.encoder.register_forward_hook(lambda m, i, o: g.__setitem__("enc", o))
    head.query.register_forward_hook(lambda m, i, o: g.__setitem__("query", o))
    head.decoder.register_forward_hook(lambda m, i, o: g.__setitem__("dec", o))
    print("children:", [n for n, _ in model.model.named_children()], "| head:", [n for n, _ in head.named_children()], flush=True)

    loader = build_loader(cfg, os.path.join(str(DATA / "iq1m"), args.trace))
    i0 = 0
    with torch.no_grad():
        for batch in loader:
            b = batch["spectrum"].spectrum.shape[0]
            if i0 + b > args.frame:
                k = args.frame - i0
                batch = optree.tree_map(lambda x: x.to("cuda:0"), batch)
                logit = model(model.transform(batch))["occ2d"][k, 0].float().cpu().numpy()      # [1024, 256]
                spec = batch["spectrum"].spectrum[k].float().cpu().numpy()                        # [1, 64, 2, 8, 256, 2]
                tok, enc, qry, dec = (g[n][k].float().cpu().numpy() for n in ("tok", "enc", "query", "dec"))
                break
            i0 += b

    amp = spec[0, ..., 0]                                   # [64 dop, 2 el, 8 az, 256 rng]
    power = amp ** 2
    rd = np.log10(power.sum((1, 2)) + 1e-9)                 # [64, 256]
    ra = np.log10(power.sum((0, 1)) + 1e-9)                 # [8, 256]
    enc_pc, enc_var = pca1(enc[:-1])                        # 2048 patch tokens (readout dropped)
    qry_pc, qry_var = pca1(qry)
    dec_pc, dec_var = pca1(dec)
    prob = 1 / (1 + np.exp(-logit))
    ts = np.load(DATA / "cache/radar_bev/clean" / args.trace / "ts.npy")
    gt = np.unpackbits(np.load(DATA / "cache/lidar_bev/clean" / args.trace / "occ.npy", mmap_mode="r")[args.frame], axis=-1, count=256)
    cam_dir = DATA / "cache/camera_bev/tc_clean" / args.trace
    cam = (np.load(cam_dir / "prob.npy", mmap_mode="r")[args.frame].astype(np.float32) / 255 if (cam_dir / "prob.npy").exists()
           else np.unpackbits(np.load(cam_dir / "occ.npy", mmap_mode="r")[args.frame], axis=-1, count=256).astype(np.float32))
    speed = float(np.load(DATA / "cache/radar_bev/clean" / args.trace / "speed.npy")[args.frame])

    save(rd, out / "p1_rd.png", "magma")
    save(np.repeat(ra, 8, axis=0), out / "p1b_ra.png", "magma")
    save(enc_pc.reshape(32, 64), out / "p2_enc.png", "cividis")
    save(qry_pc.reshape(64, 16), out / "p3_query.png", "cividis")
    save(dec_pc.reshape(64, 16), out / "p4_dec.png", "cividis")
    save(prob, out / "p5_prob.png", "gray_r", vmin=0, vmax=1)
    save(cam, out / "p6_cam.png", "gray_r", vmin=0, vmax=1)
    save(gt.astype(np.float32), out / "p7_lidar.png", "gray_r", vmin=0, vmax=1)
    stats = {"trace": args.trace, "frame": args.frame, "t_s": float(ts[args.frame] - ts[0]), "speed_m_s": speed,
             "spectrum": list(spec.shape), "tokenizer": list(tok.shape), "encoder": list(enc.shape), "query": list(qry.shape),
             "decoder": list(dec.shape), "logit": list(logit.shape), "pca1_var": {"encoder": enc_var, "query": qry_var, "decoder": dec_var},
             "readout_token_norm": float(np.linalg.norm(enc[-1])), "query_minus_readout_norm_mean": float(np.linalg.norm(qry - enc[-1][None], axis=1).mean()),
             "rd_db_range": [float(rd.min()), float(rd.max())], "occupied_cells": int((prob > 0.5).sum()), "gt_cells": int(gt.sum())}
    json.dump(stats, open(out / "stats.json", "w"), indent=2)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
