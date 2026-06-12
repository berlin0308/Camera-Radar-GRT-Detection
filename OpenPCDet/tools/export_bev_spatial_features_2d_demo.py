#!/usr/bin/env python3
"""
Offline export of spatial_features_2d heatmaps (channel-mean, jet colormap) for demos.

Loads a checkpoint and runs up to backbone_2d for view-1 (full eval forward hook) and
optionally view-2 from bev_align_* keys (same convention as training).

L_align uses GAP+MLP on spatial_features_2d; this script visualizes the same tensor before the projector.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import _init_path  # noqa: F401
import numpy as np
import torch
from torch.utils.data import DataLoader, SequentialSampler

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pcdet.config import cfg, cfg_from_list, cfg_from_yaml_file
from pcdet.datasets import __all__ as DATASET_CLASSES
from pcdet.models import build_network, load_data_to_gpu
from pcdet.utils import common_utils


def build_second_view_batch(batch_dict):
    """Mirror BevFusion._build_bev_align_second_view_batch (avoid importing detector graph)."""
    out = {}
    if "batch_size" in batch_dict:
        out["batch_size"] = batch_dict["batch_size"]
    for k, v in batch_dict.items():
        if k.startswith("bev_align_") and k != "bev_align_has_view2":
            out[k[len("bev_align_") :]] = v
    for k in ("metadata", "frame_id", "use_lead_xyz", "domain"):
        if k in batch_dict and k not in out:
            out[k] = batch_dict[k]
    return out


def _unwrap(model):
    return model.module if isinstance(model, torch.nn.parallel.DistributedDataParallel) else model


def _save_heatmap_chw(path: Path, chw: np.ndarray):
    """chw: (C, H, W) float."""
    m = chw.mean(axis=0)
    m = (m - m.min()) / (m.max() - m.min() + 1e-8)
    plt.imsave(str(path), m, cmap="jet", vmin=0.0, vmax=1.0)


def _gap_channel_cosine(t1: torch.Tensor, t2: torch.Tensor) -> float:
    """Cosine similarity of per-channel spatial means (cheap proxy for GAP features, no MLP)."""
    z1 = t1.float().mean(dim=(2, 3)).flatten()
    z2 = t2.float().mean(dim=(2, 3)).flatten()
    z1 = torch.nn.functional.normalize(z1, dim=0, eps=1e-6)
    z2 = torch.nn.functional.normalize(z2, dim=0, eps=1e-6)
    return float((z1 * z2).sum().item())


def parse_config():
    parser = argparse.ArgumentParser(description="Export spatial_features_2d heatmaps")
    parser.add_argument("--cfg_file", type=str, required=True)
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--out_dir", type=str, required=True)
    parser.add_argument("--sample_index", type=int, default=0, help="Index into SequentialSampler order")
    parser.add_argument(
        "--dual_view",
        action="store_true",
        help="Set BEV_ALIGN_DUAL_PREPARE on a copy of DATA_CONFIG (requires training=True dataset)",
    )
    parser.add_argument(
        "--with_align_projector",
        action="store_true",
        help="Instantiate MODEL.BEV_SPATIAL_ALIGN so ckpt projector weights load (for z cosine like training)",
    )
    parser.add_argument("--set", dest="set_cfgs", default=None, nargs=argparse.REMAINDER)
    args = parser.parse_args()

    cfg_from_yaml_file(args.cfg_file, cfg)
    cfg.TAG = Path(args.cfg_file).stem
    cfg.EXP_GROUP_PATH = "/".join(args.cfg_file.split("/")[1:-1])
    if args.set_cfgs is not None:
        cfg_from_list(args.set_cfgs, cfg)
    return args


def main():
    args = parse_config()
    log_file = Path(args.out_dir) / "export_bev_demo.log"
    log_file.parent.mkdir(parents=True, exist_ok=True)
    logger = common_utils.create_logger(str(log_file), rank=0)

    if args.with_align_projector:
        from easydict import EasyDict

        if "BEV_SPATIAL_ALIGN" not in cfg.MODEL:
            cfg.MODEL.BEV_SPATIAL_ALIGN = EasyDict()
        cfg.MODEL.BEV_SPATIAL_ALIGN.ENABLED = True
        cfg.MODEL.BEV_SPATIAL_ALIGN.LAMBDA = float(cfg.MODEL.BEV_SPATIAL_ALIGN.get("LAMBDA", 0.1))
        cfg.MODEL.BEV_SPATIAL_ALIGN.PROJ_DIM = int(cfg.MODEL.BEV_SPATIAL_ALIGN.get("PROJ_DIM", 128))

    dataset_cfg = copy.deepcopy(cfg.DATA_CONFIG)
    if args.dual_view:
        dataset_cfg.BEV_ALIGN_DUAL_PREPARE = True

    ds_type = dataset_cfg.DATASET
    if ds_type not in DATASET_CLASSES:
        logger.error("Unknown DATASET %s" % ds_type)
        sys.exit(1)

    dataset = DATASET_CLASSES[ds_type](
        dataset_cfg=dataset_cfg,
        class_names=cfg.CLASS_NAMES,
        training=True,
        logger=logger,
    )
    if args.sample_index < 0 or args.sample_index >= len(dataset):
        logger.error("sample_index %d out of range [0, %d)" % (args.sample_index, len(dataset)))
        sys.exit(1)

    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
        collate_fn=dataset.collate_batch,
        sampler=SequentialSampler(dataset),
    )

    it = iter(loader)
    for _ in range(args.sample_index + 1):
        batch_dict = next(it)

    if args.dual_view and not batch_dict.get("bev_align_has_view2", False):
        logger.warning(
            "dual_view requested but batch has no second view (BEV_ALIGN_DUAL_PREPARE may be off or split has no pairs)."
        )

    model = build_network(model_cfg=cfg.MODEL, num_class=len(cfg.CLASS_NAMES), dataset=dataset)
    model.load_params_from_file(filename=args.ckpt, logger=logger, to_cpu=False)
    model.cuda()
    model.eval()

    root = _unwrap(model)
    if not hasattr(root, "backbone_2d") or root.backbone_2d is None:
        logger.error("Model has no backbone_2d; this export targets BEVFusion-style detectors.")
        sys.exit(1)

    captured = []

    def _hook(_module, _inp, out_dict):
        if isinstance(out_dict, dict) and "spatial_features_2d" in out_dict:
            captured.append(out_dict["spatial_features_2d"].detach())

    handle = root.backbone_2d.register_forward_hook(_hook)

    load_data_to_gpu(batch_dict)
    batch_dict["domain"] = batch_dict.get("domain", "cosmos")

    with torch.no_grad():
        _ = model(batch_dict)

    handle.remove()

    if not captured:
        logger.error("Hook did not capture spatial_features_2d.")
        sys.exit(1)

    feat1 = captured[-1]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = {
        "sample_index": args.sample_index,
        "dual_view": bool(args.dual_view),
        "frame_id": batch_dict.get("frame_id"),
        "domain": batch_dict.get("domain"),
    }

    f1_np = feat1.float().cpu().numpy()
    _save_heatmap_chw(out_dir / "spatial_features_2d_view1.png", f1_np[0])

    cos_gap = None
    cos_proj = None
    feat2 = None

    if batch_dict.get("bev_align_has_view2", False):
        if not hasattr(root, "_forward_until_before_dense_head"):
            logger.error("Second view export needs BevFusion._forward_until_before_dense_head.")
            sys.exit(1)
        bd2 = build_second_view_batch(batch_dict)
        load_data_to_gpu(bd2)
        captured.clear()
        handle = root.backbone_2d.register_forward_hook(_hook)
        with torch.no_grad():
            bd2 = root._forward_until_before_dense_head(bd2)
        handle.remove()
        if "spatial_features_2d" in bd2:
            feat2 = bd2["spatial_features_2d"]
            f2_np = feat2.float().cpu().numpy()
            _save_heatmap_chw(out_dir / "spatial_features_2d_view2.png", f2_np[0])
            d = np.abs(f1_np[0].mean(0) - f2_np[0].mean(0))
            d = (d - d.min()) / (d.max() - d.min() + 1e-8)
            plt.imsave(str(out_dir / "spatial_features_2d_mean_diff.png"), d, cmap="jet", vmin=0.0, vmax=1.0)
            cos_gap = _gap_channel_cosine(feat1[0:1], feat2[0:1])
            meta["cosine_gap_channels_mean"] = cos_gap

            if getattr(root, "bev_align_projector", None) is not None:
                z1 = root.bev_align_projector(feat1[0:1])
                z2 = root.bev_align_projector(feat2[0:1])
                z1 = torch.nn.functional.normalize(z1, dim=-1, eps=1e-6)
                z2 = torch.nn.functional.normalize(z2, dim=-1, eps=1e-6)
                cos_proj = float((z1 * z2).sum(dim=-1).mean().item())
                meta["cosine_projector"] = cos_proj

    _npz = {"view1": f1_np}
    if feat2 is not None:
        _npz["view2"] = feat2.float().cpu().numpy()
    np.savez_compressed(str(out_dir / "spatial_features_2d_tensors.npz"), **_npz)

    with open(out_dir / "export_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, default=str)

    logger.info("Saved under %s meta=%s" % (out_dir, meta))
    print("Done. Outputs in %s" % out_dir.resolve())


if __name__ == "__main__":
    main()
