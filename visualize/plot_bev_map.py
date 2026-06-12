#!/usr/bin/env python3
"""
Pair-based Cosmos sequence visualization and comparison.

Workflow:
1) Pick one pair item from cosmos_rgb_pair_lidar_map_val.json.
2) Export sequence PNGs for view_a / view_b into structured folders.
3) Run two forwards per frame with the same LiDAR token but different RGB view.
4) Save BEV maps, input point clouds, and output overlays (point cloud + predicted boxes).
5) Compute projector cosine and InfoNCE-like loss (B=1 fallback in current training code path).
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _setup_openpcdet_imports(repo_root: Path) -> None:
    openpcdet_root = (repo_root / "OpenPCDet").resolve()
    tools_dir = openpcdet_root / "tools"
    for p in (openpcdet_root, tools_dir):
        sp = str(p)
        if sp not in sys.path:
            sys.path.insert(0, sp)
    import _init_path  # noqa: F401


def _bev_front_fov_mask_2d(
    h: int,
    w: int,
    pc_range: List[float],
    fov_deg: float,
    min_x: float,
    max_range: float,
) -> np.ndarray:
    """Boolean (H,W): True inside the same front wedge as training (lidar x-forward, y-left)."""
    from pcdet.datasets.nuscenes import nuscenes_utils

    ii, jj = np.mgrid[0:h, 0:w]
    x_min, y_min, _z_min, x_max, y_max, _z_max = pc_range
    x = jj.astype(np.float32) / max(w - 1, 1) * (x_max - x_min) + x_min
    y = y_max - ii.astype(np.float32) / max(h - 1, 1) * (y_max - y_min)
    xy = np.stack([x.ravel(), y.ravel()], axis=1).astype(np.float32)
    m = nuscenes_utils.boxes_in_front_fov(xy, fov_deg=fov_deg, min_x=min_x, max_range=max_range)
    return m.reshape(h, w)


def _apply_front_fov_blackout_bev_uint8(
    img: np.ndarray,
    pc_range: List[float],
    fov_deg: float,
    min_x: float,
    max_range: float,
) -> np.ndarray:
    """Set BEV image pixels outside the front FOV wedge to black (same xy mapping as _xy_to_pixel)."""
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError("Expected HxWx3 uint8 BEV image")
    h, w = img.shape[0], img.shape[1]
    m = _bev_front_fov_mask_2d(h, w, pc_range, fov_deg, min_x, max_range)
    out = img.copy()
    out[~m] = 0
    return out


def _save_bev_heatmap(path: Path, spatial_features_2d: torch.Tensor) -> None:
    """Save mean-channel BEV activation map (full grid, no FOV wedge mask)."""
    fmap = spatial_features_2d.detach().float().cpu().numpy()
    bev = fmap[0].mean(axis=0)
    bev_disp = (bev - bev.min()) / (bev.max() - bev.min() + 1e-8)
    plt.imsave(str(path), bev_disp, cmap="jet", vmin=0.0, vmax=1.0)


def _sanitize_name(name: str, fallback: str) -> str:
    x = re.sub(r"[^A-Za-z0-9_\-]+", "_", name).strip("_")
    return x if x else fallback


def _sample_name_from_view_path(view_path: str, fallback: str) -> str:
    stem = Path(view_path).stem
    m = re.search(r"_\d+_(.+)$", stem)
    if m:
        return _sanitize_name(m.group(1), fallback=fallback)
    parts = stem.split("_")
    if len(parts) >= 2:
        return _sanitize_name("_".join(parts[-2:]), fallback=fallback)
    if len(parts) == 1:
        return _sanitize_name(parts[0], fallback=fallback)
    return _sanitize_name(stem, fallback=fallback)


def _frame_png_name(seq_i: int, token: str, frame_id: str | None) -> str:
    sid = _sanitize_name(token, fallback=f"token_{seq_i:06d}")
    fid = _sanitize_name(str(frame_id), fallback=f"{seq_i:06d}") if frame_id is not None else f"{seq_i:06d}"
    # Keep filename manageable while preserving sample identity.
    sid_short = sid[-48:] if len(sid) > 48 else sid
    return f"{seq_i:06d}_{fid}_{sid_short}.png"


def _extract_frame_from_mp4(mp4_path: Path, frame_index: int, out_png: Path) -> None:
    cap = cv2.VideoCapture(str(mp4_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open mp4: {mp4_path}")
    if frame_index > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, float(frame_index))
    ok, frame = cap.read()
    if not ok:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0.0)
        ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        raise RuntimeError(f"Cannot decode frame from mp4: {mp4_path}")
    out_png.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_png), frame)


def _load_lidar_points(dataset_root: Path, lidar_rel_path: str) -> np.ndarray:
    lidar_path = dataset_root / lidar_rel_path
    if not lidar_path.exists():
        raise FileNotFoundError(f"LiDAR file not found: {lidar_path}")
    pts = np.fromfile(str(lidar_path), dtype=np.float32)
    pts = pts.reshape(-1, 5)[:, :4]  # x, y, z, intensity
    return pts


def _xy_to_pixel(points_xy: np.ndarray, pc_range: List[float], image_size: int) -> np.ndarray:
    x_min, y_min, _z_min, x_max, y_max, _z_max = pc_range
    x = points_xy[:, 0]
    y = points_xy[:, 1]
    px = ((x - x_min) / max(x_max - x_min, 1e-6) * (image_size - 1)).astype(np.int32)
    py = ((y_max - y) / max(y_max - y_min, 1e-6) * (image_size - 1)).astype(np.int32)
    return np.stack([px, py], axis=1)


def _render_points_bev(
    points: np.ndarray,
    pc_range: List[float],
    image_size: int = 1024,
    fov_deg: Optional[float] = None,
    fov_min_x: Optional[float] = None,
    fov_max_range: Optional[float] = None,
) -> np.ndarray:
    canvas = np.zeros((image_size, image_size, 3), dtype=np.uint8)
    if points.shape[0] == 0:
        return canvas
    x_min, y_min, _z_min, x_max, y_max, _z_max = pc_range
    mask = (
        (points[:, 0] >= x_min)
        & (points[:, 0] <= x_max)
        & (points[:, 1] >= y_min)
        & (points[:, 1] <= y_max)
    )
    pts = points[mask]
    if fov_deg is not None and fov_min_x is not None and fov_max_range is not None:
        from pcdet.datasets.nuscenes import nuscenes_utils

        fm = nuscenes_utils.points_xy_in_front_fov(
            pts, fov_deg=float(fov_deg), min_x=float(fov_min_x), max_range=float(fov_max_range)
        )
        pts = pts[fm]
    if pts.shape[0] == 0:
        return canvas
    pix = _xy_to_pixel(pts[:, :2], pc_range=pc_range, image_size=image_size)
    pix[:, 0] = np.clip(pix[:, 0], 0, image_size - 1)
    pix[:, 1] = np.clip(pix[:, 1], 0, image_size - 1)
    canvas[pix[:, 1], pix[:, 0]] = (255, 255, 255)
    return canvas


def _draw_pred_boxes_on_bev(
    bev_img: np.ndarray,
    pred_boxes: np.ndarray,
    pc_range: List[float],
    image_size: int = 1024,
    color: Tuple[int, int, int] = (0, 255, 0),
) -> np.ndarray:
    out = bev_img.copy()
    if pred_boxes is None or pred_boxes.size == 0:
        return out
    for box in pred_boxes:
        x, y = float(box[0]), float(box[1])
        dx, dy = float(box[3]), float(box[4])
        yaw = float(box[6])
        c, s = np.cos(yaw), np.sin(yaw)
        rot = np.array([[c, -s], [s, c]], dtype=np.float32)
        half = np.array(
            [
                [dx / 2, dy / 2],
                [dx / 2, -dy / 2],
                [-dx / 2, -dy / 2],
                [-dx / 2, dy / 2],
            ],
            dtype=np.float32,
        )
        corners = half @ rot.T
        corners[:, 0] += x
        corners[:, 1] += y
        pix = _xy_to_pixel(corners, pc_range=pc_range, image_size=image_size)
        pix[:, 0] = np.clip(pix[:, 0], 0, image_size - 1)
        pix[:, 1] = np.clip(pix[:, 1], 0, image_size - 1)
        cv2.polylines(out, [pix.reshape(-1, 1, 2)], isClosed=True, color=color, thickness=1, lineType=cv2.LINE_AA)
    return out


def _get_first_camera_name(info: Dict) -> str:
    cams = info.get("cams", {})
    if not cams:
        raise RuntimeError("No camera entries in info['cams']")
    return sorted(cams.keys())[0]


def _resolve_camera_name(requested: str, info: Dict) -> str:
    """Map CLI names (e.g. cam_front) to keys present in info['cams'] (Cosmos uses CAM_FRONT)."""
    cams = info.get("cams", {})
    if not cams:
        raise RuntimeError("No camera entries in info['cams']")
    if requested in cams:
        return requested
    req = requested.strip().lower().replace("-", "_")
    if req in ("cam_front", "front", "camera_front") and "CAM_FRONT" in cams:
        return "CAM_FRONT"
    return _get_first_camera_name(info)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Cosmos pair BEV compare")
    parser.add_argument("--repo_root", type=str, default="/home/nas/polin/cmu-berlin/MSCV-Capstone")
    parser.add_argument("--cfg_file", type=str, default="cfgs/nuscenes_models/bevfusion_cosmos.yaml")
    parser.add_argument(
        "--ckpt",
        type=str,
        default="/home/nas/polin/cmu-berlin/MSCV-Capstone/OpenPCDet/output/nuscenes_models/bevfusion_cosmos/bev_align_infonce_bs4_cuda1_20260415_fixnan_v4_noamp/ckpt/latest_model.pth",
    )
    parser.add_argument(
        "--pair_json",
        type=str,
        default="/home/nas/polin/cmu-berlin/MSCV-Capstone/data/cosmos_drive_dreams/cosmos_rgb_pair_lidar_map_val.json",
    )
    parser.add_argument("--pair_index", type=int, default=0, help="Index in pair_json.mappings")
    parser.add_argument("--pair_token", type=str, default=None, help="Token to choose, overrides pair_index")
    parser.add_argument("--pair_index_b", type=int, default=None, help="Optional second mapping index for B (cross-scene compare)")
    parser.add_argument("--pair_token_b", type=str, default=None, help="Optional second mapping token for B (overrides pair_index_b)")
    parser.add_argument("--view_key_a", type=str, default="a", choices=["a", "b"], help="A uses view_a or view_b")
    parser.add_argument("--view_key_b", type=str, default="b", choices=["a", "b"], help="B uses view_a or view_b")
    parser.add_argument("--sequence_len", type=int, default=16, help="How many mappings from same pair_group to export")
    parser.add_argument(
        "--camera_name",
        type=str,
        default="CAM_FRONT",
        help="Camera key in info['cams'] (Cosmos: CAM_FRONT). Aliases: cam_front, front, camera_front.",
    )
    parser.add_argument("--bev_image_size", type=int, default=1024)
    parser.add_argument(
        "--skip_front_fov_viz_mask",
        action="store_true",
        help="If set, do not apply training-aligned front FOV wedge blackout to BEV PNGs (LiDAR / heatmap / output).",
    )
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--output_dir", type=str, default="visualize/bev_map_pair_output")
    parser.add_argument("--run_tag", type=str, default=None, help="Optional run folder name under output_dir")
    parser.add_argument(
        "--disable_datetime_subdir",
        action="store_true",
        help="Disable auto datetime run subdirectory under output_dir",
    )
    parser.add_argument("--set", dest="set_cfgs", default=None, nargs=argparse.REMAINDER)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    repo_root = Path(args.repo_root).resolve()
    _setup_openpcdet_imports(repo_root)

    from easydict import EasyDict
    from pcdet.config import cfg, cfg_from_list, cfg_from_yaml_file
    from pcdet.datasets import __all__ as DATASET_CLASSES
    from pcdet.models import build_network, load_data_to_gpu
    from pcdet.models.bev_align.spatial_bev_align import bev_align_infonce_loss
    from pcdet.utils import common_utils

    openpcdet_root = (repo_root / "OpenPCDet").resolve()
    tools_root = openpcdet_root / "tools"
    os.chdir(tools_root)

    cfg_file = Path(args.cfg_file)
    if not cfg_file.is_absolute():
        cfg_file = (tools_root / cfg_file).resolve()
    ckpt = Path(args.ckpt).resolve()
    pair_json = Path(args.pair_json).resolve()

    out_root = Path(args.output_dir)
    if not out_root.is_absolute():
        out_root = (repo_root / out_root).resolve()
    if args.disable_datetime_subdir:
        run_folder = _sanitize_name(args.run_tag, fallback="run") if args.run_tag else "run"
    else:
        run_folder = _sanitize_name(args.run_tag, fallback=datetime.now().strftime("%Y%m%d_%H%M%S")) if args.run_tag else datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = out_root / run_folder
    out_dir.mkdir(parents=True, exist_ok=True)

    logger = common_utils.create_logger(str(out_dir / "plot_bev_map.log"), rank=0)

    cfg_from_yaml_file(str(cfg_file), cfg)
    if args.set_cfgs is not None:
        cfg_from_list(args.set_cfgs, cfg)

    cam_cfg = cfg.DATA_CONFIG.get("CAMERA_CONFIG", None)
    if cam_cfg is None:
        cam_cfg = {}
    fov_viz: Optional[Tuple[float, float, float]] = None
    if (not args.skip_front_fov_viz_mask) and bool(cam_cfg.get("FILTER_GT_AND_POINTS_FRONT_FOV", False)):
        fov_viz = (
            float(cam_cfg.get("FRONT_FOV_DEG", 120)),
            float(cam_cfg.get("FRONT_FOV_MIN_X", 0.1)),
            float(cam_cfg.get("FRONT_FOV_MAX_RANGE", 50.0)),
        )
        logger.info(
            "LiDAR/output viz: blackout outside front FOV wedge (deg=%.1f min_x=%.3f max_range=%.1f); "
            "bev_maps (spatial_features_2d) saved full-grid without wedge mask.",
            fov_viz[0],
            fov_viz[1],
            fov_viz[2],
        )

    if "BEV_SPATIAL_ALIGN" not in cfg.MODEL:
        cfg.MODEL.BEV_SPATIAL_ALIGN = EasyDict()
    cfg.MODEL.BEV_SPATIAL_ALIGN.ENABLED = True
    cfg.MODEL.BEV_SPATIAL_ALIGN.PROJ_DIM = int(cfg.MODEL.BEV_SPATIAL_ALIGN.get("PROJ_DIM", 128))

    with open(pair_json, "r", encoding="utf-8") as f:
        pair_meta = json.load(f)
    mappings = pair_meta.get("mappings", [])
    if not mappings:
        raise RuntimeError("No mappings found in pair_json")

    if args.pair_token:
        target = next((m for m in mappings if m.get("token") == args.pair_token), None)
        if target is None:
            raise RuntimeError(f"pair_token not found in mappings: {args.pair_token}")
        target_global_idx = next(i for i, m in enumerate(mappings) if m.get("token") == args.pair_token)
    else:
        if args.pair_index < 0 or args.pair_index >= len(mappings):
            raise RuntimeError(f"pair_index out of range: {args.pair_index}")
        target = mappings[args.pair_index]
        target_global_idx = args.pair_index

    pair_group_id = target.get("pair_group_id")
    same_group_a = [(i, m) for i, m in enumerate(mappings) if m.get("pair_group_id") == pair_group_id]
    same_group_a.sort(key=lambda x: int(x[1].get("frame_id", "0")))
    global_to_group_pos_a = {gidx: pos for pos, (gidx, _m) in enumerate(same_group_a)}
    start_pos_a = global_to_group_pos_a.get(target_global_idx, 0)
    selected_group_a = same_group_a[start_pos_a : start_pos_a + max(1, int(args.sequence_len))]
    if len(selected_group_a) == 0:
        raise RuntimeError("No sequence mappings selected for A pair_group")

    target_b = None
    target_global_idx_b = None
    pair_group_id_b = None
    selected_group_b = None
    compare_mode = "same_mapping"
    if args.pair_token_b is not None or args.pair_index_b is not None:
        compare_mode = "cross_mapping"
        if args.pair_token_b is not None:
            target_b = next((m for m in mappings if m.get("token") == args.pair_token_b), None)
            if target_b is None:
                raise RuntimeError(f"pair_token_b not found in mappings: {args.pair_token_b}")
            target_global_idx_b = next(i for i, m in enumerate(mappings) if m.get("token") == args.pair_token_b)
        else:
            if args.pair_index_b < 0 or args.pair_index_b >= len(mappings):
                raise RuntimeError(f"pair_index_b out of range: {args.pair_index_b}")
            target_b = mappings[args.pair_index_b]
            target_global_idx_b = args.pair_index_b

        pair_group_id_b = target_b.get("pair_group_id")
        same_group_b = [(i, m) for i, m in enumerate(mappings) if m.get("pair_group_id") == pair_group_id_b]
        same_group_b.sort(key=lambda x: int(x[1].get("frame_id", "0")))
        global_to_group_pos_b = {gidx: pos for pos, (gidx, _m) in enumerate(same_group_b)}
        start_pos_b = global_to_group_pos_b.get(target_global_idx_b, 0)
        selected_group_b = same_group_b[start_pos_b : start_pos_b + max(1, int(args.sequence_len))]
        if len(selected_group_b) == 0:
            raise RuntimeError("No sequence mappings selected for B pair_group")
    else:
        target_b = target
        target_global_idx_b = target_global_idx
        pair_group_id_b = pair_group_id
        selected_group_b = selected_group_a

    seq_len_eff = min(len(selected_group_a), len(selected_group_b), max(1, int(args.sequence_len)))
    selected_group_a = selected_group_a[:seq_len_eff]
    selected_group_b = selected_group_b[:seq_len_eff]

    sample_name_a = _sample_name_from_view_path(target[f"view_{args.view_key_a}"], fallback="sample_a")
    sample_name_b = _sample_name_from_view_path(target_b[f"view_{args.view_key_b}"], fallback="sample_b")

    dir_map = {
        "bev_maps": {
            sample_name_a: out_dir / "bev_maps" / sample_name_a,
            sample_name_b: out_dir / "bev_maps" / sample_name_b,
        },
        "input_lidar": {
            sample_name_a: out_dir / "input_lidar" / sample_name_a,
            sample_name_b: out_dir / "input_lidar" / sample_name_b,
        },
        "input_radar": {
            sample_name_a: out_dir / "input_radar" / sample_name_a,
            sample_name_b: out_dir / "input_radar" / sample_name_b,
        },
        "input_rgb": {
            sample_name_a: out_dir / "input_rgb" / sample_name_a,
            sample_name_b: out_dir / "input_rgb" / sample_name_b,
        },
        "output": {
            sample_name_a: out_dir / "output" / sample_name_a,
            sample_name_b: out_dir / "output" / sample_name_b,
        },
    }
    for cat in dir_map.values():
        for d in cat.values():
            d.mkdir(parents=True, exist_ok=True)

    ds_type = cfg.DATA_CONFIG.DATASET
    dataset = DATASET_CLASSES[ds_type](
        dataset_cfg=cfg.DATA_CONFIG,
        class_names=cfg.CLASS_NAMES,
        training=False,
        logger=logger,
    )

    token_to_idx = {info.get("token"): i for i, info in enumerate(dataset.infos)}
    model = build_network(model_cfg=cfg.MODEL, num_class=len(cfg.CLASS_NAMES), dataset=dataset)
    model.load_params_from_file(filename=str(ckpt), logger=logger, to_cpu=False)
    model.cuda()
    model.eval()
    root_model = model.module if isinstance(model, torch.nn.parallel.DistributedDataParallel) else model

    captured: List[torch.Tensor] = []

    def _hook(_module, _inp, out_dict):
        if isinstance(out_dict, dict) and "spatial_features_2d" in out_dict:
            captured.append(out_dict["spatial_features_2d"].detach())

    handle = root_model.backbone_2d.register_forward_hook(_hook)

    pair_root = pair_json.parent / "single_view_mp4"
    dataset_root = pair_json.parent
    pc_range = list(cfg.DATA_CONFIG.POINT_CLOUD_RANGE)
    per_frame_results = []
    infonce_values = []
    cosine_values = []
    note = "Model has no bev_align_projector; cannot compute projector InfoNCE."

    def _run_single(ds_idx_local: int, rgb_png: Path, out_bev_png: Path) -> Tuple[torch.Tensor, np.ndarray]:
        orig_info_local = dataset.infos[ds_idx_local]
        cam_local = _resolve_camera_name(args.camera_name, orig_info_local)
        orig_cam_path_local = orig_info_local["cams"][cam_local]["data_path"]
        try:
            dataset.infos[ds_idx_local]["cams"][cam_local]["data_path"] = str(rgb_png)
            batch = dataset.collate_batch([dataset[ds_idx_local]])
            load_data_to_gpu(batch)
            captured.clear()
            with torch.no_grad():
                pred_dicts, _ = model(batch)
            if not captured:
                raise RuntimeError(f"No spatial_features_2d captured for ds_idx={ds_idx_local}")
            feat_local = captured[-1]
            _save_bev_heatmap(out_bev_png, feat_local)
            pred_boxes = pred_dicts[0]["pred_boxes"].detach().cpu().numpy() if len(pred_dicts) > 0 else np.zeros((0, 7), dtype=np.float32)
            return feat_local, pred_boxes
        finally:
            dataset.infos[ds_idx_local]["cams"][cam_local]["data_path"] = orig_cam_path_local

    try:
        for seq_i in range(seq_len_eff):
            _gidx_a, mapping_a = selected_group_a[seq_i]
            _gidx_b, mapping_b = selected_group_b[seq_i]

            token_a = mapping_a["token"]
            token_b = mapping_b["token"]
            if token_a not in token_to_idx:
                logger.warning("Skip A token not found in dataset infos: %s", token_a)
                continue
            if token_b not in token_to_idx:
                logger.warning("Skip B token not found in dataset infos: %s", token_b)
                continue

            ds_idx_a = token_to_idx[token_a]
            ds_idx_b = token_to_idx[token_b]
            frame_id_int_a = int(mapping_a.get("frame_id", "0"))
            frame_id_int_b = int(mapping_b.get("frame_id", "0"))
            view_a_mp4 = pair_root / mapping_a[f"view_{args.view_key_a}"]
            view_b_mp4 = pair_root / mapping_b[f"view_{args.view_key_b}"]

            png_name = _frame_png_name(
                seq_i=seq_i,
                token=f"{token_a}__{token_b}" if compare_mode == "cross_mapping" else token_a,
                frame_id=f"{mapping_a.get('frame_id', 'na')}_{mapping_b.get('frame_id', 'na')}",
            )
            rgb_a_png = dir_map["input_rgb"][sample_name_a] / png_name
            rgb_b_png = dir_map["input_rgb"][sample_name_b] / png_name
            _extract_frame_from_mp4(view_a_mp4, frame_id_int_a, rgb_a_png)
            _extract_frame_from_mp4(view_b_mp4, frame_id_int_b, rgb_b_png)

            lidar_points_a = _load_lidar_points(dataset_root=dataset_root, lidar_rel_path=mapping_a["lidar_path"])
            lidar_points_b = _load_lidar_points(dataset_root=dataset_root, lidar_rel_path=mapping_b["lidar_path"])
            if fov_viz is not None:
                fd, mn, mxr = fov_viz
                lidar_img_a = _render_points_bev(
                    lidar_points_a,
                    pc_range=pc_range,
                    image_size=int(args.bev_image_size),
                    fov_deg=fd,
                    fov_min_x=mn,
                    fov_max_range=mxr,
                )
                lidar_img_b = _render_points_bev(
                    lidar_points_b,
                    pc_range=pc_range,
                    image_size=int(args.bev_image_size),
                    fov_deg=fd,
                    fov_min_x=mn,
                    fov_max_range=mxr,
                )
            else:
                lidar_img_a = _render_points_bev(lidar_points_a, pc_range=pc_range, image_size=int(args.bev_image_size))
                lidar_img_b = _render_points_bev(lidar_points_b, pc_range=pc_range, image_size=int(args.bev_image_size))
            if fov_viz is not None:
                fd, mn, mxr = fov_viz
                lidar_img_a = _apply_front_fov_blackout_bev_uint8(lidar_img_a, pc_range, fd, mn, mxr)
                lidar_img_b = _apply_front_fov_blackout_bev_uint8(lidar_img_b, pc_range, fd, mn, mxr)
            lidar_a_png = dir_map["input_lidar"][sample_name_a] / png_name
            lidar_b_png = dir_map["input_lidar"][sample_name_b] / png_name
            cv2.imwrite(str(lidar_a_png), lidar_img_a)
            cv2.imwrite(str(lidar_b_png), lidar_img_b)

            # Cosmos val has no radar point cloud in this pipeline; keep a visual placeholder with LiDAR points.
            radar_img_a = lidar_img_a
            radar_img_b = lidar_img_b
            radar_a_png = dir_map["input_radar"][sample_name_a] / png_name
            radar_b_png = dir_map["input_radar"][sample_name_b] / png_name
            cv2.imwrite(str(radar_a_png), radar_img_a)
            cv2.imwrite(str(radar_b_png), radar_img_b)

            bev_a_png = dir_map["bev_maps"][sample_name_a] / png_name
            bev_b_png = dir_map["bev_maps"][sample_name_b] / png_name
            feat_a, pred_boxes_a = _run_single(ds_idx_a, rgb_a_png, bev_a_png)
            feat_b, pred_boxes_b = _run_single(ds_idx_b, rgb_b_png, bev_b_png)

            out_a = _draw_pred_boxes_on_bev(
                lidar_img_a, pred_boxes=pred_boxes_a, pc_range=pc_range, image_size=int(args.bev_image_size)
            )
            out_b = _draw_pred_boxes_on_bev(
                lidar_img_b, pred_boxes=pred_boxes_b, pc_range=pc_range, image_size=int(args.bev_image_size)
            )
            if fov_viz is not None:
                fd, mn, mxr = fov_viz
                out_a = _apply_front_fov_blackout_bev_uint8(out_a, pc_range, fd, mn, mxr)
                out_b = _apply_front_fov_blackout_bev_uint8(out_b, pc_range, fd, mn, mxr)
            out_a_png = dir_map["output"][sample_name_a] / png_name
            out_b_png = dir_map["output"][sample_name_b] / png_name
            cv2.imwrite(str(out_a_png), out_a)
            cv2.imwrite(str(out_b_png), out_b)

            infonce_loss = None
            cosine_proj = None
            if getattr(root_model, "bev_align_projector", None) is not None:
                z_a = root_model.bev_align_projector(feat_a)
                z_b = root_model.bev_align_projector(feat_b)
                la, _pos_sim, _neg_sim = bev_align_infonce_loss(z_a, z_b, temperature=float(args.temperature))
                z_a_n = torch.nn.functional.normalize(z_a, dim=-1, eps=1e-6)
                z_b_n = torch.nn.functional.normalize(z_b, dim=-1, eps=1e-6)
                cosine_proj = float((z_a_n * z_b_n).sum(dim=-1).mean().item())
                infonce_loss = float(la.detach().cpu().item())
                infonce_values.append(infonce_loss)
                cosine_values.append(cosine_proj)
                note = (
                    "Current bev_align_infonce_loss implementation falls back to cosine-style loss when batch size is 1. "
                    "So per-frame value is B=1 fallback result."
                )

            per_frame_results.append(
                {
                    "seq_index": seq_i,
                    "token_a": token_a,
                    "token_b": token_b,
                    "dataset_index_a": int(ds_idx_a),
                    "dataset_index_b": int(ds_idx_b),
                    "frame_id_a": mapping_a.get("frame_id"),
                    "frame_id_b": mapping_b.get("frame_id"),
                    "lidar_path_a": mapping_a.get("lidar_path"),
                    "lidar_path_b": mapping_b.get("lidar_path"),
                    "view_a_mp4": str(view_a_mp4),
                    "view_b_mp4": str(view_b_mp4),
                    "input_rgb_a_png": str(rgb_a_png),
                    "input_rgb_b_png": str(rgb_b_png),
                    "input_lidar_a_png": str(lidar_a_png),
                    "input_lidar_b_png": str(lidar_b_png),
                    "input_radar_a_png": str(radar_a_png),
                    "input_radar_b_png": str(radar_b_png),
                    "bev_map_a_png": str(bev_a_png),
                    "bev_map_b_png": str(bev_b_png),
                    "output_a_png": str(out_a_png),
                    "output_b_png": str(out_b_png),
                    "projector_cosine": cosine_proj,
                    "infonce_loss": infonce_loss,
                }
            )
    finally:
        handle.remove()

    result = {
        "pair_group_id": pair_group_id,
        "pair_group_id_b": pair_group_id_b,
        "compare_mode": compare_mode,
        "view_key_a": args.view_key_a,
        "view_key_b": args.view_key_b,
        "run_dir": str(out_dir),
        "run_folder": run_folder,
        "sample_name_a": sample_name_a,
        "sample_name_b": sample_name_b,
        "selected_count": len(per_frame_results),
        "sequence_len_requested": int(args.sequence_len),
        "bev_image_size": int(args.bev_image_size),
        "temperature": float(args.temperature),
        "radar_note": "Cosmos val pair pipeline has no radar points here; input_radar uses LiDAR point visualization fallback.",
        "mean_projector_cosine": float(np.mean(cosine_values)) if cosine_values else None,
        "mean_infonce_loss": float(np.mean(infonce_values)) if infonce_values else None,
        "infonce_note": note,
        "frames": per_frame_results,
    }
    with open(out_dir / "pair_result.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    logger.info("Done. outputs=%s", out_dir)
    print(f"Done. pair_result: {out_dir / 'pair_result.json'}")


if __name__ == "__main__":
    main()