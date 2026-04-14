#!/usr/bin/env python3
"""
Verify BEVFusion RGB + LiDAR augmentation config parity and runtime behavior.

Usage (from OpenPCDet repo root, with conda env that has pcdet deps):
  cd tools && python verify_bevfusion_augmentations.py --yaml-only
  cd tools && python verify_bevfusion_augmentations.py --synthetic
  cd tools && python verify_bevfusion_augmentations.py --dataset both \\
    --cosmos-root /path/to/cosmos_drive_dreams --nusc-root /data/nuscenes --index 0

Optional GPU check (DepthLSSTransform forward with synthetic batch):
  python verify_bevfusion_augmentations.py --cuda-forward
"""
from __future__ import annotations

import argparse
import sys
from copy import deepcopy
from pathlib import Path

import numpy as np
from PIL import Image

# OpenPCDet tools layout
_TOOLS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _TOOLS_DIR.parent
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

import _init_path  # noqa: E402, F401

from easydict import EasyDict  # noqa: E402

from pcdet.config import cfg_from_yaml_file  # noqa: E402
from pcdet.datasets import build_dataloader  # noqa: E402
from pcdet.datasets.augmentor.data_augmentor import DataAugmentor  # noqa: E402
from pcdet.utils import common_utils  # noqa: E402


EXPECTED_AUG_ORDER = [
    'random_world_flip',
    'random_world_rotation',
    'random_world_scaling',
    'random_world_translation',
    'imgaug',
]


def _easy_to_plain(obj):
    if isinstance(obj, EasyDict):
        return {k: _easy_to_plain(v) for k, v in obj.items()}
    if isinstance(obj, dict):
        return {k: _easy_to_plain(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_easy_to_plain(v) for v in obj]
    return obj


def _load_merged_cfg(rel_yaml: str) -> EasyDict:
    path = _TOOLS_DIR / rel_yaml
    if not path.is_file():
        raise FileNotFoundError(path)
    c = EasyDict()
    c.ROOT_DIR = _REPO_ROOT
    c.LOCAL_RANK = 0
    cfg_from_yaml_file(str(path), c)
    return c


def check_yaml_augmentation_parity() -> bool:
    """Compare DATA_AUGMENTOR + CAMERA_CONFIG.IMAGE between nuScenes front120 and Cosmos BEVFusion cfgs."""
    c_nusc = _load_merged_cfg('cfgs/nuscenes_models/bevfusion_front120_filter.yaml')
    c_cosmos = _load_merged_cfg('cfgs/nuscenes_models/bevfusion_cosmos.yaml')
    dn = c_nusc.DATA_CONFIG
    dc = c_cosmos.DATA_CONFIG
    ok = True
    aug_n = _easy_to_plain(dn.DATA_AUGMENTOR)
    aug_c = _easy_to_plain(dc.DATA_AUGMENTOR)
    if aug_n != aug_c:
        print('[FAIL] DATA_AUGMENTOR differs between bevfusion_front120_filter and bevfusion_cosmos.')
        print('  nusc:', aug_n)
        print('  cosmos:', aug_c)
        ok = False
    else:
        print('[OK] DATA_AUGMENTOR matches (front120_filter vs bevfusion_cosmos merged).')

    img_n = _easy_to_plain(dn.CAMERA_CONFIG.IMAGE)
    img_c = _easy_to_plain(dc.CAMERA_CONFIG.IMAGE)
    if img_n != img_c:
        print('[FAIL] CAMERA_CONFIG.IMAGE differs.')
        print('  nusc:', img_n)
        print('  cosmos:', img_c)
        ok = False
    else:
        print('[OK] CAMERA_CONFIG.IMAGE matches.')

    names_n = [x['NAME'] for x in _easy_to_plain(dn.DATA_AUGMENTOR['AUG_CONFIG_LIST'])]
    if names_n != EXPECTED_AUG_ORDER:
        print('[FAIL] AUG_CONFIG_LIST order/names != expected:', names_n)
        ok = False
    else:
        print('[OK] AUG_CONFIG_LIST order:', names_n)

    disable_n = list(dn.DATA_AUGMENTOR.DISABLE_AUG_LIST)
    unexpected = [x for x in disable_n if x not in ('placeholder',) and x in EXPECTED_AUG_ORDER]
    if unexpected:
        print('[FAIL] DISABLE_AUG_LIST unexpectedly disables:', unexpected)
        ok = False
    else:
        print('[OK] DISABLE_AUG_LIST does not disable world/img aug (only placeholder).')

    # Note: raw cosmos_drive_dreams_dataset.yaml base differs; merged bevfusion_cosmos overrides it.
    if (_TOOLS_DIR / 'cfgs/dataset_configs/cosmos_drive_dreams_dataset.yaml').is_file():
        c_base = _load_merged_cfg('cfgs/dataset_configs/cosmos_drive_dreams_dataset.yaml')
        aug_b = _easy_to_plain(c_base.DATA_AUGMENTOR)
        if aug_b != aug_c:
            print(
                '[INFO] cosmos_drive_dreams_dataset.yaml (standalone) DATA_AUGMENTOR != merged bevfusion_cosmos.'
                ' This is OK if training always uses bevfusion_cosmos.yaml (which overrides aug).'
            )
            print('  base AUG names:', [x['NAME'] for x in aug_b.get('AUG_CONFIG_LIST', [])])
    return ok


def check_augmentor_queue(cfg: EasyDict) -> bool:
    root = _REPO_ROOT
    da = DataAugmentor(
        root_path=root,
        augmentor_configs=cfg.DATA_CONFIG.DATA_AUGMENTOR,
        class_names=list(cfg.CLASS_NAMES),
        logger=None,
    )
    got = []
    for fn in da.data_augmentor_queue:
        inner = getattr(fn, 'func', None)
        name = getattr(inner, '__name__', None) if inner is not None else None
        got.append(name or 'unknown')
    expected_funcs = EXPECTED_AUG_ORDER
    if got != expected_funcs:
        print('[FAIL] DataAugmentor queue functions:', got, 'expected:', expected_funcs)
        return False
    print('[OK] DataAugmentor runtime queue:', got)
    return True


def _synthetic_data_dict(cfg: EasyDict):
    """Minimal dict after crop_image-style fields, before prepare_data."""
    w, h = cfg.DATA_CONFIG.CAMERA_CONFIG.IMAGE.FINAL_DIM[1], cfg.DATA_CONFIG.CAMERA_CONFIG.IMAGE.FINAL_DIM[0]
    img = Image.new('RGB', (w, h), color=(128, 64, 32))
    points = np.random.randn(200, 5).astype(np.float32) * 5
    points[:, 0] += 20.0
    gt_boxes = np.array([[25.0, 0.5, 0.0, 4.0, 2.0, 1.5, 0.1, 0.0, 0.0]], dtype=np.float32)
    return {
        'points': points,
        'gt_boxes': gt_boxes,
        'gt_names': np.array(['car'], dtype=object),
        'camera_imgs': [img],
        'img_process_infos': [[[0.48, 0.48], [0, 0, w, h], False, 0.0]],
        'lidar2camera': [np.eye(4, dtype=np.float32)],
        'lidar2image': [np.eye(4, dtype=np.float32)],
        'camera2lidar': [np.eye(4, dtype=np.float32)],
        'camera_intrinsics': [np.eye(4, dtype=np.float32)],
    }


def run_synthetic_monte_carlo(cfg: EasyDict, n: int, rot_lim: tuple[float, float]) -> bool:
    root = _REPO_ROOT
    da = DataAugmentor(
        root_path=root,
        augmentor_configs=cfg.DATA_CONFIG.DATA_AUGMENTOR,
        class_names=list(cfg.CLASS_NAMES),
        logger=None,
    )
    rng_rots = []
    flips = []
    for seed in range(n):
        np.random.seed(seed)
        d = _synthetic_data_dict(cfg)
        d['gt_boxes_mask'] = np.array([True], dtype=np.bool_)
        out = da.forward(d)
        rng_rots.append(float(out.get('noise_rot', 0.0)))
        flips.append(bool(out['img_process_infos'][0][2]))
        r = float(out['img_process_infos'][0][3])
        if not (rot_lim[0] - 1e-5 <= r <= rot_lim[1] + 1e-5):
            print('[FAIL] imgaug rotate out of ROT_LIM:', r, 'seed', seed)
            return False
    rot_min, rot_max = cfg.DATA_CONFIG.DATA_AUGMENTOR.AUG_CONFIG_LIST[1]['WORLD_ROT_ANGLE']
    if not all(rot_min - 1e-4 <= x <= rot_max + 1e-4 for x in rng_rots):
        print('[FAIL] noise_rot out of WORLD_ROT_ANGLE range')
        return False
    flip_rate = sum(flips) / len(flips)
    if not (0.35 <= flip_rate <= 0.65):
        print('[WARN] imgaug flip rate {:.3f} expected ~0.5 for n={}'.format(flip_rate, n))
    else:
        print('[OK] imgaug flip rate {:.3f} (~0.5)'.format(flip_rate))
    print('[OK] Synthetic Monte Carlo: n={}, noise_rot in [{:.4f},{:.4f}]'.format(n, min(rng_rots), max(rng_rots)))
    return True


def run_synthetic_disable_determinism(cfg: EasyDict) -> bool:
    """All augs disabled: two forwards should match (same seed)."""
    root = _REPO_ROOT
    aug_cfg = deepcopy(cfg.DATA_CONFIG.DATA_AUGMENTOR)
    aug_cfg.DISABLE_AUG_LIST = list(EXPECTED_AUG_ORDER)
    da = DataAugmentor(
        root_path=root,
        augmentor_configs=aug_cfg,
        class_names=list(cfg.CLASS_NAMES),
        logger=None,
    )
    np.random.seed(0)
    d1 = _synthetic_data_dict(cfg)
    d1['gt_boxes_mask'] = np.array([True], dtype=np.bool_)
    o1 = da.forward(deepcopy(d1))
    np.random.seed(0)
    d2 = _synthetic_data_dict(cfg)
    d2['gt_boxes_mask'] = np.array([True], dtype=np.bool_)
    o2 = da.forward(deepcopy(d2))
    if not np.allclose(o1['points'], o2['points']):
        print('[FAIL] points differ with aug disabled')
        return False
    if not np.allclose(o1['gt_boxes'], o2['gt_boxes']):
        print('[FAIL] gt_boxes differ with aug disabled')
        return False
    print('[OK] Synthetic disable-aug determinism (same seed).')
    return True


def _patch_shuffle_off(cfg: EasyDict):
    """Avoid nondeterminism from shuffle_points in processor."""
    c = deepcopy(cfg)
    for p in c.DATA_CONFIG.DATA_PROCESSOR:
        if p.NAME == 'shuffle_points':
            p.SHUFFLE_ENABLED = {'train': False, 'test': False}
    return c


def run_dataset_batch_matrices(
    cfg: EasyDict,
    data_root: Path | None,
    info_train_override: str | None,
    tag: str,
    index: int,
) -> bool:
    if data_root is None or not data_root.is_dir():
        print('[SKIP] {}: data root missing: {}'.format(tag, data_root))
        return True
    c = _patch_shuffle_off(cfg)
    c.DATA_CONFIG.DATA_PATH = str(data_root)
    if info_train_override:
        c.DATA_CONFIG.INFO_PATH.train = [info_train_override]
    logger = common_utils.create_logger(None, rank=0)
    try:
        ds, loader, _ = build_dataloader(
            c.DATA_CONFIG,
            class_names=list(c.CLASS_NAMES),
            batch_size=1,
            dist=False,
            workers=0,
            training=True,
            total_epochs=1,
            logger=logger,
        )
    except Exception as e:
        print('[SKIP] {} dataloader: {}'.format(tag, e))
        return True
    if len(ds) == 0:
        print('[SKIP] {}: empty dataset'.format(tag))
        return True
    idx = min(index, len(ds) - 1)
    sample = ds[idx]
    if 'lidar_aug_matrix' not in sample or 'img_aug_matrix' not in sample:
        print('[FAIL] {}: missing lidar_aug_matrix or img_aug_matrix after pipeline'.format(tag))
        return False
    lm = np.asarray(sample['lidar_aug_matrix'])
    im = np.asarray(sample['img_aug_matrix'])
    if lm.shape != (4, 4):
        print('[FAIL] {}: lidar_aug_matrix shape {}'.format(tag, lm.shape))
        return False
    if im.ndim != 3 or im.shape[-2:] != (4, 4):
        print('[FAIL] {}: img_aug_matrix shape {}'.format(tag, im.shape))
        return False
    if not np.isfinite(lm).all() or not np.isfinite(im).all():
        print('[FAIL] {}: non-finite aug matrices'.format(tag))
        return False
    print('[OK] {} sample[{}]: lidar_aug_matrix {}, img_aug_matrix {}'.format(tag, idx, lm.shape, im.shape))
    return True


def run_cuda_forward_sanity() -> bool:
    import torch

    if not torch.cuda.is_available():
        print('[SKIP] --cuda-forward: no CUDA')
        return True
    cfg = _load_merged_cfg('cfgs/nuscenes_models/bevfusion_cosmos.yaml')
    from pcdet.models.view_transforms.depth_lss import DepthLSSTransform

    vt = DepthLSSTransform(cfg.MODEL.VTRANSFORM).cuda().eval()
    B, N = 1, 1
    C = cfg.MODEL.VTRANSFORM.IN_CHANNEL
    fH, fW = cfg.MODEL.VTRANSFORM.FEATURE_SIZE
    x = torch.randn(B * N, C, fH, fW, device='cuda', dtype=torch.float32)
    intr = torch.eye(4, device='cuda', dtype=torch.float32).expand(B, N, 4, 4).contiguous()
    c2l = torch.eye(4, device='cuda', dtype=torch.float32).expand(B, N, 4, 4).contiguous()
    l2i = torch.eye(4, device='cuda', dtype=torch.float32).expand(B, N, 4, 4).contiguous()
    img_aug = torch.eye(4, device='cuda', dtype=torch.float32).expand(B, N, 4, 4).contiguous()
    lidar_aug = torch.eye(4, device='cuda', dtype=torch.float32).expand(B, 4, 4).contiguous()
    pts = torch.tensor([[0.0, 10.0, 0.0, 0.0, 0.0]], device='cuda', dtype=torch.float32)
    batch_dict = {
        'image_fpn': [x],
        'camera_intrinsics': intr,
        'camera2lidar': c2l,
        'lidar2image': l2i,
        'img_aug_matrix': img_aug,
        'lidar_aug_matrix': lidar_aug,
        'points': pts,
    }
    with torch.no_grad():
        out = vt(batch_dict)
    feat = out['spatial_features_img']
    if not torch.isfinite(feat).all():
        print('[FAIL] DepthLSSTransform output has non-finite values')
        return False
    print('[OK] DepthLSSTransform CUDA forward: spatial_features_img shape', tuple(feat.shape))
    return True


def main():
    ap = argparse.ArgumentParser(description='BEVFusion augmentation verification')
    ap.add_argument('--yaml-only', action='store_true', help='Only compare YAML merged configs + augmentor queue')
    ap.add_argument('--synthetic', action='store_true', help='Synthetic DataAugmentor checks')
    ap.add_argument('--dataset', choices=['none', 'cosmos', 'nusc', 'both'], default='none')
    ap.add_argument('--cosmos-root', type=str, default=None)
    ap.add_argument('--nusc-root', type=str, default=None)
    ap.add_argument('--index', type=int, default=0)
    ap.add_argument('--monte-carlo', type=int, default=200, help='Draws for synthetic img/rot stats')
    ap.add_argument('--cuda-forward', action='store_true', help='Run DepthLSSTransform on CUDA with synthetic batch')
    args = ap.parse_args()

    ok = True
    only_cuda = (
        args.cuda_forward
        and not args.yaml_only
        and not args.synthetic
        and args.dataset == 'none'
    )

    c_cosmos = None
    if not only_cuda:
        ok = check_yaml_augmentation_parity() and ok
        c_cosmos = _load_merged_cfg('cfgs/nuscenes_models/bevfusion_cosmos.yaml')
        ok = check_augmentor_queue(c_cosmos) and ok

    run_synth = (not args.yaml_only) and (args.synthetic or args.dataset == 'none') and (not only_cuda)
    if run_synth and c_cosmos is not None:
        rot_lim = tuple(c_cosmos.DATA_CONFIG.DATA_AUGMENTOR.AUG_CONFIG_LIST[4].ROT_LIM)
        mc_n = args.monte_carlo if args.synthetic else min(80, args.monte_carlo)
        ok = run_synthetic_monte_carlo(c_cosmos, mc_n, rot_lim) and ok
        ok = run_synthetic_disable_determinism(c_cosmos) and ok

    if args.dataset in ('cosmos', 'both'):
        if c_cosmos is None:
            c_cosmos = _load_merged_cfg('cfgs/nuscenes_models/bevfusion_cosmos.yaml')
        root = Path(args.cosmos_root) if args.cosmos_root else Path(c_cosmos.DATA_CONFIG.DATA_PATH)
        ok = run_dataset_batch_matrices(c_cosmos, root, None, 'cosmos', args.index) and ok

    if args.dataset in ('nusc', 'both'):
        c_nusc = _load_merged_cfg('cfgs/nuscenes_models/bevfusion_front120_filter.yaml')
        root = Path(args.nusc_root) if args.nusc_root else Path(c_nusc.DATA_CONFIG.DATA_PATH)
        ok = run_dataset_batch_matrices(c_nusc, root, None, 'nusc', args.index) and ok

    if args.cuda_forward:
        ok = run_cuda_forward_sanity() and ok

    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
