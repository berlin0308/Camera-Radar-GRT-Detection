"""
Run BEVFusion demo on the first nuScenes sample: LIDAR + single front camera (CAM_FRONT).
Uses NuScenesDataset so calibration and image paths come from the pkl infos.
Headless-friendly: set --no_viz and --save_image to save output without display.
"""
import _init_path
import argparse
from pathlib import Path

import numpy as np
import torch

from pcdet.config import cfg, cfg_from_yaml_file
from pcdet.datasets import NuScenesDataset
from pcdet.models import build_network, load_data_to_gpu
from pcdet.utils import common_utils

# Optional visualization
V = None
OPEN3D_FLAG = False
try:
    import open3d
    from visual_utils import open3d_vis_utils as V
    OPEN3D_FLAG = True
except Exception:
    try:
        import mayavi.mlab as mlab
        from visual_utils import visualize_utils as V
    except Exception:
        pass


def parse_config():
    parser = argparse.ArgumentParser(description='BEVFusion demo on first nuScenes sample (LIDAR + CAM_FRONT).')
    parser.add_argument('--cfg_file', type=str, default='cfgs/nuscenes_models/bevfusion_front120_filter.yaml')
    parser.add_argument('--ckpt', type=str, required=True, help='path to BEVFusion checkpoint')
    parser.add_argument('--nuscenes_root', type=str, default=None,
                        help='nuScenes data root (e.g. .../v1.0-trainval). Default: cfg DATA_PATH/VERSION.')
    parser.add_argument('--sample_index', type=int, default=0, help='which sample index (default: 0 = first)')
    parser.add_argument('--save_image', type=str, default='demo_nuscenes_first.png', help='output image path')
    parser.add_argument('--no_viz', action='store_true', help='headless: do not show GUI, only save image')
    args = parser.parse_args()
    cfg_from_yaml_file(args.cfg_file, cfg)
    return args, cfg


def main():
    args, cfg = parse_config()
    logger = common_utils.create_logger()
    logger.info('BEVFusion demo: first nuScenes sample (LIDAR + CAM_FRONT), save image.')

    # Dataset root: NuScenesDataset does root_path / VERSION internally, so pass parent of versioned dir
    # (e.g. .../data/nuscenes) when user gives .../v1.0-trainval.
    version = cfg.DATA_CONFIG.VERSION
    if args.nuscenes_root:
        p = Path(args.nuscenes_root).resolve()
        root_path = p.parent if p.name == version else p
    else:
        root_path = Path(cfg.DATA_CONFIG.DATA_PATH) / version
        if not root_path.is_absolute():
            root_path = (Path(__file__).resolve().parent / root_path).resolve()
    logger.info('nuScenes root (data dir): %s (dataset will use %s)', root_path, root_path / version)

    dataset = NuScenesDataset(
        dataset_cfg=cfg.DATA_CONFIG,
        class_names=cfg.CLASS_NAMES,
        training=False,
        root_path=root_path,
        logger=logger,
    )
    if len(dataset) == 0:
        raise FileNotFoundError(
            'No samples in NuScenes dataset. Generate infos first, e.g.: '
            'python -m pcdet.datasets.nuscenes.nuscenes_dataset --func create_nuscenes_infos '
            '--cfg_file cfgs/dataset_configs/nuscenes_dataset.yaml --version v1.0-trainval --with_cam'
        )
    idx = min(args.sample_index, len(dataset) - 1)
    logger.info('Using sample index %d (total %d)', idx, len(dataset))

    model = build_network(
        model_cfg=cfg.MODEL,
        num_class=len(cfg.CLASS_NAMES),
        dataset=dataset,
    )
    model.load_params_from_file(filename=args.ckpt, logger=logger, to_cpu=True)
    model.cuda()
    model.eval()

    data_dict = dataset.collate_batch([dataset[idx]])
    load_data_to_gpu(data_dict)
    with torch.no_grad():
        pred_dicts, _ = model.forward(data_dict)

    save_path = args.save_image
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    need_viz = (not args.no_viz or save_path) and V is not None
    if need_viz:
        try:
            V.draw_scenes(
                points=data_dict['points'][:, 1:],
                ref_boxes=pred_dicts[0]['pred_boxes'],
                ref_scores=pred_dicts[0]['pred_scores'],
                ref_labels=pred_dicts[0]['pred_labels'],
                save_path=save_path,
                run_interactive=not args.no_viz,
            )
            if save_path:
                logger.info('Saved image to %s', save_path)
        except Exception as e:
            logger.warning('Visualization failed: %s', e)
    else:
        if V is None and save_path:
            logger.warning('Cannot save image: no open3d/mayavi. Install open3d for headless save.')
    n_boxes = pred_dicts[0]['pred_boxes'].shape[0]
    logger.info('Predicted %d boxes. Demo done.', n_boxes)


if __name__ == '__main__':
    main()
