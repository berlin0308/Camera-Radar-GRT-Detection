"""
Run BEVFusion on multiple nuScenes frames (LIDAR + CAM_FRONT) and save as MP4 video.
Frames can be dataset order (--num_frames from --sample_start) or consecutive in one scene (--one_scene).
"""
import _init_path
import argparse
import shutil
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import torch

from pcdet.config import cfg, cfg_from_yaml_file
from pcdet.datasets import NuScenesDataset
from pcdet.models import build_network, load_data_to_gpu
from pcdet.utils import common_utils

V = None
try:
    import open3d
    from visual_utils import open3d_vis_utils as V
except Exception:
    try:
        import mayavi.mlab as mlab
        from visual_utils import visualize_utils as V
    except Exception:
        pass


def _scene_id_from_info(info):
    """Extract scene id from lidar_path, e.g. 'samples/LIDAR_TOP/n008-xxx__LIDAR_TOP__...' -> 'n008-xxx'."""
    path = info.get('lidar_path', '')
    if '__LIDAR_TOP__' in path:
        return path.split('__LIDAR_TOP__')[0].split('/')[-1]
    return path.split('/')[-1].split('__')[0] if '__' in path else path


def _indices_one_scene(dataset, num_frames):
    """Return list of dataset indices that form consecutive frames in one scene (same scene_id)."""
    scene_to_indices = {}
    for idx in range(len(dataset)):
        info = dataset.infos[idx]
        sid = _scene_id_from_info(info)
        scene_to_indices.setdefault(sid, []).append(idx)
    for sid, indices in scene_to_indices.items():
        if len(indices) >= num_frames:
            return sorted(indices)[:num_frames]
    return None


def parse_config():
    parser = argparse.ArgumentParser(description='BEVFusion demo on multiple nuScenes frames, output MP4.')
    parser.add_argument('--cfg_file', type=str, default='cfgs/nuscenes_models/bevfusion_front120_filter.yaml')
    parser.add_argument('--ckpt', type=str, required=True, help='path to BEVFusion checkpoint')
    parser.add_argument('--nuscenes_root', type=str, default=None,
                        help='nuScenes root (e.g. .../v1.0-trainval). Default: from config.')
    parser.add_argument('--num_frames', type=int, default=50, help='number of frames to render')
    parser.add_argument('--sample_start', type=int, default=0, help='start sample index (ignored if --one_scene)')
    parser.add_argument('--one_scene', action='store_true',
                        help='use consecutive frames from a single scene (temporally ordered)')
    parser.add_argument('--output_mp4', type=str, default='demo_nuscenes.mp4', help='output video path')
    parser.add_argument('--fps', type=float, default=10.0, help='output video FPS')
    parser.add_argument('--no_viz', action='store_true', help='headless (no GUI)')
    args = parser.parse_args()
    cfg_from_yaml_file(args.cfg_file, cfg)
    return args, cfg


def main():
    args, cfg = parse_config()
    logger = common_utils.create_logger()
    logger.info('BEVFusion multi-frame demo -> MP4 (LIDAR + CAM_FRONT).')

    version = cfg.DATA_CONFIG.VERSION
    if args.nuscenes_root:
        p = Path(args.nuscenes_root).resolve()
        root_path = p.parent if p.name == version else p
    else:
        root_path = Path(cfg.DATA_CONFIG.DATA_PATH) / version
        if not root_path.is_absolute():
            root_path = (Path(__file__).resolve().parent / root_path).resolve()

    dataset = NuScenesDataset(
        dataset_cfg=cfg.DATA_CONFIG,
        class_names=cfg.CLASS_NAMES,
        training=False,
        root_path=root_path,
        logger=logger,
    )
    if len(dataset) == 0:
        raise FileNotFoundError('No samples. Generate nuscenes infos first.')

    if args.one_scene:
        indices = _indices_one_scene(dataset, args.num_frames)
        if indices is None:
            raise RuntimeError(
                'No single scene has >= %d samples. Try smaller --num_frames or drop --one_scene.' % args.num_frames
            )
        logger.info('Using %d consecutive frames from one scene (indices %s...)', len(indices), indices[:5])
    else:
        end = min(args.sample_start + args.num_frames, len(dataset))
        indices = list(range(args.sample_start, end))
        logger.info('Using dataset indices %d..%d (%d frames). Not necessarily same scene.',
                    args.sample_start, end - 1, len(indices))

    if len(indices) == 0:
        raise ValueError('No frames to render.')

    model = build_network(
        model_cfg=cfg.MODEL,
        num_class=len(cfg.CLASS_NAMES),
        dataset=dataset,
    )
    model.load_params_from_file(filename=args.ckpt, logger=logger, to_cpu=True)
    model.cuda()
    model.eval()

    if V is None:
        raise RuntimeError('Need open3d or mayavi for rendering. Install open3d for headless video.')

    video_frames_dir = tempfile.mkdtemp(prefix='openpcdet_nuscenes_frames_')
    try:
        with torch.no_grad():
            for k, idx in enumerate(indices):
                logger.info('Frame %d/%d (dataset index %d)', k + 1, len(indices), idx)
                data_dict = dataset.collate_batch([dataset[idx]])
                load_data_to_gpu(data_dict)
                pred_dicts, _ = model.forward(data_dict)

                save_path = str(Path(video_frames_dir) / f'frame_{k:06d}.png')
                gt_boxes = data_dict.get('gt_boxes')
                if gt_boxes is not None and isinstance(gt_boxes, torch.Tensor):
                    gt_boxes = gt_boxes[0].cpu().numpy()
                try:
                    V.draw_scenes(
                        points=data_dict['points'][:, 1:],
                        gt_boxes=gt_boxes,
                        ref_boxes=pred_dicts[0]['pred_boxes'],
                        ref_scores=pred_dicts[0]['pred_scores'],
                        ref_labels=pred_dicts[0]['pred_labels'],
                        save_path=save_path,
                        run_interactive=False,
                    )
                except Exception as e:
                    logger.warning('Visualization failed for frame %d: %s', k, e)

        frame_files = sorted(Path(video_frames_dir).glob('frame_*.png'))
        if not frame_files:
            logger.warning('No frames saved; video not written.')
            sys.exit(1)
        first = cv2.imread(str(frame_files[0]))
        if first is None:
            logger.warning('Could not read frame images; video not written.')
            return
        h, w = first.shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(args.output_mp4, fourcc, args.fps, (w, h))
        for fp in frame_files:
            im = cv2.imread(str(fp))
            if im is not None:
                out.write(im)
        out.release()
        logger.info('Saved video to %s (%d frames, %.1f fps)', args.output_mp4, len(frame_files), args.fps)
    finally:
        shutil.rmtree(video_frames_dir, ignore_errors=True)


if __name__ == '__main__':
    main()
