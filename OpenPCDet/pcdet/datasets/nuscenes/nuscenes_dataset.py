import copy
import pickle
from pathlib import Path

import numpy as np
from tqdm import tqdm

from ...ops.roiaware_pool3d import roiaware_pool3d_utils
from ...utils import common_utils
from ..dataset import DatasetTemplate
from pyquaternion import Quaternion
from PIL import Image


class NuScenesDataset(DatasetTemplate):
    def __init__(self, dataset_cfg, class_names, training=True, root_path=None, logger=None):
        root_path = (root_path if root_path is not None else Path(dataset_cfg.DATA_PATH)) / dataset_cfg.VERSION
        super().__init__(
            dataset_cfg=dataset_cfg, class_names=class_names, training=training, root_path=root_path, logger=logger
        )
        self.infos = []
        self.camera_config = self.dataset_cfg.get('CAMERA_CONFIG', None)
        if self.camera_config is not None:
            self.use_camera = self.camera_config.get('USE_CAMERA', True)
            self.camera_image_config = self.camera_config.IMAGE
            # If set, only load these cameras (e.g. ['CAM_FRONT'] for single front-cam).
            _default_cams = [
                'CAM_FRONT', 'CAM_FRONT_RIGHT', 'CAM_FRONT_LEFT',
                'CAM_BACK', 'CAM_BACK_LEFT', 'CAM_BACK_RIGHT',
            ]
            self.camera_names = self.camera_config.get('CAMERA_NAMES', _default_cams)
        else:
            self.use_camera = False
            self.camera_names = []

        self.include_nuscenes_data(self.mode)
        if self.training and self.dataset_cfg.get('BALANCED_RESAMPLING', False):
            self.infos = self.balanced_infos_resampling(self.infos)

    def include_nuscenes_data(self, mode):
        self.logger.info('Loading NuScenes dataset')
        nuscenes_infos = []

        for info_path in self.dataset_cfg.INFO_PATH[mode]:
            info_path = self.root_path / info_path
            if not info_path.exists():
                continue
            with open(info_path, 'rb') as f:
                infos = pickle.load(f)
                nuscenes_infos.extend(infos)

        self.infos.extend(nuscenes_infos)
        self.logger.info('Total samples for NuScenes dataset: %d' % (len(nuscenes_infos)))

    def balanced_infos_resampling(self, infos):
        """
        Class-balanced sampling of nuScenes dataset from https://arxiv.org/abs/1908.09492
        """
        if self.class_names is None:
            return infos

        cls_infos = {name: [] for name in self.class_names}
        for info in infos:
            for name in set(info['gt_names']):
                if name in self.class_names:
                    cls_infos[name].append(info)

        duplicated_samples = sum([len(v) for _, v in cls_infos.items()])
        cls_dist = {k: len(v) / duplicated_samples for k, v in cls_infos.items()}

        sampled_infos = []

        frac = 1.0 / len(self.class_names)
        ratios = [frac / v for v in cls_dist.values()]

        for cur_cls_infos, ratio in zip(list(cls_infos.values()), ratios):
            sampled_infos += np.random.choice(
                cur_cls_infos, int(len(cur_cls_infos) * ratio)
            ).tolist()
        self.logger.info('Total samples after balanced resampling: %s' % (len(sampled_infos)))

        cls_infos_new = {name: [] for name in self.class_names}
        for info in sampled_infos:
            for name in set(info['gt_names']):
                if name in self.class_names:
                    cls_infos_new[name].append(info)

        cls_dist_new = {k: len(v) / len(sampled_infos) for k, v in cls_infos_new.items()}

        return sampled_infos

    def get_sweep(self, sweep_info):
        def remove_ego_points(points, center_radius=1.0):
            mask = ~((np.abs(points[:, 0]) < center_radius) & (np.abs(points[:, 1]) < center_radius))
            return points[mask]

        lidar_path = self.root_path / sweep_info['lidar_path']
        points_sweep = np.fromfile(str(lidar_path), dtype=np.float32, count=-1).reshape([-1, 5])[:, :4]
        points_sweep = remove_ego_points(points_sweep).T
        if sweep_info['transform_matrix'] is not None:
            num_points = points_sweep.shape[1]
            points_sweep[:3, :] = sweep_info['transform_matrix'].dot(
                np.vstack((points_sweep[:3, :], np.ones(num_points))))[:3, :]

        cur_times = sweep_info['time_lag'] * np.ones((1, points_sweep.shape[1]))
        return points_sweep.T, cur_times.T

    def get_lidar_with_sweeps(self, index, max_sweeps=1):
        info = self.infos[index]
        lidar_path = self.root_path / info['lidar_path']
        points = np.fromfile(str(lidar_path), dtype=np.float32, count=-1).reshape([-1, 5])[:, :4]

        sweep_points_list = [points]
        sweep_times_list = [np.zeros((points.shape[0], 1))]

        for k in np.random.choice(len(info['sweeps']), max_sweeps - 1, replace=False):
            points_sweep, times_sweep = self.get_sweep(info['sweeps'][k])
            sweep_points_list.append(points_sweep)
            sweep_times_list.append(times_sweep)

        points = np.concatenate(sweep_points_list, axis=0)
        times = np.concatenate(sweep_times_list, axis=0).astype(points.dtype)

        points = np.concatenate((points, times), axis=1)
        return points

    def crop_image(self, input_dict):
        W, H = input_dict["ori_shape"]
        imgs = input_dict["camera_imgs"]
        img_process_infos = []
        crop_images = []
        for img in imgs:
            if self.training == True:
                fH, fW = self.camera_image_config.FINAL_DIM
                resize_lim = self.camera_image_config.RESIZE_LIM_TRAIN
                resize = np.random.uniform(*resize_lim)
                resize_dims = (int(W * resize), int(H * resize))
                newW, newH = resize_dims
                crop_h = newH - fH
                crop_w = int(np.random.uniform(0, max(0, newW - fW)))
                crop = (crop_w, crop_h, crop_w + fW, crop_h + fH)
            else:
                fH, fW = self.camera_image_config.FINAL_DIM
                resize_lim = self.camera_image_config.RESIZE_LIM_TEST
                resize = np.mean(resize_lim)
                resize_dims = (int(W * resize), int(H * resize))
                newW, newH = resize_dims
                crop_h = newH - fH
                crop_w = int(max(0, newW - fW) / 2)
                crop = (crop_w, crop_h, crop_w + fW, crop_h + fH)
            
            # reisze and crop image
            img = img.resize(resize_dims)
            img = img.crop(crop)
            crop_images.append(img)
            img_process_infos.append([resize, crop, False, 0])
        
        input_dict['img_process_infos'] = img_process_infos
        input_dict['camera_imgs'] = crop_images
        return input_dict

    def apply_front_fov_filter_after_augmentation(self, data_dict):
        """
        Keep lidar points and GT boxes whose (x,y) center lies in front horizontal FOV (lidar frame, after aug).
        Controlled by CAMERA_CONFIG.FILTER_GT_AND_POINTS_FRONT_FOV and FRONT_FOV_* (default 120 deg).
        """
        cc = self.camera_config
        if cc is None or not cc.get('FILTER_GT_AND_POINTS_FRONT_FOV', False):
            return data_dict
        from . import nuscenes_utils

        fov_deg = float(cc.get('FRONT_FOV_DEG', 120))
        min_x = float(cc.get('FRONT_FOV_MIN_X', 0.1))
        max_range = float(cc.get('FRONT_FOV_MAX_RANGE', 50.0))
        pts = data_dict.get('points')
        if pts is not None and len(pts) > 0:
            mask = nuscenes_utils.points_xy_in_front_fov(
                pts, fov_deg=fov_deg, min_x=min_x, max_range=max_range
            )
            data_dict['points'] = pts[mask]
        if data_dict.get('gt_boxes') is not None and len(data_dict['gt_boxes']) > 0:
            gb = data_dict['gt_boxes']
            mask = nuscenes_utils.boxes_in_front_fov(
                gb[:, 0:2], fov_deg=fov_deg, min_x=min_x, max_range=max_range
            )
            data_dict['gt_boxes'] = gb[mask]
            if data_dict.get('gt_names') is not None:
                gn = np.asarray(data_dict['gt_names'], dtype=object)
                data_dict['gt_names'] = gn[mask]
        return data_dict

    def load_camera_info(self, input_dict, info):
        input_dict["image_paths"] = []
        input_dict["lidar2camera"] = []
        input_dict["lidar2image"] = []
        input_dict["camera2ego"] = []
        input_dict["camera_intrinsics"] = []
        input_dict["camera2lidar"] = []

        cam_keys = [k for k in self.camera_names if k in info["cams"]]
        for cam_key in cam_keys:
            camera_info = info["cams"][cam_key]
            input_dict["image_paths"].append(camera_info["data_path"])

            # lidar to camera transform
            lidar2camera_r = np.linalg.inv(camera_info["sensor2lidar_rotation"])
            lidar2camera_t = (
                camera_info["sensor2lidar_translation"] @ lidar2camera_r.T
            )
            lidar2camera_rt = np.eye(4).astype(np.float32)
            lidar2camera_rt[:3, :3] = lidar2camera_r.T
            lidar2camera_rt[3, :3] = -lidar2camera_t
            input_dict["lidar2camera"].append(lidar2camera_rt.T)

            # camera intrinsics
            camera_intrinsics = np.eye(4).astype(np.float32)
            camera_intrinsics[:3, :3] = camera_info["camera_intrinsics"]
            input_dict["camera_intrinsics"].append(camera_intrinsics)

            # lidar to image transform
            lidar2image = camera_intrinsics @ lidar2camera_rt.T
            input_dict["lidar2image"].append(lidar2image)

            # camera to ego transform
            camera2ego = np.eye(4).astype(np.float32)
            camera2ego[:3, :3] = Quaternion(
                camera_info["sensor2ego_rotation"]
            ).rotation_matrix
            camera2ego[:3, 3] = camera_info["sensor2ego_translation"]
            input_dict["camera2ego"].append(camera2ego)

            # camera to lidar transform
            camera2lidar = np.eye(4).astype(np.float32)
            camera2lidar[:3, :3] = camera_info["sensor2lidar_rotation"]
            camera2lidar[:3, 3] = camera_info["sensor2lidar_translation"]
            input_dict["camera2lidar"].append(camera2lidar)
        # read image
        filename = input_dict["image_paths"]
        images = []
        for name in filename:
            images.append(Image.open(str(self.root_path / name)))
        
        input_dict["camera_imgs"] = images
        input_dict["ori_shape"] = images[0].size
        
        # resize and crop image
        input_dict = self.crop_image(input_dict)

        return input_dict

    def __len__(self):
        if self._merge_all_iters_to_one_epoch:
            return len(self.infos) * self.total_epochs

        return len(self.infos)

    def __getitem__(self, index):
        if self._merge_all_iters_to_one_epoch:
            index = index % len(self.infos)

        info = copy.deepcopy(self.infos[index])
        points = self.get_lidar_with_sweeps(index, max_sweeps=self.dataset_cfg.MAX_SWEEPS)

        input_dict = {
            'points': points,
            'frame_id': Path(info['lidar_path']).stem,
            'metadata': {'token': info['token']}
        }

        if 'gt_boxes' in info:
            if self.dataset_cfg.get('FILTER_MIN_POINTS_IN_GT', False):
                mask = (info['num_lidar_pts'] > self.dataset_cfg.FILTER_MIN_POINTS_IN_GT - 1)
            else:
                mask = None

            input_dict.update({
                'gt_names': info['gt_names'] if mask is None else info['gt_names'][mask],
                'gt_boxes': info['gt_boxes'] if mask is None else info['gt_boxes'][mask]
            })
        if self.use_camera:
            input_dict = self.load_camera_info(input_dict, info)

        data_dict = self.prepare_data(data_dict=input_dict)

        if self.dataset_cfg.get('SET_NAN_VELOCITY_TO_ZEROS', False) and 'gt_boxes' in info:
            gt_boxes = data_dict['gt_boxes']
            gt_boxes[np.isnan(gt_boxes)] = 0
            data_dict['gt_boxes'] = gt_boxes

        if not self.dataset_cfg.PRED_VELOCITY and 'gt_boxes' in data_dict:
            data_dict['gt_boxes'] = data_dict['gt_boxes'][:, [0, 1, 2, 3, 4, 5, 6, -1]]

        if self.training and self.dataset_cfg.get('BEV_ALIGN_DUAL_PREPARE', False):
            data_dict_b = self.prepare_data(copy.deepcopy(input_dict))
            for k, v in data_dict_b.items():
                data_dict['bev_align_' + k] = v
            if self.dataset_cfg.get('SET_NAN_VELOCITY_TO_ZEROS', False) and 'bev_align_gt_boxes' in data_dict:
                gb2 = data_dict['bev_align_gt_boxes']
                gb2[np.isnan(gb2)] = 0
                data_dict['bev_align_gt_boxes'] = gb2
            if not self.dataset_cfg.PRED_VELOCITY and 'bev_align_gt_boxes' in data_dict:
                data_dict['bev_align_gt_boxes'] = data_dict['bev_align_gt_boxes'][:, [0, 1, 2, 3, 4, 5, 6, -1]]
            data_dict['bev_align_has_view2'] = True
        else:
            data_dict['bev_align_has_view2'] = False

        return data_dict

    def evaluation(self, det_annos, class_names, **kwargs):
        import json
        output_path = Path(kwargs['output_path'])
        output_path.mkdir(exist_ok=True, parents=True)
        # Custom / Cosmos data: run nuScenes-style mAP/NDS using GT from infos and pred from det_annos
        version = getattr(self.dataset_cfg, 'VERSION', '')
        if not version or version not in ('v1.0-trainval', 'v1.0-test', 'v1.0-mini'):
            def _default(o):
                if isinstance(o, np.ndarray):
                    return o.tolist()
                raise TypeError(type(o))
            res_path = output_path / 'results_det_annos.json'
            with open(res_path, 'w') as f:
                json.dump(det_annos, f, indent=0, default=_default)
            self.logger.info('Predictions saved to %s' % res_path)
            # Build EvalBoxes from Cosmos infos (GT) and det_annos (pred), then run nuScenes-style eval
            try:
                from . import nuscenes_utils
                cc = self.camera_config or {}
                eval_fov = cc.get('EVAL_FRONT_FOV_ONLY', False)
                fov_deg = float(cc.get('FRONT_FOV_DEG', 120))
                fov_min_x = float(cc.get('FRONT_FOV_MIN_X', 0.1))
                fov_max_range = float(cc.get('FRONT_FOV_MAX_RANGE', 50.0))
                if eval_fov:
                    self.logger.info(
                        'Cosmos eval: EVAL_FRONT_FOV_ONLY (FRONT_FOV_DEG=%.1f, max_range=%.1f).'
                        % (fov_deg, fov_max_range)
                    )
                gt_boxes = nuscenes_utils.build_cosmos_gt_eval_boxes(self.infos, class_names)
                pred_boxes = nuscenes_utils.build_cosmos_pred_eval_boxes(det_annos)
                result_str, result_dict = nuscenes_utils.run_cosmos_nuscenes_style_eval(
                    gt_boxes,
                    pred_boxes,
                    class_names,
                    eval_front_fov_only=eval_fov,
                    fov_deg=fov_deg,
                    fov_min_x=fov_min_x,
                    fov_max_range=fov_max_range,
                )
                self.logger.info(result_str)
                return result_str, result_dict
            except Exception as e:
                self.logger.warning('Cosmos nuScenes-style eval failed: %s' % e)
                return 'Custom/Cosmos eval: predictions saved to %s (eval failed: %s)' % (res_path, e), {}

        from nuscenes.nuscenes import NuScenes
        from . import nuscenes_utils
        nusc = NuScenes(version=self.dataset_cfg.VERSION, dataroot=str(self.root_path), verbose=True)
        nusc_annos = nuscenes_utils.transform_det_annos_to_nusc_annos(det_annos, nusc)
        nusc_annos['meta'] = {
            'use_camera': False,
            'use_lidar': True,
            'use_radar': False,
            'use_map': False,
            'use_external': False,
        }

        output_path = Path(kwargs['output_path'])
        output_path.mkdir(exist_ok=True, parents=True)
        res_path = str(output_path / 'results_nusc.json')
        with open(res_path, 'w') as f:
            json.dump(nusc_annos, f)

        self.logger.info(f'The predictions of NuScenes have been saved to {res_path}')

        if self.dataset_cfg.VERSION == 'v1.0-test':
            return 'No ground-truth annotations for evaluation', {}

        from nuscenes.eval.detection.config import config_factory
        from nuscenes.eval.common.loaders import load_prediction, load_gt, add_center_dist
        from nuscenes.eval.common.data_classes import EvalBoxes
        from nuscenes.eval.detection.data_classes import DetectionBox, DetectionMetrics, DetectionMetricDataList
        from nuscenes.eval.detection.algo import accumulate, calc_ap, calc_tp
        from nuscenes.eval.detection.constants import TP_METRICS

        eval_set_map = {
            'v1.0-mini': 'mini_val',
            'v1.0-trainval': 'val',
            'v1.0-test': 'test'
        }
        try:
            eval_version = 'detection_cvpr_2019'
            eval_config = config_factory(eval_version)
        except Exception:
            eval_version = 'cvpr_2019'
            eval_config = config_factory(eval_version)

        eval_set = eval_set_map[self.dataset_cfg.VERSION]
        max_eval_samples = kwargs.get('max_eval_samples', None)
        cc = self.camera_config or {}
        eval_front_fov_only = cc.get('EVAL_FRONT_FOV_ONLY', False) or kwargs.get('eval_front_fov_only', False)
        fov_deg = float(cc.get('FRONT_FOV_DEG', 70))
        fov_min_x = float(cc.get('FRONT_FOV_MIN_X', 0.1))
        fov_max_range = float(cc.get('FRONT_FOV_MAX_RANGE', 50.0))

        use_manual_path = max_eval_samples is not None or eval_front_fov_only
        if use_manual_path:
            verbose = False
            if max_eval_samples is not None:
                self.logger.info('Partial eval (%d samples): running NuScenes metrics on subset.', len(det_annos))
            if eval_front_fov_only:
                self.logger.info(
                    'Eval restricted to front-camera FOV (%.1f deg, max_range=%.1fm, min_x=%.2f).'
                    % (fov_deg, fov_max_range, fov_min_x)
                )
            pred_boxes, meta = load_prediction(
                res_path, eval_config.max_boxes_per_sample, DetectionBox, verbose=verbose
            )
            gt_boxes_full = load_gt(nusc, eval_set, DetectionBox, verbose=verbose)
            if max_eval_samples is not None:
                gt_boxes = EvalBoxes()
                for st in pred_boxes.sample_tokens:
                    if st in gt_boxes_full.boxes:
                        gt_boxes.add_boxes(st, list(gt_boxes_full.boxes[st]))
                    else:
                        gt_boxes.add_boxes(st, [])
            else:
                gt_boxes = gt_boxes_full
            if eval_front_fov_only:
                # Training FOV is in LIDAR frame; DetectionBox translations are global — pass nusc.
                pred_boxes = nuscenes_utils.filter_eval_boxes_by_front_fov(
                    pred_boxes,
                    fov_deg=fov_deg,
                    min_x=fov_min_x,
                    max_range=fov_max_range,
                    nusc=nusc,
                )
                gt_boxes = nuscenes_utils.filter_eval_boxes_by_front_fov(
                    gt_boxes,
                    fov_deg=fov_deg,
                    min_x=fov_min_x,
                    max_range=fov_max_range,
                    nusc=nusc,
                )
            pred_boxes = add_center_dist(nusc, pred_boxes)
            gt_boxes = add_center_dist(nusc, gt_boxes)
            # Upstream filter_eval_boxes uses first dict key's first box; use robust variant for FOV eval.
            pred_boxes = nuscenes_utils.filter_eval_boxes_robust(
                nusc, pred_boxes, eval_config.class_range, verbose=verbose
            )
            gt_boxes = nuscenes_utils.filter_eval_boxes_robust(
                nusc, gt_boxes, eval_config.class_range, verbose=verbose
            )
            metric_data_list = DetectionMetricDataList()
            for class_name in eval_config.class_names:
                for dist_th in eval_config.dist_ths:
                    md = accumulate(gt_boxes, pred_boxes, class_name, eval_config.dist_fcn_callable, dist_th)
                    metric_data_list.set(class_name, dist_th, md)
            metrics = DetectionMetrics(eval_config)
            for class_name in eval_config.class_names:
                for dist_th in eval_config.dist_ths:
                    ap = calc_ap(metric_data_list[(class_name, dist_th)], eval_config.min_recall, eval_config.min_precision)
                    metrics.add_label_ap(class_name, dist_th, ap)
                for metric_name in TP_METRICS:
                    if class_name in ['traffic_cone'] and metric_name in ['attr_err', 'vel_err', 'orient_err']:
                        tp = float('nan')
                    elif class_name in ['barrier'] and metric_name in ['attr_err', 'vel_err']:
                        tp = float('nan')
                    else:
                        md = metric_data_list[(class_name, eval_config.dist_th_tp)]
                        tp = calc_tp(md, eval_config.min_recall, metric_name)
                    metrics.add_label_tp(class_name, metric_name, tp)
            metrics.add_runtime(0.0)
            metrics_summary = metrics.serialize()
            metrics_summary['meta'] = meta.copy()
            if max_eval_samples is not None:
                metrics_summary['meta']['partial_eval_samples'] = len(pred_boxes.sample_tokens)
            if eval_front_fov_only:
                metrics_summary['meta']['eval_front_fov_only'] = True
                metrics_summary['meta']['front_fov_deg'] = fov_deg
                metrics_summary['meta']['front_fov_max_range'] = fov_max_range
            with open(output_path / 'metrics_summary.json', 'w') as f:
                json.dump(metrics_summary, f, indent=2)
        else:
            from nuscenes.eval.detection.evaluate import NuScenesEval
            nusc_eval = NuScenesEval(
                nusc,
                config=eval_config,
                result_path=res_path,
                eval_set=eval_set,
                output_dir=str(output_path),
                verbose=True,
            )
            metrics_summary = nusc_eval.main(plot_examples=0, render_curves=False)

        result_str, result_dict = nuscenes_utils.format_nuscene_results(
            metrics_summary, self.class_names, version=eval_version
        )
        return result_str, result_dict

    def create_groundtruth_database(self, used_classes=None, max_sweeps=10):
        import torch

        database_save_path = self.root_path / f'gt_database_{max_sweeps}sweeps_withvelo'
        db_info_save_path = self.root_path / f'nuscenes_dbinfos_{max_sweeps}sweeps_withvelo.pkl'

        database_save_path.mkdir(parents=True, exist_ok=True)
        all_db_infos = {}

        for idx in tqdm(range(len(self.infos))):
            sample_idx = idx
            info = self.infos[idx]
            points = self.get_lidar_with_sweeps(idx, max_sweeps=max_sweeps)
            gt_boxes = info['gt_boxes']
            gt_names = info['gt_names']

            box_idxs_of_pts = roiaware_pool3d_utils.points_in_boxes_gpu(
                torch.from_numpy(points[:, 0:3]).unsqueeze(dim=0).float().cuda(),
                torch.from_numpy(gt_boxes[:, 0:7]).unsqueeze(dim=0).float().cuda()
            ).long().squeeze(dim=0).cpu().numpy()

            for i in range(gt_boxes.shape[0]):
                filename = '%s_%s_%d.bin' % (sample_idx, gt_names[i], i)
                filepath = database_save_path / filename
                gt_points = points[box_idxs_of_pts == i]

                gt_points[:, :3] -= gt_boxes[i, :3]
                with open(filepath, 'w') as f:
                    gt_points.tofile(f)

                if (used_classes is None) or gt_names[i] in used_classes:
                    db_path = str(filepath.relative_to(self.root_path))  # gt_database/xxxxx.bin
                    db_info = {'name': gt_names[i], 'path': db_path, 'image_idx': sample_idx, 'gt_idx': i,
                               'box3d_lidar': gt_boxes[i], 'num_points_in_gt': gt_points.shape[0]}
                    if gt_names[i] in all_db_infos:
                        all_db_infos[gt_names[i]].append(db_info)
                    else:
                        all_db_infos[gt_names[i]] = [db_info]
        for k, v in all_db_infos.items():
            print('Database %s: %d' % (k, len(v)))

        with open(db_info_save_path, 'wb') as f:
            pickle.dump(all_db_infos, f)


def create_nuscenes_val_weather_subsets(version, root_nuscenes, max_sweeps=10):
    """
    Build val-only subsets where scene.description contains 'rain' or 'night' (whole-word match).

    Requires existing ``nuscenes_infos_{max_sweeps}sweeps_val.pkl`` under ``root_nuscenes/version/``.
    Use the same ``--with_cam`` setting as when that val pkl was generated (BEVFusion needs camera fields).
    """
    import pickle
    from pathlib import Path

    from . import nuscenes_utils

    root = Path(root_nuscenes) / version
    val_pkl = root / ('nuscenes_infos_%dsweeps_val.pkl' % max_sweeps)
    if not val_pkl.is_file():
        raise FileNotFoundError(
            '%s not found. Run create_nuscenes_infos first (add --with_cam for BEVFusion).' % val_pkl
        )
    with open(val_pkl, 'rb') as f:
        val_infos = pickle.load(f)
    print('Loaded %d val infos from %s' % (len(val_infos), val_pkl))

    table_root = root / version
    return nuscenes_utils.write_nuscenes_val_rain_night_subset_pkls_from_json(
        val_infos=val_infos, max_sweeps=max_sweeps, save_dir=root, table_root=table_root
    )


def create_nuscenes_info(
    version,
    data_path,
    save_path,
    max_sweeps=10,
    with_cam=False,
    train_sample_ratio=None,
    train_subsample_seed=42,
    train_info_out_name=None,
):
    from nuscenes.nuscenes import NuScenes
    from nuscenes.utils import splits
    from . import nuscenes_utils
    data_path = data_path / version
    save_path = save_path / version

    assert version in ['v1.0-trainval', 'v1.0-test', 'v1.0-mini']
    if version == 'v1.0-trainval':
        train_scenes = splits.train
        val_scenes = splits.val
    elif version == 'v1.0-test':
        train_scenes = splits.test
        val_scenes = []
    elif version == 'v1.0-mini':
        train_scenes = splits.mini_train
        val_scenes = splits.mini_val
    else:
        raise NotImplementedError

    nusc = NuScenes(version=version, dataroot=data_path, verbose=True)
    available_scenes = nuscenes_utils.get_available_scenes(nusc)
    available_scene_names = [s['name'] for s in available_scenes]
    train_scenes = list(filter(lambda x: x in available_scene_names, train_scenes))
    val_scenes = list(filter(lambda x: x in available_scene_names, val_scenes))
    train_scenes = set([available_scenes[available_scene_names.index(s)]['token'] for s in train_scenes])
    val_scenes = set([available_scenes[available_scene_names.index(s)]['token'] for s in val_scenes])

    print('%s: train scene(%d), val scene(%d)' % (version, len(train_scenes), len(val_scenes)))

    train_nusc_infos, val_nusc_infos = nuscenes_utils.fill_trainval_infos(
        data_path=data_path, nusc=nusc, train_scenes=train_scenes, val_scenes=val_scenes,
        test='test' in version, max_sweeps=max_sweeps, with_cam=with_cam
    )

    if version == 'v1.0-test':
        print('test sample: %d' % len(train_nusc_infos))
        with open(save_path / f'nuscenes_infos_{max_sweeps}sweeps_test.pkl', 'wb') as f:
            pickle.dump(train_nusc_infos, f)
    else:
        print('train sample: %d, val sample: %d' % (len(train_nusc_infos), len(val_nusc_infos)))
        train_to_save = train_nusc_infos
        train_pkl_name = f'nuscenes_infos_{max_sweeps}sweeps_train.pkl'
        if train_sample_ratio is not None and 0 < float(train_sample_ratio) < 1:
            # train_nusc_infos = official train split keyframes only (~28130 for v1.0-trainval);
            # val_nusc_infos = val split (~6019). Subsample applies ONLY to train, never to val.
            n_full = len(train_nusc_infos)
            n_val = len(val_nusc_infos)
            n_keep = max(1, int(n_full * float(train_sample_ratio)))
            rng = np.random.RandomState(int(train_subsample_seed))
            indices = rng.choice(n_full, size=n_keep, replace=False)
            indices.sort()
            train_to_save = [train_nusc_infos[i] for i in indices]
            print(
                'Train-split-only subsample for pkl: keep %d / %d train keyframes (ratio=%s, seed=%s). '
                'Full dataset is train+val=%d; val pkl still has all %d val keyframes.'
                % (
                    n_keep,
                    n_full,
                    train_sample_ratio,
                    train_subsample_seed,
                    n_full + n_val,
                    n_val,
                )
            )
            if train_info_out_name:
                train_pkl_name = train_info_out_name
            else:
                pct_int = int(round(float(train_sample_ratio) * 100))
                train_pkl_name = f'nuscenes_infos_{max_sweeps}sweeps_train_{pct_int}pct.pkl'
        with open(save_path / train_pkl_name, 'wb') as f:
            pickle.dump(train_to_save, f)
        print('Wrote train infos to %s' % (save_path / train_pkl_name))
        with open(save_path / f'nuscenes_infos_{max_sweeps}sweeps_val.pkl', 'wb') as f:
            pickle.dump(val_nusc_infos, f)


if __name__ == '__main__':
    import yaml
    import argparse
    from pathlib import Path
    from easydict import EasyDict

    parser = argparse.ArgumentParser(description='arg parser')
    parser.add_argument('--cfg_file', type=str, default=None, help='specify the config of dataset')
    parser.add_argument('--func', type=str, default='create_nuscenes_infos', help='')
    parser.add_argument('--version', type=str, default='v1.0-trainval', help='')
    parser.add_argument('--with_cam', action='store_true', default=False, help='use camera or not')
    parser.add_argument(
        '--train_sample_ratio',
        type=float,
        default=None,
        help='If in (0,1), randomly keep this fraction of the **train split keyframes only** (v1.0-trainval '
        '~28130), not val (~6019) and not train+val (~34149). Writes a separate train pkl; val pkl is still full.',
    )
    parser.add_argument('--train_subsample_seed', type=int, default=42, help='RNG seed for train subset pkl')
    parser.add_argument(
        '--train_info_out_name',
        type=str,
        default=None,
        help='Output filename for subset train pkl (default: nuscenes_infos_{N}sweeps_train_{pct}pct.pkl)',
    )
    parser.add_argument(
        '--nuscenes_root',
        type=str,
        default=None,
        help='nuScenes root directory containing the version folder (default: <OpenPCDet>/data/nuscenes)',
    )
    parser.add_argument(
        '--skip_gt_database',
        action='store_true',
        default=False,
        help='Skip create_groundtruth_database after writing pkls (e.g. when only refreshing a subset train pkl)',
    )
    args = parser.parse_args()

    if args.func == 'create_nuscenes_infos':
        dataset_cfg = EasyDict(yaml.safe_load(open(args.cfg_file)))
        ROOT_DIR = (Path(__file__).resolve().parent / '../../../').resolve()
        nusc_root = Path(args.nuscenes_root) if args.nuscenes_root else (ROOT_DIR / 'data' / 'nuscenes')
        dataset_cfg.VERSION = args.version
        create_nuscenes_info(
            version=dataset_cfg.VERSION,
            data_path=nusc_root,
            save_path=nusc_root,
            max_sweeps=dataset_cfg.MAX_SWEEPS,
            with_cam=args.with_cam,
            train_sample_ratio=args.train_sample_ratio,
            train_subsample_seed=args.train_subsample_seed,
            train_info_out_name=args.train_info_out_name,
        )

        subset_only = args.train_sample_ratio is not None and 0 < float(args.train_sample_ratio) < 1
        if subset_only or args.skip_gt_database:
            print(
                'Skipping create_groundtruth_database (subset train pkl or --skip_gt_database). '
                'Keep using nuscenes_dbinfos_* from the full train run.'
            )
        else:
            nuscenes_dataset = NuScenesDataset(
                dataset_cfg=dataset_cfg, class_names=None,
                root_path=nusc_root,
                logger=common_utils.create_logger(), training=True
            )
            nuscenes_dataset.create_groundtruth_database(max_sweeps=dataset_cfg.MAX_SWEEPS)

    elif args.func == 'create_nuscenes_val_weather_subsets':
        dataset_cfg = EasyDict(yaml.safe_load(open(args.cfg_file)))
        ROOT_DIR = (Path(__file__).resolve().parent / '../../../').resolve()
        ver = args.version or dataset_cfg.get('VERSION', 'v1.0-trainval')
        create_nuscenes_val_weather_subsets(
            version=ver,
            root_nuscenes=ROOT_DIR / 'data' / 'nuscenes',
            max_sweeps=dataset_cfg.MAX_SWEEPS,
        )

    else:
        raise NotImplementedError('Unsupported func: %s' % args.func)
