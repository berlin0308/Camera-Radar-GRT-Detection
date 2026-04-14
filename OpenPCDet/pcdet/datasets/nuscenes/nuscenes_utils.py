"""
The NuScenes data pre-processing and evaluation is modified from
https://github.com/traveller59/second.pytorch and https://github.com/poodarchu/Det3D
"""

import json
import operator
import pickle
import re
from functools import reduce
from pathlib import Path

import numpy as np
import tqdm
from nuscenes.utils.data_classes import Box
from nuscenes.utils.geometry_utils import transform_matrix
from pyquaternion import Quaternion

map_name_from_general_to_detection = {
    'human.pedestrian.adult': 'pedestrian',
    'human.pedestrian.child': 'pedestrian',
    'human.pedestrian.wheelchair': 'ignore',
    'human.pedestrian.stroller': 'ignore',
    'human.pedestrian.personal_mobility': 'ignore',
    'human.pedestrian.police_officer': 'pedestrian',
    'human.pedestrian.construction_worker': 'pedestrian',
    'animal': 'ignore',
    'vehicle.car': 'car',
    'vehicle.motorcycle': 'motorcycle',
    'vehicle.bicycle': 'bicycle',
    'vehicle.bus.bendy': 'bus',
    'vehicle.bus.rigid': 'bus',
    'vehicle.truck': 'truck',
    'vehicle.construction': 'construction_vehicle',
    'vehicle.emergency.ambulance': 'ignore',
    'vehicle.emergency.police': 'ignore',
    'vehicle.trailer': 'trailer',
    'movable_object.barrier': 'barrier',
    'movable_object.trafficcone': 'traffic_cone',
    'movable_object.pushable_pullable': 'ignore',
    'movable_object.debris': 'ignore',
    'static_object.bicycle_rack': 'ignore',
}


cls_attr_dist = {
    'barrier': {
        'cycle.with_rider': 0,
        'cycle.without_rider': 0,
        'pedestrian.moving': 0,
        'pedestrian.sitting_lying_down': 0,
        'pedestrian.standing': 0,
        'vehicle.moving': 0,
        'vehicle.parked': 0,
        'vehicle.stopped': 0,
    },
    'bicycle': {
        'cycle.with_rider': 2791,
        'cycle.without_rider': 8946,
        'pedestrian.moving': 0,
        'pedestrian.sitting_lying_down': 0,
        'pedestrian.standing': 0,
        'vehicle.moving': 0,
        'vehicle.parked': 0,
        'vehicle.stopped': 0,
    },
    'bus': {
        'cycle.with_rider': 0,
        'cycle.without_rider': 0,
        'pedestrian.moving': 0,
        'pedestrian.sitting_lying_down': 0,
        'pedestrian.standing': 0,
        'vehicle.moving': 9092,
        'vehicle.parked': 3294,
        'vehicle.stopped': 3881,
    },
    'car': {
        'cycle.with_rider': 0,
        'cycle.without_rider': 0,
        'pedestrian.moving': 0,
        'pedestrian.sitting_lying_down': 0,
        'pedestrian.standing': 0,
        'vehicle.moving': 114304,
        'vehicle.parked': 330133,
        'vehicle.stopped': 46898,
    },
    'construction_vehicle': {
        'cycle.with_rider': 0,
        'cycle.without_rider': 0,
        'pedestrian.moving': 0,
        'pedestrian.sitting_lying_down': 0,
        'pedestrian.standing': 0,
        'vehicle.moving': 882,
        'vehicle.parked': 11549,
        'vehicle.stopped': 2102,
    },
    'ignore': {
        'cycle.with_rider': 307,
        'cycle.without_rider': 73,
        'pedestrian.moving': 0,
        'pedestrian.sitting_lying_down': 0,
        'pedestrian.standing': 0,
        'vehicle.moving': 165,
        'vehicle.parked': 400,
        'vehicle.stopped': 102,
    },
    'motorcycle': {
        'cycle.with_rider': 4233,
        'cycle.without_rider': 8326,
        'pedestrian.moving': 0,
        'pedestrian.sitting_lying_down': 0,
        'pedestrian.standing': 0,
        'vehicle.moving': 0,
        'vehicle.parked': 0,
        'vehicle.stopped': 0,
    },
    'pedestrian': {
        'cycle.with_rider': 0,
        'cycle.without_rider': 0,
        'pedestrian.moving': 157444,
        'pedestrian.sitting_lying_down': 13939,
        'pedestrian.standing': 46530,
        'vehicle.moving': 0,
        'vehicle.parked': 0,
        'vehicle.stopped': 0,
    },
    'traffic_cone': {
        'cycle.with_rider': 0,
        'cycle.without_rider': 0,
        'pedestrian.moving': 0,
        'pedestrian.sitting_lying_down': 0,
        'pedestrian.standing': 0,
        'vehicle.moving': 0,
        'vehicle.parked': 0,
        'vehicle.stopped': 0,
    },
    'trailer': {
        'cycle.with_rider': 0,
        'cycle.without_rider': 0,
        'pedestrian.moving': 0,
        'pedestrian.sitting_lying_down': 0,
        'pedestrian.standing': 0,
        'vehicle.moving': 3421,
        'vehicle.parked': 19224,
        'vehicle.stopped': 1895,
    },
    'truck': {
        'cycle.with_rider': 0,
        'cycle.without_rider': 0,
        'pedestrian.moving': 0,
        'pedestrian.sitting_lying_down': 0,
        'pedestrian.standing': 0,
        'vehicle.moving': 21339,
        'vehicle.parked': 55626,
        'vehicle.stopped': 11097,
    },
}


def get_available_scenes(nusc):
    available_scenes = []
    print('total scene num:', len(nusc.scene))
    for scene in nusc.scene:
        scene_token = scene['token']
        scene_rec = nusc.get('scene', scene_token)
        sample_rec = nusc.get('sample', scene_rec['first_sample_token'])
        sd_rec = nusc.get('sample_data', sample_rec['data']['LIDAR_TOP'])
        has_more_frames = True
        scene_not_exist = False
        while has_more_frames:
            lidar_path, boxes, _ = nusc.get_sample_data(sd_rec['token'])
            if not Path(lidar_path).exists():
                scene_not_exist = True
                break
            else:
                break
            # if not sd_rec['next'] == '':
            #     sd_rec = nusc.get('sample_data', sd_rec['next'])
            # else:
            #     has_more_frames = False
        if scene_not_exist:
            continue
        available_scenes.append(scene)
    print('exist scene num:', len(available_scenes))
    return available_scenes


def get_sample_data(nusc, sample_data_token, selected_anntokens=None):
    """
    Returns the data path as well as all annotations related to that sample_data.
    Note that the boxes are transformed into the current sensor's coordinate frame.
    Args:
        nusc:
        sample_data_token: Sample_data token.
        selected_anntokens: If provided only return the selected annotation.

    Returns:

    """
    # Retrieve sensor & pose records
    sd_record = nusc.get('sample_data', sample_data_token)
    cs_record = nusc.get('calibrated_sensor', sd_record['calibrated_sensor_token'])
    sensor_record = nusc.get('sensor', cs_record['sensor_token'])
    pose_record = nusc.get('ego_pose', sd_record['ego_pose_token'])

    data_path = nusc.get_sample_data_path(sample_data_token)

    if sensor_record['modality'] == 'camera':
        cam_intrinsic = np.array(cs_record['camera_intrinsic'])
        imsize = (sd_record['width'], sd_record['height'])
    else:
        cam_intrinsic = imsize = None

    # Retrieve all sample annotations and map to sensor coordinate system.
    if selected_anntokens is not None:
        boxes = list(map(nusc.get_box, selected_anntokens))
    else:
        boxes = nusc.get_boxes(sample_data_token)

    # Make list of Box objects including coord system transforms.
    box_list = []
    for box in boxes:
        box.velocity = nusc.box_velocity(box.token)
        # Move box to ego vehicle coord system
        box.translate(-np.array(pose_record['translation']))
        box.rotate(Quaternion(pose_record['rotation']).inverse)

        #  Move box to sensor coord system
        box.translate(-np.array(cs_record['translation']))
        box.rotate(Quaternion(cs_record['rotation']).inverse)

        box_list.append(box)

    return data_path, box_list, cam_intrinsic


def quaternion_yaw(q: Quaternion) -> float:
    """
    Calculate the yaw angle from a quaternion.
    Note that this only works for a quaternion that represents a box in lidar or global coordinate frame.
    It does not work for a box in the camera frame.
    :param q: Quaternion of interest.
    :return: Yaw angle in radians.
    """

    # Project into xy plane.
    v = np.dot(q.rotation_matrix, np.array([1, 0, 0]))

    # Measure yaw using arctan.
    yaw = np.arctan2(v[1], v[0])

    return yaw
    

def obtain_sensor2top(
    nusc, sensor_token, l2e_t, l2e_r_mat, e2g_t, e2g_r_mat, sensor_type="lidar"
):
    """Obtain the info with RT matric from general sensor to Top LiDAR.

    Args:
        nusc (class): Dataset class in the nuScenes dataset.
        sensor_token (str): Sample data token corresponding to the
            specific sensor type.
        l2e_t (np.ndarray): Translation from lidar to ego in shape (1, 3).
        l2e_r_mat (np.ndarray): Rotation matrix from lidar to ego
            in shape (3, 3).
        e2g_t (np.ndarray): Translation from ego to global in shape (1, 3).
        e2g_r_mat (np.ndarray): Rotation matrix from ego to global
            in shape (3, 3).
        sensor_type (str): Sensor to calibrate. Default: 'lidar'.

    Returns:
        sweep (dict): Sweep information after transformation.
    """
    sd_rec = nusc.get("sample_data", sensor_token)
    cs_record = nusc.get("calibrated_sensor", sd_rec["calibrated_sensor_token"])
    pose_record = nusc.get("ego_pose", sd_rec["ego_pose_token"])
    data_path = str(nusc.get_sample_data_path(sd_rec["token"]))
    # if os.getcwd() in data_path:  # path from lyftdataset is absolute path
    #     data_path = data_path.split(f"{os.getcwd()}/")[-1]  # relative path
    sweep = {
        "data_path": data_path,
        "type": sensor_type,
        "sample_data_token": sd_rec["token"],
        "sensor2ego_translation": cs_record["translation"],
        "sensor2ego_rotation": cs_record["rotation"],
        "ego2global_translation": pose_record["translation"],
        "ego2global_rotation": pose_record["rotation"],
        "timestamp": sd_rec["timestamp"],
    }
    l2e_r_s = sweep["sensor2ego_rotation"]
    l2e_t_s = sweep["sensor2ego_translation"]
    e2g_r_s = sweep["ego2global_rotation"]
    e2g_t_s = sweep["ego2global_translation"]

    # obtain the RT from sensor to Top LiDAR
    # sweep->ego->global->ego'->lidar
    l2e_r_s_mat = Quaternion(l2e_r_s).rotation_matrix
    e2g_r_s_mat = Quaternion(e2g_r_s).rotation_matrix
    R = (l2e_r_s_mat.T @ e2g_r_s_mat.T) @ (
        np.linalg.inv(e2g_r_mat).T @ np.linalg.inv(l2e_r_mat).T
    )
    T = (l2e_t_s @ e2g_r_s_mat.T + e2g_t_s) @ (
        np.linalg.inv(e2g_r_mat).T @ np.linalg.inv(l2e_r_mat).T
    )
    T -= (
        e2g_t @ (np.linalg.inv(e2g_r_mat).T @ np.linalg.inv(l2e_r_mat).T)
        + l2e_t @ np.linalg.inv(l2e_r_mat).T
    ).squeeze(0)
    sweep["sensor2lidar_rotation"] = R.T  # points @ R.T + T
    sweep["sensor2lidar_translation"] = T
    return sweep


def build_scene_token_rain_night_tags(nusc):
    """
    Tag each scene_token using nuScenes scene.description (same rules as export_nuscenes_weather_night_scenes.py).
    """
    rain_re = re.compile(r'\brain\b', re.IGNORECASE)
    night_re = re.compile(r'\bnight\b', re.IGNORECASE)
    scene_tags = {}
    for scene in nusc.scene:
        desc = scene.get('description', '') or ''
        scene_tags[scene['token']] = {
            'rain': rain_re.search(desc) is not None,
            'night': night_re.search(desc) is not None,
        }
    return scene_tags


def write_nuscenes_val_rain_night_subset_pkls_from_json(val_infos, max_sweeps, save_dir, table_root):
    """
    Same outputs as write_nuscenes_val_rain_night_subset_pkls but only reads scene.json + sample.json
    under ``table_root`` (nuScenes table folder: dataroot/version/).
    Avoids constructing a full NuScenes object (much faster on large / remote disks).
    """
    save_dir = Path(save_dir)
    table_root = Path(table_root)
    scene_path = table_root / 'scene.json'
    sample_path = table_root / 'sample.json'
    if not scene_path.is_file():
        raise FileNotFoundError(scene_path)
    if not sample_path.is_file():
        raise FileNotFoundError(sample_path)

    rain_re = re.compile(r'\brain\b', re.IGNORECASE)
    night_re = re.compile(r'\bnight\b', re.IGNORECASE)
    scene_tags = {}
    for scene in json.loads(scene_path.read_text()):
        desc = scene.get('description', '') or ''
        scene_tags[scene['token']] = {
            'rain': rain_re.search(desc) is not None,
            'night': night_re.search(desc) is not None,
        }

    print('Loading %s (sample token -> scene_token)...' % sample_path.name)
    sample_to_scene = {
        s['token']: s['scene_token'] for s in json.loads(sample_path.read_text())
    }

    rain_infos = []
    night_infos = []
    missing = 0
    for info in val_infos:
        tok = info['token']
        st = sample_to_scene.get(tok)
        if st is None:
            missing += 1
            continue
        tags = scene_tags.get(st)
        if tags is None:
            continue
        if tags['rain']:
            rain_infos.append(info)
        if tags['night']:
            night_infos.append(info)

    if missing:
        print('Warning: %d val infos skipped (sample token not in sample.json)' % missing)

    stats = {}
    for tag_name, lst in [('rain', rain_infos), ('night', night_infos)]:
        path = save_dir / ('nuscenes_infos_%dsweeps_val_%s.pkl' % (max_sweeps, tag_name))
        with open(path, 'wb') as f:
            pickle.dump(lst, f)
        stats[tag_name] = {'path': str(path), 'num_samples': len(lst)}
        print('Wrote %s (%d samples)' % (path, len(lst)))
    return stats


def write_nuscenes_val_rain_night_subset_pkls(nusc, val_infos, max_sweeps, save_dir):
    """
    Split official val infos (already split by nuScenes train/val scenes) into rain / night lists.

    Writes:
      nuscenes_infos_{max_sweeps}sweeps_val_rain.pkl
      nuscenes_infos_{max_sweeps}sweeps_val_night.pkl
    """
    save_dir = Path(save_dir)
    scene_tags = build_scene_token_rain_night_tags(nusc)
    rain_infos = []
    night_infos = []
    missing = 0
    for info in val_infos:
        try:
            sample_rec = nusc.get('sample', info['token'])
        except KeyError:
            missing += 1
            continue
        st = sample_rec['scene_token']
        tags = scene_tags.get(st)
        if tags is None:
            continue
        if tags['rain']:
            rain_infos.append(info)
        if tags['night']:
            night_infos.append(info)

    if missing:
        print('Warning: %d val infos skipped (sample token not found in nusc.sample)' % missing)

    stats = {}
    for tag_name, lst in [('rain', rain_infos), ('night', night_infos)]:
        path = save_dir / ('nuscenes_infos_%dsweeps_val_%s.pkl' % (max_sweeps, tag_name))
        with open(path, 'wb') as f:
            pickle.dump(lst, f)
        stats[tag_name] = {'path': str(path), 'num_samples': len(lst)}
        print('Wrote %s (%d samples)' % (path, len(lst)))
    return stats


def fill_trainval_infos(data_path, nusc, train_scenes, val_scenes, test=False, max_sweeps=10, with_cam=False):
    train_nusc_infos = []
    val_nusc_infos = []
    progress_bar = tqdm.tqdm(total=len(nusc.sample), desc='create_info', dynamic_ncols=True)

    ref_chan = 'LIDAR_TOP'  # The radar channel from which we track back n sweeps to aggregate the point cloud.
    chan = 'LIDAR_TOP'  # The reference channel of the current sample_rec that the point clouds are mapped to.

    for index, sample in enumerate(nusc.sample):
        progress_bar.update()

        ref_sd_token = sample['data'][ref_chan]
        ref_sd_rec = nusc.get('sample_data', ref_sd_token)
        ref_cs_rec = nusc.get('calibrated_sensor', ref_sd_rec['calibrated_sensor_token'])
        ref_pose_rec = nusc.get('ego_pose', ref_sd_rec['ego_pose_token'])
        ref_time = 1e-6 * ref_sd_rec['timestamp']

        ref_lidar_path, ref_boxes, _ = get_sample_data(nusc, ref_sd_token)

        ref_cam_front_token = sample['data']['CAM_FRONT']
        ref_cam_path, _, ref_cam_intrinsic = nusc.get_sample_data(ref_cam_front_token)

        # Homogeneous transform from ego car frame to reference frame
        ref_from_car = transform_matrix(
            ref_cs_rec['translation'], Quaternion(ref_cs_rec['rotation']), inverse=True
        )

        # Homogeneous transformation matrix from global to _current_ ego car frame
        car_from_global = transform_matrix(
            ref_pose_rec['translation'], Quaternion(ref_pose_rec['rotation']), inverse=True,
        )

        info = {
            'lidar_path': Path(ref_lidar_path).relative_to(data_path).__str__(),
            'cam_front_path': Path(ref_cam_path).relative_to(data_path).__str__(),
            'cam_intrinsic': ref_cam_intrinsic,
            'token': sample['token'],
            'sweeps': [],
            'ref_from_car': ref_from_car,
            'car_from_global': car_from_global,
            'timestamp': ref_time,
        }
        if with_cam:
            info['cams'] = dict()
            l2e_r = ref_cs_rec["rotation"]
            l2e_t = ref_cs_rec["translation"],
            e2g_r = ref_pose_rec["rotation"]
            e2g_t = ref_pose_rec["translation"]
            l2e_r_mat = Quaternion(l2e_r).rotation_matrix
            e2g_r_mat = Quaternion(e2g_r).rotation_matrix

            # obtain 6 image's information per frame
            camera_types = [
                "CAM_FRONT",
                "CAM_FRONT_RIGHT",
                "CAM_FRONT_LEFT",
                "CAM_BACK",
                "CAM_BACK_LEFT",
                "CAM_BACK_RIGHT",
            ]
            for cam in camera_types:
                cam_token = sample["data"][cam]
                cam_path, _, camera_intrinsics = nusc.get_sample_data(cam_token)
                cam_info = obtain_sensor2top(
                    nusc, cam_token, l2e_t, l2e_r_mat, e2g_t, e2g_r_mat, cam
                )
                cam_info['data_path'] = Path(cam_info['data_path']).relative_to(data_path).__str__()
                cam_info.update(camera_intrinsics=camera_intrinsics)
                info["cams"].update({cam: cam_info})
        

        sample_data_token = sample['data'][chan]
        curr_sd_rec = nusc.get('sample_data', sample_data_token)
        sweeps = []
        while len(sweeps) < max_sweeps - 1:
            if curr_sd_rec['prev'] == '':
                if len(sweeps) == 0:
                    sweep = {
                        'lidar_path': Path(ref_lidar_path).relative_to(data_path).__str__(),
                        'sample_data_token': curr_sd_rec['token'],
                        'transform_matrix': None,
                        'time_lag': curr_sd_rec['timestamp'] * 0,
                    }
                    sweeps.append(sweep)
                else:
                    sweeps.append(sweeps[-1])
            else:
                curr_sd_rec = nusc.get('sample_data', curr_sd_rec['prev'])

                # Get past pose
                current_pose_rec = nusc.get('ego_pose', curr_sd_rec['ego_pose_token'])
                global_from_car = transform_matrix(
                    current_pose_rec['translation'], Quaternion(current_pose_rec['rotation']), inverse=False,
                )

                # Homogeneous transformation matrix from sensor coordinate frame to ego car frame.
                current_cs_rec = nusc.get(
                    'calibrated_sensor', curr_sd_rec['calibrated_sensor_token']
                )
                car_from_current = transform_matrix(
                    current_cs_rec['translation'], Quaternion(current_cs_rec['rotation']), inverse=False,
                )

                tm = reduce(np.dot, [ref_from_car, car_from_global, global_from_car, car_from_current])

                lidar_path = nusc.get_sample_data_path(curr_sd_rec['token'])

                time_lag = ref_time - 1e-6 * curr_sd_rec['timestamp']

                sweep = {
                    'lidar_path': Path(lidar_path).relative_to(data_path).__str__(),
                    'sample_data_token': curr_sd_rec['token'],
                    'transform_matrix': tm,
                    'global_from_car': global_from_car,
                    'car_from_current': car_from_current,
                    'time_lag': time_lag,
                }
                sweeps.append(sweep)

        info['sweeps'] = sweeps

        assert len(info['sweeps']) == max_sweeps - 1, \
            f"sweep {curr_sd_rec['token']} only has {len(info['sweeps'])} sweeps, " \
            f"you should duplicate to sweep num {max_sweeps - 1}"

        if not test:
            annotations = [nusc.get('sample_annotation', token) for token in sample['anns']]

            # the filtering gives 0.5~1 map improvement
            num_lidar_pts = np.array([anno['num_lidar_pts'] for anno in annotations])
            num_radar_pts = np.array([anno['num_radar_pts'] for anno in annotations])
            mask = (num_lidar_pts + num_radar_pts > 0)

            locs = np.array([b.center for b in ref_boxes]).reshape(-1, 3)
            dims = np.array([b.wlh for b in ref_boxes]).reshape(-1, 3)[:, [1, 0, 2]]  # wlh == > dxdydz (lwh)
            velocity = np.array([b.velocity for b in ref_boxes]).reshape(-1, 3)
            rots = np.array([quaternion_yaw(b.orientation) for b in ref_boxes]).reshape(-1, 1)
            names = np.array([b.name for b in ref_boxes])
            tokens = np.array([b.token for b in ref_boxes])
            gt_boxes = np.concatenate([locs, dims, rots, velocity[:, :2]], axis=1)

            assert len(annotations) == len(gt_boxes) == len(velocity)

            info['gt_boxes'] = gt_boxes[mask, :]
            info['gt_boxes_velocity'] = velocity[mask, :]
            info['gt_names'] = np.array([map_name_from_general_to_detection[name] for name in names])[mask]
            info['gt_boxes_token'] = tokens[mask]
            info['num_lidar_pts'] = num_lidar_pts[mask]
            info['num_radar_pts'] = num_radar_pts[mask]

        if sample['scene_token'] in train_scenes:
            train_nusc_infos.append(info)
        else:
            val_nusc_infos.append(info)

    progress_bar.close()
    return train_nusc_infos, val_nusc_infos


def boxes_lidar_to_nusenes(det_info):
    boxes3d = det_info['boxes_lidar']
    scores = det_info['score']
    labels = det_info['pred_labels']

    box_list = []
    for k in range(boxes3d.shape[0]):
        quat = Quaternion(axis=[0, 0, 1], radians=boxes3d[k, 6])
        velocity = (*boxes3d[k, 7:9], 0.0) if boxes3d.shape[1] == 9 else (0.0, 0.0, 0.0)
        box = Box(
            boxes3d[k, :3],
            boxes3d[k, [4, 3, 5]],  # wlh
            quat, label=labels[k], score=scores[k], velocity=velocity,
        )
        box_list.append(box)
    return box_list


def lidar_nusc_box_to_global(nusc, boxes, sample_token):
    s_record = nusc.get('sample', sample_token)
    sample_data_token = s_record['data']['LIDAR_TOP']

    sd_record = nusc.get('sample_data', sample_data_token)
    cs_record = nusc.get('calibrated_sensor', sd_record['calibrated_sensor_token'])
    sensor_record = nusc.get('sensor', cs_record['sensor_token'])
    pose_record = nusc.get('ego_pose', sd_record['ego_pose_token'])

    data_path = nusc.get_sample_data_path(sample_data_token)
    box_list = []
    for box in boxes:
        # Move box to ego vehicle coord system
        box.rotate(Quaternion(cs_record['rotation']))
        box.translate(np.array(cs_record['translation']))
        # Move box to global coord system
        box.rotate(Quaternion(pose_record['rotation']))
        box.translate(np.array(pose_record['translation']))
        box_list.append(box)
    return box_list


def transform_det_annos_to_nusc_annos(det_annos, nusc):
    nusc_annos = {
        'results': {},
        'meta': None,
    }

    for det in det_annos:
        annos = []
        box_list = boxes_lidar_to_nusenes(det)
        box_list = lidar_nusc_box_to_global(
            nusc=nusc, boxes=box_list, sample_token=det['metadata']['token']
        )

        for k, box in enumerate(box_list):
            name = det['name'][k]
            if np.sqrt(box.velocity[0] ** 2 + box.velocity[1] ** 2) > 0.2:
                if name in ['car', 'construction_vehicle', 'bus', 'truck', 'trailer']:
                    attr = 'vehicle.moving'
                elif name in ['bicycle', 'motorcycle']:
                    attr = 'cycle.with_rider'
                else:
                    attr = None
            else:
                if name in ['pedestrian']:
                    attr = 'pedestrian.standing'
                elif name in ['bus']:
                    attr = 'vehicle.stopped'
                else:
                    attr = None
            attr = attr if attr is not None else max(
                cls_attr_dist[name].items(), key=operator.itemgetter(1))[0]
            nusc_anno = {
                'sample_token': det['metadata']['token'],
                'translation': box.center.tolist(),
                'size': box.wlh.tolist(),
                'rotation': box.orientation.elements.tolist(),
                'velocity': box.velocity[:2].tolist(),
                'detection_name': name,
                'detection_score': box.score,
                'attribute_name': attr
            }
            annos.append(nusc_anno)

        nusc_annos['results'].update({det["metadata"]["token"]: annos})

    return nusc_annos


def boxes_in_front_fov(boxes_xy, fov_deg=70, min_x=0.1, max_range=50.0):
    """
    Return boolean mask for boxes whose center (x, y) lies in front-camera FOV.
    Lidar coords: x forward, y left. Front FOV: x > 0, |atan2(y,x)| <= fov_deg/2, range <= max_range.
    :param boxes_xy: (N, 2) or (N, 7+) array; first two cols are x, y.
    :param fov_deg: horizontal FOV in degrees (e.g. 70 for CAM_FRONT).
    :param min_x: minimum x (exclude behind ego).
    :param max_range: max distance sqrt(x^2 + y^2).
    :return: (N,) boolean mask.
    """
    xy = np.asarray(boxes_xy)
    if xy.ndim == 1:
        xy = xy.reshape(1, -1)
    x, y = xy[:, 0], xy[:, 1]
    half_fov_rad = np.deg2rad(fov_deg / 2.0)
    in_front = x > min_x
    range_ok = np.sqrt(x * x + y * y) <= max_range
    angle = np.abs(np.arctan2(y, x))
    angle_ok = angle <= half_fov_rad
    return in_front & range_ok & angle_ok


def points_xy_in_front_fov(points, fov_deg=120, min_x=0.1, max_range=50.0):
    """
    Boolean mask for lidar points whose (x, y) lies in the same front wedge as boxes_in_front_fov.
    :param points: (N, C) with x, y in first two columns.
    """
    if points is None or len(points) == 0:
        return np.array([], dtype=bool)
    return boxes_in_front_fov(points[:, 0:2], fov_deg=fov_deg, min_x=min_x, max_range=max_range)


def global_box_centers_to_lidar_xy(nusc, sample_token, centers_xyz):
    """
    Map 3D box centers from nuScenes global frame to LIDAR_TOP (x, y) in meters.
    Matches the inverse of lidar_nusc_box_to_global() on box centers.
    """
    from nuscenes.utils.geometry_utils import transform_matrix

    s_record = nusc.get('sample', sample_token)
    sd_record = nusc.get('sample_data', s_record['data']['LIDAR_TOP'])
    cs_record = nusc.get('calibrated_sensor', sd_record['calibrated_sensor_token'])
    pose_record = nusc.get('ego_pose', sd_record['ego_pose_token'])

    car_from_global = transform_matrix(
        np.asarray(pose_record['translation'], dtype=np.float64),
        Quaternion(pose_record['rotation']),
        inverse=True,
    )
    lidar_from_car = transform_matrix(
        np.asarray(cs_record['translation'], dtype=np.float64),
        Quaternion(cs_record['rotation']),
        inverse=True,
    )
    T = lidar_from_car @ car_from_global

    pts = np.asarray(centers_xyz, dtype=np.float64)
    if pts.ndim == 1:
        pts = pts.reshape(1, -1)
    n = pts.shape[0]
    hom = np.concatenate([pts[:, :3], np.ones((n, 1), dtype=np.float64)], axis=1)
    lidar = (hom @ T.T)[:, :2]
    return lidar


def filter_eval_boxes_by_front_fov(
    eval_boxes, fov_deg=70, min_x=0.1, max_range=50.0, nusc=None
):
    """
    Return new EvalBoxes keeping only boxes whose center is in front horizontal FOV.

    Training (NuScenesDataset.apply_front_fov_filter_after_augmentation) applies the same
    wedge in LIDAR frame on gt_boxes[:, 0:2]. Official eval loads DetectionBox in **global**
    coordinates; pass ``nusc`` so centers are converted global -> LIDAR_TOP before the test.

    For Cosmos / lidar-frame EvalBoxes already in ego/lidar, leave ``nusc=None`` (uses .translation xy as-is).
    """
    from nuscenes.eval.common.data_classes import EvalBoxes

    out = EvalBoxes()
    for sample_token in eval_boxes.sample_tokens:
        boxes = eval_boxes[sample_token]
        if not boxes:
            out.add_boxes(sample_token, [])
            continue
        centers = np.array([[b.translation[0], b.translation[1], b.translation[2]] for b in boxes])
        if nusc is not None:
            xy = global_box_centers_to_lidar_xy(nusc, sample_token, centers)
        else:
            xy = centers[:, 0:2]
        mask = boxes_in_front_fov(xy, fov_deg=fov_deg, min_x=min_x, max_range=max_range)
        out.add_boxes(sample_token, [b for b, m in zip(boxes, mask) if m])
    return out


def filter_eval_boxes_robust(nusc, eval_boxes, max_dist, verbose=False):
    """
    Same behavior as nuscenes.eval.common.loaders.filter_eval_boxes (distance, num_pts, bike-rack),
    but finds any sample with ≥1 box to infer DetectionBox vs TrackingBox. The upstream devkit uses
    boxes[first_dict_key][0], which breaks when the chronologically first samples are empty after FOV
    filtering or when key order does not match a nonempty-first layout.
    """
    from nuscenes.eval.detection.data_classes import DetectionBox
    from nuscenes.eval.tracking.data_classes import TrackingBox
    from nuscenes.utils.data_classes import Box
    from nuscenes.utils.geometry_utils import points_in_box
    from pyquaternion import Quaternion

    if len(eval_boxes.boxes) == 0:
        return eval_boxes

    first_key = None
    for st in eval_boxes.sample_tokens:
        if len(eval_boxes[st]) > 0:
            first_key = st
            break
    if first_key is None:
        return eval_boxes

    box0 = eval_boxes.boxes[first_key][0]
    if isinstance(box0, DetectionBox):
        class_field = 'detection_name'
    elif isinstance(box0, TrackingBox):
        class_field = 'tracking_name'
    else:
        raise Exception('Error: Invalid box type: %s' % box0)

    total, dist_filter, point_filter, bike_rack_filter = 0, 0, 0, 0
    for sample_token in eval_boxes.sample_tokens:
        total += len(eval_boxes[sample_token])
        eval_boxes.boxes[sample_token] = [
            box
            for box in eval_boxes[sample_token]
            if box.ego_dist < max_dist[box.__getattribute__(class_field)]
        ]
        dist_filter += len(eval_boxes[sample_token])

        eval_boxes.boxes[sample_token] = [
            box for box in eval_boxes[sample_token] if not box.num_pts == 0
        ]
        point_filter += len(eval_boxes[sample_token])

        sample_anns = nusc.get('sample', sample_token)['anns']
        bikerack_recs = [
            nusc.get('sample_annotation', ann)
            for ann in sample_anns
            if nusc.get('sample_annotation', ann)['category_name'] == 'static_object.bicycle_rack'
        ]
        bikerack_boxes = [
            Box(rec['translation'], rec['size'], Quaternion(rec['rotation'])) for rec in bikerack_recs
        ]
        filtered_boxes = []
        for box in eval_boxes[sample_token]:
            if box.__getattribute__(class_field) in ['bicycle', 'motorcycle']:
                in_a_bikerack = False
                for bikerack_box in bikerack_boxes:
                    if np.sum(points_in_box(bikerack_box, np.expand_dims(np.array(box.translation), axis=1))) > 0:
                        in_a_bikerack = True
                if not in_a_bikerack:
                    filtered_boxes.append(box)
            else:
                filtered_boxes.append(box)

        eval_boxes.boxes[sample_token] = filtered_boxes
        bike_rack_filter += len(eval_boxes.boxes[sample_token])

    if verbose:
        print('=> Original number of boxes: %d' % total)
        print('=> After distance based filtering: %d' % dist_filter)
        print('=> After LIDAR points based filtering: %d' % point_filter)
        print('=> After bike rack filtering: %d' % bike_rack_filter)

    return eval_boxes


def _detection_box_cosmos(token, x, y, z, size, rotation, velocity, name, score, num_pts):
    """
    Build DetectionBox compatible with old/new nuscenes-devkit (only pass __init__ params that exist).
    """
    from nuscenes.eval.detection.data_classes import DetectionBox
    import inspect
    sig = inspect.signature(DetectionBox.__init__)
    candidates = dict(
        sample_token=token,
        translation=(x, y, z),
        size=size,
        rotation=rotation,
        velocity=velocity,
        num_pts=num_pts,
        detection_name=name,
        detection_score=score,
        attribute_name='',
        ego_translation=(x, y, z),
    )
    kwargs = {k: v for k, v in candidates.items() if k in sig.parameters}
    box = DetectionBox(**kwargs)
    if hasattr(box, 'ego_translation'):
        try:
            box.ego_translation = (x, y, z)
        except Exception:
            pass
    return box


def build_cosmos_gt_eval_boxes(infos, class_names):
    """
    Build EvalBoxes (DetectionBox) from Cosmos infos for nuScenes-style eval.
    Boxes are in lidar frame; ego is at origin so ego_translation = translation.
    """
    from nuscenes.eval.common.data_classes import EvalBoxes
    from nuscenes.eval.detection.constants import DETECTION_NAMES

    gt_boxes = EvalBoxes()
    for info in infos:
        token = info['token']
        if 'gt_boxes' not in info or 'gt_names' not in info:
            gt_boxes.add_boxes(token, [])
            continue
        boxes_arr = np.asarray(info['gt_boxes'])
        names = info['gt_names']
        if boxes_arr.size == 0:
            gt_boxes.add_boxes(token, [])
            continue
        if boxes_arr.ndim == 1:
            boxes_arr = boxes_arr.reshape(1, -1)
        box_list = []
        for k in range(boxes_arr.shape[0]):
            name = str(names[k]).strip()
            if name not in DETECTION_NAMES:
                continue
            x, y, z = float(boxes_arr[k, 0]), float(boxes_arr[k, 1]), float(boxes_arr[k, 2])
            # nuScenes size is (width, length, height); our gt_boxes are (l, w, h) or (dx, dy, dz)
            dx, dy, dz = float(boxes_arr[k, 3]), float(boxes_arr[k, 4]), float(boxes_arr[k, 5])
            size = (dy, dx, dz)  # w, l, h for nuScenes
            yaw = float(boxes_arr[k, 6])
            quat = Quaternion(axis=[0, 0, 1], radians=yaw)
            rotation = tuple(quat.elements)
            vx = vy = 0.0
            if boxes_arr.shape[1] >= 9:
                vx, vy = float(boxes_arr[k, 7]), float(boxes_arr[k, 8])
            velocity = (vx, vy)
            box_list.append(_detection_box_cosmos(
                token, x, y, z, size, rotation, velocity, name, -1.0, 1))
        gt_boxes.add_boxes(token, box_list)
    return gt_boxes


def build_cosmos_pred_eval_boxes(det_annos):
    """
    Build EvalBoxes (DetectionBox) from det_annos (list of per-sample pred dicts).
    """
    from nuscenes.eval.common.data_classes import EvalBoxes
    from nuscenes.eval.detection.constants import DETECTION_NAMES

    pred_boxes = EvalBoxes()
    for det in det_annos:
        token = det['metadata']['token']
        boxes_lidar = np.asarray(det['boxes_lidar'])
        scores = np.asarray(det['score'])
        names = np.asarray(det['name']) if isinstance(det['name'], (list, np.ndarray)) else [det['name']]
        if boxes_lidar.size == 0:
            pred_boxes.add_boxes(token, [])
            continue
        if boxes_lidar.ndim == 1:
            boxes_lidar = boxes_lidar.reshape(1, -1)
        n = boxes_lidar.shape[0]
        if scores.ndim == 0:
            scores = np.full(n, float(scores))
        box_list = []
        for k in range(n):
            name = str(names[k]).strip()
            if name not in DETECTION_NAMES:
                continue
            x, y, z = float(boxes_lidar[k, 0]), float(boxes_lidar[k, 1]), float(boxes_lidar[k, 2])
            dx, dy, dz = float(boxes_lidar[k, 3]), float(boxes_lidar[k, 4]), float(boxes_lidar[k, 5])
            size = (dy, dx, dz)
            yaw = float(boxes_lidar[k, 6])
            quat = Quaternion(axis=[0, 0, 1], radians=yaw)
            rotation = tuple(quat.elements)
            vx = vy = 0.0
            if boxes_lidar.shape[1] >= 9:
                vx, vy = float(boxes_lidar[k, 7]), float(boxes_lidar[k, 8])
            velocity = (vx, vy)
            box_list.append(_detection_box_cosmos(
                token, x, y, z, size, rotation, velocity, name, float(scores[k]), -1))
        pred_boxes.add_boxes(token, box_list)
    return pred_boxes


def _box_xy_range_from_ego(box):
    """2D range from ego (lidar frame: ego at origin). Works when ego_translation unset on old devkit."""
    try:
        return float(box.ego_dist)
    except Exception:
        t = getattr(box, 'translation', (0.0, 0.0, 0.0))
        return float(np.sqrt(t[0] ** 2 + t[1] ** 2))


def filter_eval_boxes_cosmos(eval_boxes, class_range):
    """
    Filter boxes by max distance per class (no nusc). Keeps boxes with ego_dist < class_range[detection_name].
    """
    from nuscenes.eval.common.data_classes import EvalBoxes
    from nuscenes.eval.detection.data_classes import DetectionBox

    out = EvalBoxes()
    for sample_token in eval_boxes.sample_tokens:
        boxes = eval_boxes[sample_token]
        filtered = []
        for b in boxes:
            if not isinstance(b, DetectionBox):
                continue
            max_d = class_range.get(b.detection_name, 50.0)
            if _box_xy_range_from_ego(b) < max_d:
                filtered.append(b)
        out.add_boxes(sample_token, filtered)
    return out


def run_cosmos_nuscenes_style_eval(
    gt_boxes,
    pred_boxes,
    class_names,
    eval_version='detection_cvpr_2019',
    eval_front_fov_only=False,
    fov_deg=120,
    fov_min_x=0.1,
    fov_max_range=50.0,
):
    """
    Run nuScenes-style mAP/NDS using accumulate, calc_ap, calc_tp. Returns result_str and result_dict.
    When eval_front_fov_only is True, filter GT and predictions to front horizontal FOV (same geometry as training).
    """
    from nuscenes.eval.common.data_classes import EvalBoxes
    from nuscenes.eval.detection.config import config_factory
    from nuscenes.eval.detection.data_classes import DetectionMetrics, DetectionMetricDataList
    from nuscenes.eval.detection.algo import accumulate, calc_ap, calc_tp
    from nuscenes.eval.detection.constants import TP_METRICS

    try:
        eval_config = config_factory(eval_version)
    except Exception:
        eval_version = 'cvpr_2019'
        eval_config = config_factory(eval_version)

    gt_boxes = filter_eval_boxes_cosmos(gt_boxes, eval_config.class_range)
    pred_boxes = filter_eval_boxes_cosmos(pred_boxes, eval_config.class_range)
    if eval_front_fov_only:
        gt_boxes = filter_eval_boxes_by_front_fov(
            gt_boxes, fov_deg=fov_deg, min_x=fov_min_x, max_range=fov_max_range
        )
        pred_boxes = filter_eval_boxes_by_front_fov(
            pred_boxes, fov_deg=fov_deg, min_x=fov_min_x, max_range=fov_max_range
        )
    # If partial eval (fewer pred samples than gt), restrict gt to pred sample_tokens
    pred_tokens = set(pred_boxes.sample_tokens)
    if pred_tokens and len(gt_boxes.sample_tokens) > len(pred_tokens):
        gt_filtered = EvalBoxes()
        for st in pred_boxes.sample_tokens:
            gt_filtered.add_boxes(st, gt_boxes.boxes.get(st, []))
        gt_boxes = gt_filtered

    metric_data_list = DetectionMetricDataList()
    for class_name in class_names:
        if class_name not in eval_config.class_names:
            continue
        for dist_th in eval_config.dist_ths:
            md = accumulate(gt_boxes, pred_boxes, class_name, eval_config.dist_fcn_callable, dist_th)
            metric_data_list.set(class_name, dist_th, md)

    metrics = DetectionMetrics(eval_config)
    for class_name in class_names:
        if class_name not in eval_config.class_names:
            continue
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
    metrics_summary['meta'] = {
        'custom_eval': 'Cosmos',
        'eval_version': eval_version,
        'eval_front_fov_only': bool(eval_front_fov_only),
        'front_fov_deg': float(fov_deg) if eval_front_fov_only else None,
    }
    out_class_names = list(eval_config.class_names)
    return format_nuscene_results(metrics_summary, out_class_names, version=eval_version)


def format_nuscene_results(metrics, class_names, version='default'):
    result = '----------------Nuscene %s results-----------------\n' % version
    for name in class_names:
        threshs = ', '.join(str(k) for k in metrics['label_aps'][name].keys())
        ap_list = list(metrics['label_aps'][name].values())

        err_name =', '.join([x.split('_')[0] for x in list(metrics['label_tp_errors'][name].keys())])
        error_list = list(metrics['label_tp_errors'][name].values())

        result += f'***{name} error@{err_name} | AP@{threshs}\n'
        result += ', '.join(['%.2f' % x for x in error_list]) + ' | '
        result += ', '.join(['%.2f' % (x * 100) for x in ap_list])
        result += f" | mean AP: {metrics['mean_dist_aps'][name]}"
        result += '\n'

    result += '--------------average performance-------------\n'
    details = {}
    for key, val in metrics['tp_errors'].items():
        result += '%s:\t %.4f\n' % (key, val)
        details[key] = val

    result += 'mAP:\t %.4f\n' % metrics['mean_ap']
    result += 'NDS:\t %.4f\n' % metrics['nd_score']

    details.update({
        'mAP': metrics['mean_ap'],
        'NDS': metrics['nd_score'],
    })

    return result, details
