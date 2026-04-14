"""
Create nuScenes-format info pkl for Cosmos-Drive-Dreams (front RGB + lidar only).
Extracts lidar frames from lidar_raw/*.tar to lidar_bin/<clip_id>/<frame>.bin,
loads GT from all_object_info/*.tar (object_to_world, object_lwh, object_type),
creates a placeholder front image, and writes cosmos_infos_val.pkl / cosmos_infos_train.pkl
under the data root so run_bevfusion_eval_custom.sh can run BEVFusion with GT.

Split is by clip: lidar_raw/*.tar are sorted; the first floor(N * train_ratio) clips go to train,
the rest to val (default 0.85 / 0.15).

Usage (from OpenPCDet/tools, with conda env that has numpy):
  python create_cosmos_infos.py --data_path /home/nas/polin/cmu-berlin/MSCV-Capstone/data/cosmos_drive_dreams
  python create_cosmos_infos.py --data_path /path/to/cosmos_drive_dreams [--max_clips N] [--train_ratio 0.85]

Optional:
  --max_clips: process at most N clips (default: all)
  --train_ratio: fraction of clips for train split (default: 0.85; use 0 for all samples in val only)
  --filter_gt_front_fov: drop GT whose box center is outside front horizontal FOV (same wedge as BEVFusion CAMERA_CONFIG)
  --front_fov_deg / --front_fov_min_x / --front_fov_max_range: FOV parameters (defaults: 120, 0.1, 50)
"""
import argparse
import io
import json
import os
import pickle
import sys
import tarfile
from pathlib import Path

import numpy as np
from tqdm import tqdm

# OpenPCDet root (parent of tools/) so pcdet imports work regardless of cwd
_OPENPCDET_ROOT = Path(__file__).resolve().parent.parent
if str(_OPENPCDET_ROOT) not in sys.path:
    sys.path.insert(0, str(_OPENPCDET_ROOT))
from pcdet.datasets.nuscenes import nuscenes_utils  # noqa: E402

# Map RDS-HQ / Cosmos object_type -> nuScenes names (BEVFusion CLASS_NAMES).
# Excluded raw types (no key here): Protruding_object, Other_vehicle, Animal,
# Stroller, Train_or_tram_car, Others, and any unknown string.
# See docs/LABEL_MAPPING_APPENDIX.md.
COSMOS_TO_NUSCENES_TYPE = {
    "Automobile": "car",
    "Car": "car",
    "Vehicle": "car",
    "Heavy_truck": "truck",
    "Truck": "truck",
    "Trailer": "trailer",
    "Bus": "bus",
    "Trolley_bus": "bus",
    "Person": "pedestrian",
    "Pedestrian": "pedestrian",
    "Rider": "bicycle",
    "Cyclist": "bicycle",
    "Bicycle": "bicycle",
    "Motorcycle": "motorcycle",
    "Construction": "construction_vehicle",
}

# Cosmos front camera name in pose/intrinsic tars
CAM_FRONT = "camera_front_wide_120fov"
MAX_SWEEPS = 10  # match nuscenes; we duplicate current frame for sweeps


def _read_npy_from_tar(tar_path, member_suffix):
    """Read first .npy member whose name ends with member_suffix; return array or None."""
    if not os.path.isfile(tar_path):
        return None
    try:
        with tarfile.open(tar_path, "r:*") as tf:
            for m in tf.getmembers():
                if m.name.endswith(member_suffix) and m.isfile():
                    f = tf.extractfile(m)
                    if f is None:
                        continue
                    buf = f.read()
                    arr = np.load(io.BytesIO(buf), allow_pickle=False)
                    return arr if isinstance(arr, np.ndarray) else arr.get("arr_0", arr)
    except Exception:
        pass
    return None


def _read_npz_from_tar_member(tar_path, member_name):
    with tarfile.open(tar_path, "r:*") as tf:
        f = tf.extractfile(member_name)
        if f is None:
            return None
        return np.load(io.BytesIO(f.read()), allow_pickle=False)


def _list_lidar_frames_in_tar(tar_path):
    """Return list of (member_name, frame_id_str) for .lidar_raw.npz in tar."""
    out = []
    with tarfile.open(tar_path, "r:*") as tf:
        for m in tf.getmembers():
            if not m.isfile or not m.name.endswith(".lidar_raw.npz"):
                continue
            # name like "<clip_id>.000012.lidar_raw.npz" -> frame_id "000012"
            parts = m.name.replace(".lidar_raw.npz", "").rsplit(".", 1)
            if len(parts) == 2 and parts[1].isdigit():
                out.append((m.name, parts[1]))
    out.sort(key=lambda x: x[1])
    return out


def create_placeholder_image(save_path, height=256, width=704):
    """Create a single gray placeholder image for front camera (BEVFusion crop size)."""
    from PIL import Image
    img = np.ones((height, width, 3), dtype=np.uint8) * 128
    Image.fromarray(img).save(save_path)


def build_sensor2lidar(cam_to_world, lidar_to_world):
    """Camera-to-lidar 4x4: p_lidar = cam2lidar @ p_cam. lidar_to_world and cam_to_world are 4x4."""
    world_to_lidar = np.linalg.inv(lidar_to_world)
    cam2lidar = world_to_lidar @ cam_to_world
    return cam2lidar[:3, :3].astype(np.float32), cam2lidar[:3, 3].astype(np.float32)


def _read_json_from_tar(tar_path, member_suffix):
    """Read first member whose name ends with member_suffix as JSON; return dict or None."""
    if not os.path.isfile(tar_path):
        return None
    try:
        with tarfile.open(tar_path, "r:*") as tf:
            for m in tf.getmembers():
                if m.name.endswith(member_suffix) and m.isfile():
                    f = tf.extractfile(m)
                    if f is None:
                        continue
                    return json.loads(f.read().decode("utf-8"))
    except Exception:
        pass
    return None


def _object_info_to_gt_boxes_lidar(all_object_info_frame, world_to_lidar):
    """
    Convert Cosmos all_object_info (one frame) to nuScenes-style gt_boxes in lidar frame.
    all_object_info_frame: dict of tracking_id -> {object_to_world (4x4), object_lwh [l,w,h], object_type}
    world_to_lidar: 4x4
    Returns: gt_boxes (N, 9), gt_names (N,), num_lidar_pts (N,) int (placeholder 1; not counted per box).
    """
    boxes = []
    names = []
    for tid, obj in all_object_info_frame.items():
        obj_type = obj.get("object_type", "Others")
        nus_type = COSMOS_TO_NUSCENES_TYPE.get(obj_type)
        if nus_type is None:
            continue
        obj_to_world = np.array(obj["object_to_world"], dtype=np.float32)
        if obj_to_world.ndim == 2 and obj_to_world.shape[0] >= 3 and obj_to_world.shape[1] >= 4:
            pass
        else:
            continue
        if obj_to_world.shape[0] == 3:
            O = np.eye(4)
            O[:3, :] = obj_to_world
            obj_to_world = O
        lwh = np.array(obj["object_lwh"], dtype=np.float32).flatten()
        if len(lwh) < 3:
            continue
        length, width, height = float(lwh[0]), float(lwh[1]), float(lwh[2])
        center_world = obj_to_world[:3, 3]
        center_lidar = (world_to_lidar @ np.append(center_world, 1.0))[:3]
        rot_world = obj_to_world[:3, :3]
        rot_lidar = world_to_lidar[:3, :3] @ rot_world
        yaw = np.arctan2(rot_lidar[1, 0], rot_lidar[0, 0]).astype(np.float32)
        # nuScenes: (x,y,z, dx,dy,dz, yaw, vx, vy); dx,dy,dz = length, width, height
        boxes.append([center_lidar[0], center_lidar[1], center_lidar[2], length, width, height, yaw, 0.0, 0.0])
        names.append(nus_type)
    if not boxes:
        return np.zeros((0, 9), dtype=np.float32), np.array([], dtype=object), np.array([], dtype=np.int32)
    gt_boxes = np.array(boxes, dtype=np.float32)
    gt_names = np.array(names, dtype=object)
    # Use 1 so optional FILTER_MIN_POINTS_IN_GT in dataset config still keeps GT (-1 would be filtered out)
    num_lidar_pts = np.ones(len(boxes), dtype=np.int32)
    return gt_boxes, gt_names, num_lidar_pts


def run(
    data_path,
    max_clips=None,
    train_ratio=0.85,
    filter_gt_front_fov=False,
    front_fov_deg=120.0,
    front_fov_min_x=0.1,
    front_fov_max_range=50.0,
):
    data_path = Path(data_path).resolve()
    train_ratio = float(train_ratio)
    if train_ratio < 0.0 or train_ratio > 1.0:
        raise ValueError(f"train_ratio must be in [0, 1], got {train_ratio}")
    lidar_raw_dir = data_path / "lidar_raw"
    pose_dir = data_path / "pose"
    intrinsic_dir = data_path / "pinhole_intrinsic"
    all_object_info_dir = data_path / "all_object_info"
    lidar_bin_dir = data_path / "lidar_bin"
    lidar_bin_dir.mkdir(parents=True, exist_ok=True)

    # One placeholder image for all samples (front camera)
    placeholder_rel = "front_placeholder.png"
    placeholder_path = data_path / placeholder_rel
    create_placeholder_image(placeholder_path)

    tar_list = sorted(lidar_raw_dir.glob("*.tar"))
    if not tar_list:
        print("No lidar_raw/*.tar found under", data_path)
        return
    if max_clips is not None and max_clips > 0:
        tar_list = tar_list[: max_clips]

    n_train = int(len(tar_list) * train_ratio) if train_ratio > 0 else 0
    train_infos = []
    val_infos = []

    for clip_idx, lidar_tar in enumerate(tqdm(tar_list, desc="Clips")):
        clip_id = lidar_tar.stem
        pose_tar = pose_dir / f"{clip_id}.tar"
        intrinsic_tar = intrinsic_dir / f"{clip_id}.tar"

        # Load camera intrinsic (same for all frames in clip)
        intrinsic_arr = _read_npy_from_tar(
            str(intrinsic_tar), f".pinhole_intrinsic.{CAM_FRONT}.npy"
        )
        if intrinsic_arr is None:
            continue
        intrinsic_arr = np.asarray(intrinsic_arr, dtype=np.float32)
        if intrinsic_arr.ndim == 2 and intrinsic_arr.shape[0] >= 3 and intrinsic_arr.shape[1] >= 3:
            K = intrinsic_arr[:3, :3].copy()
        elif intrinsic_arr.size == 9:
            K = intrinsic_arr.reshape(3, 3).copy()
        elif intrinsic_arr.size >= 4:
            # fx, fy, cx, cy or similar vector
            flat = np.atleast_1d(intrinsic_arr).flat
            fx, fy = float(flat[0]), float(flat[1])
            cx, cy = float(flat[2]), float(flat[3])
            K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float32)
        else:
            K = np.eye(3, dtype=np.float32)

        frames = _list_lidar_frames_in_tar(str(lidar_tar))
        if not frames:
            continue

        clip_lidar_bin = lidar_bin_dir / clip_id
        clip_lidar_bin.mkdir(parents=True, exist_ok=True)

        for member_name, frame_id in frames:
            # Extract lidar to .bin (x,y,z,intensity,timestamp) float32
            npz = _read_npz_from_tar_member(str(lidar_tar), member_name)
            if npz is None:
                continue
            xyz = npz["xyz"]
            if xyz.size == 0:
                continue
            if xyz.ndim == 3:
                xyz = xyz.reshape(-1, 3)
            n = xyz.shape[0]
            intensity = np.zeros((n, 1), dtype=np.float32)
            timestamp = np.zeros((n, 1), dtype=np.float32)
            points = np.concatenate([xyz.astype(np.float32), intensity, timestamp], axis=1)
            bin_rel = f"lidar_bin/{clip_id}/{frame_id}.bin"
            bin_path = data_path / bin_rel
            points.tofile(str(bin_path))

            lidar_to_world = npz["lidar_to_world"].astype(np.float32)
            if lidar_to_world.ndim == 3:
                lidar_to_world = lidar_to_world.squeeze(0)
            if lidar_to_world.shape[0] == 3:
                L = np.eye(4)
                L[:3, :] = lidar_to_world
                lidar_to_world = L

            # Pose for this frame: pose.<frame_id>.pose.<CAM_FRONT>.npy
            cam_pose_arr = _read_npy_from_tar(
                str(pose_tar), f".{frame_id}.pose.{CAM_FRONT}.npy"
            )
            if cam_pose_arr is None:
                cam_pose_arr = _read_npy_from_tar(
                    str(pose_tar), ".000000.pose." + CAM_FRONT + ".npy"
                )
            if cam_pose_arr is None:
                cam_to_world = np.eye(4, dtype=np.float32)
            else:
                cam_to_world = np.asarray(cam_pose_arr, dtype=np.float32)
                if cam_to_world.ndim == 3:
                    cam_to_world = cam_to_world.squeeze(0)
                if cam_to_world.shape[0] == 3:
                    C = np.eye(4)
                    C[:3, :] = cam_to_world
                    cam_to_world = C

            R_cl, t_cl = build_sensor2lidar(cam_to_world, lidar_to_world)
            # sensor2ego for camera: identity quaternion (w,x,y,z) and zero translation
            sensor2ego_rotation = [1.0, 0.0, 0.0, 0.0]
            sensor2ego_translation = np.zeros(3, dtype=np.float32)

            token = f"{clip_id}_{frame_id}"
            # Sweeps: duplicate current frame (max_sweeps - 1) times for BEVFusion
            sweeps = []
            for _ in range(MAX_SWEEPS - 1):
                sweeps.append({
                    "lidar_path": bin_rel,
                    "sample_data_token": token,
                    "transform_matrix": None,
                    "time_lag": 0.0,
                })

            cams = {
                "CAM_FRONT": {
                    "data_path": placeholder_rel,
                    "sensor2lidar_rotation": R_cl,
                    "sensor2lidar_translation": t_cl,
                    "sensor2ego_rotation": sensor2ego_rotation,
                    "sensor2ego_translation": sensor2ego_translation,
                    "camera_intrinsics": K,
                }
            }

            info = {
                "lidar_path": bin_rel,
                "token": token,
                "sweeps": sweeps,
                "cams": cams,
            }
            # Load GT from all_object_info (object_to_world, object_lwh, object_type) and convert to lidar frame
            obj_info_tar = all_object_info_dir / f"{clip_id}.tar"
            frame_obj = _read_json_from_tar(str(obj_info_tar), f".{frame_id}.all_object_info.json")
            if frame_obj is not None:
                world_to_lidar = np.linalg.inv(lidar_to_world)
                gt_boxes, gt_names, num_lidar_pts = _object_info_to_gt_boxes_lidar(frame_obj, world_to_lidar)
                if filter_gt_front_fov and gt_boxes.shape[0] > 0:
                    mask = nuscenes_utils.boxes_in_front_fov(
                        gt_boxes[:, 0:2],
                        fov_deg=float(front_fov_deg),
                        min_x=float(front_fov_min_x),
                        max_range=float(front_fov_max_range),
                    )
                    gt_boxes = gt_boxes[mask]
                    gt_names = gt_names[mask]
                    num_lidar_pts = num_lidar_pts[mask]
                info["gt_boxes"] = gt_boxes
                info["gt_names"] = gt_names
                info["num_lidar_pts"] = num_lidar_pts
            else:
                info["gt_boxes"] = np.zeros((0, 9), dtype=np.float32)
                info["gt_names"] = np.array([], dtype=object)
                info["num_lidar_pts"] = np.array([], dtype=np.int32)
            if clip_idx < n_train:
                train_infos.append(info)
            else:
                val_infos.append(info)

    # Save pkl
    if train_infos:
        with open(data_path / "cosmos_infos_train.pkl", "wb") as f:
            pickle.dump(train_infos, f)
        print("Saved cosmos_infos_train.pkl:", len(train_infos), "samples")
    with open(data_path / "cosmos_infos_val.pkl", "wb") as f:
        pickle.dump(val_infos, f)
    print("Saved cosmos_infos_val.pkl:", len(val_infos), "samples")
    print("Placeholder image:", placeholder_path)
    print("Lidar bins under:", lidar_bin_dir)


def main():
    parser = argparse.ArgumentParser(description="Create Cosmos-Drive-Dreams nuScenes-format infos")
    parser.add_argument("--data_path", type=str, required=True,
                        help="Path to cosmos_drive_dreams root (with lidar_raw, pose, pinhole_intrinsic)")
    parser.add_argument("--max_clips", type=int, default=None,
                        help="Process at most N clips (default: all)")
    parser.add_argument("--train_ratio", type=float, default=0.85,
                        help="Fraction of clips for train split; rest = val (default: 0.85). Use 0 for val-only.")
    parser.add_argument("--filter_gt_front_fov", action="store_true",
                        help="Keep only GT boxes whose center lies in front-camera horizontal FOV wedge in lidar frame.")
    parser.add_argument("--front_fov_deg", type=float, default=120.0, help="Horizontal FOV degrees (full width).")
    parser.add_argument("--front_fov_min_x", type=float, default=0.1, help="Minimum x (forward) for box center.")
    parser.add_argument("--front_fov_max_range", type=float, default=50.0, help="Max range sqrt(x^2+y^2) in meters.")
    args = parser.parse_args()
    run(
        args.data_path,
        max_clips=args.max_clips,
        train_ratio=args.train_ratio,
        filter_gt_front_fov=args.filter_gt_front_fov,
        front_fov_deg=args.front_fov_deg,
        front_fov_min_x=args.front_fov_min_x,
        front_fov_max_range=args.front_fov_max_range,
    )


if __name__ == "__main__":
    main()
