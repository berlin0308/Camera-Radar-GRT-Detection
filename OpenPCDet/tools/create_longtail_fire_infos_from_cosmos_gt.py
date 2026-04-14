"""
Build OpenPCDet NuScenes-format info pkls for nuscenes_longtail_fire using GT from Cosmos-Drive-Dreams.

Long-tail export often has empty sample_annotation.json while LiDAR/CAM paths are valid.
3D boxes match RDS/Cosmos keyframes: we read lidar_to_world + all_object_info from the same
Cosmos tars as create_cosmos_infos.py (lidar_raw + all_object_info + pose + pinhole_intrinsic).

Lidar filenames must look like: samples/LIDAR_TOP/<clip_id>__<frame>.pcd.bin

Outputs (under longtail root):
  longtail_fire_infos_train.pkl
  longtail_fire_infos_val.pkl

Use with dataset yaml VERSION: '' so root_path is the longtail folder and lidar_path is valid.

Usage (from OpenPCDet/tools):
  python create_longtail_fire_infos_from_cosmos_gt.py \\
    --longtail_root /path/to/nuscenes_longtail_fire \\
    --cosmos_root /path/to/cosmos_drive_dreams \\
    [--train_ratio 0.85] [--split_json /path/to/fire_scene_split.json] [--seed 42]
"""
import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
from tqdm import tqdm

# Reuse Cosmos conversion helpers (same GT math as BEVFusion Cosmos pipeline)
from create_cosmos_infos import (
    CAM_FRONT,
    MAX_SWEEPS,
    build_sensor2lidar,
    _object_info_to_gt_boxes_lidar,
    _read_json_from_tar,
    _read_npz_from_tar_member,
    _read_npy_from_tar,
)


def _parse_lidar_filename(filename: str):
    """Return (clip_id, frame_id) or None."""
    if not filename.endswith(".pcd.bin"):
        return None
    name = Path(filename).name
    if "__" not in name:
        return None
    clip_id, rest = name.rsplit("__", 1)
    frame_id = rest.replace(".pcd.bin", "")
    if not frame_id.isdigit():
        return None
    return clip_id, frame_id


def _normalize_lidar_to_world(npz_l2w):
    lidar_to_world = np.asarray(npz_l2w, dtype=np.float32)
    if lidar_to_world.ndim == 3:
        lidar_to_world = lidar_to_world.squeeze(0)
    if lidar_to_world.shape[0] == 3:
        L = np.eye(4, dtype=np.float32)
        L[:3, :] = lidar_to_world
        lidar_to_world = L
    return lidar_to_world


def _normalize_cam_to_world(cam_pose_arr):
    cam_to_world = np.asarray(cam_pose_arr, dtype=np.float32)
    if cam_to_world.ndim == 3:
        cam_to_world = cam_to_world.squeeze(0)
    if cam_to_world.shape[0] == 3:
        C = np.eye(4, dtype=np.float32)
        C[:3, :] = cam_to_world
        cam_to_world = C
    return cam_to_world


def build_one_info(
    sample_token,
    lidar_rel_path,
    cam_rel_path,
    clip_id,
    frame_id,
    cosmos_root: Path,
    longtail_root: Path,
):
    lidar_tar = cosmos_root / "lidar_raw" / f"{clip_id}.tar"
    pose_tar = cosmos_root / "pose" / f"{clip_id}.tar"
    intrinsic_tar = cosmos_root / "pinhole_intrinsic" / f"{clip_id}.tar"
    obj_tar = cosmos_root / "all_object_info" / f"{clip_id}.tar"

    if not lidar_tar.is_file():
        return None, f"missing lidar tar {lidar_tar.name}"

    member = f"{clip_id}.{frame_id}.lidar_raw.npz"
    npz = _read_npz_from_tar_member(str(lidar_tar), member)
    if npz is None:
        return None, f"no npz {member} in {lidar_tar.name}"

    lidar_to_world = _normalize_lidar_to_world(npz["lidar_to_world"])

    K = _read_npy_from_tar(str(intrinsic_tar), f".pinhole_intrinsic.{CAM_FRONT}.npy")
    if K is None:
        return None, f"missing intrinsic for {clip_id}"
    K = np.asarray(K, dtype=np.float32)
    if K.ndim == 2 and K.shape[0] >= 3 and K.shape[1] >= 3:
        Kin = K[:3, :3].copy()
    elif K.size == 9:
        Kin = K.reshape(3, 3).copy()
    else:
        flat = np.atleast_1d(K).flat
        fx, fy = float(flat[0]), float(flat[1])
        cx, cy = float(flat[2]), float(flat[3])
        Kin = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float32)

    cam_pose_arr = _read_npy_from_tar(str(pose_tar), f".{frame_id}.pose.{CAM_FRONT}.npy")
    if cam_pose_arr is None:
        cam_pose_arr = _read_npy_from_tar(str(pose_tar), ".000000.pose." + CAM_FRONT + ".npy")
    if cam_pose_arr is None:
        cam_to_world = np.eye(4, dtype=np.float32)
    else:
        cam_to_world = _normalize_cam_to_world(cam_pose_arr)

    R_cl, t_cl = build_sensor2lidar(cam_to_world, lidar_to_world)
    sensor2ego_rotation = [1.0, 0.0, 0.0, 0.0]
    sensor2ego_translation = np.zeros(3, dtype=np.float32)

    sweeps = []
    for _ in range(MAX_SWEEPS - 1):
        sweeps.append({
            "lidar_path": lidar_rel_path,
            "sample_data_token": sample_token,
            "transform_matrix": None,
            "time_lag": 0.0,
        })

    cams = {
        "CAM_FRONT": {
            "data_path": cam_rel_path,
            "sensor2lidar_rotation": R_cl,
            "sensor2lidar_translation": t_cl,
            "sensor2ego_rotation": sensor2ego_rotation,
            "sensor2ego_translation": sensor2ego_translation,
            "camera_intrinsics": Kin,
        }
    }

    info = {
        "lidar_path": lidar_rel_path,
        "token": sample_token,
        "sweeps": sweeps,
        "cams": cams,
    }

    frame_obj = _read_json_from_tar(str(obj_tar), f".{frame_id}.all_object_info.json")
    world_to_lidar = np.linalg.inv(lidar_to_world)
    if frame_obj is not None:
        gt_boxes, gt_names, num_lidar_pts = _object_info_to_gt_boxes_lidar(frame_obj, world_to_lidar)
        info["gt_boxes"] = gt_boxes
        info["gt_names"] = gt_names
        info["num_lidar_pts"] = num_lidar_pts
    else:
        info["gt_boxes"] = np.zeros((0, 9), dtype=np.float32)
        info["gt_names"] = np.array([], dtype=object)
        info["num_lidar_pts"] = np.array([], dtype=np.int32)

    lidar_disk = longtail_root / lidar_rel_path
    cam_disk = longtail_root / cam_rel_path
    if not lidar_disk.is_file():
        return None, f"missing lidar file {lidar_rel_path}"
    if not cam_disk.is_file():
        return None, f"missing camera file {cam_rel_path}"

    return info, None


def clip_from_lidar_path(lidar_rel_path: str):
    parsed = _parse_lidar_filename(lidar_rel_path)
    return parsed[0] if parsed else None


def run(
    longtail_root: Path,
    cosmos_root: Path,
    train_ratio: float,
    split_json,
    seed: int,
):
    import pickle

    longtail_root = longtail_root.resolve()
    cosmos_root = cosmos_root.resolve()
    meta_dir = longtail_root / "v1.0-trainval"
    sample_path = meta_dir / "sample.json"
    if not sample_path.is_file():
        print("Missing", sample_path, file=sys.stderr)
        sys.exit(1)

    with open(sample_path, "r", encoding="utf-8") as f:
        samples = json.load(f)

    train_clips = set()
    val_clips = set()
    if split_json is not None and split_json.is_file():
        with open(split_json, "r", encoding="utf-8") as f:
            sp = json.load(f)
        train_clips = set(sp.get("train") or [])
        val_clips = set(sp.get("val") or [])

    sd_path = meta_dir / "sample_data.json"
    with open(sd_path, "r", encoding="utf-8") as f:
        sample_data = json.load(f)
    sd_by_token = {x["token"]: x for x in sample_data}

    # lidar basename -> (sample_token, lidar_rel, cam_rel)
    by_lidar_basename = {}
    for sample in samples:
        stoken = sample["token"]
        lid_rec = sd_by_token.get(sample["data"]["LIDAR_TOP"])
        cam_rec = sd_by_token.get(sample["data"]["CAM_FRONT"])
        if lid_rec is None or cam_rec is None:
            continue
        lidar_rel = lid_rec["filename"]
        cam_rel = cam_rec["filename"]
        by_lidar_basename[Path(lidar_rel).name] = (stoken, lidar_rel, cam_rel)

    lidar_glob = sorted((longtail_root / "samples" / "LIDAR_TOP").glob("*.pcd.bin"))
    built = []
    skipped = []
    for lidar_disk in tqdm(lidar_glob, desc="build infos (on-disk lidar only)"):
        key = lidar_disk.name
        row = by_lidar_basename.get(key)
        if row is None:
            skipped.append((key, "no matching sample in sample.json"))
            continue
        stoken, lidar_rel, cam_rel = row
        parsed = _parse_lidar_filename(lidar_rel)
        if parsed is None:
            skipped.append((stoken, f"bad lidar name {lidar_rel}"))
            continue
        clip_id, frame_id = parsed
        info, err = build_one_info(stoken, lidar_rel, cam_rel, clip_id, frame_id, cosmos_root, longtail_root)
        if info is None:
            skipped.append((stoken, err))
            continue
        built.append((clip_id, info))

    print("Built infos:", len(built), "skipped:", len(skipped))
    if skipped[:5]:
        for t, e in skipped[:5]:
            print("  skip", t[:12], "...", e)

    rng = random.Random(seed)
    train_infos = []
    val_infos = []

    use_split_file = split_json is not None and split_json.is_file()
    if use_split_file and val_clips:
        for clip_id, info in built:
            if clip_id in val_clips:
                val_infos.append(info)
            elif clip_id in train_clips:
                train_infos.append(info)
            else:
                val_infos.append(info)
    elif use_split_file and train_clips:
        # val list empty (common): only "train" clips are defined — split those by train_ratio
        in_pool = [(c, i) for c, i in built if c in train_clips]
        out_pool = [(c, i) for c, i in built if c not in train_clips]
        rng.shuffle(in_pool)
        n_train = int(round(len(in_pool) * train_ratio)) if in_pool else 0
        if len(in_pool) > 1 and n_train >= len(in_pool):
            n_train = len(in_pool) - 1
        if len(in_pool) == 1:
            n_train = 1
        train_infos = [i for _, i in in_pool[:n_train]]
        val_infos = [i for _, i in in_pool[n_train:]] + [i for _, i in out_pool]
    else:
        pool = built[:]
        rng.shuffle(pool)
        n_train = int(round(len(pool) * train_ratio)) if pool else 0
        if len(pool) > 1 and n_train >= len(pool):
            n_train = len(pool) - 1
        if len(pool) == 1:
            n_train = 1
        train_infos = [i for _, i in pool[:n_train]]
        val_infos = [i for _, i in pool[n_train:]]

    if not val_infos and train_infos:
        n_mv = max(1, min(len(train_infos) - 1, int(len(train_infos) * (1.0 - train_ratio))))
        rng.shuffle(train_infos)
        val_infos = train_infos[-n_mv:]
        train_infos = train_infos[:-n_mv]
        print("Adjusted split: val was empty, moved", n_mv, "samples to val")

    out_train = longtail_root / "longtail_fire_infos_train.pkl"
    out_val = longtail_root / "longtail_fire_infos_val.pkl"
    with open(out_train, "wb") as f:
        pickle.dump(train_infos, f)
    with open(out_val, "wb") as f:
        pickle.dump(val_infos, f)

    n_gt_train = sum(int(x["gt_boxes"].shape[0]) for x in train_infos)
    n_gt_val = sum(int(x["gt_boxes"].shape[0]) for x in val_infos)
    print("Wrote", out_train, len(train_infos), "samples,", n_gt_train, "gt boxes")
    print("Wrote", out_val, len(val_infos), "samples,", n_gt_val, "gt boxes")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--longtail_root", type=str, required=True)
    ap.add_argument("--cosmos_root", type=str, required=True)
    ap.add_argument("--train_ratio", type=float, default=0.85)
    ap.add_argument("--split_json", type=str, default=None, help="Optional fire_scene_split.json (train/val clip lists)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    run(
        Path(args.longtail_root),
        Path(args.cosmos_root),
        args.train_ratio,
        Path(args.split_json) if args.split_json else None,
        args.seed,
    )


if __name__ == "__main__":
    main()
