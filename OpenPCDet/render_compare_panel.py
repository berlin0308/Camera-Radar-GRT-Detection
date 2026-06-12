import os
import json
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from PIL import Image
from pyquaternion import Quaternion

from nuscenes.nuscenes import NuScenes
from nuscenes.utils.data_classes import Box, LidarPointCloud
from nuscenes.utils.geometry_utils import BoxVisibility, box_in_image

DATAROOT = "/home/nas/polin/cmu-berlin/MSCV-Capstone/OpenPCDet/data/nuscenes.nas_backup_20260401_182515/v1.0-trainval"
VERSION = "v1.0-trainval"

WEAK_RESULTS = "/home/nas/polin/cmu-berlin/MSCV-Capstone/OpenPCDet/output/nuscenes_models/transfusion_lidar/official_transfusion_lidar_demo_bs1/eval/epoch_no_number/val/default/final_result/data/results_nusc.json"
STRONG_RESULTS = "/home/nas/polin/cmu-berlin/MSCV-Capstone/OpenPCDet/output/nuscenes_models/bevfusion/official_bevfusion_demo_bs1/eval/epoch_no_number/val/default/final_result/data/results_nusc.json"

OUTDIR = "/home/nas/polin/cmu-berlin/MSCV-Capstone/OpenPCDet/demo_compare_panels"
os.makedirs(OUTDIR, exist_ok=True)

def load_results(path):
    with open(path, "r") as f:
        return json.load(f)["results"]

def pred_to_box(det):
    return Box(
        center=np.array(det["translation"]),
        size=np.array(det["size"]),
        orientation=Quaternion(det["rotation"]),
        name=det.get("detection_name", ""),
        score=det.get("detection_score", 0.0),
        velocity=np.array([0.0, 0.0, 0.0])
    )

def get_sample_data_by_channel(nusc, sample_token, channel):
    sample = nusc.get("sample", sample_token)
    sd_token = sample["data"][channel]
    return nusc.get("sample_data", sd_token)

def transform_box_global_to_sensor(nusc, box, sample_data):
    box = Box(
        box.center.copy(),
        box.wlh.copy(),
        Quaternion(box.orientation),
        name=box.name,
        score=box.score
    )

    ego_pose = nusc.get("ego_pose", sample_data["ego_pose_token"])
    cs = nusc.get("calibrated_sensor", sample_data["calibrated_sensor_token"])

    box.translate(-np.array(ego_pose["translation"]))
    box.rotate(Quaternion(ego_pose["rotation"]).inverse)

    box.translate(-np.array(cs["translation"]))
    box.rotate(Quaternion(cs["rotation"]).inverse)

    return box

def draw_bev(ax, points_xy, pred_boxes, score_thr, title, color):
    if points_xy is not None and points_xy.shape[1] > 0:
        ax.scatter(points_xy[0, :], points_xy[1, :], s=0.15, c="lightgray")

    shown = 0
    for det in pred_boxes:
        if det.get("detection_score", 0.0) < score_thr:
            continue

        box = pred_to_box(det)
        corners = box.bottom_corners()[:2, :]
        poly = Polygon(corners.T, closed=True, fill=False, edgecolor=color, linewidth=1.2)
        ax.add_patch(poly)
        shown += 1

    ax.set_title(f"{title} (shown>{score_thr}, n={shown})", fontsize=12)
    ax.set_aspect("equal")
    ax.set_xlim(-40, 40)
    ax.set_ylim(-40, 40)
    ax.set_xlabel("x")
    ax.set_ylabel("y")

def draw_camera(ax, img_path, nusc, cam_sd, pred_boxes, score_thr, title, color):
    img = np.array(Image.open(img_path).convert("RGB"))
    ax.imshow(img)

    cs = nusc.get("calibrated_sensor", cam_sd["calibrated_sensor_token"])
    cam_intrinsic = np.array(cs["camera_intrinsic"])

    shown = 0
    for det in pred_boxes:
        if det.get("detection_score", 0.0) < score_thr:
            continue

        box = pred_to_box(det)
        box = transform_box_global_to_sensor(nusc, box, cam_sd)

        if box_in_image(box, cam_intrinsic, (img.shape[1], img.shape[0]), vis_level=BoxVisibility.ANY):
            box.render(ax, view=cam_intrinsic, normalize=True, colors=(color, color, color))
            shown += 1

    ax.set_title(f"{title} (shown>{score_thr}, n={shown})", fontsize=12)
    ax.axis("off")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--token", required=True, help="nuScenes sample token")
    parser.add_argument("--score_thr", type=float, default=0.35)
    args = parser.parse_args()

    nusc = NuScenes(version=VERSION, dataroot=DATAROOT, verbose=False)
    weak = load_results(WEAK_RESULTS)
    strong = load_results(STRONG_RESULTS)

    token = args.token
    score_thr = args.score_thr

    if token not in weak:
        raise KeyError(f"token not found in weak results: {token}")
    if token not in strong:
        raise KeyError(f"token not found in strong results: {token}")

    lidar_sd = get_sample_data_by_channel(nusc, token, "LIDAR_TOP")
    cam_sd = get_sample_data_by_channel(nusc, token, "CAM_FRONT")

    lidar_path = os.path.join(DATAROOT, lidar_sd["filename"])
    cam_path = os.path.join(DATAROOT, cam_sd["filename"])

    pc = LidarPointCloud.from_file(lidar_path)
    pts = pc.points[:3, :]
    mask = (np.abs(pts[0, :]) < 40) & (np.abs(pts[1, :]) < 40)
    points_xy = pts[:2, mask]

    fig, axes = plt.subplots(2, 2, figsize=(16, 10))

    draw_bev(
        axes[0, 0], points_xy, weak[token], score_thr,
        "Weak model (TransFusion-LiDAR) - BEV", "orange"
    )
    draw_bev(
        axes[0, 1], points_xy, strong[token], score_thr,
        "Strong model (BEVFusion) - BEV", "deeppink"
    )

    draw_camera(
        axes[1, 0], cam_path, nusc, cam_sd, weak[token], score_thr,
        "Weak model (TransFusion-LiDAR) - Camera", "orange"
    )
    draw_camera(
        axes[1, 1], cam_path, nusc, cam_sd, strong[token], score_thr,
        "Strong model (BEVFusion) - Camera", "deeppink"
    )

    fig.suptitle(f"Token: {token}", fontsize=14)
    plt.tight_layout()

    out_path = os.path.join(OUTDIR, f"{token}_compare.png")
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    print("saved:", out_path)

if __name__ == "__main__":
    main()
