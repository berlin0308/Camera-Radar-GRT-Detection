import os
import json
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from pyquaternion import Quaternion

from nuscenes.nuscenes import NuScenes
from nuscenes.utils.data_classes import Box
from nuscenes.utils.geometry_utils import box_in_image, BoxVisibility

# ===== Paths =====
DATAROOT = "/home/nas/polin/cmu-berlin/MSCV-Capstone/OpenPCDet/data/nuscenes.nas_backup_20260401_182515/v1.0-trainval"
VERSION = "v1.0-trainval"

WEAK_RESULTS = "/home/nas/polin/cmu-berlin/MSCV-Capstone/OpenPCDet/output/nuscenes_models/bevfusion_front120_filter/berlin-nusc-scratch-cuda2-amp-20260411_033321/eval/eval_with_train/epoch_4/val/final_result/data/results_nusc.json"
STRONG_RESULTS = "/home/nas/polin/cmu-berlin/MSCV-Capstone/OpenPCDet/output/nuscenes_models/bevfusion_front120_filter/berlin-nusc-10pct-gpu0-20260413_154327/eval/eval_with_train/epoch_6/val/final_result/data/results_nusc.json"

OUTDIR = "/home/nas/polin/cmu-berlin/MSCV-Capstone/OpenPCDet/demo_results"
os.makedirs(OUTDIR, exist_ok=True)

# ===== Demo samples =====
TOKENS = {
    "rain": "497c804c355940f0b543631e7547cfb7",
    "normal": "9851e24eeb8e40cf962e45b1975aff53",
}

# Score threshold: lower = more boxes, higher = cleaner image
SCORE_THRESH = 0.50

# Weak/Strong colors
MODEL_COLORS = {
    "weak": (1.0, 0.0, 0.0),    # red
    "strong": (0.0, 0.7, 0.0),  # green
}

def load_results(path):
    with open(path, "r") as f:
        return json.load(f)["results"]

def get_cam_front_sd_token(nusc, sample_token):
    # Some records in this dataset export do not have sample["data"], so scan sample_data directly.
    for sd in nusc.sample_data:
        if sd["sample_token"] != sample_token:
            continue
        cs = nusc.get("calibrated_sensor", sd["calibrated_sensor_token"])
        sensor = nusc.get("sensor", cs["sensor_token"])
        if sensor["channel"] == "CAM_FRONT":
            return sd["token"]
    raise RuntimeError(f"CAM_FRONT not found for sample_token={sample_token}")

def pred_to_box(det):
    return Box(
        center=np.array(det["translation"]),
        size=np.array(det["size"]),
        orientation=Quaternion(det["rotation"]),
        label=np.nan,
        score=float(det.get("detection_score", 0.0)),
        velocity=np.array([0.0, 0.0, 0.0]),
        name=det.get("detection_name", "")
    )

def project_box_to_camera(nusc, box, cam_sd):
    # Global -> ego
    pose = nusc.get("ego_pose", cam_sd["ego_pose_token"])
    box.translate(-np.array(pose["translation"]))
    box.rotate(Quaternion(pose["rotation"]).inverse)

    # Ego -> camera
    cs = nusc.get("calibrated_sensor", cam_sd["calibrated_sensor_token"])
    box.translate(-np.array(cs["translation"]))
    box.rotate(Quaternion(cs["rotation"]).inverse)

    return cs

def render_one(nusc, results, sample_token, model_name, out_path):
    cam_sd_token = get_cam_front_sd_token(nusc, sample_token)
    cam_sd = nusc.get("sample_data", cam_sd_token)

    img_path = os.path.join(DATAROOT, cam_sd["filename"])
    img = Image.open(img_path).convert("RGB")

    fig, ax = plt.subplots(1, 1, figsize=(14, 8))
    ax.imshow(img)
    ax.axis("off")

    color = MODEL_COLORS[model_name]
    cs = nusc.get("calibrated_sensor", cam_sd["calibrated_sensor_token"])
    cam_intrinsic = np.array(cs["camera_intrinsic"])

    preds = results.get(sample_token, [])
    kept = 0

    for det in preds:
        score = float(det.get("detection_score", 0.0))
        if score < SCORE_THRESH:
            continue

        box = pred_to_box(det)
        project_box_to_camera(nusc, box, cam_sd)

        # Must be in front of camera and visible
        if box_in_image(box, cam_intrinsic, (img.size[0], img.size[1]), vis_level=BoxVisibility.ANY):
            box.render(ax, view=cam_intrinsic, normalize=True, colors=(color, color, color))
            # Label near box center if visible
            corners = box.corners()
            center = corners.mean(axis=1)
            if center[2] > 0:
                pts = view_points(center.reshape(3, 1), cam_intrinsic, normalize=True)
                x, y = float(pts[0, 0]), float(pts[1, 0])
                ax.text(x, y, f'{det["detection_name"]}:{score:.2f}', color=color, fontsize=8,
                        bbox=dict(facecolor='white', alpha=0.5, edgecolor='none', pad=1))
            kept += 1

    title = f"{sample_token} | {model_name.upper()} | score>={SCORE_THRESH} | boxes={kept}"
    ax.set_title(title, fontsize=12)
    plt.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

def view_points(points: np.ndarray, view: np.ndarray, normalize: bool) -> np.ndarray:
    assert view.shape[0] <= 4
    assert view.shape[1] <= 4
    points = np.vstack((points, np.ones((1, points.shape[1]))))
    viewpad = np.eye(4)
    viewpad[:view.shape[0], :view.shape[1]] = view
    points = np.dot(viewpad, points)
    points = points[:3, :]
    if normalize:
        points = points / points[2:3, :]
    return points

def main():
    nusc = NuScenes(version=VERSION, dataroot=DATAROOT, verbose=False)

    weak_results = load_results(WEAK_RESULTS)
    strong_results = load_results(STRONG_RESULTS)

    jobs = [
        ("normal", TOKENS["normal"], "weak", weak_results, os.path.join(OUTDIR, "normal_weak.jpg")),
        ("normal", TOKENS["normal"], "strong", strong_results, os.path.join(OUTDIR, "normal_strong.jpg")),
        ("rain", TOKENS["rain"], "weak", weak_results, os.path.join(OUTDIR, "rain_weak.jpg")),
        ("rain", TOKENS["rain"], "strong", strong_results, os.path.join(OUTDIR, "rain_strong.jpg")),
    ]

    for scene_name, token, model_name, results, out_path in jobs:
        print(f"Rendering {scene_name} / {model_name} -> {out_path}")
        render_one(nusc, results, token, model_name, out_path)

    print("\nDone. Output files:")
    for fn in ["normal_weak.jpg", "normal_strong.jpg", "rain_weak.jpg", "rain_strong.jpg"]:
        print(os.path.join(OUTDIR, fn))

if __name__ == "__main__":
    main()
