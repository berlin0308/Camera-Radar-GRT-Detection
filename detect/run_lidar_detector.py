"""Run an OpenPCDet nuScenes-pretrained LiDAR 3D detector on I/Q-1M LiDAR frames (no fine-tuning).

Purpose (research spike, branch research/occ-to-det): does an off-the-shelf LiDAR 3D detector give
usable pseudo-GT boxes on clean I/Q-1M LiDAR, so we can score occupancy -> box conversion without
labelling anything? Output is boxes in the *LiDAR sensor frame* (x fwd, y left, z up, origin at
the LiDAR), one record per detection, plus the LiDAR frame index and timestamp.

Models (OpenPCDet model zoo, nuScenes val; the CenterPoint .pth files were deleted from Google
Drive in 2026, so the two survivors are used):
  voxelnext    cbgs_voxel0075_voxelnext   fully sparse CenterPoint successor, mAP 60.5 / NDS 66.7 (default)
  transfusion  transfusion_lidar          TransFusion-L, mAP 64.6 / NDS 69.4

Domain shift handled here (recorded in meta.json):
  * z shift: the model was trained with a roof LiDAR ~1.84 m above ground (nuScenes LIDAR_TOP);
    ours is handheld ~1.0-1.2 m. Points are shifted so the ground sits at the nuScenes height
    before inference; boxes are shifted back.
  * intensity = Ouster reflectivity (0-255), timestamp = 0 (single sweep, nuScenes uses 10).

Output  data/cache/det/<name>/<trace>/det.npz   boxes f32 [M,9] (x,y,z,dx,dy,dz,heading,vx,vy; the
        nuScenes heads also regress velocity), scores, labels (1-based nuScenes class ids),
        frame (LiDAR frame index), ts; + meta.json.
        Chunks of --chunk frames are written under chunks/ so a killed run resumes.

Usage (env: envs/pcdet, see scripts/setup_pcdet_env.sh):
  $CAPSTONE_ROOT/envs/pcdet/bin/python detect/run_lidar_detector.py --trace outdoor/fifth --stride 100 --gpu 2
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from tqdm import tqdm  # noqa: E402

from detect.iq1m_lidar import DATA, LidarFrames  # noqa: E402
from iq1m_paths import THIRD_PARTY  # noqa: E402

PCDET_TOOLS = THIRD_PARTY / "OpenPCDet/tools"

NUSC_LIDAR_HEIGHT = 1.84  # m, nuScenes LIDAR_TOP above ground
CLASSES = ["car", "truck", "construction_vehicle", "bus", "trailer", "barrier", "motorcycle",
           "bicycle", "pedestrian", "traffic_cone"]
MODELS = {
    "voxelnext": ("cfgs/nuscenes_models/cbgs_voxel0075_voxelnext.yaml", "cbgs_voxel0075_voxelnext_nuscenes.pth"),
    "transfusion": ("cfgs/nuscenes_models/transfusion_lidar.yaml", "transfusion_lidar_nuscenes.pth"),
}


def _stub_optional_imports(names: list[str]) -> None:
    """`import pcdet.datasets` imports every dataset module (Argoverse, Waymo, Lyft, ...) at module
    level, each with its own SDK (and Argoverse's torch.jit.script breaks on kornia >= 0.7). We only
    use DatasetTemplate.prepare_data, so those SDKs and dataset packages are replaced by empty
    modules whose attributes are more empty modules."""
    import importlib.abc
    import importlib.machinery
    import types

    class Stub(types.ModuleType):
        def __getattr__(self, item):
            if item.startswith("__"):
                raise AttributeError(item)
            return Stub(f"{self.__name__}.{item}")

    class Finder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
        def find_spec(self, name, path, target=None):
            if any(name == n or name.startswith(n + ".") for n in names):
                return importlib.machinery.ModuleSpec(name, self, is_package=True)
            return None

        def create_module(self, spec):
            return Stub(spec.name)

        def exec_module(self, module):
            pass

    sys.meta_path.insert(0, Finder())


def build_model(cfg_file: str, ckpt: str):
    os.chdir(PCDET_TOOLS)  # _BASE_CONFIG_ paths are relative to tools/
    for name, alias in (("int", int), ("float", float), ("bool", bool)):  # pcdet still uses np.int etc. (numpy < 1.24)
        if not hasattr(np, name):
            setattr(np, name, alias)
    _stub_optional_imports(["av2", "lyft_dataset_sdk", "waymo_open_dataset", "tensorflow", "nuscenes",
                            "SharedArray", "fire"] +
                           [f"pcdet.datasets.{d}" for d in ("argo2", "waymo", "lyft", "pandaset", "once")])
    from pcdet.config import cfg, cfg_from_yaml_file
    from pcdet.datasets import DatasetTemplate
    from pcdet.models import build_network
    from pcdet.utils import common_utils

    cfg_from_yaml_file(cfg_file, cfg)
    assert list(cfg.CLASS_NAMES) == CLASSES, cfg.CLASS_NAMES

    class Frames(DatasetTemplate):
        """Just enough of a dataset for prepare_data (feature encoding + voxelisation)."""
        def __init__(self):
            super().__init__(dataset_cfg=cfg.DATA_CONFIG, class_names=cfg.CLASS_NAMES,
                             training=False, root_path=None, logger=common_utils.create_logger())

        def one(self, points: np.ndarray):
            return self.collate_batch([self.prepare_data({"points": points, "frame_id": 0})])

    ds = Frames()
    model = build_network(model_cfg=cfg.MODEL, num_class=len(cfg.CLASS_NAMES), dataset=ds)
    model.load_params_from_file(filename=ckpt, logger=ds.logger, to_cpu=True)
    return model.cuda().eval(), ds, cfg


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--trace", required=True, help="e.g. outdoor/fifth")
    p.add_argument("--model", default="voxelnext", choices=list(MODELS))
    p.add_argument("--name", default=None, help="output folder, default <model>_nusc")
    p.add_argument("--stride", type=int, default=1, help="run every k-th LiDAR frame")
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--n", type=int, default=None, help="max frames (after stride)")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--rows-every", type=int, default=0,
                   help="run only the LiDAR frames within 1 ms of every k-th GT row of the data root (det-v1 label rows: 4); overrides --stride / --start / --n")
    p.add_argument("--rows-file", default=None, help="JSON {trace: [GT rows]}: run only the LiDAR frames within 1 ms of these rows (overrides the others)")
    p.add_argument("--chunk", type=int, default=500)
    p.add_argument("--empty-on-sparse", action="store_true", help="a frame too sparse for VoxelNeXt's top-K decode gets no boxes (logged, listed in meta.json) "
                   "instead of stopping the run; off by default")
    p.add_argument("--out", default=str(DATA / "cache/det"))
    args = p.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    args.name = args.name or f"{args.model}_nusc"
    args.cfg = str(PCDET_TOOLS / MODELS[args.model][0])
    args.ckpt = str(DATA / "checkpoints/openpcdet" / MODELS[args.model][1])

    lf = LidarFrames(args.trace)
    idx = np.arange(args.start, len(lf), args.stride)
    if args.n:
        idx = idx[:args.n]
    if args.rows_every or args.rows_file:
        gt_ts = np.load(DATA / "cache/lidar_bev/clean" / args.trace / "lidar_ts.npy")
        gt_ts = gt_ts[np.array(json.load(open(args.rows_file))[args.trace], int)] if args.rows_file else gt_ts[::args.rows_every]
        near = np.searchsorted(lf.ts, gt_ts).clip(1, len(lf.ts) - 1)
        near = np.where(np.abs(lf.ts[near] - gt_ts) < np.abs(lf.ts[near - 1] - gt_ts), near, near - 1)
        idx = np.unique(near[(np.abs(lf.ts[near] - gt_ts) < 1e-3) & (near < len(lf))])
    out = Path(args.out) / args.name / args.trace
    (out / "chunks").mkdir(parents=True, exist_ok=True)
    tag = (f"rf_n{len(idx)}" if args.rows_file else f"r{args.rows_every}_n{len(idx)}") if (args.rows_every or args.rows_file) else f"s{args.stride}_f{args.start}_n{len(idx)}"

    h = lf.ground_height()
    # Our ground is at z = -h; nuScenes' is at -1.84. Add to points before inference, subtract from boxes after.
    z_shift = h - NUSC_LIDAR_HEIGHT
    print(f"{args.trace}: {len(lf)} frames, running {len(idx)} (stride {args.stride}); "
          f"LiDAR height {h:.2f} m -> z shift {z_shift:+.2f} m", flush=True)

    model, ds, cfg = build_model(args.cfg, args.ckpt)
    start = time.perf_counter()
    sparse = []
    from pcdet.models import load_data_to_gpu
    with torch.no_grad():
        for c0 in range(0, len(idx), args.chunk):
            chunk = idx[c0:c0 + args.chunk]
            f = out / "chunks" / f"{tag}_{c0:06d}.npz"
            if f.exists():
                continue
            rec = {k: [] for k in ("boxes", "scores", "labels", "frame")}
            for i in tqdm(chunk, desc=f"{args.trace} chunk {c0}", mininterval=5):
                pts = lf.points(int(i))
                pts[:, 2] += z_shift
                pts = np.c_[pts, np.zeros((len(pts), 1), np.float32)]  # timestamp column
                batch = ds.one(pts)
                load_data_to_gpu(batch)
                try:
                    pred = model.forward(batch)[0][0]
                except RuntimeError as e:          # VoxelNeXt's top-K decode needs >= K (500) voxel candidates
                    if not (args.empty_on_sparse and "is invalid for input of size" in str(e)):
                        raise
                    print(f"frame {int(i)}: too few voxels for the top-K decode ({e}); recorded with no boxes", flush=True)
                    sparse.append(int(i))
                    continue
                b = pred["pred_boxes"].cpu().numpy().astype(np.float32)
                b[:, 2] -= z_shift
                rec["boxes"].append(b)
                rec["scores"].append(pred["pred_scores"].cpu().numpy().astype(np.float32))
                rec["labels"].append(pred["pred_labels"].cpu().numpy().astype(np.int16))
                rec["frame"].append(np.full(len(b), i, np.int32))
            empty = {"boxes": np.zeros((0, 9), np.float32), "scores": np.zeros(0, np.float32), "labels": np.zeros(0, np.int16), "frame": np.zeros(0, np.int32)}
            np.savez(f, **{k: np.concatenate(v) if v else empty[k] for k, v in rec.items()})     # a chunk of only too-sparse frames has no boxes
    elapsed = time.perf_counter() - start

    parts = [np.load(f) for f in sorted((out / "chunks").glob(f"{tag}_*.npz"))]
    det = {k: np.concatenate([q[k] for q in parts]) for k in ("boxes", "scores", "labels", "frame")}
    det["ts"] = lf.ts[det["frame"]]
    np.savez(out / "det.npz", frames=idx, frame_ts=lf.ts[idx], **det)
    commit = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"],
                            capture_output=True, text=True).stdout.strip()
    json.dump({"trace": args.trace, "model": args.model, "frames_run": int(len(idx)), "stride": args.stride, "rows_every": args.rows_every,
               "lidar_height_m": h, "z_shift_m": z_shift, "nusc_lidar_height_m": NUSC_LIDAR_HEIGHT,
               "intensity": "ouster reflectivity 0-255", "sweeps": 1, "cfg": args.cfg,
               "ckpt": args.ckpt, "classes": CLASSES,
               "score_thresh_model": next(pp.SCORE_THRESH for pp in (cfg.MODEL.DENSE_HEAD.get("POST_PROCESSING"),
                                                                     cfg.MODEL.get("POST_PROCESSING")) if pp and "SCORE_THRESH" in pp),
               "detections": int(len(det["scores"])), "seconds": elapsed, "commit": commit, "sparse_frames_no_boxes": sparse},
              open(out / "meta.json", "w"), indent=2)
    print(f"done: {len(det['scores'])} detections on {len(idx)} frames in {elapsed:.0f}s "
          f"({len(idx) / max(elapsed, 1e-9):.1f} fps) -> {out}")


if __name__ == "__main__":
    main()
