#!/usr/bin/env python3
"""
Verify OpenPCDet Cosmos test pipeline (plan section 0) and report long-tail status.
Run from anywhere: python scripts/verify_openpcdet_plan.py

Exit code: 0 if Cosmos val infos + lidar paths + NuScenesDataset __getitem__ succeed; 1 otherwise.
"""
from __future__ import annotations

import json
import os
import pickle

import numpy as np
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
COSMOS_ROOT = REPO / "data" / "cosmos_drive_dreams"
LONGTAIL_ROOT = REPO / "data" / "nuscenes_longtail_fire"
OPENPCDET = REPO / "OpenPCDet"
TOOLS = OPENPCDET / "tools"
COSMOS_SCRIPTS = REPO / "Cosmos-Drive-Dreams" / "scripts"


def _check_cosmos_pkl_and_paths() -> tuple[bool, list[str]]:
    msgs: list[str] = []
    ok = True
    val_pkl = COSMOS_ROOT / "cosmos_infos_val.pkl"
    train_pkl = COSMOS_ROOT / "cosmos_infos_train.pkl"
    if not val_pkl.is_file():
        msgs.append(f"FAIL: missing {val_pkl}")
        return False, msgs
    msgs.append(f"OK: {val_pkl.name} exists")
    if not train_pkl.is_file():
        msgs.append(
            "WARN: cosmos_infos_train.pkl missing — train.py needs it. "
            "Regenerate: cd OpenPCDet/tools && python create_cosmos_infos.py "
            f"--data_path {COSMOS_ROOT} --train_ratio 0.85"
        )
        ok = True  # test pipeline still OK with val only
    else:
        msgs.append(f"OK: {train_pkl.name} exists")

    with open(val_pkl, "rb") as f:
        infos = pickle.load(f)
    if len(infos) == 0:
        msgs.append("FAIL: val pkl empty")
        return False, msgs
    msgs.append(f"OK: val infos count = {len(infos)}")

    info = infos[0]
    lidar_rel = info["lidar_path"]
    lidar_abs = COSMOS_ROOT / lidar_rel
    if not lidar_abs.is_file():
        msgs.append(f"FAIL: lidar missing {lidar_abs}")
        return False, msgs
    msgs.append(f"OK: lidar readable ({lidar_abs.stat().st_size} bytes)")

    cams = info.get("cams", {})
    if "CAM_FRONT" in cams:
        img_rel = cams["CAM_FRONT"]["data_path"]
        img_abs = COSMOS_ROOT / img_rel
        if not img_abs.is_file():
            msgs.append(f"FAIL: CAM_FRONT missing {img_abs}")
            return False, msgs
        msgs.append(f"OK: CAM_FRONT readable ({img_abs.name})")

    gt = info.get("gt_boxes")
    if gt is None or np.asarray(gt).size == 0:
        msgs.append("WARN: first sample has no gt_boxes (may be OK for some clips)")
    else:
        msgs.append(f"OK: gt_boxes shape {np.asarray(gt).shape}")

    sweeps = info.get("sweeps", [])
    msgs.append(f"INFO: len(sweeps) = {len(sweeps)} (MAX_SWEEPS=10 needs enough sweeps or use 1)")

    return ok, msgs


def _check_openpcdet_dataset_smoke() -> tuple[bool, list[str]]:
    msgs: list[str] = []
    snippet = r"""
from pcdet.config import cfg, cfg_from_yaml_file, cfg_from_list
from pcdet.datasets.nuscenes.nuscenes_dataset import NuScenesDataset
from pcdet.utils import common_utils

cfg_from_yaml_file('cfgs/nuscenes_models/bevfusion_cosmos.yaml', cfg)
cfg_from_list(['DATA_CONFIG.MAX_SWEEPS', '1'], cfg)
logger = common_utils.create_logger()
ds = NuScenesDataset(
    dataset_cfg=cfg.DATA_CONFIG,
    class_names=cfg.CLASS_NAMES,
    training=False,
    root_path=None,
    logger=logger,
)
assert len(ds) > 0
_ = ds[0]
print('NuScenesDataset_smoke_OK')
"""
    proc = subprocess.run(
        [sys.executable, "-c", snippet],
        cwd=str(TOOLS),
        env={**os.environ, "PYTHONPATH": str(OPENPCDET)},
        capture_output=True,
        text=True,
        timeout=300,
    )
    if proc.returncode != 0:
        msgs.append("FAIL: NuScenesDataset smoke test")
        msgs.append(proc.stderr[-4000:] if proc.stderr else "")
        msgs.append(proc.stdout[-2000:] if proc.stdout else "")
        return False, msgs
    if "NuScenesDataset_smoke_OK" not in proc.stdout:
        msgs.append("FAIL: unexpected smoke output")
        msgs.append(proc.stdout)
        return False, msgs
    msgs.append("OK: NuScenesDataset __getitem__ (bevfusion_cosmos, MAX_SWEEPS=1)")
    return True, msgs


def _check_longtail() -> tuple[list[str], dict]:
    out: list[str] = []
    status = {
        "nuscenes_longtail_fire_dir": LONGTAIL_ROOT.is_dir(),
        "longtail_scripts_present": False,
        "sample_annotation_count": None,
    }
    if not LONGTAIL_ROOT.is_dir():
        out.append(f"INFO: {LONGTAIL_ROOT} not present (expected until export is run)")
    else:
        ann = LONGTAIL_ROOT / "v1.0-trainval" / "sample_annotation.json"
        if ann.is_file():
            try:
                data = json.loads(ann.read_text())
                status["sample_annotation_count"] = len(data)
                if len(data) == 0:
                    out.append(
                        "WARN: sample_annotation.json n_ann = 0 (no GT; see "
                        "OPENPCDET_REMOTE_SETUP_REPORT.md §2 all_object_info)"
                    )
                else:
                    out.append(f"OK: sample_annotation.json n_ann = {len(data)}")
            except Exception as e:
                out.append(f"WARN: could not read sample_annotation.json: {e}")
        else:
            out.append(f"WARN: missing {ann}")

    need = (
        "longtail_cosmos_to_nuscenes.py",
        "create_longtail_nuscenes_infos.py",
        "rds_hq_to_nuscenes.py",
    )
    found = [n for n in need if (COSMOS_SCRIPTS / n).is_file()]
    status["longtail_scripts_present"] = len(found) == len(need)
    if len(found) == len(need):
        out.append("OK: long-tail converter scripts present under Cosmos-Drive-Dreams/scripts/")
    else:
        out.append(
            f"WARN: long-tail scripts missing ({len(found)}/{len(need)}). "
            f"Found: {found}. See data/OPENPCDET_REMOTE_SETUP_REPORT.md §4."
        )

    train_pkl = LONGTAIL_ROOT / "v1.0-trainval" / "nuscenes_infos_10sweeps_train.pkl"
    val_pkl_lt = LONGTAIL_ROOT / "v1.0-trainval" / "nuscenes_infos_10sweeps_val.pkl"
    if train_pkl.is_file():
        out.append(
            f"INFO: long-tail train pkl on disk ({train_pkl.stat().st_size} bytes). "
            "If unpickling fails in your env, align numpy with the machine that created the pkls."
        )
    if val_pkl_lt.is_file():
        out.append(f"INFO: long-tail val pkl on disk ({val_pkl_lt.stat().st_size} bytes)")
    return out, status


def _print_commands_and_recommendation(longtail: dict) -> None:
    print("\n--- OpenPCDet commands (from OpenPCDet/tools, PYTHONPATH=.. or cd tools) ---\n")
    print("# Cosmos BEVFusion test (needs BEVFUSION_CKPT + optional SWIN_PRETRAINED):")
    print(
        "# From repo root MSCV-Capstone:"
    )
    print(
        "BEVFUSION_CKPT=/path/to/checkpoint_epoch_6.pth "
        "bash OpenPCDet/scripts/run_bevfusion_eval_custom.sh"
    )
    print("# Or directly:")
    print(
        "cd OpenPCDet/tools && PYTHONPATH=.. python test.py "
        "--cfg_file cfgs/nuscenes_models/bevfusion_cosmos.yaml "
        "--ckpt /path/to.pth --batch_size 1 --cuda_id 0 --max_samples 100"
    )
    print("\n# Cosmos train (after cosmos_infos_train.pkl exists):")
    print(
        "cd OpenPCDet/tools && PYTHONPATH=.. python train.py "
        "--cfg_file cfgs/nuscenes_models/bevfusion_cosmos.yaml "
        "--batch_size 2 --epochs 10"
    )
    print("\n# Long-tail fire train (after data + pkls exist; LiDAR-only CenterPoint, no dbinfos):")
    print(
        "cd OpenPCDet/tools && PYTHONPATH=.. python train.py "
        "--cfg_file cfgs/nuscenes_models/cbgs_voxel0075_res3d_centerpoint_longtail_fire.yaml "
        "--batch_size 2 --epochs 20"
    )
    print("\n# Long-tail report §5 sanity checks:")
    print(
        f"python3 -c \"import json; d=json.load(open('{LONGTAIL_ROOT}/v1.0-trainval/sample_annotation.json')); "
        f"print('n_ann', len(d))\""
    )
    print(
        "python3 -c \"import pickle; t=pickle.load(open("
        f"'{LONGTAIL_ROOT}/v1.0-trainval/nuscenes_infos_10sweeps_train.pkl','rb')); "
        "import numpy as np; print('gt', sum(len(x['gt_boxes']) for x in t))\""
    )

    print("\n--- Recommendation (plan §1) ---\n")
    ann_n = longtail.get("sample_annotation_count")
    has_gt = ann_n is not None and ann_n > 0
    if longtail.get("nuscenes_longtail_fire_dir") and has_gt:
        print(
            "Both Cosmos and long-tail artifacts look usable; choose by task: "
            "RGB+LiDAR / BEVFusion → Cosmos; LiDAR-only or fire split → long-tail config."
        )
    elif longtail.get("nuscenes_longtail_fire_dir") and not has_gt:
        print(
            "Long-tail export exists but annotations are empty (n_ann=0). "
            "Use cosmos_drive_dreams for supervised OpenPCDet until object-info is fixed and data is regenerated."
        )
    else:
        print(
            "Phase 1: prioritize cosmos_drive_dreams (val pipeline verified here). "
            "Bring up long-tail when nuscenes_longtail_fire/ and scripts from the handoff report are available."
        )

    print("\n--- Long-tail train / aug note ---\n")
    print(
        "Default long-tail yaml omits gt_sampling (no nuscenes_dbinfos required). "
        "For stock nuScenes aug with gt_sampling, generate dbinfos via OpenPCDet nuScenes tooling "
        "and switch DATA_AUGMENTOR in a copied model yaml."
    )


def main() -> int:
    print("=== Cosmos: pkl + paths ===")
    ok, msgs = _check_cosmos_pkl_and_paths()
    for m in msgs:
        print(m)
    if not ok:
        _print_commands_and_recommendation({})
        return 1

    print("\n=== Cosmos: OpenPCDet NuScenesDataset smoke (cwd=OpenPCDet/tools) ===")
    ok2, msgs2 = _check_openpcdet_dataset_smoke()
    for m in msgs2:
        print(m)
    if not ok2:
        _print_commands_and_recommendation({})
        return 1

    print("\n=== Long-tail: data + scripts ===")
    lmsgs, lstat = _check_longtail()
    for m in lmsgs:
        print(m)

    _print_commands_and_recommendation(lstat)
    return 0


if __name__ == "__main__":
    sys.exit(main())
