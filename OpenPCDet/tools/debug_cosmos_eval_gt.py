"""
Debug why eval sees gt_num=0: simulate dataset load as in test.py and check first sample.
Run from OpenPCDet/tools: python debug_cosmos_eval_gt.py
"""
import _init_path
import argparse
import logging
from pathlib import Path

from pcdet.config import cfg, cfg_from_yaml_file, cfg_from_list
from pcdet.datasets import build_dataloader

# Minimal logger so dataset init does not fail
def _logger():
    log = logging.getLogger("debug_cosmos")
    if not log.handlers:
        h = logging.StreamHandler()
        log.addHandler(h)
        log.setLevel(logging.INFO)
    return log


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cfg_file", type=str, default="cfgs/nuscenes_models/bevfusion_cosmos.yaml")
    parser.add_argument("--data_path", type=str,
                        default="/home/nas/polin/cmu-berlin/MSCV-Capstone/data/cosmos_drive_dreams")
    args = parser.parse_args()

    cfg_from_yaml_file(args.cfg_file, cfg)
    cfg_from_list(["DATA_CONFIG.DATA_PATH", args.data_path], cfg)

    test_set, test_loader, _ = build_dataloader(
        dataset_cfg=cfg.DATA_CONFIG,
        class_names=cfg.CLASS_NAMES,
        batch_size=1,
        dist=False,
        workers=0,
        logger=_logger(),
        training=False,
    )
    # First batch (after prepare_data + collate)
    batch = next(iter(test_loader))
    gt = batch.get("gt_boxes")
    print("CLASS_NAMES:", cfg.CLASS_NAMES)
    print("First batch gt_boxes shape:", gt.shape if gt is not None else None)
    print("First batch gt_num:", (gt.shape[1] if gt is not None and len(gt.shape) >= 2 else 0))

    # Raw first sample from pkl (before prepare_data filter)
    info0 = test_set.infos[0]
    gt_names0 = info0.get("gt_names", [])
    gt_boxes0 = info0.get("gt_boxes", None)
    print("\nFirst sample (index 0) from pkl:")
    print("  gt_boxes shape:", gt_boxes0.shape if gt_boxes0 is not None else None)
    print("  gt_names (first 5):", list(gt_names0[:5]) if hasattr(gt_names0, "__len__") else gt_names0)
    in_class = [n in cfg.CLASS_NAMES for n in gt_names0]
    print("  all gt_names in CLASS_NAMES:", all(in_class), "count in:", sum(in_class))


if __name__ == "__main__":
    main()
