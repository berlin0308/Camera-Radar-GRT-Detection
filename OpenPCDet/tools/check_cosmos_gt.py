"""
Quick check: load cosmos_infos_val.pkl and report how many samples have non-empty gt_boxes.
Also check whether gt_names would pass CLASS_NAMES filter (as in DatasetTemplate.prepare_data).
Run from OpenPCDet root or tools with: python tools/check_cosmos_gt.py [--data_path PATH]
"""
import argparse
import pickle
from pathlib import Path

# CLASS_NAMES from bevfusion_cosmos.yaml (must match eval)
BEVFUSION_CLASS_NAMES = [
    "car", "truck", "construction_vehicle", "bus", "trailer",
    "barrier", "motorcycle", "bicycle", "pedestrian", "traffic_cone",
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", type=str,
                        default="/home/nas/polin/cmu-berlin/MSCV-Capstone/data/cosmos_drive_dreams",
                        help="Path to cosmos_drive_dreams (where cosmos_infos_val.pkl lives)")
    args = parser.parse_args()
    data_path = Path(args.data_path)
    pkl_path = data_path / "cosmos_infos_val.pkl"
    if not pkl_path.exists():
        print("Not found:", pkl_path)
        return
    with open(pkl_path, "rb") as f:
        infos = pickle.load(f)
    n_total = len(infos)
    n_with_gt = sum(1 for info in infos if "gt_boxes" in info and info["gt_boxes"].size > 0)
    gt_counts = [info["gt_boxes"].shape[0] for info in infos if "gt_boxes" in info]
    total_boxes = sum(gt_counts)
    print("cosmos_infos_val.pkl:")
    print("  total samples:", n_total)
    print("  samples with at least one GT box:", n_with_gt)
    print("  total GT boxes:", total_boxes)

    # After keep_arrays_by_name(gt_names, CLASS_NAMES), how many samples would still have GT?
    n_after_filter = 0
    for info in infos:
        if "gt_boxes" not in info or "gt_names" not in info:
            continue
        names = info["gt_names"]
        kept = sum(1 for n in names if n in BEVFUSION_CLASS_NAMES)
        if kept > 0:
            n_after_filter += 1
    print("  samples with at least one GT box after CLASS_NAMES filter:", n_after_filter)

    if n_total > 0 and n_after_filter == 0:
        print("  -> All GT would be filtered out by CLASS_NAMES (recall=0). Check gt_names vs CLASS_NAMES.")
        print("  -> First sample gt_names (example):", list(infos[0]["gt_names"][:5]))
        print("  -> CLASS_NAMES:", BEVFUSION_CLASS_NAMES)

    # Show first sample detail for debugging
    if n_total > 0:
        info0 = infos[0]
        names0 = info0.get("gt_names", [])
        print("\nFirst sample detail:")
        print("  gt_names types:", [type(n).__name__ for n in names0[:3]])
        print("  first 3 gt_names repr:", [repr(n) for n in names0[:3]])
        for n in names0[:5]:
            in_list = n in BEVFUSION_CLASS_NAMES
            print("    %r in CLASS_NAMES: %s" % (n, in_list))


if __name__ == "__main__":
    main()
