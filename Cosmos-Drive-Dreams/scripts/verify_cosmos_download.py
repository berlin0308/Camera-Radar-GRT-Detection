#!/usr/bin/env python3
"""
Check local Cosmos-Drive-Dreams layout after download.py:
  lidar_raw/*.tar count, cosmos_synthetic presence, optional free disk space.

Expected full dataset: ~5843 lidar_raw tars (official RDS-HQ clip count; Hub may differ slightly).

After a successful full download, regenerate OpenPCDet infos:
  cd OpenPCDet/tools && python create_cosmos_infos.py --data_path <same_root>
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

EXPECTED_LIDAR_TARS = 5843
# Synthetic is shipped as multi-part archives under single_view/
SYNTHETIC_SUBDIR = Path("cosmos_synthetic") / "single_view"
MIN_FREE_GIB_RECOMMENDED = 50  # warn only; full dataset needs far more


def main() -> int:
    p = argparse.ArgumentParser(description="Verify Cosmos-Drive-Dreams download completeness")
    p.add_argument(
        "--data_path",
        type=str,
        default=None,
        help="Dataset root (contains lidar_raw/, cosmos_synthetic/). "
        "Default: <repo>/data/cosmos_drive_dreams",
    )
    p.add_argument(
        "--min_free_gib",
        type=float,
        default=MIN_FREE_GIB_RECOMMENDED,
        help="Warn if free space on data_path device falls below this (GiB)",
    )
    args = p.parse_args()

    here = Path(__file__).resolve()
    repo_root = here.parent.parent.parent
    data_path = Path(args.data_path).resolve() if args.data_path else repo_root / "data" / "cosmos_drive_dreams"

    if not data_path.is_dir():
        print(f"FAIL: data_path is not a directory: {data_path}")
        return 1

    lidar_raw = data_path / "lidar_raw"
    if not lidar_raw.is_dir():
        print(f"FAIL: missing lidar_raw/: {lidar_raw}")
        return 1

    tars = sorted(lidar_raw.glob("*.tar"))
    n = len(tars)
    print(f"lidar_raw/*.tar count: {n} (expected ~{EXPECTED_LIDAR_TARS})")
    if n < EXPECTED_LIDAR_TARS - 10:
        print("  WARNING: far fewer tars than full dataset; download may be incomplete or partial.")
    elif n >= EXPECTED_LIDAR_TARS - 10:
        print("  OK: lidar clip count looks like full (or near-full) dataset.")

    syn = data_path / SYNTHETIC_SUBDIR
    if syn.is_dir():
        parts = list(syn.glob("generation.tar.gz.part-*"))
        cap = syn / "caption.tar.gz"
        print(f"cosmos_synthetic single_view: {syn}")
        print(f"  generation.tar.gz.part-* files: {len(parts)}")
        print(f"  caption.tar.gz exists: {cap.is_file()}")
        if len(parts) == 0 and not any(syn.iterdir()):
            print("  WARNING: synthetic folder empty or part files missing.")
    else:
        print(f"WARNING: missing {SYNTHETIC_SUBDIR} (synthetic not downloaded or different layout)")

    for name in ("all_object_info", "pose", "pinhole_intrinsic"):
        d = data_path / name
        ok = d.is_dir() and any(d.iterdir())
        print(f"common/{name}/ populated: {ok}")

    try:
        usage = shutil.disk_usage(data_path)
        free_gib = usage.free / (1024**3)
        print(f"Free space on device: {free_gib:.1f} GiB")
        if free_gib < args.min_free_gib:
            print(
                f"  WARNING: free space below {args.min_free_gib} GiB "
                "(full lidar+synthetic needs much more; see HF README ~3TB all / ~700GB synthetic)."
            )
    except OSError as e:
        print(f"(could not read disk usage: {e})")

    print()
    print("Regenerate OpenPCDet infos after updating data:")
    print(f"  cd OpenPCDet/tools && python create_cosmos_infos.py --data_path {data_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
