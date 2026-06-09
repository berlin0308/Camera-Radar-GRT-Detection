#!/usr/bin/env python3
"""Ensure `_camera/meta.json` contains the `segment` channel entry."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace_dir", help="Absolute trace directory path.")
    parser.add_argument("--height", type=int, default=160)
    parser.add_argument("--width", type=int, default=160)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    trace = Path(args.trace_dir)
    camera_dir = trace / "_camera"
    meta_path = camera_dir / "meta.json"
    segment_file = camera_dir / "segment"
    index_file = camera_dir / "segment_i"

    if not meta_path.exists():
        raise FileNotFoundError(f"Missing meta file: {meta_path}")
    if not segment_file.exists() or not index_file.exists():
        raise FileNotFoundError(
            f"Missing segment data/index: {segment_file} {index_file}"
        )

    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    if "segment" not in meta:
        meta["segment"] = {
            "format": "lzmaf",
            "type": "u1",
            "shape": [args.height, args.width],
            "desc": "Semantic segmentation labels aligned to radar frame.",
        }
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=4)
            f.write("\n")
        print(f"Added segment channel entry to {meta_path}")
    else:
        print(f"segment channel already present in {meta_path}")


if __name__ == "__main__":
    main()
