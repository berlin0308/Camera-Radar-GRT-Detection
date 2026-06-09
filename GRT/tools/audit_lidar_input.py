#!/usr/bin/env python3
"""Audit lidar channels/transforms and emit executable design hints."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


def _read_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _safe_size(path: Path) -> int | None:
    if not path.exists():
        return None
    return path.stat().st_size


def _load_channels(trace_dir: Path) -> dict[str, dict]:
    lidar_meta_path = trace_dir / "lidar" / "meta.json"
    if not lidar_meta_path.exists():
        raise FileNotFoundError(f"Missing lidar metadata: {lidar_meta_path}")
    meta = _read_json(lidar_meta_path)
    return {
        name: {
            "format": spec.get("format"),
            "dtype": spec.get("type"),
            "shape": spec.get("shape"),
            "bytes": _safe_size(trace_dir / "lidar" / name),
        }
        for name, spec in meta.items()
    }


def _load_fusion(trace_dir: Path) -> dict:
    fusion_path = trace_dir / "_fusion" / "indices.npz"
    if not fusion_path.exists():
        return {
            "present": False,
            "path": str(fusion_path),
            "hint": "Run GRT/tools/prepare_trace.py first.",
        }

    import numpy as np

    npz = np.load(fusion_path)
    sensors = [str(s) for s in npz["sensors"]]
    indices = npz["indices"]
    return {
        "present": True,
        "path": str(fusion_path),
        "shape": list(indices.shape),
        "sensors": sensors,
    }


def build_report(trace_dir: Path) -> dict:
    lidar_json = _read_json(trace_dir / "lidar" / "lidar.json")
    intrinsics = lidar_json.get("beam_intrinsics", {})
    altitude_angles = intrinsics.get("beam_altitude_angles", [])
    azimuth_angles = intrinsics.get("beam_azimuth_angles", [])

    channels = _load_channels(trace_dir)
    fusion = _load_fusion(trace_dir)

    recommended = {
        "range_only": {
            "train_cfg": "grt/lidar_range_only",
            "pipeline": ["Destagger", "Map3D", "Reshape", "FloatChannels(1)"],
        },
        "bev_multichannel": {
            "train_cfg": "grt/lidar_bev_multichannel",
            "pipeline": ["Destagger", "BEVMultiChannel(count,z_min,z_max)"],
        },
        "range_image_multichannel": {
            "train_cfg": "grt/lidar_range_image_multichannel",
            "pipeline": ["Destagger", "Depth", "RangeImageMultiChannel"],
        },
    }

    return {
        "trace_dir": str(trace_dir),
        "lidar_channels": channels,
        "fusion_alignment": fusion,
        "lidar_intrinsics": {
            "n_altitude_beams": len(altitude_angles),
            "n_azimuth_offsets": len(azimuth_angles),
        },
        "recommended_lidar_variants": recommended,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("trace_dir", help="Path to one trace directory.")
    p.add_argument(
        "-o",
        "--out",
        default=None,
        help="Optional output JSON path. Defaults to <trace>/lidar_audit_report.json.",
    )
    args = p.parse_args()

    trace_dir = Path(args.trace_dir).resolve()
    report = build_report(trace_dir)
    out_path = Path(args.out).resolve() if args.out else trace_dir / "lidar_audit_report.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(out_path)


if __name__ == "__main__":
    main()
