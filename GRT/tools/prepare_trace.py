#!/usr/bin/env python3
"""Prepare a single IQ-1M trace for legacy GRT training (fusion + symlinks)."""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np


def _link_camera(trace_dir: str) -> None:
    cam = os.path.join(trace_dir, "camera")
    src = os.path.join(trace_dir, "_camera")
    if os.path.isdir(src) and not os.path.exists(cam):
        os.symlink("_camera", cam)


def _stub_imu(trace_dir: str) -> None:
    imu_dir = os.path.join(trace_dir, "imu")
    meta_path = os.path.join(imu_dir, "meta.json")
    if os.path.isfile(meta_path):
        with open(meta_path) as f:
            meta = json.load(f)
        if isinstance(meta.get("ts"), dict):
            return
    os.makedirs(imu_dir, exist_ok=True)
    meta = {
        "ts": {"format": "raw", "type": "f8", "shape": [], "description": "Timestamp."},
        "rot": {"format": "raw", "type": "f4", "shape": [4], "description": "Quaternion."},
        "acc": {"format": "raw", "type": "f4", "shape": [3], "description": "Acceleration."},
        "avel": {"format": "raw", "type": "f4", "shape": [3], "description": "Angular velocity."},
    }
    with open(meta_path, "w") as f:
        json.dump(meta, f)
    ts = np.array([0.0], dtype=np.float64)
    ts.tofile(os.path.join(imu_dir, "ts"))
    np.zeros(4, dtype=np.float32).tofile(os.path.join(imu_dir, "rot"))
    np.zeros(3, dtype=np.float32).tofile(os.path.join(imu_dir, "acc"))
    np.zeros(3, dtype=np.float32).tofile(os.path.join(imu_dir, "avel"))


def _write_fusion(trace_dir: str, n: int | None = None) -> None:
    radar_ts = os.path.join(trace_dir, "radar", "ts")
    if not os.path.isfile(radar_ts):
        raise FileNotFoundError(f"Missing {radar_ts}")
    radar_n = len(np.fromfile(radar_ts, dtype=np.float64))
    if n is None:
        n = radar_n

    lidar_ts_path = os.path.join(trace_dir, "lidar", "ts")
    if not os.path.isfile(lidar_ts_path):
        raise FileNotFoundError(f"Missing {lidar_ts_path}")
    lidar_n = len(np.fromfile(lidar_ts_path, dtype=np.float64))
    # Some lzmaf index files are missing the final sentinel offset, so keep one
    # frame margin to avoid out-of-range reads at sequence tail.
    lidar_idx = np.linspace(0, max(lidar_n - 2, 0), n, dtype=np.int64)

    cam_ts_path = os.path.join(trace_dir, "camera", "ts")
    if not os.path.isfile(cam_ts_path):
        cam_ts_path = os.path.join(trace_dir, "_camera", "ts")
    cam_n = len(np.fromfile(cam_ts_path, dtype=np.float64))
    cam_idx = np.linspace(0, max(cam_n - 2, 0), n, dtype=np.int64)

    indices = np.stack([
        np.arange(n, dtype=np.uint32),
        lidar_idx.astype(np.uint32),
        cam_idx.astype(np.uint32),
    ], axis=1)
    sensors = np.array(["radar", "lidar", "camera"], dtype="U16")

    fusion_dir = os.path.join(trace_dir, "_fusion")
    os.makedirs(fusion_dir, exist_ok=True)
    out = os.path.join(fusion_dir, "indices.npz")
    np.savez(out, indices=indices, sensors=sensors)
    print(f"Wrote {out} shape={indices.shape} (radar frames={radar_n})")


def _maybe_generate_cfar(trace_dir: str, cfar: bool, cfar_force: bool) -> None:
    if not cfar:
        return
    tools_dir = os.path.dirname(os.path.abspath(__file__))
    repo_root = os.path.dirname(tools_dir)
    script = os.path.join(tools_dir, "generate_cfar_masks.py")
    cmd = [sys.executable, script, os.path.abspath(trace_dir)]
    if cfar_force:
        cmd.append("--force")
    import subprocess

    subprocess.run(cmd, check=True, cwd=repo_root)


def prepare(
    trace_dir: str,
    n: int | None = None,
    *,
    cfar: bool = False,
    cfar_force: bool = False,
) -> None:
    _link_camera(trace_dir)
    _stub_imu(trace_dir)
    _write_fusion(trace_dir, n=n)
    _maybe_generate_cfar(trace_dir, cfar=cfar, cfar_force=cfar_force)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("trace_dir", help="Path to trace directory")
    p.add_argument("-n", type=int, default=None, help="Fusion length (default: radar frames)")
    p.add_argument(
        "--cfar",
        action="store_true",
        help="Generate _radar/cfar CA-CFAR masks for repr/cfar training.",
    )
    p.add_argument(
        "--cfar-force",
        action="store_true",
        help="Overwrite existing _radar/cfar channel.",
    )
    args = p.parse_args()
    prepare(
        os.path.abspath(args.trace_dir),
        n=args.n,
        cfar=args.cfar,
        cfar_force=args.cfar_force,
    )


if __name__ == "__main__":
    main()
