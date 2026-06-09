#!/usr/bin/env python3
"""Export lidar intermediate products as standalone PNG files."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont


REPO_ROOT = Path(__file__).resolve().parents[1]
MODELS_ROOT = REPO_ROOT / "models" / "grt"
FORMAT_SRC = MODELS_ROOT / "format" / "src"
if str(FORMAT_SRC) not in sys.path:
    sys.path.insert(0, str(FORMAT_SRC))
if str(MODELS_ROOT) not in sys.path:
    sys.path.insert(0, str(MODELS_ROOT))

from roverd import Dataset  # noqa: E402
from deepradar.transforms.lidar import Depth, Destagger, Map2D, Map3D  # noqa: E402


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        default=str(REPO_ROOT / "data" / "iq1m"),
        help="Dataset root (contains bike/, city/, etc).",
    )
    parser.add_argument("--trace", default="bike/edgewood.back")
    parser.add_argument("--frame", type=int, default=0)
    parser.add_argument("--out-dir", default=None)
    return parser.parse_args()


def _normalize(x: np.ndarray, pmin: float = 1.0, pmax: float = 99.0) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    lo = float(np.percentile(x, pmin))
    hi = float(np.percentile(x, pmax))
    if hi <= lo:
        return np.zeros_like(x, dtype=np.uint8)
    y = np.clip((x - lo) / (hi - lo), 0.0, 1.0)
    return (y * 255.0).astype(np.uint8)


def _to_rgb(gray: np.ndarray) -> np.ndarray:
    if gray.ndim != 2:
        raise ValueError(f"Expected 2D image, got {gray.shape}")
    return np.stack([gray, gray, gray], axis=-1)


def _caption(img: np.ndarray, text: str) -> np.ndarray:
    if img.ndim == 2:
        img = _to_rgb(img)
    base = Image.fromarray(img)
    title_h = 36
    canvas = Image.new("RGB", (base.width, base.height + title_h), (16, 16, 16))
    canvas.paste(base, (0, title_h))
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 16)
    except OSError:
        font = ImageFont.load_default()
    draw.text((10, 9), text, fill=(235, 235, 235), font=font)
    return np.asarray(canvas)


def _save(path: Path, img: np.ndarray, title: str) -> None:
    imageio.imwrite(path, _caption(img, title))


def _pointcloud_bev(destag_m: np.ndarray, lidar_json: Path, size: int = 640) -> np.ndarray:
    with open(lidar_json, "r", encoding="utf-8") as f:
        intr = json.load(f)["beam_intrinsics"]
    beam_alt = np.array(intr["beam_altitude_angles"], dtype=np.float32) / 180.0 * np.pi

    el, az = destag_m.shape
    az_ang = np.linspace(-np.pi, np.pi, az, endpoint=False, dtype=np.float32)
    el_ang = beam_alt.astype(np.float32)
    rr = destag_m

    # Spherical to Cartesian (x forward, y left, z up approximation).
    x = rr * np.cos(el_ang)[:, None] * np.cos(az_ang)[None, :]
    y = rr * np.cos(el_ang)[:, None] * np.sin(az_ang)[None, :]
    valid = (rr > 0.1) & np.isfinite(rr)
    x = x[valid]
    y = y[valid]

    bev = np.zeros((size, size, 3), dtype=np.uint8)
    if x.size == 0:
        return bev

    rmax = np.percentile(np.sqrt(x * x + y * y), 99.0)
    rmax = float(max(rmax, 1.0))
    u = np.clip((((x / rmax) + 1.0) * 0.5 * (size - 1)).astype(np.int32), 0, size - 1)
    v = np.clip((((1.0 - (y / rmax)) * 0.5) * (size - 1)).astype(np.int32), 0, size - 1)
    bev[v, u, 1] = 180
    bev[v, u, 2] = 255
    return bev


def _default_out_dir(args: argparse.Namespace) -> Path:
    trace_name = args.trace.replace("/", "__")
    return REPO_ROOT / "experiments" / "lidar_stages" / trace_name / f"frame_{args.frame:06d}"


def main() -> None:
    args = _parse_args()
    out_dir = Path(args.out_dir) if args.out_dir else _default_out_dir(args)
    out_dir.mkdir(parents=True, exist_ok=True)

    trace_dir = Path(args.data) / args.trace
    ds = Dataset(str(trace_dir))
    rng_mm = ds["lidar"]["rng"].read(args.frame, samples=1)[0]  # [El, Az], uint16

    destagger = Destagger(str(trace_dir))
    map2d = Map2D(str(trace_dir), z_min=-0.3, z_max=0.6, crop_el=0.4, crop_az=0.25)
    map3d = Map3D(str(trace_dir), decimate=(2, 8, 4), crop_az=0.25)
    depth = Depth(str(trace_dir), crop_el=0.0, crop_az=0.25)

    rng_batch = rng_mm[None, ...]
    destag = destagger(rng_batch)[0]
    bev2d = map2d(destag[None, ...])[0]  # [Az2, Nr]
    map3 = map3d(destag[None, ...])[0]  # [El2, Az2, Nr]
    depth_map = depth(destag[None, ...])[0]  # [El2, Az2]

    stage0 = _normalize(rng_mm.astype(np.float32), pmin=1.0, pmax=99.0)
    stage1 = _normalize(destag.astype(np.float32), pmin=1.0, pmax=99.0)
    stage2 = _normalize(bev2d.astype(np.float32), pmin=1.0, pmax=99.0)
    stage3 = _normalize(map3.mean(axis=0).astype(np.float32), pmin=1.0, pmax=99.0)
    stage4 = _normalize(depth_map.astype(np.float32), pmin=1.0, pmax=99.0)
    stage5 = _pointcloud_bev(destag.astype(np.float32) / 1000.0, trace_dir / "lidar" / "lidar.json")

    _save(
        out_dir / "00_range_image.png",
        stage0,
        f"00 raw range image | shape={tuple(rng_mm.shape)} (mm)",
    )
    _save(
        out_dir / "01_destaggered.png",
        stage1,
        f"01 destaggered range | shape={tuple(destag.shape)}",
    )
    _save(
        out_dir / "02_bev_map2d.png",
        stage2,
        f"02 Map2D BEV occupancy | shape={tuple(bev2d.shape)}",
    )
    _save(
        out_dir / "03_map3d.png",
        stage3,
        f"03 Map3D mean projection | shape={tuple(map3.shape)}",
    )
    _save(
        out_dir / "04_depth.png",
        stage4,
        f"04 normalized depth | shape={tuple(depth_map.shape)}",
    )
    _save(
        out_dir / "05_pointcloud_bev.png",
        stage5,
        "05 point cloud BEV projection",
    )

    meta = {
        "trace": args.trace,
        "frame": args.frame,
        "range_shape": list(rng_mm.shape),
        "destagger_shape": list(destag.shape),
        "map2d_shape": list(bev2d.shape),
        "map3d_shape": list(map3.shape),
        "depth_shape": list(depth_map.shape),
        "output_dir": str(out_dir),
    }
    with open(out_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(f"Saved lidar stage PNGs to: {out_dir}")


if __name__ == "__main__":
    main()
