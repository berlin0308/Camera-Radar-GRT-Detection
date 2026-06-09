#!/usr/bin/env python3
"""Export radar intermediate products as standalone PNG files."""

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
from video_compat import cfar_points  # noqa: E402


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        default=str(REPO_ROOT / "data" / "iq1m"),
        help="Dataset root (contains bike/, city/, etc).",
    )
    parser.add_argument(
        "--trace",
        default="bike/edgewood.back",
        help="Trace path relative to --data.",
    )
    parser.add_argument("--frame", type=int, default=0, help="Frame index.")
    parser.add_argument(
        "--out-dir",
        default=None,
        help="Output directory. Defaults to experiments/radar_stages/<trace>/frame_<idx>.",
    )
    parser.add_argument("--cfar-max-points", type=int, default=256)
    parser.add_argument("--cfar-threshold", type=float, default=0.001)
    return parser.parse_args()


def _iiqq_to_iq(iiqq: np.ndarray, scale: float) -> np.ndarray:
    iq = np.zeros((*iiqq.shape[:-1], iiqq.shape[-1] // 2), dtype=np.complex64)
    iq[..., 0::2] = 1j * iiqq[..., 0::4] + iiqq[..., 2::4]
    iq[..., 1::2] = 1j * iiqq[..., 1::4] + iiqq[..., 3::4]
    return iq * scale


def _virtual_aperture(iq: np.ndarray) -> np.ndarray:
    d, tx, rx, r = iq.shape
    assert tx == 3 and rx == 4, f"Expected 3x4 antennas, got {iq.shape}"
    out = np.zeros((d, 8, 2, r), dtype=np.complex64)
    out[:, 0:4, 0, :] = iq[:, 0, :, :]
    out[:, 4:8, 0, :] = iq[:, 2, :, :]
    out[:, 2:6, 1, :] = iq[:, 1, :, :]
    return out


def _fft4d_shift(daer: np.ndarray) -> np.ndarray:
    ffted = np.fft.fftn(daer, axes=(0, 1, 2, 3))
    return np.fft.fftshift(ffted, axes=(0, 1, 2))


def _complex_phase(fft_cube: np.ndarray) -> np.ndarray:
    mag = np.sqrt(np.abs(fft_cube))
    phase = np.angle(fft_cube)
    phase = (phase + np.pi) % (2 * np.pi) - np.pi
    return np.stack([mag, phase], axis=-1).astype(np.float32)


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


def _caption(rgb: np.ndarray, text: str) -> np.ndarray:
    base = Image.fromarray(rgb)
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


def _save_stage(path: Path, image: np.ndarray, caption: str) -> None:
    if image.ndim == 2:
        image = _to_rgb(image)
    imageio.imwrite(path, _caption(image, caption))


def _cfar_canvas(
    rng: np.ndarray,
    az: np.ndarray,
    el: np.ndarray,
    intensity: np.ndarray,
    size: int = 640,
) -> np.ndarray:
    left = np.zeros((size, size, 3), dtype=np.uint8)
    right = np.zeros((size, size, 3), dtype=np.uint8)
    if rng.size == 0:
        return np.concatenate([left, right], axis=1)

    # Left: BEV scatter from range + azimuth.
    r = rng / max(float(np.max(rng)), 1.0)
    x = r * np.cos(az)
    y = r * np.sin(az)
    u = np.clip(((x + 1.0) * 0.5 * (size - 1)).astype(np.int32), 0, size - 1)
    v = np.clip((((1.0 - y) * 0.5) * (size - 1)).astype(np.int32), 0, size - 1)
    c = _normalize(intensity.reshape(-1), pmin=5.0, pmax=99.0).astype(np.int32)
    left[v, u, 0] = np.maximum(left[v, u, 0], c)
    left[v, u, 1] = np.maximum(left[v, u, 1], c // 2)
    left[v, u, 2] = np.maximum(left[v, u, 2], 255 - c // 2)

    # Right: azimuth-elevation occupancy.
    az01 = np.clip(az / np.pi + 0.5, 0.0, 1.0)
    el01 = np.clip(el / (np.pi / 2) + 0.5, 0.0, 1.0)
    uu = np.clip((az01 * (size - 1)).astype(np.int32), 0, size - 1)
    vv = np.clip(((1.0 - el01) * (size - 1)).astype(np.int32), 0, size - 1)
    right[vv, uu, 0] = np.maximum(right[vv, uu, 0], c)
    right[vv, uu, 1] = np.maximum(right[vv, uu, 1], 255 - c // 2)
    right[vv, uu, 2] = np.maximum(right[vv, uu, 2], c // 2)
    return np.concatenate([left, right], axis=1)


def _default_out_dir(args: argparse.Namespace) -> Path:
    trace_name = args.trace.replace("/", "__")
    return REPO_ROOT / "experiments" / "radar_stages" / trace_name / f"frame_{args.frame:06d}"


def main() -> None:
    args = _parse_args()
    out_dir = Path(args.out_dir) if args.out_dir else _default_out_dir(args)
    out_dir.mkdir(parents=True, exist_ok=True)

    ds = Dataset(str(Path(args.data) / args.trace))
    iiqq = ds["radar"]["iq"].read(args.frame, samples=1)[0]

    iq_raw = _iiqq_to_iq(iiqq, scale=1.0)
    iq_scaled = _iiqq_to_iq(iiqq, scale=1e-3)
    va = _virtual_aperture(iq_scaled)
    fft_cube = _fft4d_shift(va)
    cp = _complex_phase(fft_cube)

    rng, az, el, intensity = cfar_points(
        iq_raw, max_points=args.cfar_max_points, threshold=args.cfar_threshold
    )
    rng = np.asarray(rng)
    az = np.asarray(az)
    el = np.asarray(el)
    intensity = np.asarray(intensity)

    stage0 = _normalize(iiqq[:, 0, 0, :], pmin=0.5, pmax=99.5)
    iq_amp = _normalize(np.abs(iq_scaled[:, 0, 0, :]), pmin=1.0, pmax=99.0)
    iq_phase = _normalize(np.angle(iq_scaled[:, 0, 0, :]), pmin=1.0, pmax=99.0)
    stage1 = np.concatenate([iq_amp, iq_phase], axis=1)

    va_map = _normalize(np.log10(np.abs(va).mean(axis=(0, 2)) + 1e-6), pmin=1.0, pmax=99.5)
    fft_map = _normalize(
        np.log10(np.abs(fft_cube).mean(axis=(0, 2)) + 1e-6), pmin=1.0, pmax=99.5
    )
    cp_amp = _normalize(cp[..., 0].mean(axis=(0, 2)), pmin=1.0, pmax=99.0)
    cp_phase = _normalize(cp[..., 1].mean(axis=(0, 2)), pmin=1.0, pmax=99.0)
    stage4 = np.concatenate([cp_amp, cp_phase], axis=1)

    _save_stage(
        out_dir / "00_raw_iiqq_int16.png",
        stage0,
        f"00 raw IIQQ int16 | shape={tuple(iiqq.shape)} | view=DxR2(tx0,rx0)",
    )
    _save_stage(
        out_dir / "01_iq_complex64.png",
        stage1,
        f"01 IQ complex64 | shape={tuple(iq_scaled.shape)} | left=amplitude right=phase",
    )
    _save_stage(
        out_dir / "02_virtual_aperture.png",
        va_map,
        f"02 virtual aperture | shape={tuple(va.shape)} | mean over doppler/elevation",
    )
    _save_stage(
        out_dir / "03_fft_cube.png",
        fft_map,
        f"03 4D FFT + fftshift | shape={tuple(fft_cube.shape)} | log-magnitude map",
    )
    _save_stage(
        out_dir / "04_complexphase.png",
        stage4,
        f"04 ComplexPhase | shape={tuple(cp.shape)} | left=amp right=phase",
    )
    _save_stage(
        out_dir / "05_cfar_detections.png",
        _cfar_canvas(rng, az, el, intensity),
        (
            "05 CFAR detections | left=BEV(x,y) right=Az-El | "
            f"points={int(np.count_nonzero(intensity))}"
        ),
    )

    meta = {
        "trace": args.trace,
        "frame": args.frame,
        "input_shape_iiqq": list(iiqq.shape),
        "iq_shape": list(iq_scaled.shape),
        "virtual_aperture_shape": list(va.shape),
        "fft_cube_shape": list(fft_cube.shape),
        "complexphase_shape": list(cp.shape),
        "cfar_points_nonzero": int(np.count_nonzero(intensity)),
        "output_dir": str(out_dir),
    }
    with open(out_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(f"Saved radar stage PNGs to: {out_dir}")


if __name__ == "__main__":
    main()
