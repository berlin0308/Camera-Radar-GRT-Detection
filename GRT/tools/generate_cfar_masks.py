#!/usr/bin/env python3
"""Offline CA-CFAR mask generation for GRT repr/cfar training."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
MODELS_ROOT = REPO_ROOT / "models" / "grt"
FORMAT_SRC = MODELS_ROOT / "format" / "src"
for p in (str(FORMAT_SRC), str(MODELS_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from cfar_mask import CFARConfig, doppler_range_cfar_mask, mask_stats  # noqa: E402
from roverd import Dataset  # noqa: E402
from roverd.channels import RawChannel  # noqa: E402


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "trace_dirs",
        nargs="*",
        help="Trace directories. If omitted, use --data-root + --traces.",
    )
    parser.add_argument(
        "--data-root",
        default=str(REPO_ROOT / "data" / "iq1m"),
        help="Dataset root containing bike/, city/, etc.",
    )
    parser.add_argument(
        "--traces",
        nargs="*",
        default=None,
        help="Trace paths relative to --data-root (e.g. bike/edgewood.back).",
    )
    parser.add_argument("--guard", type=int, default=2)
    parser.add_argument("--train", type=int, default=8)
    parser.add_argument("--threshold", type=float, default=0.001)
    parser.add_argument("--min-range", type=int, default=4)
    parser.add_argument("--iq-scale", type=float, default=1e-3)
    parser.add_argument("--peak-window", type=int, default=3)
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Process only the first N frames (debug).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite an existing _radar/cfar channel.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Compute stats only; do not write _radar/cfar.",
    )
    return parser.parse_args()


def _resolve_trace_dirs(args: argparse.Namespace) -> list[Path]:
    if args.trace_dirs:
        return [Path(p).resolve() for p in args.trace_dirs]
    traces = args.traces or ["bike/edgewood.back"]
    root = Path(args.data_root)
    return [(root / t).resolve() for t in traces]


def _ensure_cfar_meta(radar_dir: Path, shape: list[int]) -> None:
    meta_path = radar_dir / "meta.json"
    meta = {}
    if meta_path.is_file():
        with open(meta_path, encoding="utf-8") as f:
            meta = json.load(f)
    meta["cfar"] = {
        "format": "raw",
        "type": "u1",
        "shape": shape,
        "desc": "CA-CFAR doppler-range detection mask in FFT domain.",
    }
    radar_dir.mkdir(parents=True, exist_ok=True)
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=4)
        f.write("\n")


def _frame_count(iq_channel) -> int:
    return iq_channel.filesize // iq_channel.size


def generate_for_trace(trace_dir: Path, args: argparse.Namespace) -> dict:
    cfg = CFARConfig(
        guard=args.guard,
        train=args.train,
        threshold=args.threshold,
        min_range=args.min_range,
        iq_scale=args.iq_scale,
        peak_window=args.peak_window,
    )
    ds = Dataset(str(trace_dir))
    iq_ch = ds["radar"]["iq"]
    n_frames = _frame_count(iq_ch)
    if args.max_frames is not None:
        n_frames = min(n_frames, args.max_frames)

    radar_dir = trace_dir / "_radar"
    cfar_path = radar_dir / "cfar"
    if cfar_path.exists() and not args.force and not args.dry_run:
        print(f"Skip {trace_dir}: _radar/cfar exists (use --force to overwrite)")
        return {"trace": str(trace_dir), "status": "skipped"}

    per_frame_active: list[int] = []
    sample_mask = None
    mask_shape: list[int] | None = None

    for idx in range(n_frames):
        iiqq = iq_ch.read(idx, samples=1)[0]
        mask = doppler_range_cfar_mask(iiqq, cfg=cfg)
        stats = mask_stats(mask)
        per_frame_active.append(int(stats["active_cells"]))
        if sample_mask is None:
            sample_mask = mask
            mask_shape = list(mask.shape)

        if not args.dry_run:
            if idx == 0:
                _ensure_cfar_meta(radar_dir, mask_shape or list(mask.shape))
                cfar_ch = RawChannel(
                    str(cfar_path), dtype="u1", shape=tuple(mask_shape or mask.shape)
                )
                cfar_ch.write(mask[np.newaxis], mode="wb")
            else:
                cfar_ch.write(mask[np.newaxis], mode="ab")

    report = {
        "trace": str(trace_dir),
        "status": "dry_run" if args.dry_run else "written",
        "frames": n_frames,
        "mask_shape": mask_shape,
        "cfar_config": {
            "guard": cfg.guard,
            "train": cfg.train,
            "threshold": cfg.threshold,
            "min_range": cfg.min_range,
            "iq_scale": cfg.iq_scale,
            "peak_window": cfg.peak_window,
        },
        "detections_per_frame": {
            "min": int(min(per_frame_active)) if per_frame_active else 0,
            "max": int(max(per_frame_active)) if per_frame_active else 0,
            "mean": float(np.mean(per_frame_active)) if per_frame_active else 0.0,
            "median": float(np.median(per_frame_active)) if per_frame_active else 0.0,
        },
    }
    if sample_mask is not None:
        report["mask_sparsity"] = mask_stats(sample_mask)
    return report


def main() -> None:
    args = _parse_args()
    traces = _resolve_trace_dirs(args)
    reports = [generate_for_trace(t, args) for t in traces]

    out_path = REPO_ROOT / "experiments" / "cfar_mask_reports.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(reports, f, indent=2)
        f.write("\n")

    for rep in reports:
        det = rep.get("detections_per_frame", {})
        sp = rep.get("mask_sparsity", {})
        print(
            f"{rep['trace']}: status={rep['status']} frames={rep.get('frames', 0)} "
            f"det/frame mean={det.get('mean', 0):.1f} "
            f"sparsity={sp.get('sparsity', 0):.4f}"
        )
    print(f"Report: {out_path}")


if __name__ == "__main__":
    main()
