#!/usr/bin/env python3
"""Smoke test: repr/cfar input is sparse, not dense amplitude-only."""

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

from deepradar.transforms.radar import ComplexAmplitude  # noqa: E402
from deepradar.transforms.fft import AssertTx2, FFTArray, IIQQtoIQ  # noqa: E402
from roverd import Dataset  # noqa: E402


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root",
        default=str(REPO_ROOT / "data" / "iq1m"),
    )
    parser.add_argument("--trace", default="bike/edgewood.back")
    parser.add_argument("--frames", type=int, default=5)
    return parser.parse_args()


def _pipeline(iiqq: np.ndarray, trace_dir: str, idx: int, cfar: bool) -> np.ndarray:
    x = iiqq[np.newaxis]
    for tf in (
        AssertTx2(trace_dir),
        IIQQtoIQ(trace_dir, scale=1e-3),
        FFTArray(trace_dir, pad=0, axes=[0, 1, 2, 3]),
        ComplexAmplitude(trace_dir, cfar=cfar, keepdim=False),
    ):
        x = tf(x, idx=idx)
    return x[0]


def main() -> None:
    args = _parse_args()
    trace_dir = str(Path(args.data_root) / args.trace)
    ds = Dataset(trace_dir)
    iq_ch = ds["radar"]["iq"]
    n = min(args.frames, iq_ch.filesize // iq_ch.size)

    amp_only = ComplexAmplitude(trace_dir, cfar=False, keepdim=False)
    amp_cfar = ComplexAmplitude(trace_dir, cfar=True, keepdim=False)

    rows = []
    for idx in range(n):
        iiqq = iq_ch.read(idx, samples=1)
        ffted = FFTArray(trace_dir, pad=0, axes=[0, 1, 2, 3])(
            IIQQtoIQ(trace_dir, scale=1e-3)(
                AssertTx2(trace_dir)(iiqq, idx=idx), idx=idx
            ),
            idx=idx,
        )
        dense = amp_only(ffted, idx=idx)
        masked = amp_cfar(ffted, idx=idx)

        dense_nz = float(np.count_nonzero(dense) / dense.size)
        masked_nz = float(np.count_nonzero(masked) / masked.size)
        rows.append({
            "frame": idx,
            "dense_nonzero_fraction": dense_nz,
            "cfar_nonzero_fraction": masked_nz,
            "cfar_loaded": amp_cfar.cfar is not None,
            "reduction_ratio": masked_nz / max(dense_nz, 1e-12),
        })

    report = {
        "trace": args.trace,
        "frames_checked": n,
        "cfar_channel_present": rows[0]["cfar_loaded"] if rows else False,
        "per_frame": rows,
        "pass": (
            rows
            and rows[0]["cfar_loaded"]
            and all(r["cfar_nonzero_fraction"] < r["dense_nonzero_fraction"] for r in rows)
            and all(0 < r["cfar_nonzero_fraction"] < 1.0 for r in rows)
        ),
    }

    out = REPO_ROOT / "experiments" / "cfar_verify_report.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
        f.write("\n")

    print(json.dumps(report, indent=2))
    if not report["pass"]:
        raise SystemExit("CFAR verify failed: input still trivial or mask missing.")
    print(f"PASS. Report: {out}")


if __name__ == "__main__":
    main()
