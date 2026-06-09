#!/usr/bin/env python3
"""Check Phase F1 gate: R_GRT and R_CFAR_PC vs F0 calibration."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _load(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--f0", required=True, help="F0 calibration JSON.")
    p.add_argument("--f1", required=True, help="F1 results JSON.")
    p.add_argument("--out", required=True, help="Gate report JSON path.")
    args = p.parse_args()

    f0 = _load(Path(args.f0))
    f1 = _load(Path(args.f1))
    ref_miou = float(f0["pooled"]["miou"])
    ref_minus = ref_miou - 0.05
    hard_min_r_grt = 0.58
    hard_min_r_cfar = 0.45
    max_r_cfar_loss = 2.0

    r_grt = f1["R_GRT"]
    r_cfar = f1["R_CFAR_PC"]
    failures: list[str] = []
    notes: list[str] = []

    if r_grt["miou"] < ref_minus:
        failures.append(
            f"R_GRT miou={r_grt['miou']:.4f} < REF-0.05={ref_minus:.4f}")
    if r_grt["miou"] < hard_min_r_grt:
        failures.append(
            f"R_GRT miou={r_grt['miou']:.4f} < hard_min={hard_min_r_grt:.4f}")
    if r_grt["loss"] > 1.0:
        failures.append(f"R_GRT loss={r_grt['loss']:.4f} > 1.0")

    if r_cfar["miou"] < hard_min_r_cfar:
        failures.append(
            f"R_CFAR_PC miou={r_cfar['miou']:.4f} < hard_min={hard_min_r_cfar:.4f}")
    if r_cfar["loss"] >= max_r_cfar_loss:
        failures.append(
            f"R_CFAR_PC loss={r_cfar['loss']:.4f} >= {max_r_cfar_loss}")
    if r_cfar["miou"] > r_grt["miou"] + 0.02:
        notes.append(
            f"unexpected_cfar_win: R_CFAR_PC {r_cfar['miou']:.4f} > "
            f"R_GRT {r_grt['miou']:.4f} + 0.02")

    passed = len(failures) == 0
    report = {
        "protocol": "paper_p90_finetune",
        "gate": "F1_radar",
        "passed": passed,
        "ref_miou": ref_miou,
        "thresholds": {
            "R_GRT_miou_min": max(ref_minus, hard_min_r_grt),
            "R_GRT_loss_max": 1.0,
            "R_CFAR_PC_miou_min": hard_min_r_cfar,
            "R_CFAR_PC_loss_max": max_r_cfar_loss,
            "R_CFAR_PC_vs_R_GRT_max_delta": 0.02,
        },
        "R_GRT": r_grt,
        "R_CFAR_PC": r_cfar,
        "delta_R_CFAR_PC_minus_R_GRT_miou": r_cfar["miou"] - r_grt["miou"],
        "failures": failures,
        "notes": notes,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
    print(json.dumps(report, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
