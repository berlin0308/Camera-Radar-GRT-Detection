"""T2 scale-up summary (10/15): adapter vs g1 vs radar vs camera on every fold, claim 1, the night bar, the GRT gap.

Reads results/chamfer/<name>_<row>_CR/<trace>/metrics.npz written by fusion/token_adapter_scale.py and the existing
per-frame metrics of the fold's g1 head, the radar at its validation threshold (R_t_*) and the trained camera (C_tc_*).
Means are frame means pooled over the fold's test traces. Writes results/sweep/t2_scale_summary.md.

  python scripts/t2_scale_summary.py
"""
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402

from iq1m_paths import DATA  # noqa: E402

FOLDS = {"fifth": ("t2s_fifth", "g1r_fifth_s0", ["outdoor/fifth"]),
         "ptbreeze": ("t2s_ptbreeze", "g1r_ptbreeze_s0", ["bike/ptbreeze.back", "bike/ptbreeze.out"]),
         "shadyside.central": ("t2s_central", "g1r_central_s0", ["outdoor/shadyside.central"]),
         "shadyside.central, R1 anchored threshold": ("t2s_central_r1", "g1r_central_s0", ["outdoor/shadyside.central"]),
         "fifth, seed 1 (R1)": ("t2s2_fifth", "g1r_fifth_s1", ["outdoor/fifth"]),
         "ptbreeze, seed 1 (R1)": ("t2s2_ptbreeze", "g1r_ptbreeze_s1", ["bike/ptbreeze.back", "bike/ptbreeze.out"]),
         "shadyside.central, seed 1 (R1)": ("t2s2_central", "g1r_central_s1", ["outdoor/shadyside.central"])}
ROWS16 = ["clean"] + [f"{c}_s{l}" for c in ("night", "rain", "snow", "smoke", "mud") for l in (1, 2, 3)]
ROWS21 = ["clean"] + [f"{c}_s{l}" for c in ("night", "rain", "snow", "smoke", "mud") for l in (1, 2, 3, 4)]
C = DATA / "results/chamfer"


def mean(name: str, traces: list[str]):
    v = [np.load(C / name / t / "metrics.npz")["chamfer_m"] for t in traces if (C / name / t / "metrics.npz").exists()]
    return float(np.concatenate(v).mean()) if len(v) == len(traces) else None


def main() -> None:
    out = ["# T2 scale-up: decoder-token adapter, ≈ 5× training data, three folds\n",
           "Mean Chamfer (m), frames pooled over each fold's test traces. **A** = adapter C+R, g1r = g1 under protocol v1 (same "
           "assigned frames, mixture and seed, R1 threshold; fusion/g1_protocol.py), R = radar at its validation threshold, C = trained camera. Claim 1 = A ≤ min(R, C).\n"]
    for fold, (name, g1, traces) in FOLDS.items():
        s = DATA / "results/fusion" / name / "test_summary.json"
        if not s.exists():
            out.append(f"## {fold}: not finished\n")
            continue
        out += [f"## {fold} (threshold {json.load(open(s))['threshold']}, train frames {json.load(open(s))['train_frames']})\n",
                "| row | A | g1r | R | C | A ≤ min(R, C) | A − g1r |", "|---|---|---|---|---|---|---|"]
        win, a16, g16 = 0, [], []
        for r in ROWS21:
            rv = "clean" if r == "clean" or r.startswith("night") else r
            a, g, rr, cc = mean(f"{name}_{r}_CR", traces), mean(f"fusion_{g1}_{r}_CR", traces), mean(f"R_t_{rv}_fov56", traces), mean(f"C_tc_{r}_fov56", traces)
            ok = a is not None and rr is not None and cc is not None and a <= min(rr, cc)
            if r in ROWS16:
                win += ok
                if a is not None and g is not None:
                    a16.append(a); g16.append(g)
            f = lambda x: "—" if x is None else f"{x:.3f}"
            out.append(f"| {r} | **{f(a)}** | {f(g)} | {f(rr)} | {f(cc)} | {'yes' if ok else '**no**'} | "
                       f"{'—' if a is None or g is None else f'{a - g:+.3f}'} |")
        ab = mean(f"{name}_cam_absent_CR", traces)
        out.append(f"\nClaim 1: **{win} / 16**; 16-row mean A {np.mean(a16) if a16 else float("nan"):.3f} vs g1r {np.mean(g16) if g16 else float("nan"):.3f}; camera absent {ab}\n")
    # GRT gap: in-sample (GRT training traces, clean tokens) vs held-out (R at logit 0)
    ins = []
    for d in (DATA / "cache/grt_tokens/occ2d_small/scale/clean").glob("*/*"):
        if (d / "chamfer0.npy").exists():
            ins.append(np.load(d / "chamfer0.npy"))
    held = [np.load(C / "R_clean_fov56" / t / "metrics.npz")["chamfer_m"] for t in
            ["outdoor/fifth", "outdoor/shadyside.central", "outdoor/shadyside.west", "bike/edgewood.back", "bike/edgewood.out",
             "bike/ptbreeze.back", "bike/ptbreeze.out"] if (C / "R_clean_fov56" / t / "metrics.npz").exists()]
    if ins and held:
        out.append(f"## GRT in-sample gap (logit 0, ±56°)\n\nGRT training traces (clean rows of the scale-up): "
                   f"{np.concatenate(ins).mean():.3f} m over {sum(len(x) for x in ins)} frames; held-out traces: "
                   f"{np.concatenate(held).mean():.3f} m over {sum(len(x) for x in held)} frames ({len(held)} traces).\n")
    p = DATA / "results/sweep/t2_scale_summary.md"
    p.write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
