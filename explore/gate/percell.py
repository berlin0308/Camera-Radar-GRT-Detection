"""Optional per-cell oracle (design 3.6): from the stored logits of C+R-GRT and C+R-CFAR, the map that is right wherever either column is right, scored with the
scoreboard's own frame record. Where both columns agree the composite takes their (shared) value; where they differ it takes the GT. This is an upper bound for any
per-cell gate between the two columns. CPU only; needs SCOREBOARD_PROFILE=v31 and SCOREBOARD_ROOT = the v4 store.

  python -m explore.gate.percell --rows clean night_s3 ... [--max-frames N]   # writes <OUT>/percell.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402

from explore.gate.paths import FOLD_TRACES, OUT  # noqa: E402
from scoreboard.defs import FOV_COLS, ROOT, gt_frame, threshold_level, to_full  # noqa: E402
from scoreboard.store import LogitReader  # noqa: E402
from scoreboard.metrics import COL, frame_record  # noqa: E402

A, B = "sbev_grt", "sbev_cfar"


def frames(col: str, fold: str, row: str, trace: str):
    """Yields (GT row, uint8 level map [638, 256]) of a column's stored logits for a v4 row (shard key as sbev.data.shard_key)."""
    from sbev.data import row_spec, shard_key
    d = ROOT / "logits/test" / fold / "s0" / f"{col}_CR" / shard_key(row_spec(row), "grt") / trace.replace("/", "_")
    r = LogitReader(d)
    try:
        for i, rw in enumerate(r.rows):
            yield int(rw), r.frame(i)
    finally:
        r.close()


def composite(la: np.ndarray, lb: np.ndarray, ta: int, tb: int, gt: np.ndarray) -> np.ndarray:
    """bool [638, 256] maps of the two columns (levels >= their thresholds) and the GT in the FOV -> the per-cell oracle map."""
    a, b = la >= ta, lb >= tb
    return np.where(a == b, a, gt)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--rows", nargs="+", required=True)
    p.add_argument("--every", type=int, default=1, help="use every k-th stored frame of a record")
    p.add_argument("--max-frames", type=int, default=0, help="per fold-row, 0 = all")
    a = p.parse_args()
    op = json.load(open(ROOT / "opoints.json"))
    out = {}
    t0 = time.perf_counter()
    for fold, traces in FOLD_TRACES.items():
        thr = {c: threshold_level(op[fold]["s0"][f"{c}_CR"]["cdmin"]) for c in (A, B)}
        for row in a.rows:
            cd = {"G": [], "C": [], "O": []}
            for t in traces:
                rows_ok = set(int(r) for r in np.load(ROOT / "cache/rows/test" / (t + ".npy")))
                ga = dict(frames(A, fold, row, t))
                n = 0
                for r, lb in frames(B, fold, row, t):
                    if r not in ga or r not in rows_ok or (r // 4) % a.every:
                        continue
                    gt = gt_frame(t, r)
                    gfov = gt[FOV_COLS]
                    la = ga[r]
                    comp = composite(la, lb, thr[A], thr[B], gfov)
                    cd["G"].append(frame_record(to_full(la >= thr[A]), gt)[COL["chamfer_m"]])
                    cd["C"].append(frame_record(to_full(lb >= thr[B]), gt)[COL["chamfer_m"]])
                    cd["O"].append(frame_record(to_full(comp), gt)[COL["chamfer_m"]])
                    n += 1
                    if a.max_frames and n >= a.max_frames:
                        break
            out[f"{fold}/{row}"] = {k: float(np.nanmean(v)) for k, v in cd.items()} | {"n": len(cd["G"])}
            print(fold, row, out[f"{fold}/{row}"], f"{time.perf_counter() - t0:.0f} s", flush=True)
    json.dump(out, open(OUT / "percell.json", "w"), indent=1)


if __name__ == "__main__":
    main()
