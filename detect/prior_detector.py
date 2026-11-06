"""det-v1 no-sensor prior detector (docs/designs/detection-protocol.md §4.6): the same detections on every frame, from where the
training target put box centres. CPU only.

Per class, VoxelNeXt box centres (the heads' training target, never OpenBox or Claude) are counted per cell of the head's 256 x 256
polar grid (detect.bev_box_head.cell_xy) over the counting rows; a frame's detections are the top K cells after NMS at the class
radius, scored by the count. K is chosen per class by [0, 10) m AP on the fold's validation rows.
Counting rows: Phase A uses the other development locations' label rows outside the fold's validation rows (VoxelNeXt runs there);
Phase B replaces them with GRT's 35 training traces (step B1).
"""
import json
import math
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402

from eval import det_score as S  # noqa: E402
from iq1m_paths import DATA  # noqa: E402

FOLD_TRACES = {"fifth": ["outdoor/fifth"], "central": ["outdoor/shadyside.central"], "ptbreeze": ["bike/ptbreeze.back", "bike/ptbreeze.out"]}


def val_shard_rows(fold: str) -> dict:
    """trace -> the fold's validation rows as v3.1 stored them (val_clean shards; other locations' last 15 %). Only ptbreeze.out's
    fall on the det-v1 label-row grid (11/06), so these rows are mostly unlabelled."""
    d = DATA / "scoreboard_v31/logits/val_clean" / fold / "s0/raa_rc_CR/clean"
    return {p.name.replace("_", "/", 1): set(np.load(p / "rows.npy").tolist()) for p in sorted(d.iterdir())}


def val_rows(fold: str) -> dict:
    """trace -> the label rows inside the fold's validation window (first to last v3.1 validation row of that trace): the same
    15 % of each trace, on the label-row grid, so every one of them has labels."""
    from detect.gt_candidates import label_rows_with_teacher
    out = {}
    for t, rs in val_shard_rows(fold).items():
        lo, hi = min(rs), max(rs)
        out[t] = {int(r) for r in label_rows_with_teacher(t)[0] if lo <= r <= hi}
    return out


def counts(fold: str) -> np.ndarray:
    """[2 groups, NA, NR] VoxelNeXt centre counts over the Phase A counting rows of a fold."""
    from detect.bev_box_head import NA, NR, POOL
    from detect.gt_candidates import label_rows_with_teacher, voxelnext
    from eval.figures import RES
    val = val_rows(fold)
    c = np.zeros((2, NA, NR))
    for t in sorted({t for f, ts in FOLD_TRACES.items() if f != fold for t in ts}):
        rows = [int(r) for r in label_rows_with_teacher(t)[0] if int(r) not in val.get(t, set())]
        for bs in voxelnext(t, set(rows)).values():
            for b in bs:
                az = S.az_deg(b["x"], b["y"])
                ia = int(np.clip((az + 90) / 180 * NA * POOL, 0, NA * POOL - 1)) // POOL
                ir = int(np.clip(math.hypot(b["x"], b["y"]) / RES, 0, NR - 1))
                c[S.GROUPS.index(b["group"]), ia, ir] += 1
    return c


def detections(c: np.ndarray, k: dict) -> list:
    """The prior's detections for one frame: per class the top k cells, NMS at the class radius, score = count."""
    from detect.bev_box_head import cell_xy
    xy = cell_xy()
    rad = S.radii()
    out = []
    flat_xy = xy.reshape(-1, 2)
    for gi, g in enumerate(S.GROUPS):
        cg = c[gi].ravel()
        kept = []
        for j in np.argsort(-cg, kind="stable"):
            if cg[j] <= 0 or len(kept) >= k[g]:
                break
            x, y = flat_xy[j]
            if all(math.hypot(x - q[2], y - q[3]) >= rad[g] for q in kept):
                kept.append((g, float(cg[j]), float(x), float(y), 0.5, 0.5, 0.0))
        out += kept
    return out


def select_k(c: np.ndarray, val_frames: list, truth: dict, blocks: dict, nb: int) -> dict:
    """Per class, K in the k grid with the highest [0, 10) m AP on the validation frames."""
    best = {}
    for g in S.GROUPS:
        scores = []
        for k in S.CFG["prior"]["k_grid"]:
            d = detections(c, {h: k for h in S.GROUPS})
            ser = S.Series(nb)
            for t, r in val_frames:
                m = S.match_frame(d, truth[(t, r)], "near")
                ser.add(m[g], m["n"][g], blocks[(t, r)], (t, r))
            scores.append((ser.freeze().value(), -k, k))
        best[g] = max(scores)[2]
    return best


def save(fold: str, c: np.ndarray, k: dict) -> Path:
    out = DATA / "results/det_v1/prior"
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / f"counts_{fold}.npy", c)
    json.dump({"fold": fold, "k": k, "counting_rows": "phase A: other development locations' label rows outside the fold's validation rows"},
              open(out / f"k_{fold}.json", "w"))
    return out
