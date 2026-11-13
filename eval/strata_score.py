"""Protocol v4 Amendment A strata scorer (docs/designs/v4-amendment-strata.md sections 3-4; constants in configs/v4_strata.yaml).

CPU only, no model. It builds on eval/det_score.py (matcher, AP, paired block bootstrap) and detect/gt_build.py (truth from final label states) and
adds what the amendment needs: cells, the minimum-cell rule, the "good enough" outcome rule, and the condition mean over severities.

How a stratum is scored (IMPLEMENTATION CHOICE, the amendment is silent: recorded in the PR and in docs/experiments.md):
  * class and distance: the det-v1 bucket (det_score.match_frame), as Table 5 does;
  * motion: the boxes of the other motion labels are turned into ignore regions (gt_build.truth_from_records(demote=...)); a detection that matches one is
    neither right nor wrong, and every unmatched detection is a false positive in every motion cell (KITTI-style: the stratum is a recall slice at the
    system's whole-frame precision). The same rule for both sides of a pair, so the paired difference is fair;
  * condition: AP per severity row S1-S4, mean over the four; the paired difference is the mean over severities of the per-severity difference, per
    resample (same weights for all four), so the interval is that of the mean.

Outcome per cell (section 4): delta = AP(GRT) - AP(CFAR) with the paired CI; good_enough if CI upper < margin, grt_needed if CI lower >= margin, else
unresolved; a statement needs the same outcome under S0-S3; a statement across folds needs the same outcome on all three, else "fold-dependent".
A cell with fewer than `cell.min_boxes` counted boxes or `cell.min_blocks` distinct blocks reads "n too small" (no interval).
The scorer refuses to run when configs/v4_strata.yaml is not the registered one (section 8).
"""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402

from eval import det_score as S  # noqa: E402

MOTIONS = ("moving", "stopped", "unknown")


def strata():
    """(config, sha256); SystemExit when the file is not the registered one."""
    from detect.motion_labels import strata_config
    return strata_config()


def motion_of(labels: list) -> dict:
    """motion_labels/<fold>.json 'labels' -> {(trace, row, source, src_idx): motion}."""
    return {(r["trace"], r["row"], r["source"], r["src_idx"]): r["motion"] for r in labels}


def demote_other(motion: dict | None, keep: str | None):
    """demote(record) for gt_build.truth_from_records: keep only the boxes whose motion label is `keep` (None keeps all). A record without a label is unknown."""
    if keep is None:
        return None
    return lambda b: motion.get((b["trace"], b["row"], b["source"], b["src_idx"]), "unknown") != keep


def cell_support(truth: dict, blocks: dict, group: str, bucket: str, cfg: dict = S.CFG) -> tuple:
    """(counted boxes, distinct blocks) of the class in the bucket (centre inside the region), over the frames of `truth`. Pass the S0 truth of the cell's stratum
    (the minimum-cell rule is stated on the primary scoring); other scorings change the count."""
    lo, hi = S.bucket_of(cfg, bucket)
    n, bl = 0, set()
    for k, ts in truth.items():
        for t in ts:
            if t.group == group and t.kind == "counted" and lo <= np.hypot(t.x, t.y) < hi and S.in_region(t.x, t.y, cfg):
                n += 1
                bl.add(blocks[k])
    return n, len(bl)


def too_small(n: int, nblocks: int, cell: dict) -> bool:
    return n < cell["min_boxes"] or nblocks < cell["min_blocks"]


def outcome(lo: float, hi: float, margin: float) -> str:
    if hi < margin:
        return "good_enough"
    if lo >= margin:
        return "grt_needed"
    return "unresolved"


def stated(by_scoring: dict) -> str:
    """One outcome per scoring -> the cell's statement: the common outcome, or unresolved when the scorings differ."""
    vals = set(by_scoring.values())
    return vals.pop() if len(vals) == 1 else "unresolved"


def across_folds(by_fold: dict) -> str:
    vals = set(by_fold.values())
    return vals.pop() if len(vals) == 1 and len(by_fold) > 1 else "fold-dependent"


def series(frames: list, truth: dict, blocks: dict, nb: int, group: str, bucket: str) -> "S.Series":
    """Ranked entries of one class over `frames` [(trace, row, dets)] against `truth`, in the bucket."""
    ser = S.Series(nb)
    for t, r, d in frames:
        m = S.match_frame(d, truth[(t, r)], bucket)
        ser.add(m[group], m["n"][group], blocks[(t, r)], (t, r))
    return ser.freeze()


def paired_mean(pairs: list, W: np.ndarray, cfg: dict = S.CFG) -> dict:
    """pairs: [(grt Series, cfar Series)], one per severity (or a single pair) -> mean over the pairs of AP(grt) - AP(cfar), with the CI of the mean
    over the same resampling weights. {diff, ci, a, b} (a, b = the mean APs)."""
    d = np.array([[a.value(w) - b.value(w) for a, b in pairs] for w in W]).mean(axis=1)
    return {"diff": float(np.mean([a.value() - b.value() for a, b in pairs])), "ci": S.ci(d, cfg),
            "a": float(np.mean([a.value() for a, _ in pairs])), "b": float(np.mean([b.value() for _, b in pairs]))}


def cell_result(pairs_by_scoring: dict, support: tuple, W: np.ndarray, st: dict) -> dict:
    """pairs_by_scoring: {scoring: [(grt, cfar), ...]} -> the cell record: support, per-scoring delta and outcome at the margin and its sensitivities, the statement."""
    n, nb_ = support
    if too_small(n, nb_, st["cell"]):
        return {"n": n, "blocks": nb_, "status": "n too small"}
    g = st["good_enough"]
    per = {sc: paired_mean(p, W) for sc, p in pairs_by_scoring.items()}
    out = {"n": n, "blocks": nb_, "status": "scored", "scorings": per}
    for name, margin in (("primary", g["margin_ap"]), *((f"sens_{m}", m) for m in g["margin_ap_sensitivity"])):
        by = {sc: outcome(per[sc]["ci"][0], per[sc]["ci"][1], margin) for sc in per}
        out[name] = {"margin": margin, "by_scoring": by, "statement": stated(by)}
    return out


def counts(cells: list) -> dict:
    """Cells per statement (the multiplicity line of section 4); cells that are not scored are listed under their status."""
    out: dict = {}
    for c in cells:
        k = c["primary"]["statement"] if c["status"] == "scored" else c["status"]
        out[k] = out.get(k, 0) + 1
    return out


def unknown_share_gate(unknown: int, total: int, st: dict) -> bool:
    """True when the VRU-near unknown share is above the limit: Table B is descriptive on that fold (section 3)."""
    return total > 0 and unknown / total > st["motion"]["unknown_share_max_for_outcome"]
