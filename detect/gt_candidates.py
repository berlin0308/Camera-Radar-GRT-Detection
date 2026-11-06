"""det-v1 GT candidates (docs/designs/detection-protocol.md §3.1, §2.3, §5.1; constants in configs/det_protocol.yaml). CPU only.

Per development test trace, on the det-v1 label rows (the Protocol v3.1 test logit rows, every 4th GT row):
  - OpenBox teacher boxes (detect.head_v3.teacher's class filter), in the region;
  - VoxelNeXt-only candidates: VoxelNeXt boxes (groups vru = pedestrian + bicycle, vehicle = car + truck) mapped to a row only
    within 1 ms, class-blind NMS per group at the group radius, kept if no OpenBox box of the group matches under §4.1;
  - for every box the visible extent e from the clean above-ground LiDAR points inside its footprint (+ pad), the same rule for
    both sources, and for OpenBox VRU boxes whether the centre lies in an OpenBox vehicle footprint.
Writes data_s4/labels/det_gt/work/candidates__<trace>.json (one record per box). Final-fold traces are refused.

  IQ1M_DATA=.../data_s4 python detect/gt_candidates.py --jobs 4
"""
import argparse
import json
import math
import os
import sys
from multiprocessing import Pool
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402

from eval import det_score as S  # noqa: E402
from iq1m_paths import DATA  # noqa: E402

CFG = S.CFG
TRACES = {"outdoor/fifth": "fifth", "outdoor/shadyside.central": "central", "bike/ptbreeze.back": "ptbreeze", "bike/ptbreeze.out": "ptbreeze"}
OPENBOX = {"outdoor/fifth": "openbox_fifth", "outdoor/shadyside.central": "openbox_central", "bike/ptbreeze.back": "openbox_ptbreeze_back",
           "bike/ptbreeze.out": "openbox_ptbreeze_out"}
VXN = {"outdoor/fifth": "voxelnext_nusc_full"}           # every LiDAR frame, clean (checked 11/06); others: voxelnext_detv1 (A1)
STAGE = DATA / "cache/det3d/openbox_pilot_in"
WORK = DATA / "labels/det_gt/work"
MAX_TWIN_SHARE = 0.02                                     # a VoxelNeXt cache with more same-class twins < 0.3 m failed its NMS


def guard(trace: str) -> str:
    from fusion.dev_split import refuse_final
    return refuse_final([trace])[0]


def label_rows(trace: str) -> np.ndarray:
    """§5.1: the rows of the v3.1 clean test logit shard of the trace's fold."""
    f = DATA / "scoreboard_v31/logits/test" / TRACES[trace] / "s0/raa_rc_CR/r-clean__c-tc_clean" / trace.replace("/", "_") / "rows.npy"
    return np.load(f)


def label_rows_with_teacher(trace: str) -> tuple:
    """§5.1: the v3.1 label rows that also have an OpenBox teacher frame within 1 ms (a row without one has no GT) -> (rows, dropped).
    Asserts the v3.1 rows are the 4-row grid."""
    rows = label_rows(trace)
    stride = CFG["candidates"]["label_row_stride"]
    assert (rows % stride == 0).all() and (np.diff(rows) == stride).all(), f"{trace}: v3.1 rows are not every {stride}th row"
    td = np.load(DATA / "cache/det" / OPENBOX[trace] / trace / "det.npz")
    tr = rows_of_frames(td["frame_ts"], np.load(DATA / "cache/lidar_bev/clean" / trace / "lidar_ts.npy"), CFG["candidates"]["frame_tolerance_s"])
    have = set(int(r) for r in tr if r >= 0)
    keep = np.array([r for r in rows if int(r) in have])
    return keep, int(len(rows) - len(keep))


def val_label_rows(trace: str) -> tuple:
    """Decision (a), 11/06: the v3.1 validation shard rows of this trace (every fold that validates on it) that have an OpenBox frame,
    minus the rows already in the test label set -> (rows, dropped for no teacher frame)."""
    d = DATA / "scoreboard_v31/logits/val_clean"
    want = set()
    for fold_dir in sorted(d.iterdir()):
        f = fold_dir / "s0/raa_rc_CR/clean" / trace.replace("/", "_") / "rows.npy"
        if f.exists():
            want |= set(int(r) for r in np.load(f))
    td = np.load(DATA / "cache/det" / OPENBOX[trace] / trace / "det.npz")
    tr = rows_of_frames(td["frame_ts"], np.load(DATA / "cache/lidar_bev/clean" / trace / "lidar_ts.npy"), CFG["candidates"]["frame_tolerance_s"])
    have = set(int(r) for r in tr if r >= 0)
    test = set(int(r) for r in label_rows(trace))
    keep = sorted(r for r in want if r in have and r not in test)
    return np.array(keep, int), len([r for r in want if r not in have])


def rows_of_frames(frame_ts: np.ndarray, lts: np.ndarray, tol: float) -> np.ndarray:
    """Detector frame -> GT row, -1 unless within tol seconds (§3.1)."""
    i = np.searchsorted(lts, frame_ts).clip(1, len(lts) - 1)
    i = np.where(np.abs(lts[i] - frame_ts) < np.abs(lts[i - 1] - frame_ts), i, i - 1)
    return np.where(np.abs(lts[i] - frame_ts) < tol, i, -1)


def openbox(trace: str, rows: set) -> dict:
    import detect.head_v3 as HV
    from detect.run_lidar_detector import CLASSES
    th = np.array([HV.CFG["classes"].get(c, {}).get("thresh", np.inf) for c in CLASSES])
    group = {c: g for g, cs in HV.CFG["groups"].items() for c in cs}
    d = dict(np.load(HV.teacher_path(trace)))                # an NpzFile re-reads an array on every access
    lts = np.load(DATA / "cache/lidar_bev/clean" / trace / "lidar_ts.npy")
    frow = dict(zip(d["frames"].tolist(), rows_of_frames(d["frame_ts"], lts, CFG["candidates"]["frame_tolerance_s"]).tolist()))
    out = {r: [] for r in rows}
    cls = np.array(CLASSES)[d["labels"] - 1]
    for k in range(len(d["scores"])):
        r = frow.get(int(d["frame"][k]), -1)
        if r not in out or cls[k] not in group or d["scores"][k] < th[d["labels"][k] - 1]:
            continue
        b = d["boxes"][k]
        if not S.in_region(float(b[0]), float(b[1])):
            continue
        out[r].append({"source": "openbox", "src_idx": int(k), "group": group[cls[k]], "src_cls": str(cls[k]), "score": float(d["scores"][k]),
                       "x": float(b[0]), "y": float(b[1]), "z": float(b[2]), "l": float(b[3]), "w": float(b[4]), "h": float(b[5]), "yaw": float(b[6]),
                       "planar": float(d["planar"][k]) if "planar" in d else None})
    return out


def vxn_path(trace: str, rowset: str = "test") -> Path:
    name = VXN.get(trace) or ("voxelnext_detv1_val" if rowset == "val" else "voxelnext_detv1")
    return DATA / "cache/det" / name / trace / "det.npz"


def voxelnext(trace: str, rows: set, rowset: str = "test") -> dict:
    from detect.run_lidar_detector import CLASSES
    c = CFG["candidates"]
    group = {k: g for g, ks in c["vxn_groups"].items() for k in ks}
    p = vxn_path(trace, rowset)
    if not p.exists():
        return None                                       # no VoxelNeXt run on these rows yet
    d = dict(np.load(p))
    lts = np.load(DATA / "cache/lidar_bev/clean" / trace / "lidar_ts.npy")
    frow = dict(zip(d["frames"].tolist(), rows_of_frames(d["frame_ts"], lts, c["frame_tolerance_s"]).tolist()))
    cls = np.array(CLASSES)[d["labels"] - 1]
    out = {r: [] for r in rows}
    for k in range(len(d["scores"])):
        r = frow.get(int(d["frame"][k]), -1)
        if r not in out or cls[k] not in group or d["scores"][k] < c["vxn_thresh"][cls[k]]:
            continue
        b = d["boxes"][k]
        if not S.in_region(float(b[0]), float(b[1])):
            continue
        out[r].append({"source": "voxelnext", "src_idx": int(k), "group": group[cls[k]], "src_cls": str(cls[k]), "score": float(d["scores"][k]),
                       "x": float(b[0]), "y": float(b[1]), "z": float(b[2]), "l": float(b[3]), "w": float(b[4]), "h": float(b[5]), "yaw": float(b[6]), "planar": None})
    return out


def twin_share(per_row: dict) -> float:
    """Share of boxes with a same-class twin < 0.3 m in the same row: about 0 after a working NMS, about 0.5 when it failed."""
    n = t = 0
    for bs in per_row.values():
        for i, b in enumerate(bs):
            n += 1
            t += any(j != i and q["src_cls"] == b["src_cls"] and math.hypot(q["x"] - b["x"], q["y"] - b["y"]) < 0.3 for j, q in enumerate(bs))
    return t / max(n, 1)


def group_nms(bs: list) -> list:
    """Class-blind NMS per group at the group radius (centre distance), higher score first."""
    rad = S.radii()
    out = []
    for g in S.GROUPS:
        kept = []
        for b in sorted((b for b in bs if b["group"] == g), key=lambda b: -b["score"]):
            if all(math.hypot(b["x"] - q["x"], b["y"] - q["y"]) >= rad[g] for q in kept):
                kept.append(b)
        out += kept
    return out


def truth_of(b: dict) -> S.Truth:
    return S.Truth(b["group"], b["x"], b["y"], b["l"], b["w"], b["yaw"])


def matches_openbox(v: dict, obs: list) -> bool:
    """§3.1: a VoxelNeXt box is not a candidate if an OpenBox box of its group matches it under §4.1, or (vehicles) an OpenBox centre lies
    inside its footprint."""
    rad = S.radii()[v["group"]]
    for o in obs:
        if o["group"] != v["group"]:
            continue
        if S.distance(v["group"], v["x"], v["y"], truth_of(o)) < rad:
            return True
        if v["group"] == "vehicle" and S.footprint_dist(o["x"], o["y"], v["x"], v["y"], v["l"], v["w"], v["yaw"]) == 0.0:
            return True
    return False


def extent(pts: np.ndarray, b: dict, lidar_h: float) -> tuple:
    """(e, n points), §2.3. OpenBox: its own h (z range of the instance's mask points, 0.2 m floor). VoxelNeXt candidates (no mask):
    the 5th-95th percentile z range of the above-ground points inside the unpadded footprint and at most max_height_m above the ground,
    floored. A padded footprint with the full z range was tried first and picked up walls and trees (11/06, before any label)."""
    e = CFG["extent"]
    if b["source"] == "openbox":
        return float(b["h"]), -1
    if not len(pts):
        return e["floor_m"], 0
    c, s = math.cos(b["yaw"]), math.sin(b["yaw"])
    dx, dy = pts[:, 0] - b["x"], pts[:, 1] - b["y"]
    u, v = dx * c + dy * s, -dx * s + dy * c
    m = (np.abs(u) <= b["l"] / 2) & (np.abs(v) <= b["w"] / 2) & (pts[:, 2] <= -lidar_h + e["max_height_m"])
    if m.sum() < 2:
        return e["floor_m"], int(m.sum())
    lo, hi = np.percentile(pts[m, 2], [5, 95])
    return float(max(hi - lo, e["floor_m"])), int(m.sum())


def run_trace(trace: str, rowset: str = "test") -> dict:
    os.nice(10)
    trace = guard(trace)
    rows, dropped = label_rows_with_teacher(trace) if rowset == "test" else val_label_rows(trace)
    lidar_h = json.load(open(DATA / "cache/det" / OPENBOX[trace] / trace / "meta.json"))["lidar_height_m"]
    rs = set(int(r) for r in rows)
    ob, vx = openbox(trace, rs), voxelnext(trace, rs, rowset)
    vxn_ran = vx is not None
    if not vxn_ran:
        vx = {r: [] for r in rs}
    ts = twin_share(vx)
    assert ts <= MAX_TWIN_SHARE, f"{trace}: VoxelNeXt same-class twin share {ts:.3f} > {MAX_TWIN_SHARE}: its NMS failed (see run_det_v1_vxn.sh)"
    recs, counts = [], {"rowset": rowset, "rows": len(rows), "vxn_ran": vxn_ran, "vxn_twin_share": ts, "openbox": 0, "voxelnext_raw": 0, "voxelnext_candidates": 0}
    for r in sorted(rs):
        f = STAGE / trace / f"{r:05d}.npz"
        pts = np.load(f)["pts"] if f.exists() else np.zeros((0, 3), np.float32)
        obs = ob.get(r, [])
        veh = [o for o in obs if o["group"] == "vehicle"]
        for o in obs:
            o["in_vehicle"] = o["group"] == "vru" and any(S.footprint_dist(o["x"], o["y"], v["x"], v["y"], v["l"], v["w"], v["yaw"]) == 0.0 for v in veh)
        vk = group_nms(vx.get(r, []))
        counts["voxelnext_raw"] += len(vx.get(r, []))
        cands = [v for v in vk if not matches_openbox(v, obs)]
        for v in cands:
            v["in_vehicle"] = False                       # the geometric rule applies to teacher VRU boxes only (§2.3)
        for b in obs + cands:
            b["e"], b["n_pts"] = extent(pts, b, lidar_h)
            b.update(trace=trace, row=int(r), range=math.hypot(b["x"], b["y"]), az=S.az_deg(b["x"], b["y"]), staged=f.exists(), rowset=rowset)
            recs.append(b)
        counts["openbox"] += len(obs)
        counts["voxelnext_candidates"] += len(cands)
    counts["label_rows_without_teacher_frame"] = dropped
    counts["staged_missing"] = int(sum(not b["staged"] for b in recs))
    WORK.mkdir(parents=True, exist_ok=True)
    name = f"candidates__{trace.replace('/', '_')}.json" if rowset == "test" else f"candidates_val__{trace.replace('/', '_')}.json"
    json.dump({"trace": trace, "counts": counts, "boxes": recs}, open(WORK / name, "w"))
    return {"trace": trace, **counts}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--traces", nargs="*", default=list(TRACES))
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--rowset", choices=["test", "val"], default="test")
    ap.add_argument("--rows-out", default=None, help="write the row set per trace as JSON (for run_lidar_detector --rows-file) and exit")
    a = ap.parse_args()
    if a.rows_out:
        out = {t: [int(r) for r in (label_rows_with_teacher(t) if a.rowset == "test" else val_label_rows(t))[0]] for t in a.traces}
        json.dump(out, open(a.rows_out, "w"))
        print({t: len(v) for t, v in out.items()})
        return
    from functools import partial
    with Pool(min(a.jobs, len(a.traces))) as p:
        for r in p.imap_unordered(partial(run_trace, rowset=a.rowset), a.traces):
            print(json.dumps(r), flush=True)


if __name__ == "__main__":
    main()
