"""Census for the real-world detection label set (docs/designs/realworld-det-labels.md). CPU only, descriptive, no label or score.

Three counts, all from caches that already exist (no detector, model or API call):
  captures  per capture: windows, primary / outdoor windows (realworld/segments.py labels, frozen in docs/designs/v4-realworld.md §11),
            test rows (sbev.data.test_rows: every 4th GT row at IQ1M_STRIDE=4) inside primary windows, and the VoxelNeXt boxes of the
            det-qual cache (voxelnext_rw_detqual, every primary test row) after det-v1's candidate rule (configs/det_protocol.yaml:
            classes and thresholds, 1 ms frame tolerance, region, class-blind NMS per group), per range band and per primary window.
  keep      the same on the KEEP windows of realworld/curate.py (the label rows of the design).
  vxn_recall on the frozen det-gt-v1-dev labels (development folds only): of the OpenBox boxes whose final label is pedestrian
            (not in a vehicle, e >= 0.5 m) or vehicle, the share that a VoxelNeXt box of the same group matches under det-v1's
            matcher; and the det-v1 ratio of Claude items to VoxelNeXt boxes per group. Says how much a VoxelNeXt-only candidate
            set would miss on the captures, and how many items OpenBox would add.

  IQ1M_DATA=$CAPSTONE_ROOT/data_s4/realworld_v4 IQ1M_STRIDE=4 python realworld/det_labels_census.py captures --out <json>
  IQ1M_DATA=$CAPSTONE_ROOT/data_s4/realworld_v4 IQ1M_STRIDE=4 python realworld/det_labels_census.py keep --out <json>   (after realworld/curate.py)
  IQ1M_DATA=$CAPSTONE_ROOT/data_s4 IQ1M_STRIDE=4 python realworld/det_labels_census.py vxn_recall --out <json>
"""
import argparse
import json
import math
import os
import sys
from collections import Counter
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import yaml  # noqa: E402

from iq1m_paths import DATA, FULL_DATA  # noqa: E402

SEGMENTS = FULL_DATA / "results/realworld_v4/segments/captures"
TEACHER = "voxelnext_rw_detqual"
NEAR_M = 10.0


def band(x: float, y: float) -> str:
    return "near" if math.hypot(x, y) < NEAR_M else "far"


def vxn_rows(trace: str, det_path: Path) -> dict:
    """GT row -> det-v1 VoxelNeXt boxes of that row (thresholds, groups, region, 1 ms rule), before NMS."""
    from detect.gt_candidates import rows_of_frames
    from detect.run_lidar_detector import CLASSES
    from eval import det_score as S
    c = S.CFG["candidates"]
    group = {k: g for g, ks in c["vxn_groups"].items() for k in ks}
    d = dict(np.load(det_path))
    lts = np.load(DATA / "cache/lidar_bev/clean" / trace / "lidar_ts.npy")
    frow = dict(zip(d["frames"].tolist(), rows_of_frames(d["frame_ts"], lts, c["frame_tolerance_s"]).tolist()))
    cls = np.array(CLASSES)[d["labels"] - 1]
    out = {}
    for k in range(len(d["scores"])):
        r = frow.get(int(d["frame"][k]), -1)
        if r < 0 or cls[k] not in group or d["scores"][k] < c["vxn_thresh"][cls[k]]:
            continue
        b = d["boxes"][k]
        if S.in_region(float(b[0]), float(b[1])):
            out.setdefault(r, []).append({"group": group[cls[k]], "score": float(d["scores"][k]), "x": float(b[0]), "y": float(b[1])})
    return out, set(r for r in frow.values() if r >= 0)


def cmd_captures(a) -> dict:
    from detect.gt_candidates import group_nms
    from realworld.v4_score import primary_mask
    from sbev.data import test_rows
    caps = yaml.safe_load(open(REPO / "configs/realworld_v4.yaml"))["captures"]
    out = {}
    for cap, cond in caps.items():
        t = f"realworld/{cap}"
        seg = json.load(open(SEGMENTS / f"{cap}.json"))
        lab, nw = seg["labels"], len(seg["labels"]["indoor"])
        rows = test_rows(t)
        ts = np.load(DATA / "cache/lidar_bev/clean" / t / "ts.npy")
        win = np.floor((ts[rows] - seg["t0_unix"]) / seg["window_s"]).astype(int).clip(0, nw - 1)
        prim = primary_mask(ts[rows], seg)
        per, ran = vxn_rows(t, DATA / "cache/det" / TEACHER / t / "det.npz")
        prim_rows = set(int(r) for r in rows[prim])
        counts, per_win = Counter(), {}
        for r, bs in per.items():
            if r not in prim_rows:
                continue
            w = int(np.floor((ts[r] - seg["t0_unix"]) / seg["window_s"]))
            for b in group_nms(bs):
                counts[f"{b['group']}_{band(b['x'], b['y'])}"] += 1
                per_win.setdefault(w, Counter())[b["group"]] += 1
        pw = [i for i in range(nw) if lab["primary"][i]]
        out[cap] = {
            "condition": cond, "sun_el_deg": [seg["sun_el"][0], seg["sun_el"][-1]], "windows": nw, "primary_windows": len(pw),
            "indoor_windows": int(sum(lab["indoor"])), "tilted_windows": int(sum(lab["tilted"])), "static_windows": int(sum(lab["static"])),
            "test_rows": int(len(rows)), "test_rows_primary": int(prim.sum()),
            "test_rows_outdoor": int(sum(not lab["indoor"][i] for i in win)),
            "primary_rows_with_lidar_frame": int(len(prim_rows & ran)),
            "lidar_height_m_median_primary": float(np.nanmedian([seg["ground_h"][i] for i in pw])),
            "luma_median_primary": float(np.median([seg["luma"][i] for i in pw])),
            "vxn_boxes": {k: counts.get(k, 0) for k in ("vru_near", "vru_far", "vehicle_near", "vehicle_far")},
            "primary_windows_with_box": int(sum(1 for i in pw if sum(per_win.get(i, {}).values()))),
            "vxn_per_primary_window": {str(i): dict(per_win.get(i, {})) for i in pw},
        }
    return out


def cmd_keep(a) -> dict:
    """Label rows on the KEEP windows of realworld/curate.py (Po-Lin 11/15): test rows inside kept windows whose LiDAR scan is within 1 ms
    (minus det-qual's too-sparse scans), the VoxelNeXt boxes on the rows the det-qual cache covers (det-v1 rule), and the kept rows it
    does not cover (static windows were not in v4's primary set, so VoxelNeXt never ran on them)."""
    from detect.gt_candidates import group_nms
    from realworld.curate import RAW, kept_windows, keep_mask
    from sbev.data import test_rows
    caps = yaml.safe_load(open(REPO / "configs/realworld_v4.yaml"))["captures"]
    out = {}
    for cap in caps:
        t = f"realworld/{cap}"
        rows = test_rows(t)
        ts = np.load(DATA / "cache/lidar_bev/clean" / t / "ts.npy")[rows]
        lt = np.load(DATA / "cache/lidar_bev/clean" / t / "lidar_ts.npy")[rows]
        scans = np.fromfile(RAW / cap / "lidar/ts", "f8")
        i = np.searchsorted(scans, lt).clip(1, len(scans) - 1)
        i = np.where(np.abs(scans[i] - lt) < np.abs(scans[i - 1] - lt), i, i - 1)
        meta = json.load(open(DATA / "cache/det" / TEACHER / t / "meta.json"))
        sparse = set(meta.get("sparse_frames_no_boxes", []))
        ok = (np.abs(scans[i] - lt) < 1e-3) & ~np.isin(i, list(sparse))
        keep = keep_mask(cap, ts)
        label_rows = set(int(r) for r in rows[keep & ok])
        per, ran = vxn_rows(t, DATA / "cache/det" / TEACHER / t / "det.npz")
        counts = Counter()
        for r in label_rows & ran:
            for b in group_nms(per.get(r, [])):
                counts[f"{b['group']}_{band(b['x'], b['y'])}"] += 1
        out[cap] = {"kept_windows": len(kept_windows(cap)), "label_rows": len(label_rows), "rows_with_vxn": len(label_rows & ran),
                    "rows_without_vxn": len(label_rows - ran), "dropped_no_scan_or_sparse": int((keep & ~ok).sum()),
                    "vxn_boxes": {k: counts.get(k, 0) for k in ("vru_near", "vru_far", "vehicle_near", "vehicle_far")}}
    return out


def cmd_vxn_recall(a) -> dict:
    from detect import gt_candidates as G
    from eval import det_score as S
    boxes = [b for b in json.load(open(DATA / "labels/det_gt/det-gt-v1-dev/boxes.json")) if b.get("rowset", "test") == "test"]
    hit, vx, sent = Counter(), Counter(), Counter()
    for tr in G.TRACES:
        bs = [b for b in boxes if b["trace"] == tr]
        per = G.voxelnext(tr, set(b["row"] for b in bs))
        nms = {r: G.group_nms(v) for r, v in per.items()}
        for v in nms.values():
            for x in v:
                vx[x["group"]] += 1
        for b in bs:
            if not b.get("in_vehicle"):
                sent[b["group"]] += 1
            if b["source"] != "openbox" or b.get("final") not in ("pedestrian", "vehicle"):
                continue
            g = "vru" if b["final"] == "pedestrian" else "vehicle"
            if g == "vru" and (b.get("in_vehicle") or b["e"] < S.CFG["occluded_extent_m"]):
                continue
            t = S.Truth(g, b["x"], b["y"], b["l"], b["w"], b["yaw"])
            k = f"{g}_{'near' if b['range'] < NEAR_M else 'far'}"
            hit[k + "_n"] += 1
            hit[k + "_hit"] += any(v["group"] == g and S.distance(g, v["x"], v["y"], t) < S.radii()[g] for v in nms.get(b["row"], []))
    rec = {k: {"matched": hit[k + "_hit"], "n": hit[k + "_n"], "share": hit[k + "_hit"] / max(hit[k + "_n"], 1)}
           for k in ("vru_near", "vru_far", "vehicle_near", "vehicle_far")}
    return {"label_set": "det-gt-v1-dev", "openbox_final_matched_by_voxelnext": rec, "vxn_boxes": dict(vx), "items_sent": dict(sent),
            "items_per_vxn_box": {g: sent[g] / vx[g] for g in vx}}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("mode", choices=["captures", "keep", "vxn_recall"])
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    os.nice(19)
    res = {"captures": cmd_captures, "keep": cmd_keep, "vxn_recall": cmd_vxn_recall}[a.mode](a)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
