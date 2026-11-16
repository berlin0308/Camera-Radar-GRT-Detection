"""Real capture batch A: det-v1 GT candidates on the label rows (docs/designs/realworld-det-labels.md §4.1; det-v1 §3.1, §2.3). CPU only.

Same rules as detect/gt_candidates.py, whose pure helpers it imports unchanged (group_nms, matches_openbox, extent, rows_of_frames):
  - OpenBox teacher boxes (cache `openbox_cache`, detect.head_v3's class filter, configs/det_teacher_openbox.yaml), in the region;
  - VoxelNeXt-only candidates (cache `vxn_cache`): det-v1 groups and thresholds, 1 ms frame rule, class-blind NMS per group, kept
    if no OpenBox box of the group matches under det-v1 §4.1;
  - visible extent e (OpenBox: its own h; VoxelNeXt: the staged above-ground points), OpenBox VRU boxes inside an OpenBox vehicle.
Only the loaders differ: the caches are named in configs/det_protocol_rw.yaml and the label rows come from labels/det_gt/work/rows.json.
Writes labels/det_gt/work/candidates__<trace>.json, which detect/gt_views.py items reads unchanged.

  IQ1M_DATA=$CAPSTONE_ROOT/data_s4/realworld_v4 IQ1M_STRIDE=4 envs/grt/bin/python realworld/det_candidates.py
"""
import json
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import yaml  # noqa: E402

from detect import gt_candidates as G  # noqa: E402
from eval import det_score as S  # noqa: E402
from iq1m_paths import DATA  # noqa: E402

from realworld.rw_protocol import load as load_protocol  # noqa: E402
RW = load_protocol()                                     # configs/det_protocol_rw.yaml (batch A) unless RW_PROTOCOL names another batch
WORK = DATA / "labels/det_gt/work"
STAGE = DATA / "cache/det3d/openbox_pilot_in"


def load_boxes(det_path: Path, rows: set, lts: np.ndarray, thresh: dict, group: dict, source: str) -> dict:
    """row -> boxes of one detector cache in det-v1's record layout: class filter (thresh per class name; absent = dropped), region,
    1 ms frame rule. Same fields as gt_candidates.openbox / voxelnext."""
    from detect.run_lidar_detector import CLASSES
    d = dict(np.load(det_path))
    frow = dict(zip(d["frames"].tolist(), G.rows_of_frames(d["frame_ts"], lts, S.CFG["candidates"]["frame_tolerance_s"]).tolist()))
    cls = np.array(CLASSES)[d["labels"] - 1]
    out = {r: [] for r in rows}
    for k in range(len(d["scores"])):
        r = frow.get(int(d["frame"][k]), -1)
        c = str(cls[k])
        if r not in out or c not in group or c not in thresh or d["scores"][k] < thresh[c]:
            continue
        b = d["boxes"][k]
        if not S.in_region(float(b[0]), float(b[1])):
            continue
        out[r].append({"source": source, "src_idx": int(k), "group": group[c], "src_cls": c, "score": float(d["scores"][k]),
                       "x": float(b[0]), "y": float(b[1]), "z": float(b[2]), "l": float(b[3]), "w": float(b[4]), "h": float(b[5]), "yaw": float(b[6]),
                       "planar": float(d["planar"][k]) if source == "openbox" and "planar" in d else None})
    return out


def run_trace(trace: str, rows: list) -> dict:
    import detect.head_v3 as HV
    c = S.CFG["candidates"]
    ob_th = {k: v.get("thresh", np.inf) for k, v in HV.CFG["classes"].items()}
    ob_group = {k: g for g, ks in HV.CFG["groups"].items() for k in ks}
    vx_group = {k: g for g, ks in c["vxn_groups"].items() for k in ks}
    lts = np.load(DATA / "cache/lidar_bev/clean" / trace / "lidar_ts.npy")
    rs = set(int(r) for r in rows)
    ob = load_boxes(DATA / "cache/det" / RW["openbox_cache"] / trace / "det.npz", rs, lts, ob_th, ob_group, "openbox")
    vx = load_boxes(DATA / "cache/det" / RW["vxn_cache"] / trace / "det.npz", rs, lts, c["vxn_thresh"], vx_group, "voxelnext")
    ts = G.twin_share(vx)
    assert ts <= G.MAX_TWIN_SHARE, f"{trace}: VoxelNeXt same-class twin share {ts:.3f}: its NMS failed"
    lidar_h = json.load(open(STAGE / trace / "rows.json"))["lidar_height_m"]
    recs, counts = [], {"rows": len(rs), "vxn_twin_share": ts, "openbox": 0, "voxelnext_raw": 0, "voxelnext_candidates": 0, "staged_missing": 0}
    for r in sorted(rs):
        f = STAGE / trace / f"{r:05d}.npz"
        pts = np.load(f)["pts"] if f.exists() else np.zeros((0, 3), np.float32)
        counts["staged_missing"] += not f.exists()
        obs = ob.get(r, [])
        veh = [o for o in obs if o["group"] == "vehicle"]
        for o in obs:
            o["in_vehicle"] = o["group"] == "vru" and any(S.footprint_dist(o["x"], o["y"], v["x"], v["y"], v["l"], v["w"], v["yaw"]) == 0.0 for v in veh)
        vk = G.group_nms(vx.get(r, []))
        counts["voxelnext_raw"] += len(vx.get(r, []))
        cands = [v for v in vk if not G.matches_openbox(v, obs)]
        for v in cands:
            v["in_vehicle"] = False
        for b in obs + cands:
            b["e"], b["n_pts"] = G.extent(pts, b, lidar_h)
            b.update(trace=trace, row=int(r), range=math.hypot(b["x"], b["y"]), az=S.az_deg(b["x"], b["y"]), staged=f.exists(), rowset="test",
                     batch=RW["batch"])
            recs.append(b)
        counts["openbox"] += len(obs)
        counts["voxelnext_candidates"] += len(cands)
    json.dump({"trace": trace, "version": RW["version"], "counts": counts, "boxes": recs}, open(WORK / f"candidates__{trace.replace('/', '_')}.json", "w"))
    return {"trace": trace, **counts}


def main() -> None:
    from iq1m_paths import DATA as _DATA
    from realworld.rw_protocol import check_root, load as _load
    check_root(_load(), _DATA)
    os.nice(19)
    rj = json.load(open(WORK / "rows.json"))
    tot = {}
    for t, rows in rj["traces"].items():
        c = run_trace(t, rows)
        print(json.dumps(c), flush=True)
        for k, v in c.items():
            if isinstance(v, int):
                tot[k] = tot.get(k, 0) + v
    print("total", json.dumps(tot))


if __name__ == "__main__":
    main()
