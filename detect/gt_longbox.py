"""det-v1 long-pedestrian-box fix: Amendment 5 (docs/designs/detection-protocol.md; 11/14, Po-Lin "Refit, else ignore").

The bug: detect/openbox_pilot.py keeps the masked LiDAR points with range <= p10 + 1 m. Only the far side is bounded, so a few stray near
points in the mask (mask edge, fisheye edge, bike timing) stretch the minAreaRect along the camera ray to the person: OpenBox VRU boxes
longer than 2 m, with two range clusters and an empty gap, and a centre about l/2 in front of the person.

The rule (thresholds in configs/det_protocol.yaml `long_vru_fix`): for an OpenBox VRU box with l > 2 m, take the staged LiDAR points inside the box (the masks are not
saved, so the points in the box stand in for the kept masked points), split them at the largest range gap, and
  refit   if the gap is >= GAP_M, the far side has >= DENSER x the near side's points and >= MIN_PTS points, and the refitted box is
          at most MAX_L_M long: the box is the minAreaRect of the far points (openbox_pilot.boxes_of, same z rule), score kept;
  ignore  otherwise: a pedestrian label becomes ignore regions (a VRU disc, capacity 1) at the near and the far cluster centroids,
          since which side the person is on is not clear.
The label is unchanged either way; VoxelNeXt boxes are untouched. Applied by `gt_build.py freeze --long-vru-fix <plan>`; freeze
refuses to run without the plan, and refuses a plan made under other thresholds.

  IQ1M_DATA=.../data_s4 python detect/gt_longbox.py plan [--human <queue labels.json>]    -> work/long_vru_fix.json, counts
"""
import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402

from detect import gt_build as GB  # noqa: E402
from eval import det_score as S  # noqa: E402
from iq1m_paths import DATA  # noqa: E402

_R = GB.CFG["long_vru_fix"]  # Amendment 5's thresholds (configs/det_protocol.yaml)
MIN_L_M, GAP_M, DENSER, MIN_PTS, MAX_L_M = (float(_R[k]) for k in ("min_l_m", "gap_m", "denser", "min_pts", "max_l_m"))
STAGE = DATA / "cache/det3d/openbox_pilot_in"
GEOM = ("x", "y", "z", "l", "w", "h", "yaw", "range", "az", "e")


def rule() -> dict:
    return {k: float(v) for k, v in _R.items()}


def load_plan(path) -> dict:
    """The plan's decisions, after checking it was made under the configured thresholds."""
    p = json.load(open(path))
    assert p["rule"] == rule(), f"{path} was made under {p['rule']}, the config says {rule()}: rerun gt_longbox.py plan"
    return p["items"]


def is_long(b: dict) -> bool:
    return b["source"] == "openbox" and b["group"] == "vru" and b["l"] > MIN_L_M


def points_in_box(b: dict, pts: np.ndarray, pad: float = 0.05) -> np.ndarray:
    c, s = math.cos(b["yaw"]), math.sin(b["yaw"])
    dx, dy = pts[:, 0] - b["x"], pts[:, 1] - b["y"]
    m = (np.abs(dx * c + dy * s) <= b["l"] / 2 + pad) & (np.abs(-dx * s + dy * c) <= b["w"] / 2 + pad) & \
        (np.abs(pts[:, 2] - b["z"]) <= b["h"] / 2 + pad)
    return pts[m]


def fit(xyz: np.ndarray) -> dict:
    """openbox_pilot.boxes_of's geometry (minAreaRect footprint, z from the point extent), without importing torch."""
    import cv2
    (cx, cy), (a, b), ang = cv2.minAreaRect(xyz[:, :2].astype(np.float32))
    w, l = sorted((max(a, 0.1), max(b, 0.1)))
    z = xyz[:, 2]
    return {"x": float(cx), "y": float(cy), "z": float((z.min() + z.max()) / 2), "l": float(l), "w": float(w),
            "h": float(max(z.max() - z.min(), 0.2)), "yaw": float(np.radians(ang) + (np.pi / 2 if a < b else 0.0))}


def decide(b: dict, pts: np.ndarray) -> dict:
    """-> {"action": "refit", "geom": {...}} or {"action": "ignore", "centres": [[x, y], ...]}, plus the split numbers."""
    q = points_in_box(b, pts)
    r = np.hypot(q[:, 0], q[:, 1])
    o = np.argsort(r)
    q, r = q[o], r[o]
    if len(r) < 2:
        return {"action": "ignore", "centres": [[b["x"], b["y"]]], "n_near": 0, "n_far": int(len(r)), "gap_m": 0.0, "why": "too few points"}
    g = np.diff(r)
    k = int(g.argmax())
    near, far = q[:k + 1], q[k + 1:]
    out = {"n_near": int(len(near)), "n_far": int(len(far)), "gap_m": float(g[k])}
    if g[k] >= GAP_M and len(far) >= DENSER * len(near) and len(far) >= MIN_PTS:
        geom = fit(far)
        if geom["l"] <= MAX_L_M:
            return {"action": "refit", "geom": geom, **out}
        out["why"] = f"refit still {geom['l']:.1f} m long"
    else:
        out["why"] = "no clear gap" if g[k] < GAP_M else "far side not clearly denser"
    return {"action": "ignore", "centres": [near[:, :2].mean(0).tolist(), far[:, :2].mean(0).tolist()], **out}


def apply(recs: list, plan: dict) -> int:
    """Apply a plan (id -> decision) to the working records in place; the original geometry is kept in b["long_fix"]. -> records changed.
    Call it after gt_build.assign_final: routing (queue bucket, second-rater bucket) reads range and e, and an item is routed on the
    geometry it was labelled under."""
    n = 0
    for b in recs:
        d = plan.get(b["id"]) if b["id"] else None
        if d is None:
            continue
        assert is_long(b), b["id"]
        b["long_fix"] = {"action": d["action"], "orig": {k: b[k] for k in GEOM}}
        if d["action"] == "refit":
            b.update(d["geom"])
            # derived fields follow the new geometry: range / az for buckets, e (= visible LiDAR extent = h for OpenBox) for §2.3's occluded rule
            b["range"], b["az"], b["e"] = float(math.hypot(b["x"], b["y"])), S.az_deg(b["x"], b["y"]), float(b["h"])
        else:
            b["long_fix"]["centres"] = d["centres"]
        n += 1
    return n


def ignore_truths(b: dict) -> list:
    """The ignore regions of a pedestrian box the plan could not refit (gt_build.state reads this)."""
    return [S.Truth("vru", float(x), float(y), 0.0, 0.0, 0.0, "ignore", GB.CFG["ignore_capacity"], "long_box") for x, y in b["long_fix"]["centres"]]


def cmd_plan(a) -> None:
    recs, claude = GB.load_work()
    sec = GB.second_routing()
    human = json.load(open(a.human)) if a.human else {}
    inq = set(json.load(open(GB.WORK / "queue.json"))["items"])
    plan, tally = {}, Counter()
    cache = {}
    for b in sorted((b for b in recs if b["id"] and is_long(b)), key=lambda b: (b["trace"], b["row"])):
        key = (b["trace"], b["row"])
        if key not in cache:
            cache = {key: np.load(STAGE / b["trace"] / f"{b['row']:05d}.npz")["pts"]}
        d = decide(b, cache[key])
        plan[b["id"]] = d
        r = GB.route(b, claude.get(b["id"]), False, sec.get(b["id"]))
        if r == "queue" and b["id"] not in inq:
            r = "unresolved"
        lab = GB.final_label(b, claude.get(b["id"]), human.get(b["id"]) if b["id"] in inq else None, r)
        counted = lab == "pedestrian" and b["e"] >= GB.CFG["occluded_extent_m"] and S.in_region(b["x"], b["y"])
        tally[("counted pedestrian" if counted else "other", d["action"])] += 1
    out = GB.WORK / "long_vru_fix.json"
    json.dump({"rule": rule(), "amendment": "5", "items": plan}, open(out, "w"), indent=1)
    print(len(plan), "long OpenBox VRU boxes ->", out)
    for k, v in sorted(tally.items()):
        print(" ", k, v)
    print("  ignore reasons:", Counter(d.get("why") for d in plan.values() if d["action"] == "ignore"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=["plan"])
    ap.add_argument("--human", default=None, help="Po-Lin's queue labels {id: {label}}, so the counts use the final labels")
    a = ap.parse_args()
    {"plan": cmd_plan}[a.cmd](a)


if __name__ == "__main__":
    main()
