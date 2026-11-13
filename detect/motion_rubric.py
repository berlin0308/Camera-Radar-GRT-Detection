"""Candidate sheet for the motion-labelling rubric (moving / stopped / unsure), and a Claude pilot on it. Main's brief, 2026-11-11.

The rubric will go into Yihao's labelling page and into the Claude prompt for the v5 motion pass over the boxes whose automatic motion label (Protocol v4
Amendment A, detect/motion_labels.py) is "unknown". This file only builds the example sheet and scores a draft prompt on it. It labels nothing.

Sources: OpenBox teacher boxes of the development traces (fifth, central, ptbreeze) at rows that are NOT det-v1 items: not a v3.1 test label row, not a v3.1
validation shard row, not the row of any box in work/key.json (so no gold-gate and no label-queue item), and the two other shown rows are not either.
Final-fold traces are never opened. Tracks are built exactly as in detect/motion_labels.py (same gate, same window, same speed) but keep the box of every sample.

  pool     every eligible track -> shortlist per category -> $WORK/motion_rubric/shortlist.json
  sheet    contact sheets of the shortlist (for choosing by eye) -> $WORK/motion_rubric/sheets/
  render   the chosen candidates (docs/designs/motion-rubric/chosen.json) -> docs/designs/motion-rubric/candidates/ (images + index.html + candidates.json)
  pilot    draft rubric prompt on the chosen candidates through the Claude API; camera crops and BEV track only -> candidates/pilot.json

  IQ1M_DATA=.../data_s4 IQ1M_STRIDE=4 envs/grt/bin/python detect/motion_rubric.py pool
"""
import argparse
import json
import sys
import zlib
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402

from iq1m_paths import DATA  # noqa: E402

WORK = Path(DATA) / "labels/det_gt/work"
OUT = Path(DATA) / "results/motion_rubric"
DOC = REPO / "docs/designs/motion-rubric"
CAND = DOC / "candidates"
TRACES = ["outdoor/fifth", "outdoor/shadyside.central", "bike/ptbreeze.back", "bike/ptbreeze.out"]
HALF = 5                       # +-5 rows = +-1.0 s, the amendment's window
PHASE = 2                      # rows with row % 4 == 2: t-5, t, t+5 are all off the 4-row label grid (rows % 4 == 0)
NEAR_M = 2.5                   # another VRU box this close (sensor frame) counts as a crowd member


def trace_files(trace: str) -> str:
    return trace.replace("/", "_")


# ---------------------------------------------------------------- eligibility


def item_rows(trace: str) -> set:
    """Rows that hold a det-v1 item (any candidate box of work/key.json: gold-gate, Yihao, Po-Lin's queue and the audits all draw from it)."""
    key = json.load(open(WORK / "key.json"))["items"]
    return {int(b["row"]) for b in key.values() if b["trace"] == trace}


def label_grid_rows(trace: str) -> set:
    """v3.1 test label rows and every v3.1 validation shard row of the trace (fold-agnostic)."""
    from detect import gt_candidates as GC
    out = {int(r) for r in GC.label_rows(trace)}
    d = Path(DATA) / "scoreboard_v31/logits/val_clean"
    for fold_dir in sorted(d.iterdir()):
        f = fold_dir / "s0/raa_rc_CR/clean" / trace_files(trace) / "rows.npy"
        if f.exists():
            out |= {int(r) for r in np.load(f)}
    return out


def forbidden_rows(trace: str) -> set:
    return item_rows(trace) | label_grid_rows(trace)


# ---------------------------------------------------------------- tracks


def track_of(row: int, box_idx: int, boxes: dict, world: dict, valid: np.ndarray, gate: float, m: int = HALF) -> list:
    """Same association as detect.motion_labels.chain (nearest same-group box to the last matched centre, inside the gate, stop at the first miss or invalid pose),
    but keeps the row and the box index: -> [(row, box_idx, world xy)] sorted by row. boxes[r] = list of box dicts, world[r][g] = array of world centres in
    the order of the group's boxes; boxes[r][i] with group g is world[r][g][(rank of i among group g)]."""
    g = boxes[row][box_idx]["group"]
    pts = [(row, box_idx, tuple(world[row][g][_rank(boxes[row], box_idx)]))]
    for step in (1, -1):
        last = pts[0][2]
        for k in range(1, m + 1):
            r = row + step * k
            if r < 0 or r >= len(valid) or not valid[r]:
                break
            cand = world.get(r, {}).get(g)
            if cand is None or len(cand) == 0:
                break
            d = np.hypot(cand[:, 0] - last[0], cand[:, 1] - last[1])
            j = int(np.argmin(d))
            if d[j] > gate:
                break
            last = (float(cand[j, 0]), float(cand[j, 1]))
            pts.append((r, _nth(boxes[r], g, j), last))
    pts.sort(key=lambda p: p[0])
    return pts


def _rank(bs: list, i: int) -> int:
    g = bs[i]["group"]
    return sum(1 for q in bs[:i] if q["group"] == g)


def _nth(bs: list, g: str, j: int) -> int:
    k = -1
    for i, b in enumerate(bs):
        if b["group"] == g:
            k += 1
            if k == j:
                return i
    raise IndexError((g, j))


def load_trace(trace: str) -> dict:
    """Everything one trace needs: timestamps, pose, every OpenBox box per row (in region), world centres per row and group."""
    from bev.cfar_sweeps import Pose
    from detect import gt_candidates as GC
    from detect.motion_labels import to_world
    lts = np.load(Path(DATA) / "cache/lidar_bev/clean" / trace / "lidar_ts.npy")
    pose = Pose(Path(DATA) / "iq1m" / trace / "_radar/pose.npz", lts)
    ob = GC.openbox(trace, set(range(len(lts))))
    boxes = {r: ob[r] for r in ob if ob[r]}
    world = {}
    for r, bs in boxes.items():
        if not pose.valid[r]:
            continue
        pr = (pose.x[r], pose.y[r], pose.yaw[r])
        for g in ("vru", "vehicle"):
            w = [to_world(b["x"], b["y"], pr) for b in bs if b["group"] == g]
            if w:
                world.setdefault(r, {})[g] = np.array(w)
    lidar_h = json.load(open(Path(DATA) / "cache/det" / GC.OPENBOX[trace] / trace / "meta.json"))["lidar_height_m"]
    return {"trace": trace, "lts": lts, "pose": pose, "boxes": boxes, "world": world, "lidar_h": lidar_h}


def yaw_wrap(a: float) -> float:
    return float((a + np.pi) % (2 * np.pi) - np.pi)


def features(T: dict, row: int, i: int, cfg: dict) -> dict:
    """One track's description (everything the shortlist rules use). Never shown to the labellers."""
    from detect import gt_candidates as GC
    from detect.motion_labels import label_of, speed_of
    from eval import det_score as S
    boxes, world, pose, lts = T["boxes"], T["world"], T["pose"], T["lts"]
    b = boxes[row][i]
    g = b["group"]
    gate = cfg["motion"]["gate_m"][g]
    tr = track_of(row, i, boxes, world, pose.valid, gate)
    t = np.array([lts[r] for r, _, _ in tr])
    xy = np.array([p for _, _, p in tr])
    sp = speed_of(t, xy)
    rows = [r for r, _, _ in tr]
    rel = np.array([[boxes[r][k]["x"], boxes[r][k]["y"]] for r, k, _ in tr])      # each box in the sensor frame of its own row
    veh = [o for o in boxes[row] if o["group"] == "vehicle"]
    in_vehicle = g == "vru" and any(S.footprint_dist(b["x"], b["y"], v["x"], v["y"], v["l"], v["w"], v["yaw"]) == 0.0 for v in veh)
    crowd = sum(1 for o in boxes[row] if o is not b and o["group"] == "vru" and np.hypot(o["x"] - b["x"], o["y"] - b["y"]) < NEAR_M) if g == "vru" else 0
    nbr = []                                                                   # speeds of the VRU boxes within NEAR_M of this one at row t (own tracks, same rule)
    if g == "vru":
        for k2, o in enumerate(boxes[row]):
            if k2 != i and o["group"] == "vru" and np.hypot(o["x"] - b["x"], o["y"] - b["y"]) < NEAR_M:
                t2 = track_of(row, k2, boxes, world, pose.valid, gate)
                sp2 = speed_of(np.array([lts[r] for r, _, _ in t2]), np.array([p for _, _, p in t2]))
                if len(t2) >= 7 and not np.isnan(sp2):
                    nbr.append(float(sp2))
    ambig = 0                                                                  # samples where a second same-group box also lay inside the gate
    for (r, k, p) in tr:
        c = world.get(r, {}).get(g)
        if c is not None and len(c) > 1:
            d = np.hypot(c[:, 0] - p[0], c[:, 1] - p[1])
            ambig += int(((d > 1e-6) & (d < gate)).sum() > 0)
    # does the entity reappear after the track broke? (an occlusion gap): a same-group box within 1.5 m of the last matched centre two or more rows later
    lo, hi = min(rows), max(rows)
    reacq = 0
    for edge, step, last in ((hi, 1, tr[-1][2]), (lo, -1, tr[0][2])):
        for r in range(edge + 2 * step, row + step * (HALF + 1), step):
            if 0 <= r < len(pose.valid) and pose.valid[r]:
                c = world.get(r, {}).get(g)
                if c is not None and len(c) and np.min(np.hypot(c[:, 0] - last[0], c[:, 1] - last[1])) < 1.5:
                    reacq += 1
                    break
    r0, r1 = row - HALF, row + HALF
    ego_speed = float(np.hypot(pose.x[r1] - pose.x[r0], pose.y[r1] - pose.y[r0]) / (lts[r1] - lts[r0]))
    return {
        "trace": T["trace"], "row": int(row), "idx": int(i), "group": g, "cls": b["src_cls"], "range": float(np.hypot(b["x"], b["y"])),
        "x": b["x"], "y": b["y"], "score": b["score"], "n": len(tr), "speed": None if np.isnan(sp) else float(sp),
        "auto": label_of(sp, len(tr), cfg), "rows": rows, "box_idx": [k for _, k, _ in tr],
        "world_disp": float(np.hypot(*(xy[-1] - xy[0]))) if len(xy) > 1 else 0.0,
        "rel_disp": float(np.hypot(*(rel[-1] - rel[0]))) if len(rel) > 1 else 0.0,
        "ego_speed": ego_speed, "ego_dyaw_deg": float(np.degrees(yaw_wrap(pose.yaw[r1] - pose.yaw[r0]))),
        "in_vehicle": bool(in_vehicle), "crowd": int(crowd), "nbr_speed_max": max(nbr) if nbr else None, "nbr_speed_min": min(nbr) if nbr else None, "ambig": int(ambig), "reacq": int(reacq),
        "yaw_span_deg": float(np.degrees(np.ptp(np.unwrap([boxes[r][k]["yaw"] for r, k, _ in tr])))) if g == "vru" else 0.0,
    }


# ---------------------------------------------------------------- categories

# (category id, group of categories, proposed answer, short description, eligibility on a feature dict)
CATEGORIES = [
    ("mov_ped", "clear moving", "moving", "pedestrian walking", lambda f: f["group"] == "vru" and f["cls"] == "pedestrian" and f["n"] == 11 and f["speed"] >= 1.0 and f["ego_speed"] < 1.5 and f["range"] < 12 and not f["in_vehicle"] and f["crowd"] <= 1),
    ("mov_fast_vru", "clear moving", "moving", "VRU moving fast (cyclist)", lambda f: f["group"] == "vru" and f["n"] >= 9 and f["speed"] >= 2.5 and f["range"] < 18 and not f["in_vehicle"]),
    ("mov_car", "clear moving", "moving", "car driving", lambda f: f["group"] == "vehicle" and f["n"] == 11 and f["speed"] >= 3.0 and f["range"] < 20),
    ("stop_ped", "clear stopped", "stopped", "pedestrian standing alone", lambda f: f["group"] == "vru" and f["cls"] == "pedestrian" and f["n"] == 11 and f["speed"] <= 0.1 and f["range"] < 12 and f["crowd"] == 0 and not f["in_vehicle"] and f["ego_speed"] < 0.5),
    ("stop_group", "clear stopped", "stopped", "standing group", lambda f: f["group"] == "vru" and f["n"] == 11 and f["speed"] <= 0.1 and f["crowd"] >= 2 and f["range"] < 14 and not f["in_vehicle"] and f["ego_speed"] < 0.5),
    ("parked_car", "clear stopped", "stopped", "parked car", lambda f: f["group"] == "vehicle" and f["n"] == 11 and f["speed"] <= 0.1 and f["range"] < 16 and abs(f["y"]) > 2.5),
    ("car_in_lane", "clear stopped", "stopped", "car stopped in front of the rig", lambda f: f["group"] == "vehicle" and f["n"] == 11 and f["speed"] <= 0.1 and f["range"] < 20 and abs(f["y"]) < 2.0 and f["x"] > 0),
    ("trap_alongside", "trap", "moving", "walks alongside the rig at its speed: still in the image, moving in BEV", lambda f: f["group"] == "vru" and f["n"] >= 9 and f["speed"] >= 1.0 and f["rel_disp"] <= 0.6 and f["ego_speed"] >= 1.0 and f["range"] < 12 and not f["in_vehicle"]),
    ("trap_rig_turns", "trap", "stopped", "stands still while the rig turns: sweeps across the image, static in BEV", lambda f: f["group"] == "vru" and f["n"] == 11 and f["speed"] <= 0.12 and abs(f["ego_dyaw_deg"]) >= 20 and f["range"] < 14 and not f["in_vehicle"]),
    ("trap_inplace", "trap", "stopped", "turns in place / waves / holds a bike: stopped", lambda f: f["group"] == "vru" and f["n"] >= 9 and f["speed"] <= 0.2 and f["yaw_span_deg"] >= 70 and f["range"] < 12 and not f["in_vehicle"]),
    ("trap_shuffle", "trap", "unsure", "slow shuffle, 0.7-1.1 m in 2 s (between the draft rule's 0.6 and 1.2 m)", lambda f: f["group"] == "vru" and f["n"] >= 9 and 0.7 <= f["world_disp"] <= 1.1 and f["range"] < 12 and not f["in_vehicle"]),
    ("trap_shuffle_edge", "trap", "stopped", "slow shuffle, about 0.5 m in 2 s (under the draft rule's 0.6 m: stopped)", lambda f: f["group"] == "vru" and f["n"] >= 9 and 0.4 <= f["world_disp"] <= 0.6 and f["range"] < 12 and not f["in_vehicle"]),
    ("trap_occluded", "trap", "unsure", "occluded for part of the window", lambda f: f["group"] == "vru" and 5 <= f["n"] <= 8 and f["range"] < 14 and not f["in_vehicle"]),
    ("trap_crowd", "trap", "unsure", "walker and stander within 2.5 m, track could swap", lambda f: f["group"] == "vru" and f["n"] >= 9 and f["crowd"] >= 1 and f["ambig"] >= 1 and f["range"] < 14 and not f["in_vehicle"] and f["nbr_speed_max"] is not None and ((f["speed"] <= 0.3 and f["nbr_speed_max"] >= 0.8) or (f["speed"] >= 0.8 and f["nbr_speed_min"] <= 0.3))),
    ("ignore_vehicle", "trap", "ignore", "person inside a bus or car: ignore, as in det-v1", lambda f: f["in_vehicle"] and f["range"] < 14),
]
CAT = {c[0]: c for c in CATEGORIES}


def pool_trace(trace: str, cfg: dict) -> list:
    from fusion.dev_split import refuse_final
    refuse_final([trace])
    T = load_trace(trace)
    bad = forbidden_rows(trace)
    N = len(T["lts"])
    out = []
    for row in sorted(T["boxes"]):
        if row % 4 != PHASE or row - HALF < 0 or row + HALF >= N or row in bad or (row - HALF) in bad or (row + HALF) in bad:
            continue
        if not all(T["pose"].valid[r] for r in range(row - HALF, row + HALF + 1)):
            continue
        for i in range(len(T["boxes"][row])):
            out.append(features(T, row, i, cfg))
    return out


def shortlist(feats: list, per_cat: int, seed: int = 11, min_gap_s: float = 40.0) -> dict:
    """Seeded shuffle of the eligible tracks, then greedy: at most one per trace within `min_gap_s` of an earlier pick, so the sheet is not ten frames of one scene."""
    lts = {}
    out = {}
    for cid, _, _, _, ok in CATEGORIES:
        el = [f for f in feats if f["speed"] is not None and ok(f)]
        order = np.random.default_rng([seed, zlib.crc32(cid.encode())]).permutation(len(el))
        picked = []
        for j in order:
            f = el[j]
            if f["trace"] not in lts:
                lts[f["trace"]] = np.load(Path(DATA) / "cache/lidar_bev/clean" / f["trace"] / "lidar_ts.npy")
            ts = lts[f["trace"]][f["row"]]
            if all(p["trace"] != f["trace"] or abs(lts[p["trace"]][p["row"]] - ts) > min_gap_s for p in picked):
                picked.append(f)
            if len(picked) == per_cat:
                break
        out[cid] = {"eligible": len(el), "picked": picked}
    return out



# ---------------------------------------------------------------- rendering

CROP = 400                      # pixels per camera crop
YELLOW = (0, 230, 255)


def shown_rows(c: dict) -> list:
    """The three rows shown: t-1 s, t, t+1 s."""
    return [c["row"] - HALF, c["row"], c["row"] + HALF]


def samples_of(T: dict, c: dict) -> dict:
    """row -> the track's own box (sensor frame of that row). A candidate either carries `samples` (the motion pass) or `rows` / `box_idx` into T['boxes']."""
    if "samples" in c:
        return c["samples"]
    return {r: T["boxes"][r][k] for r, k in zip(c["rows"], c["box_idx"])}


def box_at(T: dict, c: dict, row: int):
    """The track's own teacher box at `row`, or None when the track does not reach it."""
    return samples_of(T, c).get(row)


def camera_window(cam, c: dict, bx: list, side_min: float = 360.0, cap: float = 1000.0) -> tuple:
    """One fixed square window for the three frames: centred on the t box, big enough to hold the projected boxes of all three (cap `cap` px)."""
    from detect.gt_views import box_polylines, rectangle
    pts = []
    for b in bx:
        if b is None:
            continue
        for ln in box_polylines(cam, b):
            pts.append(ln)
        r = rectangle(cam, b["x"], b["y"], 1.0)
        if r:
            pts.append(np.array([[r[0], r[1]], [r[2], r[3]]]))
    if not pts:
        return None
    mid = bx[1] if bx[1] is not None else next(b for b in bx if b is not None)
    ln_mid = box_polylines(cam, mid)
    ctr_pts = np.concatenate(ln_mid) if ln_mid else np.concatenate(pts)
    ctr = ctr_pts.min(0) / 2 + ctr_pts.max(0) / 2
    allp = np.concatenate(pts)
    ext = max(np.abs(allp - ctr).max() * 2.0, (ctr_pts.max(0) - ctr_pts.min(0)).max())
    return ctr, float(min(max(1.7 * ext, side_min), cap))


def make_camera_sheet(T: dict, c: dict, frames: dict, cam, win, lts) -> np.ndarray:
    """Three crops side by side, same window, the track's box drawn in yellow, labelled with the time offset."""
    import cv2
    from detect.gt_views import box_polylines, crop_view, window
    ctr, side = win
    crops = []
    rows = shown_rows(c)
    for r, name in zip(rows, ("-1 s", "t", "+1 s")):
        img = frames[r]
        w = window(img, ctr, side, side)
        b = box_at(T, c, r)
        lines = box_polylines(cam, b) if b is not None else []
        v = crop_view(img, lines, w, CROP, 2)
        if v.shape[0] != CROP:
            v = cv2.resize(v, (CROP, CROP))
        dt = lts[r] - lts[c["row"]]
        label = f"t{dt:+.1f} s" if r != c["row"] else "t"
        cv2.putText(v, label, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(v, label, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1, cv2.LINE_AA)
        if b is None:
            cv2.putText(v, "no teacher box", (8, CROP - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 1, cv2.LINE_AA)
        crops.append(v)
    return np.concatenate(crops, axis=1)


def make_bev(T: dict, c: dict, path: Path) -> None:
    """Ego-compensated BEV: coordinates of the sensor frame at t (forward up, left = left), a 1 m grid, the box track (dots every 0.2 s, footprints at the three shown
    frames), the ego path, and the clean LiDAR GT cells (0.8-1.7 m above ground) of the three shown frames as static context."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon

    from eval.figures import N_AZ, RES
    from scoreboard.defs import gt_frame
    pose, lts, row = T["pose"], T["lts"], c["row"]
    c0, s0 = np.cos(pose.yaw[row]), np.sin(pose.yaw[row])

    def to_F(wx, wy):
        dx, dy = np.asarray(wx) - pose.x[row], np.asarray(wy) - pose.y[row]
        return c0 * dx + s0 * dy, -s0 * dx + c0 * dy                    # (forward, left) of the sensor at t

    def sensor_to_F(x, y, r):
        cr, sr = np.cos(pose.yaw[r]), np.sin(pose.yaw[r])
        return to_F(pose.x[r] + cr * np.asarray(x) - sr * np.asarray(y), pose.y[r] + sr * np.asarray(x) + cr * np.asarray(y))

    fig, ax = plt.subplots(figsize=(5.2, 5.2), dpi=100)
    fig.patch.set_facecolor("#16181d")
    ax.set_facecolor("#16181d")
    # static context: GT cells of the three shown rows, union (static things stay sharp, movers smear)
    for r in shown_rows(c):
        if r < 0 or r >= len(lts) or not pose.valid[r]:
            continue
        ia, ir = np.nonzero(gt_frame(T["trace"], r))
        az = np.radians(-np.linspace(-90, 90, N_AZ)[ia])
        rr = (ir + 0.5) * RES
        fx, fy = sensor_to_F(rr * np.cos(az), rr * np.sin(az), r)
        ax.scatter(-fy, fx, s=2.0, c="#8d93a0", alpha=0.35, linewidths=0, marker="s")
    # box track in F
    smp = {r: b for r, b in sorted(samples_of(T, c).items()) if pose.valid[r]}
    tw = np.array([sensor_to_F(b["x"], b["y"], r) for r, b in smp.items()]).reshape(-1, 2)
    ego = np.array([to_F(pose.x[r], pose.y[r]) for r in range(max(row - HALF, 0), min(row + HALF + 1, len(lts))) if pose.valid[r]]).reshape(-1, 2)
    cols = plt.cm.cool(np.linspace(0, 1, max(len(smp), 1)))
    if len(ego):
        ax.plot(-ego[:, 1], ego[:, 0], "--", c="#6fd08c", lw=1.2)
        ax.scatter(-ego[:, 1], ego[:, 0], s=10, c="#6fd08c", zorder=3)
    if len(tw):
        ax.plot(-tw[:, 1], tw[:, 0], "-", c="#ffd54a", lw=1.0, alpha=0.7)
        ax.scatter(-tw[:, 1], tw[:, 0], s=22, c=cols, zorder=4, edgecolors="none")
    for r, name in zip(shown_rows(c), ("-1 s", "t", "+1 s")):
        if r < 0 or r >= len(lts) or not pose.valid[r]:
            continue
        pr = [(T["pose"].x[r], T["pose"].y[r])]
        ex, ey = to_F(*pr[0])
        ax.scatter([-float(ey)], [float(ex)], s=70, facecolors="none", edgecolors="#6fd08c", linewidths=1.6, zorder=5)
        ax.annotate("ego " + name, (-float(ey), float(ex)), xytext=(6, -12), textcoords="offset points", color="#6fd08c", fontsize=7)
        b = box_at(T, c, r)
        if b is not None:
            cs, sn = np.cos(b["yaw"]), np.sin(b["yaw"])
            poly = []
            for dl, dw in ((0.5, 0.5), (0.5, -0.5), (-0.5, -0.5), (-0.5, 0.5)):
                lx, ly = dl * b["l"], dw * b["w"]
                px, py = sensor_to_F(b["x"] + lx * cs - ly * sn, b["y"] + lx * sn + ly * cs, r)
                poly.append((-float(py), float(px)))
            ax.add_patch(Polygon(poly, closed=True, fill=False, ec="#ffd54a", lw=1.5, zorder=6))
            bx, by = sensor_to_F(b["x"], b["y"], r)
            ax.annotate(name, (-float(by), float(bx)), xytext=(6, 6), textcoords="offset points", color="#ffd54a", fontsize=8, fontweight="bold")
    allx = np.concatenate([-tw[:, 1], -ego[:, 1]]) if len(ego) else -tw[:, 1]
    ally = np.concatenate([tw[:, 0], ego[:, 0]]) if len(ego) else tw[:, 0]
    if len(tw) and max(np.ptp(allx), np.ptp(ally)) > 15.0:                              # the ego path is far: frame the box track alone
        allx, ally = -tw[:, 1], tw[:, 0]
    cx, cy = (allx.min() + allx.max()) / 2, (ally.min() + ally.max()) / 2
    half = max(allx.max() - allx.min(), ally.max() - ally.min(), 7.0) / 2 + 2.0
    ax.set_xlim(cx - half, cx + half)
    ax.set_ylim(cy - half, cy + half)
    ax.set_aspect("equal")
    ax.set_xticks(np.arange(np.floor(cx - half), np.ceil(cx + half) + 1, 1.0))
    ax.set_yticks(np.arange(np.floor(cy - half), np.ceil(cy + half) + 1, 1.0))
    ax.grid(True, c="#3a3f4b", lw=0.5)
    ax.tick_params(labelbottom=False, labelleft=False, length=0)
    for sp in ax.spines.values():
        sp.set_color("#3a3f4b")
    ax.text(0.015, 0.985, "BEV, ego-compensated, forward = up, grid 1 m\nyellow: box track (dot per 0.2 s, footprint at -1 s, t, +1 s)\ngreen: ego path\ngray: LiDAR cells of the three frames",
            transform=ax.transAxes, va="top", color="#c9ced8", fontsize=6.5)
    fig.subplots_adjust(0.01, 0.01, 0.99, 0.99)
    fig.savefig(path, facecolor=fig.get_facecolor())
    plt.close(fig)


def render_trace(trace: str, cs: list, outdir: Path, T: dict | None = None) -> list:
    """Images of the candidates `cs` of one trace -> ids that were rendered. Reads the video once, in frame order, and crops each frame at once (no frame is kept)."""
    import cv2

    from bev.camera_geometry import Frames, nearest_camera
    from detect.camera_labels import LabelCamera
    from detect.gt_views import box_polylines, crop_view, window
    from roverd.sensors import Semseg
    outdir.mkdir(parents=True, exist_ok=True)
    cam = LabelCamera()
    T = T or load_trace(trace)
    lts = T["lts"]
    cam_ts = np.asarray(Semseg(str(Path(DATA) / "iq1m" / trace / "_camera")).metadata.timestamps)
    wins, need, crops = {}, {}, {}
    for c in cs:
        rows = [r for r in shown_rows(c) if 0 <= r < len(lts)]
        bx = [box_at(T, c, r) for r in shown_rows(c)]
        w = camera_window(cam, c, bx)
        if w is None:
            continue
        wins[c["id"]] = w
        crops[c["id"]] = {}
        for r in rows:
            need.setdefault(int(nearest_camera(cam_ts, np.array([lts[r]]))[0]), []).append((c["id"], r))
    by_id = {c["id"]: c for c in cs}
    fr = Frames(Path(DATA) / "iq1m" / trace / "_camera/video.avi")
    done = []
    for fi in sorted(need):
        img = fr.get(fi)
        for cid, r in need[fi]:
            c = by_id[cid]
            ctr, side = wins[cid]
            b = box_at(T, c, r)
            v = crop_view(img, box_polylines(cam, b) if b is not None else [], window(img, ctr, side, side), CROP, 2)
            if v.shape[0] != CROP:
                v = cv2.resize(v, (CROP, CROP))
            dt = lts[r] - lts[c["row"]]
            label = f"t{dt:+.1f} s" if r != c["row"] else "t"
            cv2.putText(v, label, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(v, label, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1, cv2.LINE_AA)
            if b is None:
                cv2.putText(v, "no teacher box", (8, CROP - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 1, cv2.LINE_AA)
            crops[cid][r] = v
    for cid, got in crops.items():
        c = by_id[cid]
        tiles = [got.get(r, np.zeros((CROP, CROP, 3), np.uint8)) for r in shown_rows(c)]
        cv2.imwrite(str(outdir / f"{cid}_cam.jpg"), np.concatenate(tiles, axis=1), [cv2.IMWRITE_JPEG_QUALITY, 86])
        make_bev(T, c, outdir / f"{cid}_bev.png")
        done.append(cid)
    return done


def render_set(cands: list, outdir: Path, prefix: str = "c") -> None:
    """For every candidate: <id>_cam.jpg (three crops) and <id>_bev.png."""
    by = {}
    for c in cands:
        by.setdefault(c["trace"], []).append(c)
    for trace, cs in by.items():
        done = render_trace(trace, cs, outdir)
        for c in cs:
            if c["id"] not in done:
                print(c["id"], "does not project into the camera", flush=True)
        print(trace, len(cs), "rendered", flush=True)


def cmd_sheet(a) -> None:
    """Number the shortlist, render every candidate to the scratch folder and build one contact sheet per category (camera strip + BEV, small)."""
    import cv2
    sl = json.load(open(OUT / "shortlist.json"))
    if a.only:
        sl = {k: v for k, v in sl.items() if k in a.only}
    sd = OUT / a.tag
    sd.mkdir(parents=True, exist_ok=True)
    cands = []
    for cid, v in sl.items():
        for k, f in enumerate(v["picked"]):
            f["id"] = f"{cid}_{k}"
            f["category"] = cid
            cands.append(f)
    render_set(cands, sd / "all")
    for cid, v in sl.items():
        tiles = []
        for f in v["picked"]:
            p1, p2 = sd / "all" / f"{f['id']}_cam.jpg", sd / "all" / f"{f['id']}_bev.png"
            if not p1.exists():
                continue
            cam_, bev = cv2.imread(str(p1)), cv2.imread(str(p2))
            bev = cv2.resize(bev, (cam_.shape[0], cam_.shape[0]))
            tile = np.concatenate([cam_, bev], axis=1)
            cv2.putText(tile, f["id"], (6, tile.shape[0] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2, cv2.LINE_AA)
            tiles.append(cv2.resize(tile, None, fx=0.62, fy=0.62, interpolation=cv2.INTER_AREA))
        for k in range(0, len(tiles), 4):
            cv2.imwrite(str(sd / f"sheet_{cid}_{k // 4}.jpg"), np.concatenate(tiles[k:k + 4], axis=0), [cv2.IMWRITE_JPEG_QUALITY, 80])
    json.dump(cands, open(sd / "numbered.json", "w"))
    print("sheets ->", sd)



def cmd_pool(a) -> None:
    from detect.motion_labels import strata_config
    cfg, sha = strata_config()
    feats = []
    for t in TRACES:
        f = pool_trace(t, cfg)
        print(t, len(f), "tracks", flush=True)
        feats += f
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump({"strata_config_sha256": sha, "tracks": len(feats)}, open(OUT / "pool_meta.json", "w"))
    if a.exclude_chosen:                                  # a new draw must not reuse a scene of the cards (same trace, within 15 rows)
        taken = [(c["trace"], c["row"]) for c in json.load(open(DOC / "chosen.json"))]
        feats = [f for f in feats if all(f["trace"] != t or abs(f["row"] - r) > 15 for t, r in taken)]
    sl = shortlist(feats, a.per_cat, seed=a.seed)
    json.dump(sl, open(OUT / "shortlist.json", "w"))
    for cid, v in sl.items():
        print(f"{cid:16s} eligible {v['eligible']:6d}  shortlisted {len(v['picked'])}")


# ---------------------------------------------------------------- final sheet

GROUPS = [("clear moving", "Clear moving"), ("clear stopped", "Clear stopped"), ("trap", "Traps")]


def cmd_render(a) -> None:
    CAND_ = DOC / ("gold" if a.set == "gold" else "candidates")
    chosen = json.load(open(DOC / ("gold_chosen.json" if a.set == "gold" else "chosen.json")))
    if not a.html_only:
        render_set(chosen, CAND_)
    for c in chosen:
        c["time_s"] = None
    for tr in {c["trace"] for c in chosen}:
        lts = np.load(Path(DATA) / "cache/lidar_bev/clean" / tr / "lidar_ts.npy")
        for c in chosen:
            if c["trace"] == tr:
                c["time_s"] = round(float(lts[c["row"]] - lts[0]), 1)
    json.dump(chosen, open(CAND_ / "candidates.json", "w"), indent=1)
    pilot = json.load(open(CAND_ / "pilot.json")) if (CAND_ / "pilot.json").exists() else None
    (CAND_ / "index.html").write_text(html_page(chosen, pilot, gold=a.set == "gold"))
    print(len(chosen), "candidates ->", CAND_)


def esc(x) -> str:
    return str(x).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def html_page(chosen: list, pilot: dict | None, gold: bool = False) -> str:
    cards = {g: [] for g, _ in GROUPS} if not gold else {"gold": []}
    cat_desc = {c[0]: c for c in CATEGORIES}
    for c in chosen:
        cat = cat_desc[c["category"]]
        pil = ""
        if pilot:
            rows = []
            for model, res in pilot["models"].items():
                for k, r in enumerate(res["runs"]):
                    got = r.get(c["id"], {}).get("answer", "?")
                    ok = "ok" if got == c["proposed"] else "no"
                    rows.append(f'<span class="ans {ok}">{esc(model)}#{k + 1}: {esc(got)}</span>')
            pil = '<div class="pilot">' + " ".join(rows) + "</div>"
        spd = "none" if c["speed"] is None else f"{c['speed']:.2f} m/s"
        cards["gold" if gold else cat[1]].append(f"""
<article class="card" id="{c['id']}">
  <header><span class="cid">{c['id']}</span><span class="cat">{esc(c['orig_id'] if gold else cat[0])}</span><span class="prop {c['proposed']}">proposed: {c['proposed']}</span></header>
  <img class="cam" src="{c['id']}_cam.jpg" alt="camera crops at t-1 s, t, t+1 s of {c['id']}" loading="lazy">
  <div class="row">
    <img class="bev" src="{c['id']}_bev.png" alt="ego-compensated BEV track of {c['id']}" loading="lazy">
    <div class="meta">
      <p class="why">{esc(c['reason'])}</p>
      {pil}
      <p class="small">Source: {esc(c['trace'])}, row {c['row']} (t = {c['time_s']} s into the trace; shown rows {c['row'] - HALF}, {c['row']}, {c['row'] + HALF}; row % 4 = 2, so none is a v3.1 test or validation row, and none holds a det-v1 item).</p>
      <p class="small hide">For Po-Lin and main only, never shown to labellers: automatic track = {esc(c['auto'])}, speed {spd}, {c['n']} samples, class {esc(c['cls'])}, range {c['range']:.1f} m, world displacement {c['world_disp']:.2f} m, displacement in the sensor frame {c['rel_disp']:.2f} m, rig speed {c['ego_speed']:.2f} m/s, rig yaw change {c['ego_dyaw_deg']:+.0f} deg, neighbours within 2.5 m: {c['crowd']}, box yaw span {c['yaw_span_deg']:.0f} deg.</p>
    </div>
  </div>
</article>""")
    counts = {}
    for c in chosen:
        counts.setdefault(c["category"], []).append(c["proposed"])
    toc = "".join(f"<tr><td>{esc(cat_desc[k][0])}</td><td>{esc(cat_desc[k][3])}</td><td>{len(v)}</td><td>{esc(cat_desc[k][2])}</td></tr>" for k, v in counts.items())
    body = "".join(f'<h2>{esc(label)}</h2><div class="grid">{"".join(cards[g])}</div>' for g, label in (GROUPS if not gold else [("gold", "Gold-gate items: proposed answers for Po-Lin to confirm")]))
    note = ""
    if pilot:
        note = "<p>Claude pilot per card: green = same as the proposed answer, red = different. Draft rubric prompt, camera crops and BEV track only (no radar, no Doppler, no automatic speed). Totals in <code>pilot.json</code> and <code>README.md</code>.</p>"
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{"Motion rubric gold items" if gold else "Motion rubric candidates"}</title>
<style>
:root{{--bg:#f6f5f2;--fg:#1d1f24;--mut:#5d636e;--card:#fff;--line:#d8d6cf;--moving:#1f7a46;--stopped:#8a5a00;--unsure:#555;--ignore:#6b3fa0;--ok:#1f7a46;--no:#b3261e}}
@media (prefers-color-scheme:dark){{:root{{--bg:#14161a;--fg:#e8e9ec;--mut:#9aa0ab;--card:#1d2026;--line:#323741;--moving:#5ccb8a;--stopped:#e0b04a;--unsure:#b5b9c2;--ignore:#c39bf0;--ok:#5ccb8a;--no:#ff8a80}}}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--fg);font:15px/1.45 system-ui,sans-serif;padding:24px max(16px,env(safe-area-inset-right)) 48px max(16px,env(safe-area-inset-left))}}
main{{max-width:1180px;margin:0 auto}}h1{{font-size:26px;margin:0 0 4px}}h2{{margin:34px 0 10px;font-size:19px;border-bottom:1px solid var(--line);padding-bottom:4px}}
p{{max-width:75ch}}table{{border-collapse:collapse;font-size:13px;margin:8px 0}}td,th{{border:1px solid var(--line);padding:3px 8px;text-align:left}}
.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(100%,560px),1fr));gap:14px}}
.card{{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:10px;min-width:0}}
.card header{{display:flex;gap:8px;align-items:baseline;flex-wrap:wrap;margin-bottom:6px}}.cid{{font:700 15px ui-monospace,monospace}}.cat{{color:var(--mut);font-size:12.5px}}
.prop{{margin-left:auto;font-weight:700;font-size:13px}}.prop.moving{{color:var(--moving)}}.prop.stopped{{color:var(--stopped)}}.prop.unsure{{color:var(--unsure)}}.prop.ignore{{color:var(--ignore)}}
.cam{{width:100%;height:auto;display:block;border-radius:4px}}.row{{display:flex;gap:10px;margin-top:8px;flex-wrap:wrap}}.bev{{width:min(100%,250px);height:auto;border-radius:4px}}.meta{{flex:1;min-width:200px}}
.why{{margin:0 0 6px}}.small{{font-size:11.5px;color:var(--mut);margin:4px 0}}.hide{{opacity:.85}}
.pilot{{display:flex;gap:6px;flex-wrap:wrap;margin:4px 0}}.ans{{font-size:12px;border:1px solid var(--line);border-radius:10px;padding:1px 8px}}.ans.ok{{color:var(--ok);border-color:var(--ok)}}.ans.no{{color:var(--no);border-color:var(--no)}}
code{{font-size:12.5px}}
</style></head><body><main>
<h1>{"Motion rubric: gold-gate items to confirm" if gold else "Motion rubric: candidate examples"}</h1>
{"<p>Ten items with a certain answer for Yihao's gold gate (pass bar 9 of 10), none of them one of the 29 cards and none in any det-v1 set. Please confirm or change each proposed answer; nothing goes to Yihao before that. The rubric: <code>rubric.md</code>.</p>" if gold else ""}
<p>{len(chosen)} candidates for the moving / stopped / unsure rubric (Protocol det-v1 motion pass, v5). Each card: camera crops at t-1 s, t and t+1 s (one fixed window, the track's own teacher box in yellow) and the ego-compensated BEV track (forward up, 1 m grid, dots every 0.2 s, rig path in green, LiDAR cells of the three frames in gray as static context). The proposed answer is mine (Claude Code), with a one-line reason; Po-Lin picks.</p>
<table><tr><th>category</th><th>what it tests</th><th>cards</th><th>proposed</th></tr>{toc}</table>
{note}
{body}
</main></body></html>
"""


# ---------------------------------------------------------------- Claude pilot

PILOT_PROMPT = """You label whether one object was moving or stopped, from a short clip. The object is the one inside the yellow box.

You get two images for the object:
1. Camera crops at t-1 s, t and t+1 s (left to right), one fixed window, the yellow box drawn where a detector put it at that time. The camera is carried by a person or a bike, so the camera itself moves and turns: an object that stays at the same place in the image may be moving with the camera, and an object that sweeps across the image may be standing still while the camera turns. A frame with a red "no teacher box" note has no yellow box; that says nothing about the object's motion.
2. A top-down map in the camera's frame at t (ego-compensated: the camera's own motion is removed). Forward is up, the grid lines are 1 m apart, the yellow dots are the object's positions every 0.2 s over the 2 s, the yellow rectangles are its footprint at t-1 s, t and t+1 s, the green line is the camera's path, and the gray cells are LiDAR returns of the static scene from the three frames.

Judge the object's displacement over the 2 s against the static background (buildings, the road, parked cars, poles) and against the 1 m grid of the map, never against its position in the image.
- The object moved 1.2 m or more over the 2 s: answer "moving".
- It moved 0.6 m or less: answer "stopped" (standing, waiting, turning in place, waving, holding a bike, parked, stopped at a light).
- In between, or you cannot tell (occluded for part of the window, a crowd where the box may have jumped to another person, too few frames): answer "unsure".
- When in doubt, answer "unsure".
- If the object is a person sitting or standing inside a vehicle (a car, a bus, a van), answer "ignore".

Reply with one JSON object and nothing else: {"answer": "moving" | "stopped" | "unsure" | "ignore", "displacement_m": <your estimate of the object's displacement over the 2 s in metres, or null>, "reason": "<one sentence>"}"""

PRICE = {"claude-opus-5-5": (4.0, 20.0), "claude-fable-5-1": (10.0, 50.0)}       # USD per M tokens, shared/models.md of the claude-api skill (11/11)
KEY_FILE = Path.home() / ".config/anthropic/api_key"


def _client():
    import anthropic
    key = KEY_FILE.read_text().strip()
    assert key, f"{KEY_FILE} is empty"
    return anthropic.Anthropic(api_key=key)


def _image_block(path: Path, media: str) -> dict:
    import base64
    return {"type": "image", "source": {"type": "base64", "media_type": media, "data": base64.b64encode(path.read_bytes()).decode()}}


def parse_answer(text: str) -> dict:
    """The first JSON object in the reply; answer is one of the four words or '?'."""
    i = text.find("{")
    j = text.rfind("}")
    try:
        d = json.loads(text[i:j + 1])
    except (ValueError, TypeError):
        return {"answer": "?", "raw": text[:300]}
    a = str(d.get("answer", "?")).strip().lower()
    return {"answer": a if a in ("moving", "stopped", "unsure", "ignore") else "?", "displacement_m": d.get("displacement_m"), "reason": d.get("reason")}


def ask(cl, model: str, cid: str, max_tokens: int = 6000) -> tuple:
    """One plain call on one candidate: the prompt text, the camera crops, the BEV track. -> (parsed answer, raw text, input tokens, output tokens)."""
    content = [{"type": "text", "text": PILOT_PROMPT},
               {"type": "text", "text": "Camera crops (t-1 s, t, t+1 s):"}, _image_block(CAND / f"{cid}_cam.jpg", "image/jpeg"),
               {"type": "text", "text": "Top-down map:"}, _image_block(CAND / f"{cid}_bev.png", "image/png")]
    m = cl.messages.create(model=model, max_tokens=max_tokens, output_config={"effort": "medium"}, messages=[{"role": "user", "content": content}])
    text = "\n".join(b.text for b in m.content if b.type == "text")
    return parse_answer(text), text, m.usage.input_tokens, m.usage.output_tokens


def cmd_pilot(a) -> None:
    chosen = json.load(open(CAND / "candidates.json"))
    cl = _client()
    t, _, ti, to = ask_text_only(cl, a.models[0].split(':')[0])                                 # one tiny call first: an auth error stops here
    print(f"auth test ok ({a.models[0].split(':')[0]}: {ti} in, {to} out tokens)", flush=True)
    out = json.load(open(CAND / "pilot.json")) if (CAND / "pilot.json").exists() else {"prompt": PILOT_PROMPT, "models": {}}
    raw_dir = CAND / "pilot_raw"
    raw_dir.mkdir(exist_ok=True)
    for model, runs in ((m.split(":")[0], int(m.split(":")[1]) if ":" in m else 1) for m in a.models):
        res = out["models"].setdefault(model, {"runs": [], "usd": 0.0, "tokens_in": 0, "tokens_out": 0})
        for k in range(len(res["runs"]), runs):
            from concurrent.futures import ThreadPoolExecutor

            def one(c, model=model, k=k):
                ans, text, ti, to = ask(cl, model, c["id"])
                (raw_dir / f"{model}_run{k + 1}_{c['id']}.txt").write_text(text)
                return c, ans, ti, to
            run = {}
            with ThreadPoolExecutor(max_workers=a.workers) as ex:
                for c, ans, ti, to in ex.map(one, chosen):
                    run[c["id"]] = ans
                    res["tokens_in"] += ti
                    res["tokens_out"] += to
                    res["usd"] = round(res["tokens_in"] * PRICE[model][0] / 1e6 + res["tokens_out"] * PRICE[model][1] / 1e6, 4)
                    print(model, k + 1, c["id"], c["proposed"], "->", ans["answer"], f"(${res['usd']:.3f})", flush=True)
            res["runs"].append(run)
            json.dump(out, open(CAND / "pilot.json", "w"), indent=1)
    print("PILOT DONE", {m: v["usd"] for m, v in out["models"].items()})


def ask_text_only(cl, model: str) -> tuple:
    m = cl.messages.create(model=model, max_tokens=300, output_config={"effort": "low"}, messages=[{"role": "user", "content": "Reply with the single word: ready"}])
    return "", "", m.usage.input_tokens, m.usage.output_tokens


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=["pool", "sheet", "render", "pilot"])
    ap.add_argument("--per-cat", type=int, default=8)
    ap.add_argument("--seed", type=int, default=11, help="pool: shortlist seed")
    ap.add_argument("--exclude-chosen", action="store_true", help="pool: drop tracks within 15 rows of a chosen card")
    ap.add_argument("--set", choices=["cards", "gold"], default="cards", help="render: which set")
    ap.add_argument("--only", nargs="*", default=None, help="sheet: categories to render")
    ap.add_argument("--tag", default="sheets", help="sheet: folder under the results folder")
    ap.add_argument("--html-only", action="store_true", help="render: rebuild index.html and candidates.json without re-rendering the images")
    ap.add_argument("--workers", type=int, default=4, help="pilot: concurrent calls")
    ap.add_argument("--models", nargs="+", default=["claude-opus-5-5:2", "claude-fable-5-1:1"], help="pilot: model[:runs]")
    a = ap.parse_args()
    {"pool": cmd_pool, "sheet": cmd_sheet, "render": cmd_render, "pilot": cmd_pilot}[a.cmd](a)


if __name__ == "__main__":
    main()
