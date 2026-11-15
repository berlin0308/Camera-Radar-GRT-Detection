"""det-v1 step A5 frame audit, GT completeness (docs/designs/detection-protocol.md §3.6.2). CPU only.

  page   the 60 frames of work/audit/frame_sample.json, each as the full fisheye frame and a BEV of the scored region with every final GT
         box (yellow = pedestrian, blue = vehicle) and ignore region (magenta) drawn. Po-Lin counts the people and vehicles in the scored
         region that have no box or region. Final labels as freeze assigns them: Claude's accepted / agreed answers plus Po-Lin's queue
         labels (--human), with Amendment 5's long-box plan (work/long_vru_fix.json) applied. One frame per JSON shard
         (~0.5 MB), so the page opens on the current frame only. Answers go to the page's `frames` collection:
         {missed_vru, missed_vehicle, note, ts, order}.
  score  snapshot Po-Lin's answers (an ArtifactData `frames` export dir) -> work/audit/frame_labels.json, and report missed objects per
         frame and GT recall = boxed / (boxed + missed) per class with Wilson 95 % intervals -> work/audit/frame_result.json. "Boxed" =
         counted GT boxes of the class inside the scored region (as drawn); a variant also counts the class's ignore regions as covered
         objects (an upper bound: an ignore region need not hold an object). No bar (§3.6.2): a disclosed limit. Skipped frames are left out.

  IQ1M_DATA=.../data_s4 python detect/gt_frame_audit.py page --human work/human/queue_labels.json --out <dir>
  IQ1M_DATA=.../data_s4 python detect/gt_frame_audit.py score --human work/human/queue_labels.json --labels <export>/frames
"""
import argparse
import base64
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402

from detect import gt_build as GB  # noqa: E402
from eval import det_score as S  # noqa: E402
from iq1m_paths import DATA  # noqa: E402

AUD = GB.WORK / "audit"
STAGE = DATA / "cache/det3d/openbox_pilot_in"
BGR = {"vru": (0, 220, 255), "vehicle": (255, 170, 30), "ignore": (230, 60, 230), "region": (90, 200, 90)}
BEV_PX_M = 22.0


def frame_id(trace: str, row: int) -> str:
    return f"{trace.split('/')[1]}-{row}"


def frame_truths(recs: list, rows: dict) -> dict:
    """{(trace, row): [(Truth, record)]} after dedup, S0, for the given rows (trace -> rows)."""
    out = {(t, int(r)): ([], []) for t, rs in rows.items() for r in rs}
    for b in recs:
        k = (b["trace"], b["row"])
        if k in out:
            for tr in GB.state(b, b["final"]):
                out[k][0].append(tr)
                out[k][1].append(b)
    res = {}
    for k, (ts, rs) in out.items():
        rec_of = {id(t): b for t, b in zip(ts, rs)}
        res[k] = [(t, rec_of[id(t)]) for t in GB.dedup(ts, rs)]
    return res


def region_lines(lh: float) -> list:
    """The scored region's edges on the ground (z = -lidar height): two azimuth edges and the range arc, as 3D polylines."""
    rg = GB.CFG["region"]
    rmax = rg["r_max_m"]
    out = []
    for a in (rg["az_min_deg"], rg["az_max_deg"]):
        th = -math.radians(a)                                # az = -degrees(atan2(y, x))
        r = np.linspace(0.8, rmax, 40)
        out.append(np.stack([r * math.cos(th), r * math.sin(th), np.full_like(r, -lh)], 1))
    th = -np.radians(np.linspace(rg["az_min_deg"], rg["az_max_deg"], 80))
    out.append(np.stack([rmax * np.cos(th), rmax * np.sin(th), np.full_like(th, -lh)], 1))
    return out


def camera_view(img: np.ndarray, cam, pairs: list, lh: float) -> np.ndarray:
    import cv2
    from detect.gt_views import box_polylines, drawn
    out = img.copy()
    for ln in region_lines(lh):
        uv, ok = cam.pixels(ln)
        if ok.sum() >= 2:
            cv2.polylines(out, [uv[ok].round().astype(np.int32)], False, BGR["region"], 2, cv2.LINE_AA)
    for t, b in sorted(pairs, key=lambda p: p[0].kind == "counted"):           # counted boxes drawn last, on top
        col = BGR[t.group] if t.kind == "counted" else BGR["ignore"]
        lines = box_polylines(cam, drawn(b, lh))
        for ln in lines:
            cv2.polylines(out, [ln.round().astype(np.int32)], False, col, 2 if t.kind == "counted" else 1, cv2.LINE_AA)
    return out


def bev_view(trace: str, row: int, pairs: list, pts_xy: np.ndarray | None = None) -> np.ndarray:
    """The scored region from above, sensor at the bottom centre, forward = up, left = left. The background is the GT BEV grid of the
    frame, or pts_xy (LiDAR-frame x, y points) when given: real-world captures draw their own staged height band (realworld/det_views.py)."""
    import cv2
    from eval.figures import N_AZ, RES
    from scoreboard.defs import gt_frame
    rg = GB.CFG["region"]
    rmax, f = rg["r_max_m"], BEV_PX_M
    half = rmax * math.sin(math.radians(max(-rg["az_min_deg"], rg["az_max_deg"])))
    W, H = int(2 * half * f) + 40, int(rmax * f) + 40

    def px(x, y):
        return np.stack([W / 2 - np.asarray(y) * f, H - 20 - np.asarray(x) * f], -1)
    out = np.full((H, W, 3), 22, np.uint8)
    for r in range(5, int(rmax) + 1, 5):
        cv2.ellipse(out, tuple(px(0, 0).astype(int)), (int(r * f), int(r * f)), 0, 180, 360, (55, 55, 55), 1, cv2.LINE_AA)
        cv2.putText(out, f"{r} m", tuple((px(r, 0) + [4, 12]).astype(int)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (120, 120, 120), 1, cv2.LINE_AA)
    if pts_xy is None:
        ia, ir = np.nonzero(gt_frame(trace, row))
        az = np.radians(-np.linspace(-90, 90, N_AZ)[ia])
        rr = (ir + 0.5) * RES
        p = px(rr * np.cos(az), rr * np.sin(az)).astype(int)
    else:
        p = px(pts_xy[:, 0].astype(float), pts_xy[:, 1].astype(float)).astype(int)
    m = (p[:, 0] >= 0) & (p[:, 0] < W) & (p[:, 1] >= 0) & (p[:, 1] < H)
    out[p[m, 1], p[m, 0]] = (225, 225, 225)
    for a in (rg["az_min_deg"], rg["az_max_deg"]):
        th = -math.radians(a)
        cv2.line(out, tuple(px(0, 0).astype(int)), tuple(px(rmax * math.cos(th), rmax * math.sin(th)).astype(int)), BGR["region"], 1, cv2.LINE_AA)
    th = -np.radians(np.linspace(rg["az_min_deg"], rg["az_max_deg"], 80))
    cv2.polylines(out, [px(rmax * np.cos(th), rmax * np.sin(th)).astype(np.int32)], False, BGR["region"], 1, cv2.LINE_AA)
    rad = S.radii()
    for t, _ in sorted(pairs, key=lambda q: q[0].kind == "counted"):
        if t.kind == "ignore" and t.group == "vru":
            cv2.circle(out, tuple(px(t.x, t.y).astype(int)), int(rad["vru"] * f), BGR["ignore"], 1, cv2.LINE_AA)
            continue
        grow = rad["vehicle"] * 2 if t.kind == "ignore" else 0.0                # vehicle ignore region: footprint + 2.5 m
        c, s = math.cos(t.yaw), math.sin(t.yaw)
        L, Wd = max(t.l, 0.3) + grow, max(t.w, 0.3) + grow
        cs = [(t.x + dl * L / 2 * c - dw * Wd / 2 * s, t.y + dl * L / 2 * s + dw * Wd / 2 * c) for dl, dw in ((1, 1), (1, -1), (-1, -1), (-1, 1))]
        q = px([a for a, _ in cs], [b for _, b in cs]).astype(np.int32)
        col = BGR[t.group] if t.kind == "counted" else BGR["ignore"]
        cv2.polylines(out, [q], True, col, 2 if t.kind == "counted" else 1, cv2.LINE_AA)
    cv2.putText(out, "sensor", tuple((px(0, 0) + [-24, 14]).astype(int)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (120, 200, 120), 1, cv2.LINE_AA)
    return out


def cmd_page(a) -> None:
    import cv2
    from detect.camera_labels import LabelCamera
    from detect.gt_review_page import build
    from detect.head_v3 import teacher_path
    from fusion.dev_split import refuse_final
    smp = json.load(open(AUD / "frame_sample.json"))["frames"]
    for t in smp:
        refuse_final(t)
    human = json.load(open(a.human)) if a.human else {}
    assert human, "Po-Lin's queue labels are needed (--human): the final boxes include them"
    recs, claude = GB.load_work()
    inq = set(json.load(open(GB.WORK / "queue.json"))["items"])
    from detect.gt_longbox import apply, load_plan
    GB.assign_final(recs, claude, GB.second_routing(), human, inq)
    n_fix = apply(recs, load_plan(GB.WORK / "long_vru_fix.json"))      # Amendment 5, after routing, as freeze applies it
    pairs = frame_truths(recs, smp)
    keys = [(t, int(r)) for t in smp for r in smp[t]]
    keys = [keys[j] for j in np.random.default_rng(GB.CFG["audit"]["seed"] + 2000).permutation(len(keys))]
    out = Path(a.out)
    (out / "data").mkdir(parents=True, exist_ok=True)
    cam = LabelCamera()
    lh = {t: json.load(open(teacher_path(t).parent / "meta.json"))["lidar_height_m"] for t in smp}
    items, key_out = [], {}
    for k, (t, r) in enumerate(keys):
        img = cv2.imread(str(STAGE / t / f"{r:05d}.jpg"))
        assert img is not None, (t, r)
        P = pairs[(t, r)]
        enc = lambda im, q: "data:image/jpeg;base64," + base64.b64encode(cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, q])[1].tobytes()).decode()
        fid = frame_id(t, r)
        (out / "data" / f"shard_{k:03d}.json").write_text(json.dumps({fid: {"cam": enc(camera_view(img, cam, P, lh[t]), 80), "bev": enc(bev_view(t, r, P), 88)}}))
        n = defaultdict(int)
        for tr, _ in P:
            if S.in_region(tr.x, tr.y):
                n[(tr.group, tr.kind)] += 1
        items.append({"id": fid, "shard": f"{k:03d}", "trace": t, "row": r,
                      "n": {"vru": n[("vru", "counted")], "vehicle": n[("vehicle", "counted")], "ignore": n[("vru", "ignore")] + n[("vehicle", "ignore")]}})
        key_out[fid] = {"trace": t, "row": r}
    page = (REPO / "detect/gt_frame_audit_page.html").read_text()
    cfg = {"title": "Frame Audit A5", "collection": "frames", "shardPath": "data/shard_{k}.json",
           "sub": f"{len(items)} frames from fifth, shadyside.central and ptbreeze. Count the people and vehicles inside the green region "
                  "that have no box and no magenta region."}
    for k_ in ("/*__TITLE__*/", "/*__CONFIG__*/{}", "/*__DATA__*/[]"):
        assert page.count(k_) == 1, k_
    page = page.replace("/*__TITLE__*/", cfg["title"]).replace("/*__CONFIG__*/{}", json.dumps(cfg)).replace("/*__DATA__*/[]", json.dumps(items, separators=(",", ":")))
    (out / "index.html").write_text(page)
    json.dump({"frames": key_out, "human_sha256": GB.sha(Path(a.human)),
               "long_vru_fix_sha256": GB.sha(GB.WORK / "long_vru_fix.json"), "long_boxes_fixed": n_fix}, open(AUD / "frame_page_key.json", "w"), indent=1)
    print(out / "index.html", len(items), "frames;", sum(i["n"]["vru"] for i in items), "pedestrian boxes,",
          sum(i["n"]["vehicle"] for i in items), "vehicle boxes,", sum(i["n"]["ignore"] for i in items), "ignore regions in the region")


def recall(boxed: dict, missed: dict) -> dict:
    """Per class -> {boxed, missed, recall, wilson95}."""
    from detect.gt_audit import wilson
    out = {}
    for g in ("vru", "vehicle"):
        b, m = boxed[g], missed[g]
        out[g] = {"boxed": b, "missed": m, "recall": b / (b + m) if b + m else None, "wilson95": wilson(b, b + m)}
    return out


def cmd_score(a) -> None:
    from detect.gt_audit import labels_from_dir
    from detect.gt_longbox import apply, load_plan
    ans = labels_from_dir(Path(a.labels))
    key = json.load(open(AUD / "frame_page_key.json"))
    assert set(ans) <= set(key["frames"]), sorted(set(ans) - set(key["frames"]))[:5]
    assert key["human_sha256"] == GB.sha(Path(a.human)) and key["long_vru_fix_sha256"] == GB.sha(GB.WORK / "long_vru_fix.json"), \
        "the page was built from other queue labels or another long-box plan"
    json.dump(ans, open(AUD / "frame_labels.json", "w"), indent=1)
    smp = json.load(open(AUD / "frame_sample.json"))["frames"]
    recs, claude = GB.load_work()
    GB.assign_final(recs, claude, GB.second_routing(), json.load(open(a.human)), set(json.load(open(GB.WORK / "queue.json"))["items"]))
    apply(recs, load_plan(GB.WORK / "long_vru_fix.json"))
    pairs = frame_truths(recs, smp)
    boxed, covered, missed, per = defaultdict(int), defaultdict(int), defaultdict(int), {}
    for fid, k in key["frames"].items():
        x = ans.get(fid, {})
        if "missed_vru" not in x:
            continue
        P = [t for t, _ in pairs[(k["trace"], k["row"])] if S.in_region(t.x, t.y)]
        for g in ("vru", "vehicle"):
            nb = sum(t.group == g and t.kind == "counted" for t in P)
            boxed[g] += nb
            covered[g] += nb + sum(t.group == g and t.kind == "ignore" for t in P)
        missed["vru"] += int(x["missed_vru"])
        missed["vehicle"] += int(x["missed_vehicle"])
        per[fid] = {"missed_vru": int(x["missed_vru"]), "missed_vehicle": int(x["missed_vehicle"]), "note": x.get("note", "")}
    res = {"frames": len(per), "skipped": len(key["frames"]) - len(per),
           "missed_per_frame": {g: missed[g] / len(per) for g in ("vru", "vehicle")} if per else None,
           "recall": recall(boxed, missed), "recall_with_ignore_regions": recall(covered, missed),
           "labels_sha256": GB.sha(AUD / "frame_labels.json"), "per_frame": per}
    json.dump(res, open(AUD / "frame_result.json", "w"), indent=1)
    print(f"{res['frames']} frames ({res['skipped']} skipped); missed per frame {res['missed_per_frame']}")
    for nm in ("recall", "recall_with_ignore_regions"):
        for g, r in res[nm].items():
            lo, hi = r["wilson95"]
            print(f"  {nm:27s} {g:8s} boxed {r['boxed']:3d} missed {r['missed']:3d} recall {r['recall']} [{lo:.2f}, {hi:.2f}]")
    print("  notes:", {f: v["note"] for f, v in per.items() if v["note"]})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=["page", "score"])
    ap.add_argument("--human", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--labels", default=None)
    a = ap.parse_args()
    {"page": cmd_page, "score": cmd_score}[a.cmd](a)


if __name__ == "__main__":
    main()
