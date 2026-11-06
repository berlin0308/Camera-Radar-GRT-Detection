"""EXPLORATORY: example frames and numbers of the camera-semantics detection pilot (branch explore/detection-semantics), for the Notebook.

  IQ1M_DATA=<sweep root> IQ1M_STRIDE=4 JAXTYPING_DISABLE=1 python scripts/detsem_extract.py --explore <explore worktree> --out <new folder>

Runs the pilot's own scoring code from the explore worktree (read only: its candidates, NMS, top-K budget, teacher loader, ignore rules and
crop geometry), so the boxes drawn are the boxes the pilot scored. Writes <out>/detsem.json and one camera crop PNG per example; nothing
else. Stored outputs only, CPU, development folds only (the pilot's loaders refuse final folds).

Example rules, fixed before any frame was looked at; each draws one item with numpy seed 0 from its pool and records the pool size:
  gain     test (outdoor/fifth): a counted teacher pedestrian box within 10 m, h >= 1 m, matched by H2x s0's top-K and not by H0x s0's.
  miss     test: the same kind of box, matched by neither.
  copy     validation: a teacher box from the teacher hand sample (H-T) rated `not`, matched by H3x s0's top-K and not by H2x s0's.
  wrong    validation: a box from the H-1 sample, stratum `gained` for H2, rated `not` (one of H2's few wrong gains).
Top-K, NMS and K are the pilot's: test K = counted pedestrian boxes within 10 m (K_counted), validation K = the H-1 / Stage 2 sample's K.
"""
import argparse
import json
import os
import sys
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--explore", required=True, help="the explore/detection-semantics worktree (read only)")
    ap.add_argument("--out", required=True, help="a new folder")
    a = ap.parse_args()
    if os.environ.get("IQ1M_STRIDE") != "4" or not os.environ.get("IQ1M_DATA"):
        raise SystemExit("set IQ1M_DATA to the sweep root and IQ1M_STRIDE=4, as the pilot ran")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    sys.path.insert(0, str(Path(a.explore).resolve()))

    import cv2
    import numpy as np

    from detect import hand_items as HI
    from detect.camera_labels import LabelCamera
    from detect.head_v3 import teacher_path
    from eval import det_semantics_score as S
    from eval import det_semantics_stage1 as T
    from iq1m_paths import DATA

    rl = T.rules()
    designs = Path(a.explore) / "docs/designs"
    res: dict = {"explore_commit": os.popen(f"git -C {a.explore} rev-parse --short HEAD").read().strip(), "rules": rl, "examples": {}}

    def frame_dump(bench, key, runs, K):
        t, r = key
        boxes = bench.fr.truth[t].get(r, [])
        ign = S.ignore_mask(boxes, "ignore", rl)
        tops = {run: T.top_k(bench.candidates(run), K).get(key, []) for run in runs}
        return {"trace": t, "row": int(r), "split": bench.split, "K": int(K),
                "teacher": [{"group": b.group, "x": b.x, "y": b.y, "l": b.l, "w": b.w, "yaw": b.yaw, "h": b.h, "ignored": bool(i), "in_vehicle": b.in_vehicle} for b, i in zip(boxes, ign)],
                "top_k": {run: [{"score": float(c[1]), "x": float(c[2]), "y": float(c[3])} for c in v] for run, v in tops.items()}}

    def hit(top, x, y):
        return bool(top) and float(np.hypot(np.array([c[2] for c in top]) - x, np.array([c[3] for c in top]) - y).min()) < 1.0

    # test: gain and miss
    xt = T.Bench("test", "h0x_s0", rl, "h0x_s0")
    Kt = T.K_counted(xt)
    runs_t = ["h0x_s0", "h2x_s0", "h3x_s0"]
    top_t = {run: T.top_k(xt.candidates(run), Kt) for run in runs_t}
    pool = {"gain": [], "miss": []}
    for k, _, b in T.teacher_ped(xt.fr):
        if b.h < 1.0 or S.ignore_mask([b], "ignore", rl)[0]:
            continue
        h0, h2 = hit(top_t["h0x_s0"].get(k, []), b.x, b.y), hit(top_t["h2x_s0"].get(k, []), b.x, b.y)
        if h2 and not h0:
            pool["gain"].append((k, b))
        elif not h2 and not h0:
            pool["miss"].append((k, b))
    for name in ("gain", "miss"):
        k, b = pool[name][int(np.random.default_rng(0).integers(len(pool[name])))]
        res["examples"][name] = {**frame_dump(xt, k, runs_t, Kt), "target": {"x": b.x, "y": b.y, "h": b.h, "source": "teacher box"}, "pool": len(pool[name])}

    # validation: copy (H-T rated not, H3 hits, H2 misses) and wrong (H-1 gained by H2, rated not)
    xv = T.Bench("xval", "h0x_s0", rl, "h0x_s0")
    Kv = int(json.load(open(HI.HAND / "h2s/key.json"))["K"])
    runs_v = ["h0x_s0", "h2x_s0", "h3x_s0"]
    top_v = {run: T.top_k(xv.candidates(run), Kv) for run in runs_v}

    def rated(name):
        key = json.load(open(HI.HAND / name / "key.json"))
        lab = json.load(open(HI.HAND / name / "ratings.json"))
        items = {it["id"]: it for it in json.load(open(HI.HAND / name / "items.json"))}
        return key, lab, items
    kht, rht, iht = rated("ht")
    copy = [iht[i] for i, v in kht["items"].items() if v["sources"][0]["stratum"] != "moved" and rht[i] == "not"
            and hit(top_v["h3x_s0"].get((iht[i]["trace"], iht[i]["row"]), []), iht[i]["x"], iht[i]["y"])
            and not hit(top_v["h2x_s0"].get((iht[i]["trace"], iht[i]["row"]), []), iht[i]["x"], iht[i]["y"])]
    k1, r1, i1 = rated("h1")
    wrong = [i1[i] for i, v in k1["items"].items() if any(s["stratum"] == "gained" and s.get("arm") == "h2" for s in v["sources"]) and r1.get(i) == "not"]
    for name, items, lab in (("copy", copy, "rated `not` in the teacher hand sample (H-T)"), ("wrong", wrong, "H2 gained box rated `not` (H-1)")):
        it = items[int(np.random.default_rng(0).integers(len(items)))]
        key = (it["trace"], it["row"])
        stratum = (kht if name == "copy" else k1)["items"][it["id"]]["sources"]
        res["examples"][name] = {**frame_dump(xv, key, runs_v, Kv), "target": {"x": it["x"], "y": it["y"], "source": lab, "stratum": stratum, "item": it["id"]}, "pool": len(items)}

    # camera crops: the pilot's position rectangle on the raw fisheye frame
    from bev.camera_geometry import nearest_camera
    from roverd.sensors import Semseg
    cam = LabelCamera()
    for name, ex in res["examples"].items():
        t, row, x, y = ex["trace"], ex["row"], ex["target"]["x"], ex["target"]["y"]
        h = json.load(open(teacher_path(t).parent / "meta.json"))["lidar_height_m"]
        rect = HI.rectangle(cam, x, y, h)
        cam_ts = np.asarray(Semseg(str(DATA / "iq1m" / t / "_camera")).metadata.timestamps)
        lts = np.load(DATA / "cache/lidar_bev/clean" / t / "lidar_ts.npy")
        cap = cv2.VideoCapture(str(DATA / "iq1m" / t / "_camera/video.avi"))
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(nearest_camera(cam_ts, np.array([lts[row]]))[0]))
        ok, frame = cap.read()
        assert ok and rect is not None, (name, t, row)
        u0, v0, u1, v1 = rect
        side = max(3.0 * (v1 - v0), 320.0)
        cu, cv_ = (u0 + u1) / 2, (v0 + v1) / 2
        x0, y0 = int(max(cu - side / 2, 0)), int(max(cv_ - side / 2, 0))
        x1, y1 = int(min(x0 + side, frame.shape[1])), int(min(y0 + side, frame.shape[0]))
        cv2.imwrite(str(out / f"crop_{name}.png"), frame[y0:y1, x0:x1])
        ex["crop"] = {"file": f"crop_{name}.png", "rect": [u0 - x0, v0 - y0, u1 - x0, v1 - y0]}

    # numbers, read from the committed result files of the explore branch
    bar, test = json.load(open(designs / "detection-semantics-s1-bar.json")), json.load(open(designs / "detection-semantics-s1-test.json"))
    bar31, test31 = json.load(open(designs / "detection-semantics-s1-v31-bar.json")), json.load(open(designs / "detection-semantics-s1-v31-test.json"))
    v2, t2 = json.load(open(designs / "detection-semantics-verdict-s2.json")), json.load(open(designs / "detection-semantics-s2-test.json"))
    rated1 = json.load(open(designs / "detection-semantics-s1-rated.json"))
    g = "ped_0-10_ignore"
    pick = lambda d: {"point": d["point"], "ci95": d["ci95"]}
    res["numbers"] = {
        "gain": {f"{arm}|{split}|{m}": pick(src["arms"][arm][g]) for arm in ("h1", "h2") for split, m, src in (("xval", "stored", bar), ("test", "stored", test), ("xval", "v31", bar31), ("test", "v31", test31))},
        "h3_vs_h2": {"xval": pick(v2["delta_vs_base"]), "test": pick(t2["vs_base"][g])},
        "h3_vs_h0": {"xval": pick(v2["delta_vs_h0"][g]), "test": pick(t2["vs_h0"][g])},
        "person_share": {"h0_matched": v2["base_person_share"], "h1_gained": rated1["arms"]["h1"]["gained"], "h2_gained": rated1["arms"]["h2"]["gained"],
                         "h3_gained_over_h2": v2["sides"]["a"]["gained"], "h3_gained_over_h0": v2["sides"]["h0x"]["gained"]},
        "known_wrong_recall": v2["known_boxes"], "stage2_verdict": v2["verdict"],
        "h0x_ap": {"xval": float(np.mean(bar["arms"]["h1"][g]["base"])), "test": float(np.mean(test["arms"]["h1"][g]["base"]))},
        "test_rows": {row: {run: v for run, v in runs.items() if run in ("h0x_s0", "h1x_s0", "h2x_s0")} for row, runs in test["rows"].items()},
        "stage0_G": {"stored": json.load(open(designs / "detection-semantics-verdict-s0.json")), "v31": json.load(open(designs / "detection-semantics-verdict-s0-v31.json"))},
    }
    json.dump(res, open(out / "detsem.json", "w"), indent=1)
    print({k: (v["trace"], v["row"], v["pool"]) for k, v in res["examples"].items()})


if __name__ == "__main__":
    main()
