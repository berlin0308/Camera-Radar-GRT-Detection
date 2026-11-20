"""explore/motion-alert part 3, EXPLORATORY (no human audit): moving / stopped labels for the near VRU boxes of the real-world sets det-gt-rw-A-v1 and
det-gt-rw-B-v1, with rubric v1 and the two-model pass of detect/motion_pass.py (same models, system prompt, ten worked examples, effort). Pre-registered in
docs/explore/motion-alert-prereg.md (part 3). Writes only under data_s4/explore/motion-alert/rw_motion/; the frozen sets are read and verified, never written.

Items: S0 counted near (< 10 m) VRU truths inside the evaluation region on the label rows; A night (2026-11-05) and B (2026-11-15) all, A day (2026-10-29) a
seeded sample (default_rng(61) permutation, first N_day, N_day from the probe by the pre-registered cost rule); dusk is not labelled.
Views (deviation, documented in the pre-registration): the real captures have teacher boxes on label rows only (0.8 s apart), so a card holds the box at t
only, as the VoxelNeXt items of the development pass: camera crops at t-1 s, t, t+1 s from the raw camera (display gamma of the capture), and the top-down
map ego-compensated with the KISS-ICP pose, the capture's own 0.8-1.7 m above-ground LiDAR band of the three frames as gray context.

  python explore/motion_alert/rw_label.py items
  IQ1M_DATA=$ROOT/data_s4/realworld_v4 python explore/motion_alert/rw_label.py render --batch A      (and B with realworld_B)
  python explore/motion_alert/rw_label.py probe | submit --n-day N | collect --model opus|fable | consensus | cost | cleanup
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from iq1m_paths import SWEEP_DATA  # noqa: E402

OUT = SWEEP_DATA / "explore/motion-alert/rw_motion"
SETS = {"A": ("realworld_v4", "det-gt-rw-A-v1"), "B": ("realworld_B", "det-gt-rw-B-v1")}
COND = {"2026-10-29": "day", "2026-11-03": "dusk", "2026-11-05": "night", "2026-11-15": "night"}
NEAR_M, DAY_SEED, PROBE_SEED, ID_SEED = 10.0, 61, 62, 63
HALF = 5                                    # +-5 LiDAR rows = +-1.0 s (rubric v1's window); views v1 only
STEP = 4                                    # views v2 (Amendment 1): the neighbouring label rows, +-4 LiDAR rows = +-0.8 s
LINK_GATE_M = 2.0                           # views v2: same-group box at t +- 0.8 s within this distance (world frame) = the same person
VIEW = os.environ.get("MALERT_VIEW", "v2")
IMG = OUT / ("images" if VIEW == "v1" else "images_v2")
CLD = OUT / ("claude" if VIEW == "v1" else "claude_v2")
NOTE_V2 = ("Note for this item: the three frames are 0.8 s apart (t-0.8 s, t, t+0.8 s), so this clip spans 1.6 s, not 2 s. Measure the displacement over "
           "the 1.6 s shown and multiply it by 1.25 to get the 2 s displacement D of the rubric; report that D in displacement_m.")
CAP_TOTAL, RULE_BUDGET = 15.0, 13.0         # USD: the hard cap, and the pre-registered budget of the N_day rule


def cond_of(trace: str) -> str:
    return COND[trace.split("/")[1][:10]]


def load_set(batch: str) -> tuple:
    """(records, rows) of a frozen real-world set, after realworld/rw_bench.py's verification."""
    from realworld import rw_bench as RB
    return RB.load_set(batch)[:2]


def near_vru(batch: str) -> list:
    """The S0 counted near VRU truths in the region, with their records: [(trace, row, record)] (detect.gt_build.truth_from_records' rule, unrolled)."""
    from detect.gt_build import dedup, state
    from eval import det_score as S
    recs, rows = load_set(batch)
    keys = {(t, int(r)) for t, rs in rows.items() for r in rs}
    by = {}
    for b in recs:
        k = (b["trace"], b["row"])
        if k in keys:
            for tr in state(b, b["final"], "S0"):
                by.setdefault(k, ([], []))
                by[k][0].append(tr)
                by[k][1].append(b)
    pairs = []
    for key, (ts, rs) in by.items():
        ids = {id(t): b for t, b in zip(ts, rs)}
        for t in dedup(ts, rs):
            if t.group == "vru" and t.kind == "counted" and math.hypot(t.x, t.y) < NEAR_M and S.in_region(t.x, t.y):
                pairs.append((key[0], int(key[1]), ids[id(t)]))
    return sorted(pairs, key=lambda p: (p[0], p[1], p[2]["source"], p[2]["src_idx"]))


def cmd_items(a) -> None:
    if (OUT / "key.json").exists() and not a.force:
        raise SystemExit("key.json exists; --force rebuilds it (ids would change)")
    allp = []
    for b in SETS:
        for t, r, rec in near_vru(b):
            c = cond_of(t)
            if c == "dusk":
                continue
            allp.append({"batch": b, "trace": t, "row": r, "cond": c, "source": rec["source"], "src_idx": rec["src_idx"], "group": "vru",
                         "range": float(math.hypot(rec["x"], rec["y"])), "box": {k: rec[k] for k in ("source", "src_idx", "group", "x", "y", "z", "l", "w", "h", "yaw")}})
    day = [p for p in allp if p["batch"] == "A" and p["cond"] == "day"]
    order = np.random.default_rng(DAY_SEED).permutation(len(day))
    for rank, j in enumerate(order):
        day[j]["day_rank"] = int(rank)
    rng = np.random.default_rng(ID_SEED)
    ids = [f"w{v:06x}" for v in rng.choice(16 ** 6, len(allp), replace=False)]
    key = {i: p for i, p in zip(ids, allp)}
    # probe: 7 A day from the front of the day order, 7 A night, 6 B, seeded
    pr = np.random.default_rng(PROBE_SEED)
    dfront = [i for i, p in key.items() if p.get("day_rank", 1e9) < 20]
    an = [i for i, p in key.items() if p["batch"] == "A" and p["cond"] == "night"]
    bn = [i for i, p in key.items() if p["batch"] == "B"]
    probe = list(pr.choice(dfront, 7, replace=False)) + list(pr.choice(an, 7, replace=False)) + list(pr.choice(bn, 6, replace=False))
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump({"seeds": {"day": DAY_SEED, "probe": PROBE_SEED, "id": ID_SEED}, "items": key, "probe": [str(x) for x in probe]}, open(OUT / "key.json", "w"))
    from collections import Counter
    print(len(key), "items;", dict(Counter((p["batch"], p["cond"]) for p in key.values())), "probe", len(probe))


# ---------------------------------------------------------------- views

def make_bev(pose, lts: np.ndarray, row: int, box, pts: dict, path: Path, shown=None, names=("-1 s", "t", "+1 s"), legend=None) -> None:
    """detect/motion_rubric.make_bev with the static context from point sets (the capture's own above-ground band) instead of the I/Q-1M GT cells;
    the legend and the drawing are the same. pts: shown row -> [n, 2] sensor-frame x, y."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon
    c0, s0 = np.cos(pose.yaw[row]), np.sin(pose.yaw[row])

    def to_F(wx, wy):
        dx, dy = np.asarray(wx) - pose.x[row], np.asarray(wy) - pose.y[row]
        return c0 * dx + s0 * dy, -s0 * dx + c0 * dy

    def sensor_to_F(x, y, r):
        cr, sr = np.cos(pose.yaw[r]), np.sin(pose.yaw[r])
        return to_F(pose.x[r] + cr * np.asarray(x) - sr * np.asarray(y), pose.y[r] + sr * np.asarray(x) + cr * np.asarray(y))

    fig, ax = plt.subplots(figsize=(5.2, 5.2), dpi=100)
    fig.patch.set_facecolor("#16181d")
    ax.set_facecolor("#16181d")
    shown = shown or [row - HALF, row, row + HALF]
    smp = box if isinstance(box, dict) and "x" not in box else {row: box}          # {row: box} (v2 track) or the box at t (v1)
    box = smp[row]
    for r in shown:
        if r not in pts or not pose.valid[r]:
            continue
        p = pts[r]
        fx, fy = sensor_to_F(p[:, 0], p[:, 1], r)
        ax.scatter(-fy, fx, s=2.0, c="#8d93a0", alpha=0.35, linewidths=0, marker="s")
    tw = np.array([sensor_to_F(b["x"], b["y"], r) for r, b in sorted(smp.items()) if pose.valid[r]]).reshape(-1, 2)
    ego = np.array([to_F(pose.x[r], pose.y[r]) for r in range(max(min(shown), 0), min(max(shown) + 1, len(lts))) if pose.valid[r]]).reshape(-1, 2)
    if len(ego):
        ax.plot(-ego[:, 1], ego[:, 0], "--", c="#6fd08c", lw=1.2)
        ax.scatter(-ego[:, 1], ego[:, 0], s=10, c="#6fd08c", zorder=3)
    if len(tw) > 1:
        ax.plot(-tw[:, 1], tw[:, 0], "-", c="#ffd54a", lw=1.0, alpha=0.7)
    ax.scatter(-tw[:, 1], tw[:, 0], s=22, c=plt.cm.cool(np.linspace(0, 1, max(len(tw), 1))), zorder=4, edgecolors="none")
    for r, name in zip(shown, names):
        if r < 0 or r >= len(lts) or not pose.valid[r]:
            continue
        ex, ey = to_F(pose.x[r], pose.y[r])
        ax.scatter([-float(ey)], [float(ex)], s=70, facecolors="none", edgecolors="#6fd08c", linewidths=1.6, zorder=5)
        ax.annotate("ego " + name, (-float(ey), float(ex)), xytext=(6, -12), textcoords="offset points", color="#6fd08c", fontsize=7)
        if r in smp:
            b = smp[r]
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
    if max(np.ptp(allx), np.ptp(ally)) > 15.0:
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
    legend = legend or "yellow: box track (dot per 0.2 s, footprint at -1 s, t, +1 s)"
    ax.text(0.015, 0.985, "BEV, ego-compensated, forward = up, grid 1 m\n" + legend + "\ngreen: ego path\ngray: LiDAR cells of the three frames",
            transform=ax.transAxes, va="top", color="#c9ced8", fontsize=6.5)
    fig.subplots_adjust(0.01, 0.01, 0.99, 0.99)
    fig.savefig(path, facecolor=fig.get_facecolor())
    plt.close(fig)


def vru_boxes_by_row(batch: str) -> dict:
    """{(trace, row): [record]}: every VRU record of the frozen set with an S0 state (counted or ignore), for linking t +- 0.8 s (views v2)."""
    from detect.gt_build import state
    recs, rows = load_set(batch)
    keys = {(t, int(r)) for t, rs in rows.items() for r in rs}
    out = {}
    for b in recs:
        k = (b["trace"], b["row"])
        if k in keys and b["group"] == "vru" and state(b, b["final"], "S0"):
            out.setdefault(k, []).append(b)
    return out


def render_trace(args) -> int:
    """All items of one trace: <id>_cam.jpg (three 400 px crops, one window) and <id>_bev.png. IQ1M_DATA must be the batch's root."""
    trace, ids = args
    import cv2
    from bev.cfar_sweeps import Pose
    from detect.camera_labels import LabelCamera
    from detect.iq1m_lidar import LidarFrames
    from iq1m_paths import DATA
    from realworld.det_stage import RW
    os.nice(19)
    cv2.setNumThreads(1)
    key = json.load(open(OUT / "key.json"))["items"]
    IMG.mkdir(parents=True, exist_ok=True)
    todo = [i for i in ids if not (IMG / f"{i}_bev.png").exists()]
    if not todo:
        return 0
    st = json.load(open(DATA / "cache/det3d/openbox_pilot_in" / trace / "rows.json"))
    h, g = st["lidar_height_m"], st["gamma"]
    lo, hi = RW["bev_band_above_ground_m"]
    lts = np.load(DATA / "cache/lidar_bev/clean" / trace / "lidar_ts.npy")
    pose = Pose(DATA / "iq1m" / trace / "_radar/pose.npz", lts)
    lf = LidarFrames(trace, with_rfl=False)
    cts = np.fromfile(DATA / "iq1m" / trace / "camera/ts", "f8")
    cap = cv2.VideoCapture(str(DATA / "iq1m" / trace / "camera/video.avi"))
    cam = LabelCamera()
    byrow = vru_boxes_by_row(key[todo[0]]["batch"]) if VIEW == "v2" else {}
    n = 0
    for k in range(0, len(todo), 30):                       # chunks: no more than ~90 camera frames in memory at once
        n += _render_chunk(todo[k:k + 30], key, h, g, lo, hi, lts, pose, lf, cts, cap, cam, byrow, trace)
    return n


def link(trace: str, r: int, b: dict, pose, byrow: dict) -> dict:
    """{row: box}: the item's box at t and, views v2, the nearest VRU box of the label rows t - 0.8 s and t + 0.8 s within LINK_GATE_M (world frame)."""
    from detect.motion_labels import to_world
    smp = {r: b}
    if VIEW != "v2" or not pose.valid[r]:
        return smp
    w0 = to_world(b["x"], b["y"], (pose.x[r], pose.y[r], pose.yaw[r]))
    for rr in (r - STEP, r + STEP):
        if rr < 0 or rr >= len(pose.valid) or not pose.valid[rr]:
            continue
        best = None
        for c in byrow.get((trace, rr), []):
            w = to_world(c["x"], c["y"], (pose.x[rr], pose.y[rr], pose.yaw[rr]))
            d = math.hypot(w[0] - w0[0], w[1] - w0[1])
            if d <= LINK_GATE_M and (best is None or d < best[0]):
                best = (d, c)
        if best is not None:
            smp[rr] = {k: best[1][k] for k in ("source", "src_idx", "group", "x", "y", "z", "l", "w", "h", "yaw")}
    return smp


def _render_chunk(todo, key, h, g, lo, hi, lts, pose, lf, cts, cap, cam, byrow, trace) -> int:
    import cv2
    from detect import motion_rubric as MR
    from detect.gt_views import box_polylines, crop_view, drawn, window
    from realworld.det_stage import apply_gamma
    d = HALF if VIEW == "v1" else STEP
    names = ("-1 s", "t", "+1 s") if VIEW == "v1" else ("-0.8 s", "t", "+0.8 s")
    frames, pts = {}, {}
    need = sorted({r for i in todo for r in (key[i]["row"] - d, key[i]["row"], key[i]["row"] + d) if 0 <= r < len(lts)})
    for r in need:
        li = int(np.argmin(np.abs(lf.ts[:len(lf)] - lts[r])))
        if abs(lf.ts[li] - lts[r]) < 0.05:
            p = lf.points(li)[:, :3]
            band = (np.hypot(p[:, 0], p[:, 1]) < 30.0) & (p[:, 2] >= lo - h) & (p[:, 2] <= hi - h)
            pts[r] = p[band, :2]
        ci = int(np.argmin(np.abs(cts - lts[r])))
        if abs(cts[ci] - lts[r]) < 0.06:
            cap.set(cv2.CAP_PROP_POS_FRAMES, ci)
            ok, im = cap.read()
            if ok:
                frames[r] = apply_gamma(im, g)
    n = 0
    for i in todo:
        it = key[i]
        r = it["row"]
        smp = {rr: drawn(bb, h) for rr, bb in link(trace, r, it["box"], pose, byrow).items()}
        shown = [r - d, r, r + d]
        win = MR.camera_window(cam, {"row": r}, [smp.get(rr) for rr in shown])
        if win is None or r not in frames:
            continue
        ctr, side = win
        tiles = []
        for rr in shown:
            if rr not in frames:
                tiles.append(np.zeros((MR.CROP, MR.CROP, 3), np.uint8))
                continue
            img = frames[rr]
            v = crop_view(img, box_polylines(cam, smp[rr]) if rr in smp else [], window(img, ctr, side, side), MR.CROP, 2)
            if v.shape[0] != MR.CROP:
                v = cv2.resize(v, (MR.CROP, MR.CROP))
            label = f"t{lts[rr] - lts[r]:+.1f} s" if rr != r else "t"
            cv2.putText(v, label, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(v, label, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1, cv2.LINE_AA)
            if rr not in smp:
                cv2.putText(v, "no teacher box", (8, MR.CROP - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 1, cv2.LINE_AA)
            tiles.append(v)
        cv2.imwrite(str(IMG / f"{i}_cam.jpg"), np.concatenate(tiles, axis=1), [cv2.IMWRITE_JPEG_QUALITY, 86])
        legend = None if VIEW == "v1" else "yellow: box track (dot and footprint at -0.8 s, t, +0.8 s)"
        make_bev(pose, lts, r, smp, pts, IMG / f"{i}_bev.png", shown=shown, names=names, legend=legend)
        n += 1
    return n


def cmd_render(a) -> None:
    from multiprocessing import Pool
    from iq1m_paths import DATA
    assert Path(DATA).resolve() == (SWEEP_DATA / SETS[a.batch][0]).resolve(), f"IQ1M_DATA must be {SWEEP_DATA / SETS[a.batch][0]}"
    key = json.load(open(OUT / "key.json"))["items"]
    by = {}
    for i, p in key.items():
        if p["batch"] == a.batch:
            by.setdefault(p["trace"], []).append(i)
    with Pool(max(1, min(a.jobs, len(by), 8))) as pool:
        for t, n in zip(by, pool.map(render_trace, list(by.items()), chunksize=1)):
            print(t, n, "rendered", flush=True)
    missing = [i for i, p in key.items() if not (IMG / f"{i}_bev.png").exists()]
    json.dump(missing, open(OUT / f"render_missing_{VIEW}.json", "w"))
    print(len(missing), "items without views so far (both batches)")
    print("RW RENDER DONE", a.batch)


# ---------------------------------------------------------------- the two-model pass (detect/motion_pass.py, pointed at this root)

def mp():
    """detect.motion_pass with its paths pointed here and no prior spend; items.json is written from key.json in its schema."""
    from detect import motion_pass as MP
    MP.OUTD, MP.IMG, MP.CL, MP.CAP_USD = OUT, IMG, CLD, CAP_TOTAL
    MP.PRIOR_SPEND_USD = 0.0
    if VIEW == "v2":                                         # the v1 probe is spent money: count it
        MP.CL = OUT / "claude"
        MP.PRIOR_SPEND_USD = MP.spent() - 0.0
        MP.CL = CLD
        CLD.mkdir(parents=True, exist_ok=True)
        if not (CLD / "example_files.json").exists() and (OUT / "claude/example_files.json").exists():
            (CLD / "example_files.json").write_text((OUT / "claude/example_files.json").read_text())   # the same uploaded worked examples
    key = json.load(open(OUT / "key.json"))
    (OUT / "items.json").write_text(json.dumps([{"id": i, "trace": p["trace"], "row": p["row"]} for i, p in key["items"].items()]))
    return MP, key


def request(MP, cid: str, files: dict, model: str) -> dict:
    """detect.motion_pass.request; views v2 add one text block after the item's images (after the cached prefix) saying the frames are 0.8 s apart."""
    r = MP.request(cid, files, model)
    if VIEW == "v2":
        r["params"]["messages"][0]["content"].append({"type": "text", "text": NOTE_V2})
    return r


def submit_ids(MP, model: str, ids: list, probe: bool) -> None:
    cl = MP.client()
    files = MP.example_files(cl)
    d = MP.mdir(model)
    d.mkdir(parents=True, exist_ok=True)
    subs = MP.load_json(d / "submitted.json", [])
    done = {i for s in subs for i in s["ids"]}
    ids = [i for i in ids if i not in done and (MP.IMG / f"{i}_bev.png").exists()]
    if not ids:
        print(model, "nothing to submit")
        return
    b = cl.messages.batches.create(requests=[request(MP, i, files, model) for i in ids])
    subs.append({"batch_id": b.id, "ids": ids, "probe": probe, "collected": False, "group": "vru"})
    json.dump(subs, open(d / "submitted.json", "w"))
    print("batch", b.id, model, len(ids), "requests", flush=True)


def cmd_probe(a) -> None:
    MP, key = mp()
    for m in MP.MODELS:
        submit_ids(MP, m, key["probe"], True)


def per_item_cost(MP) -> tuple:
    """Amendment 1: (per-item cost of both models from the probe EXCLUDING the one-time cache write, x 1.15; one cache write per model, x 1.15).
    The v1 rule (probe mean x 1.15) charged the 12k-token 1-hour cache write of a 20-item probe batch to every item."""
    tot, fixed = 0.0, 0.0
    for m in MP.MODELS:
        ans = MP.load_json(MP.mdir(m) / "claude.json", {})
        us = [v["usage"] for v in ans.values() if "usage" in v]
        assert len(us) >= 15, f"{m}: probe not collected"
        tot += float(np.mean([MP.usd(m, u["in"], u["out"], u["cr"], 0) for u in us]))
        fixed += MP.usd(m, 0, 0, 0, max(max(u["cw"] for u in us), max(u["cr"] for u in us)))
    return tot * 1.15, fixed * 1.15


def cmd_plan(a) -> None:
    MP, key = mp()
    c, fixed = per_item_cost(MP)
    missing = set(MP.load_json(OUT / f"render_missing_{VIEW}.json", []))
    items = key["items"]
    done = set(MP.load_json(MP.mdir("opus") / "claude.json", {}))
    night = [i for i, p in items.items() if p["cond"] == "night" and i not in missing and i not in done]
    left = RULE_BUDGET - MP.spent() - fixed - c * len(night)
    n_day = int(min(345, max(0, math.floor(left / c))))
    print(f"spent {MP.spent():.2f} (v1 probe {MP.PRIOR_SPEND_USD:.2f}); per item (both models, x1.15) {c:.4f}; cache writes {fixed:.2f}; "
          f"night items left {len(night)} -> {c * len(night):.2f}; N_day = {n_day}")
    json.dump({"per_item_usd": c, "fixed_usd": fixed, "spent_before": MP.spent(), "n_night": len(night), "n_day": n_day, "view": VIEW},
              open(OUT / f"plan_{VIEW}.json", "w"), indent=1)


def cmd_submit(a) -> None:
    MP, key = mp()
    plan = json.load(open(OUT / f"plan_{VIEW}.json"))
    items = key["items"]
    ids = [i for i, p in items.items() if p["cond"] == "night" or p.get("day_rank", 1e9) < plan["n_day"]]
    done = set(MP.load_json(MP.mdir("opus") / "claude.json", {}))
    proj = plan["fixed_usd"] + plan["per_item_usd"] * len([i for i in ids if i not in done])
    if MP.spent() + proj > CAP_TOTAL:
        raise SystemExit(f"spent {MP.spent():.2f} + projected {proj:.2f} > cap {CAP_TOTAL}")
    for m in MP.MODELS:
        submit_ids(MP, m, ids, False)


def cmd_collect(a) -> None:
    MP, _ = mp()
    a.poll = 60
    MP.cmd_collect(a)


def cmd_passthrough(name):
    def f(a):
        MP, _ = mp()
        a.cap = CAP_TOTAL
        getattr(MP, name)(a)
    return f


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=["items", "render", "probe", "plan", "submit", "collect", "consensus", "cost", "cleanup", "disagree"])
    ap.add_argument("--batch", choices=list(SETS))
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--model", default="opus")
    ap.add_argument("--group", default="all")
    a = ap.parse_args()
    {"items": cmd_items, "render": cmd_render, "probe": cmd_probe, "plan": cmd_plan, "submit": cmd_submit, "collect": cmd_collect,
     "consensus": cmd_passthrough("cmd_consensus"), "cost": cmd_passthrough("cmd_cost"), "cleanup": cmd_passthrough("cmd_cleanup"),
     "disagree": cmd_passthrough("cmd_disagree")}[a.cmd](a)


if __name__ == "__main__":
    main()
