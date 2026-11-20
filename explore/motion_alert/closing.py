"""explore/motion-alert parts 1 and 2 (8), EXPLORATORY: per near box of the development folds, the radar's closing speed (ego-compensated Doppler of the
row's own CFAR sweep) against the radial component of the LiDAR track velocity; per test-row sweep, the radar-only ego speed (no SLAM prior) against SLAM;
on fifth, the radar reading at each cr_tok (C+R-GRT) detection. Pre-registered in docs/explore/motion-alert-prereg.md. Read only: det-gt-v1-dev, motion-v5,
the OpenBox teacher cache, _radar/pose.npz, scoreboard_v5/cache/cfar_meta/clean, scoreboard_v5 det.npz. CPU only.

  IQ1M_DATA=<root>/data_s4 IQ1M_STRIDE=4 SCOREBOARD_ROOT=V5_ROOT=<root>/data_s4/scoreboard_v5 SCOREBOARD_PROFILE=v31 \
      nice -n 19 python explore/motion_alert/closing.py extract --fold fifth          (central, ptbreeze)
  ... closing.py dets                       # cr_tok detections on fifth
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = str(min(int(os.environ.get(_v, "8")), 8))

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import pickle  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from iq1m_paths import DATA, SWEEP_DATA  # noqa: E402

OUT = SWEEP_DATA / "explore/motion-alert"
CFAR = Path(DATA) / "scoreboard_v5/cache/cfar_meta/clean"
HALF = {"vru": 0.6, "vehicle": 1.5}
NEAR_M = 10.0
K_MAIN, K_SENS = 5, 3


def paired_truth(recs: list, rows: dict) -> dict:
    """{(trace, row): [(Truth, record)]}: detect.gt_build.truth_from_records (no demote) with each kept truth's record."""
    from detect.gt_build import dedup, state
    out = {(t, int(r)): ([], []) for t, rs in rows.items() for r in rs}
    for b in recs:
        k = (b["trace"], b["row"])
        if k in out:
            for tr in state(b, b["final"], "S0"):
                out[k][0].append(tr)
                out[k][1].append(b)
    res = {}
    for k, (ts, rs) in out.items():
        ids = {id(t): b for t, b in zip(ts, rs)}
        res[k] = [(t, ids[id(t)]) for t in dedup(ts, rs)]
    return res


def wmedian(x: np.ndarray, w: np.ndarray) -> float:
    o = np.argsort(x)
    c = np.cumsum(w[o])
    return float(x[o][np.searchsorted(c, 0.5 * c[-1])])


def wrap(x, vmax):
    return (x + vmax) % (2 * vmax) - vmax


def free_fit(pts: np.ndarray, vmax: float) -> tuple:
    """Static-world Doppler fit WITHOUT the SLAM prior (pre-registration part 2): speed grid 0..v_max in half-bin steps, heading +-45 deg, both signs,
    max inliers (|res| < max(0.1, 1.2 bins)), then least squares on the inliers (explore/motion_velocity/extract.ego_fit's refinement). -> (vx, vy, inlier share)."""
    if len(pts) < 8:
        return np.nan, np.nan, np.nan
    step = 0.5 * vmax / 32
    tol = max(0.1, 1.2 * vmax / 32)
    th = np.arctan2(pts[:, 1], pts[:, 0])
    d = pts[:, 4].astype(np.float64)
    c, s = np.cos(th), np.sin(th)
    sp = np.arange(0.0, vmax + 1e-9, step)
    hd = np.radians(np.arange(-45, 45.1, 1.0))
    S_, H = np.meshgrid(np.concatenate([sp, -sp[1:]]), hd, indexing="ij")
    vx, vy = (S_ * np.cos(H)).ravel(), (S_ * np.sin(H)).ravel()
    best, bj = -1, 0
    for k in range(0, len(vx), 4096):                           # chunks keep the [cand, points] matrix small
        pred = vx[k:k + 4096, None] * c[None] + vy[k:k + 4096, None] * s[None]
        cnt = (np.abs(wrap(d[None] - pred, vmax)) < tol).sum(1)
        j = int(cnt.argmax())
        if cnt[j] > best:
            best, bj = int(cnt[j]), k + j
    bx, by = vx[bj], vy[bj]
    res = wrap(d - bx * c - by * s, vmax)
    m = np.abs(res) < tol
    for _ in range(2):
        if m.sum() < 4:
            break
        A = np.stack([c[m], s[m]], 1)
        bx, by = np.linalg.lstsq(A, bx * c[m] + by * s[m] + res[m], rcond=None)[0]
        res = wrap(d - bx * c - by * s, vmax)
        m = np.abs(res) < tol
    return float(bx), float(by), float(m.mean())


def reading(pts: np.ndarray, x: float, y: float, h: float, fit: tuple, vmax: float) -> dict:
    """Radar reading at a centre: residuals (wrapped) of the sweep's CFAR points in the class window; power-weighted median and strongest point."""
    vx, vy, _ = fit
    rng, bth = math.hypot(x, y), math.atan2(y, x)
    static = vx * math.cos(bth) + vy * math.sin(bth) if np.isfinite(vx) else np.nan
    if not len(pts) or not np.isfinite(vx):
        return {"n_pts": 0, "res_w": np.nan, "res_strong": np.nan, "static": static}
    pr, pth = np.hypot(pts[:, 0], pts[:, 1]), np.arctan2(pts[:, 1], pts[:, 0])
    m = (np.abs(pr - rng) <= h) & (np.abs(rng * (pth - bth)) <= h)
    q = pts[m]
    if not len(q):
        return {"n_pts": 0, "res_w": np.nan, "res_strong": np.nan, "static": static}
    res = wrap(q[:, 4].astype(np.float64) - vx * np.cos(pth[m]) - vy * np.sin(pth[m]), vmax)
    w = 10 ** (q[:, 3].astype(np.float64) / 10)
    return {"n_pts": int(len(q)), "res_w": wmedian(res, w), "res_strong": float(res[int(np.argmax(q[:, 3]))]), "static": float(static)}


def ls_vel(t: np.ndarray, xy: np.ndarray) -> tuple:
    tc = t - t.mean()
    den = float((tc ** 2).sum())
    return float((tc * (xy[:, 0] - xy[:, 0].mean())).sum() / den), float((tc * (xy[:, 1] - xy[:, 1].mean())).sum() / den)


def back_chain(anchor: tuple, row: int, g: str, world: dict, valid: np.ndarray, gate: float, m: int) -> list:
    """Backward-only chain (detect.motion_labels.chain's association) up to m rows: [(row, (wx, wy))], oldest first, the anchor last."""
    pts, last = [(row, anchor)], anchor
    for k in range(1, m + 1):
        r = row - k
        if r < 0 or not valid[r]:
            break
        cand = world.get(r, {}).get(g)
        if cand is None or len(cand) == 0:
            break
        d = np.hypot(cand[:, 0] - last[0], cand[:, 1] - last[1])
        j = int(np.argmin(d))
        if d[j] > gate:
            break
        last = (float(cand[j, 0]), float(cand[j, 1]))
        pts.append((r, last))
    return pts[::-1]


def to_sensor(vx: float, vy: float, yaw: float) -> tuple:
    c, s = math.cos(yaw), math.sin(yaw)
    return c * vx + s * vy, -s * vx + c * vy


def cmd_extract(a) -> None:
    from bev.cfar_sweeps import MetaStore, Pose
    from detect import gt_candidates as GC
    from detect.motion_labels import chain, strata_config, to_world
    from eval import det_score as S
    from eval import v5_score as V
    from explore.motion_strata import motion_maps
    from explore.motion_velocity.extract import ego_fit
    from fusion.dev_split import refuse_final
    cfg, _ = strata_config()
    recs, _ = V.label_set("det-gt-v1-dev")
    F = V.Fold(a.fold, recs, "det-gt-v1-dev")
    refuse_final(list(F.traces))
    mv = motion_maps()["v5"]
    PT = paired_truth(F.recs, F.rows)
    T0 = F.truth("S0")
    assert all([t for t, _ in PT[k]] == T0[k] for k in F.keys), "paired truth differs from Fold.truth"
    boxes, sweeps = [], []
    for trace in F.traces:
        lts = np.load(Path(DATA) / "cache/lidar_bev/clean" / trace / "lidar_ts.npy")
        pf = Path(DATA) / "iq1m" / trace / "_radar/pose.npz"
        pose = Pose(pf, lts)
        pm, pp = Pose(pf, lts - 0.2), Pose(pf, lts + 0.2)
        speed = np.load(Path(DATA) / "cache/radar_bev/clean" / trace / "speed.npy")
        vmax = json.load(open(Path(DATA) / "cache/radar_bev/clean" / trace / "speed_meta.json"))["v_max"]
        rj = json.load(open(Path(DATA) / "iq1m" / trace / "radar/radar.json"))
        store = MetaStore(CFAR / trace)
        rts = np.fromfile(Path(DATA) / "iq1m" / trace / "radar/ts", dtype="f8")
        ref = np.searchsorted(rts, np.load(Path(DATA) / "cache/lidar_bev/clean" / trace / "ts.npy"))      # the row's own sweep (extract.py, sbev/radar_meta)
        ob = GC.openbox(trace, set(range(len(lts))))
        world = {}
        for r, bs in ob.items():
            if not bs or not pose.valid[r]:
                continue
            pr_ = (pose.x[r], pose.y[r], pose.yaw[r])
            for g in ("vru", "vehicle"):
                w = [to_world(b["x"], b["y"], pr_) for b in bs if b["group"] == g]
                if w:
                    world.setdefault(r, {})[g] = np.array(w)
        rows = F.rows.get(trace, [])
        fits, ffits, swd = {}, {}, {}
        for row in rows:
            fi = int(ref[row])
            if fi not in store.pos:
                continue
            pts = store.frame(fi)
            fits[row] = ego_fit(pts, vmax, float(speed[row]))
            ffits[row] = free_fit(pts, vmax)
            ok = pose.valid[row] and pm.valid[row] and pp.valid[row]
            vw = ((pp.x[row] - pm.x[row]) / 0.4, (pp.y[row] - pm.y[row]) / 0.4) if ok else (np.nan, np.nan)
            ves = to_sensor(*vw, pose.yaw[row]) if ok else (np.nan, np.nan)
            sweeps.append({"fold": a.fold, "trace": trace, "row": int(row), "block": F.blocks[(trace, row)], "slam_speed": float(speed[row]),
                           "ego_sx": ves[0], "ego_sy": ves[1], "fit_vx": fits[row][0], "fit_vy": fits[row][1], "fit_inl": fits[row][2],
                           "free_vx": ffits[row][0], "free_vy": ffits[row][1], "free_inl": ffits[row][2], "n_pts": int(len(pts)), "v_max": vmax})
            swd[row] = sweeps[-1]
        for row in rows:
            key = (trace, row)
            if row not in fits:
                continue
            pts = store.frame(int(ref[row]))
            sw = swd[row]
            for ti, (t, b) in enumerate(PT[key]):
                if t.kind != "counted" or t.group not in HALF:
                    continue
                rng = math.hypot(t.x, t.y)
                if rng >= NEAR_M or not S.in_region(t.x, t.y):
                    continue
                g = t.group
                rd = reading(pts, t.x, t.y, HALF[g], fits[row], vmax)
                rec = {"fold": a.fold, "trace": trace, "row": int(row), "ti": ti, "block": F.blocks[key], "t": float(lts[row]), "group": g,
                       "source": b["source"], "src_idx": b["src_idx"], "x": t.x, "y": t.y, "range": rng,
                       "motion": mv.get((trace, row, b["source"], b["src_idx"]), "unknown"), "slam_speed": float(speed[row]),
                       "ego_sx": sw["ego_sx"], "ego_sy": sw["ego_sy"], "v_max": vmax, **rd}
                rec.update(ref_n=0, vr_ref=np.nan, vrel_ref=np.nan, track_speed=np.nan, track_start=None, k5=np.nan, k3=np.nan)
                if b["source"] == "openbox" and pose.valid[row] and row in world and g in world[row]:
                    pr_ = (pose.x[row], pose.y[row], pose.yaw[row])
                    anc = to_world(t.x, t.y, pr_)
                    tt, xy = chain(anc, row, g, world, lts, pose.valid, cfg)
                    rhat = (t.x / rng, t.y / rng)
                    if len(tt) >= cfg["motion"]["min_samples"]:
                        vw = ls_vel(tt, xy)
                        vs = to_sensor(*vw, pose.yaw[row])
                        rec.update(ref_n=int(len(tt)), vr_ref=vs[0] * rhat[0] + vs[1] * rhat[1], track_speed=float(math.hypot(*vw)),
                                   vrel_ref=(vs[0] - sw["ego_sx"]) * rhat[0] + (vs[1] - sw["ego_sy"]) * rhat[1])
                    gate = cfg["motion"]["gate_m"][g]
                    bc = back_chain(anc, row, g, world, pose.valid, gate, 300)
                    rec["track_start"] = int(bc[0][0])
                    rec["track_start_xy"] = [round(bc[0][1][0], 2), round(bc[0][1][1], 2)]
                    for kk, name in ((K_MAIN, "k5"), (K_SENS, "k3")):
                        if len(bc) >= kk:
                            seg = bc[-kk:]
                            vw = ls_vel(np.array([lts[r] for r, _ in seg]), np.array([p for _, p in seg]))
                            vs = to_sensor(*vw, pose.yaw[row])
                            rec[name] = vs[0] * rhat[0] + vs[1] * rhat[1]
                boxes.append(rec)
        print(trace, "rows", len(rows), "sweeps fitted", len(fits), "boxes", sum(1 for b in boxes if b["trace"] == trace),
              "doppler res", rj["doppler_resolution"], "v_max", vmax, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    pickle.dump({"boxes": boxes, "sweeps": sweeps}, open(OUT / f"closing_{a.fold}.pkl", "wb"))
    print("EXTRACT DONE", a.fold, len(boxes), "boxes", len(sweeps), "sweeps", flush=True)


def val_threshold(col: str, fold: str, F, group: str) -> float:
    from eval import det_score as S
    from eval import v5_score as V
    from sbev.gate_v5 import val_dets, val_truth
    vt, vkeys, vblocks, vnb = val_truth(fold, "det-gt-v1-dev")
    vd = val_dets(col, 0, fold)
    nms = F.nms(col, 0)
    frames = [(t, r, S.nms(V.with_box(vd[(t, r)]), nms)) for t, r in vkeys]
    return S.threshold_at_fppf(V.series_for(frames, vt, vblocks, vnb, group, "near"), S.CFG["fp_per_frame"])


def cmd_dets(a) -> None:
    """cr_tok on fifth: each detection at or above its class threshold, its match (analysis/model_next/failure_lib.traced_match) and the radar reading at its centre."""
    sys.path.insert(0, str(REPO / "analysis/model_next"))
    import failure_lib as FL
    from bev.cfar_sweeps import MetaStore
    from eval import v5_score as V
    from explore.motion_velocity.extract import ego_fit
    fold, col = "fifth", "cr_tok"
    recs, _ = V.label_set("det-gt-v1-dev")
    F = V.Fold(fold, recs, "det-gt-v1-dev")
    thr = {g: val_threshold(col, fold, F, g) for g in HALF}
    print("thresholds", thr, "nms", F.nms(col, 0), flush=True)
    truth = F.truth("S0")
    out = []
    for trace in F.traces:
        lts = np.load(Path(DATA) / "cache/lidar_bev/clean" / trace / "lidar_ts.npy")
        speed = np.load(Path(DATA) / "cache/radar_bev/clean" / trace / "speed.npy")
        vmax = json.load(open(Path(DATA) / "cache/radar_bev/clean" / trace / "speed_meta.json"))["v_max"]
        store = MetaStore(CFAR / trace)
        ref = np.searchsorted(np.fromfile(Path(DATA) / "iq1m" / trace / "radar/ts", dtype="f8"), np.load(Path(DATA) / "cache/lidar_bev/clean" / trace / "ts.npy"))
        for t, r, dets in F.frames(col, 0, "clean"):
            if t != trace or int(ref[r]) not in store.pos:
                continue
            kept = [d for d in dets if d[0] in thr and d[1] >= thr[d[0]]]
            m = FL.traced_match(kept, truth[(t, r)])
            pts = store.frame(int(ref[r]))
            fit = ego_fit(pts, vmax, float(speed[r]))
            for d in m["dets"]:
                if math.hypot(d["x"], d["y"]) >= NEAR_M or d["out"] in ("oos",):
                    continue
                rd = reading(pts, d["x"], d["y"], HALF[d["g"]], fit, vmax)
                out.append({"trace": t, "row": int(r), "block": F.blocks[(t, r)], "g": d["g"], "s": d["s"], "x": d["x"], "y": d["y"], "out": d["out"],
                            "ti": d["t"], "range": math.hypot(d["x"], d["y"]), "slam_speed": float(speed[r]), **rd})
    pickle.dump({"dets": out, "thr": thr, "nms": F.nms(col, 0)}, open(OUT / "dets_cr_tok_fifth.pkl", "wb"))
    print("DETS DONE", len(out), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=["extract", "dets"])
    ap.add_argument("--fold", choices=["fifth", "central", "ptbreeze"])
    a = ap.parse_args()
    {"extract": cmd_extract, "dets": cmd_dets}[a.cmd](a)


if __name__ == "__main__":
    main()
