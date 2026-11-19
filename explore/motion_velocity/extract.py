"""explore/motion-velocity, EXPLORATORY: per labelled box (motion-v5 moving / stopped, det-gt-v1-dev counted, three dev folds), the inputs a detector sees at the
box, for a linear "is velocity already encoded?" probe (probe.py).

Per box (centre in the radar frame, x forward, y left; BEV az convention: left = negative):
  tok      GRT occ2d-small decoder token of the 64 x 16 patch holding the box centre (fp16 512; detect/rtok.py layout, token = a * 16 + r)
  occ      GRT occupancy probability in a window around the centre (max, mean, share >= 0.5); the C+R-GRT occupancy-map input
  cfar     CFAR-CASO detections of the row's own radar sweep (the C+R-CFAR-1 input, scoreboard_v5/cache/cfar_meta/clean) inside the window:
           raw Doppler (as the network gets it, not ego-compensated) and the residual after a per-frame static-world fit
           d = vx cos(theta) + vy sin(theta), wrapped to [-v_max, v_max) (a classical ego-velocity estimate from all points of the sweep, searched around
           the SLAM speed). Chirps: outdoor v_max 1.79 m/s, 0.056 m/s per bin; bike v_max 7.98 m/s, 0.249 m/s per bin (cache speed_meta.json, radar.json)
  base     range, |az|, CFAR point count and max power in the window
  ego      SLAM ego speed of the row (cache/radar_bev/clean/<trace>/speed.npy)
Window half-widths: VRU 0.6 m, vehicle 1.5 m (range and lateral). Inputs are read only; nothing under cache/, labels/ or scoreboard_v5/ is written.

  IQ1M_DATA=<root>/data_s4 IQ1M_STRIDE=4 nice -n 19 python explore/motion_velocity/extract.py --out $IQ1M_DATA/explore/motion-velocity
"""
import argparse
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402

from bev.cfar_sweeps import MetaStore  # noqa: E402
from fusion.dev_split import refuse_final  # noqa: E402
from iq1m_paths import DATA  # noqa: E402

DATA = Path(DATA)
TRACES = {"fifth": ["outdoor/fifth"], "central": ["outdoor/shadyside.central"], "ptbreeze": ["bike/ptbreeze.back", "bike/ptbreeze.out"]}
RES, N_AZ, N_RNG, RMAX = 0.0874, 1024, 256, 256 * 0.0874
FOV = (-55.9, 56.3)                     # configs/fov.yaml
HALF = {"vru": 0.6, "vehicle": 1.5}
TOK = DATA / "cache/grt_tokens/occ2d_small/clean"
CFAR = DATA / "scoreboard_v5/cache/cfar_meta/clean"
DAZ = np.radians(180 / (N_AZ - 1))


def ego_fit(pts: np.ndarray, vmax: float, s0: float) -> tuple:
    """Static-world Doppler fit of one sweep: d = vx cos(theta) + vy sin(theta) (wrapped to [-v_max, v_max)). Polar grid search around the SLAM speed s0
    (speed s0 +- 0.5 m/s in 0.05 steps, heading within +-45 deg of boresight in 1 deg steps; the released GRT `vel` head gives the same speed to 0.064 m/s,
    docs/experiments.md 10/13, so this is deployable), maximising points with |residual| < tol, tol = max(0.1, 1.2 Doppler bins); then least squares on the
    inliers. -> (vx, vy, inlier share). The sign convention is free (both signs of the speed are searched)."""
    if len(pts) < 8:
        return np.nan, np.nan, np.nan
    tol = max(0.1, 1.2 * vmax / 32)
    th = np.arctan2(pts[:, 1], pts[:, 0])
    d = pts[:, 4].astype(np.float64)
    c, s = np.cos(th), np.sin(th)
    sp = np.arange(max(0.0, s0 - 0.5), s0 + 0.5001, 0.05)
    hd = np.radians(np.arange(-45, 45.1, 1.0))
    S, H = np.meshgrid(np.concatenate([sp, -sp]), hd, indexing="ij")
    vx, vy = (S * np.cos(H)).ravel(), (S * np.sin(H)).ravel()
    pred = vx[:, None] * c[None] + vy[:, None] * s[None]
    res = (d[None] - pred + vmax) % (2 * vmax) - vmax
    j = int((np.abs(res) < tol).sum(1).argmax())
    bx, by = vx[j], vy[j]
    res = (d - bx * c - by * s + vmax) % (2 * vmax) - vmax
    m = np.abs(res) < tol
    for _ in range(2):                                       # refine on the inliers, unwrapped around the current solution
        if m.sum() < 4:
            break
        A = np.stack([c[m], s[m]], 1)
        y = bx * c[m] + by * s[m] + res[m]
        bx, by = np.linalg.lstsq(A, y, rcond=None)[0]
        res = (d - bx * c - by * s + vmax) % (2 * vmax) - vmax
        m = np.abs(res) < tol
    return float(bx), float(by), float(m.mean())


def wrap(x, vmax):
    return (x + vmax) % (2 * vmax) - vmax


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    mv = json.load(open(DATA / "labels/motion_v5/motion-v5/labels.json"))["labels"]
    boxes = {(b["trace"], b["row"], b["source"], b["src_idx"]): b for b in json.load(open(DATA / "labels/det_gt/det-gt-v1-dev/boxes.json"))}
    speed_a = {}
    for f in TRACES:
        for r in json.load(open(DATA / f"results/v4_amend/motion_labels/{f}.json"))["labels"]:
            speed_a[(r["trace"], r["row"], r["source"], r["src_idx"])] = r["speed"]
    recs, toks = [], []
    for fold, traces in TRACES.items():
        for trace in refuse_final(traces):
            L = [r for r in mv if r["trace"] == trace and r["counted"] and r["group"] in HALF and r["motion"] in ("moving", "stopped")]
            ts = np.load(TOK / trace / "ts.npy")
            assert np.array_equal(ts, np.load(DATA / "cache/radar_bev/clean" / trace / "ts.npy")), trace
            tokens = np.load(TOK / trace / "tokens.npy", mmap_mode="r")
            prob = np.load(DATA / "cache/radar_bev/clean" / trace / "prob.npy", mmap_mode="r")
            speed = np.load(DATA / "cache/radar_bev/clean" / trace / "speed.npy")
            vmax = json.load(open(DATA / "cache/radar_bev/clean" / trace / "speed_meta.json"))["v_max"]
            store = MetaStore(CFAR / trace)
            rts = np.fromfile(DATA / "iq1m" / trace / "radar/ts", dtype="f8")
            gt_ts = np.load(DATA / "cache/lidar_bev/clean" / trace / "ts.npy")
            ref = np.searchsorted(rts, gt_ts)                 # as sbev/radar_meta.MetaSource: the row's own radar frame
            fits = {}
            n_skip = {"geometry": 0, "fov": 0, "no_cfar_frame": 0}
            for r in sorted(L, key=lambda r: (r["row"], r["source"], r["src_idx"])):
                k = (r["trace"], r["row"], r["source"], r["src_idx"])
                b = boxes.get(k)
                if b is None:
                    n_skip["geometry"] += 1
                    continue
                row, g = int(r["row"]), r["group"]
                rng, az = float(np.hypot(b["x"], b["y"])), float(-np.degrees(np.arctan2(b["y"], b["x"])))
                if not (FOV[0] < az < FOV[1] and rng < RMAX):
                    n_skip["fov"] += 1
                    continue
                ia = int(round((az + 90) / 180 * (N_AZ - 1)))
                ir = min(int(rng / RES), N_RNG - 1)
                toks.append(np.asarray(tokens[row, (ia // 16) * 16 + ir // 16], np.float16))
                h = HALF[g]
                wa, wr = max(1, int(np.ceil(h / max(rng, 0.5) / DAZ))), max(1, int(np.ceil(h / RES)))
                p = np.asarray(prob[row, max(0, ia - wa):ia + wa + 1, max(0, ir - wr):ir + wr + 1], np.float32) / 255
                fi = int(ref[row])
                if fi not in store.pos:
                    n_skip["no_cfar_frame"] += 1
                    toks.pop()
                    continue
                pts = store.frame(fi)
                if fi not in fits:
                    fits[fi] = ego_fit(pts, vmax, float(speed[row]))
                vx, vy, inl = fits[fi]
                pr, pth = np.hypot(pts[:, 0], pts[:, 1]), np.arctan2(pts[:, 1], pts[:, 0])
                bth = np.arctan2(b["y"], b["x"])
                m = (np.abs(pr - rng) <= h) & (np.abs(rng * (pth - bth)) <= h)
                q = pts[m]
                d = q[:, 4].astype(np.float64)
                res = wrap(d - vx * np.cos(pth[m]) - vy * np.sin(pth[m]), vmax) if len(q) and np.isfinite(vx) else np.zeros(0)
                st_line = vx * np.cos(bth) + vy * np.sin(bth) if np.isfinite(vx) else np.nan
                ar = np.abs(res)
                w = 10 ** (q[:, 3] / 10) if len(q) else np.zeros(0)
                recs.append({
                    "fold": fold, "trace": trace, "row": row, "source": r["source"], "src_idx": r["src_idx"], "item": r.get("item"), "group": g,
                    "motion": r["motion"], "auto": r["auto"], "from": r["from"], "speed_auto": speed_a.get(k),
                    "range": rng, "az": az, "t": float(ts[row] - ts[0]), "ego_v": float(speed[row]),
                    "occ_max": float(p.max()), "occ_mean": float(p.mean()), "occ_frac": float((p >= 0.5).mean()),
                    "n_cfar": int(len(q)), "pow_max": float(q[:, 3].max()) if len(q) else 0.0, "pow_sum": float(np.log10(w.sum() + 1)),
                    "d_raw_med": float(np.median(d)) if len(q) else 0.0, "d_raw_absmed": float(np.median(np.abs(d))) if len(q) else 0.0,
                    "d_raw_std": float(d.std()) if len(q) else 0.0,
                    "res_absmed": float(np.median(ar)) if len(ar) else 0.0, "res_absmax": float(ar.max()) if len(ar) else 0.0,
                    "res_frac": float((ar > max(0.25, 1.5 * vmax / 32)).mean()) if len(ar) else 0.0, "res_wabs": float((ar * w).sum() / w.sum()) if len(ar) else 0.0,
                    "has_cfar": int(len(q) > 0), "fit_vx": vx, "fit_vy": vy, "fit_inlier": inl, "static_line": float(st_line), "v_max": vmax,
                    "fit_speed": float(np.hypot(vx, vy)) if np.isfinite(vx) else np.nan,
                })
            print(trace, "boxes", len(L), "kept", sum(1 for x in recs if x["trace"] == trace), "skipped", n_skip, "fitted sweeps", len(fits), flush=True)
    np.save(out / "tokens.npy", np.stack(toks))
    json.dump(recs, open(out / "boxes.json", "w"))
    print("done", len(recs), "boxes", flush=True)


if __name__ == "__main__":
    os.nice(0)
    main()
