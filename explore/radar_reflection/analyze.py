"""Radar reflection check, analysis (docs/explore/radar-reflection-check-prereg.md + its addendum). CPU only; reads extract.py's cubes, the label table,
SLAM speed and GRT's occupancy `prob` of the labelled rows. Writes features.csv and results.json next to the report.

  IQ1M_DATA=.../data_s4 IQ1M_STRIDE=4 nice -n 19 python -m explore.radar_reflection.analyze --out docs/explore/radar-reflection-check
"""
import argparse
import csv
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402

from explore.radar_reflection import features as F  # noqa: E402
from explore.radar_reflection.extract import LABELS, OUT, VEHICLES, calib_rows  # noqa: E402
from fusion.dev_split import refuse_final  # noqa: E402
from iq1m_paths import DATA  # noqa: E402

NP = ("reflection", "depiction")
SCORES = ("S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8", "S9")
SEED = 0


def trace_setup(trace: str) -> dict:
    """Per trace: cubes, SLAM and scaled vel-head speed per stored row, the label-free Doppler sign."""
    from eval.ego_speed_curve import slam_speed
    d = dict(np.load(OUT / (trace.replace("/", "_") + ".npz")))
    vf = OUT / (trace.replace("/", "_") + "__veh.npz")
    if vf.exists():                                          # vehicle reference rows appended; a row in both files keeps its first copy
        dv = np.load(vf)
        d = {k: np.concatenate([d[k], dv[k]]) for k in ("rows", "P", "vel")}
    rows = d["rows"]
    ts_all = np.load(DATA / "cache/lidar_bev/clean" / trace / "ts.npy")
    rj = json.load(open(DATA / "iq1m" / trace / "radar/radar.json"))
    v_slam = slam_speed(trace, ts_all)
    cal = [r for r in calib_rows(trace, ts_all, 100) if r in set(rows.tolist())]
    pos = {}
    for i, r in enumerate(rows):
        pos.setdefault(int(r), i)
    votes = {s: float(np.mean([F.sign_votes(F.dc_mask(d["P"][pos[r]]), v_slam[r], rj["doppler_resolution"], s) for r in cal])) for s in (+1, -1)}
    sigma = +1 if votes[+1] > votes[-1] else -1
    if abs(votes[+1] - votes[-1]) < 0.02:
        raise SystemExit(f"{trace}: Doppler sign unclear ({votes}); pre-registration says stop")
    moving = [r for r in cal if v_slam[r] > 0.3]
    scale = float(np.median([v_slam[r] / max(d["vel"][pos[r]], 1e-6) for r in moving]))
    mae = float(np.mean([abs(d["vel"][pos[r]] * scale - v_slam[r]) for r in moving]))
    base = np.median(np.stack([F.dc_mask(d["P"][pos[r]]).sum(0) for r in cal]), axis=0)      # [8, 256] label-free per-cell baseline (addendum 1 B, S9)
    return {"trace": trace, "P": d["P"], "pos": pos, "base": base, "ts": ts_all, "dres": rj["doppler_resolution"], "v_slam": v_slam, "vel": d["vel"] * scale,
            "sigma": sigma, "votes": votes, "vel_scale": scale, "vel_mae": mae, "n_cal": len(cal)}


def box_scores(T: dict, r: dict, ego: str, tau_fixed=None, nbins: int = 1) -> dict:
    i = T["pos"][int(r["row"])]
    P = F.dc_mask(T["P"][i])
    th, rng = float(r["az"]), float(r["range"])
    ab, rb = F.az_bin(th), F.rng_bin(rng)
    v = float(T["v_slam"][int(r["row"])]) if ego == "slam" else float(T["vel"][i])
    vax = F.v_axis(T["dres"])
    vres = F.residual(vax, F.v_static(v, th, T["sigma"]))
    X = F.window(P, ab, rb, nbins=nbins)
    thr = F.tau(v) if tau_fixed is None else tau_fixed
    s7, s8, s9 = F.amp_scores(P, ab, rb, rng, T["base"])
    return {"S1": F.s1_contrast(P, ab, rb), "S2": F.s2_nonstatic(X, vres, thr), "S3": F.s3_spread(X, vres), "S4": float(F.s4_points(X, P)), "S2pt": F.s2_points(X, P, vres, thr),
            "S7": s7, "S8": s8, "S9": s9, "v_ego": v}


def occ_scores(trace: str, rows_r: list) -> dict:
    prob = np.load(DATA / "cache/radar_bev/clean" / trace / "prob.npy", mmap_mode="r")
    out = {}
    for r in rows_r:
        th, rng, row = float(r["az"]), float(r["range"]), int(r["row"])
        c0 = int(round((th - 5 + 90) / 180 * 1023)); c1 = int(round((th + 5 + 90) / 180 * 1023)) + 1
        rb = F.rng_bin(rng)
        w = np.asarray(prob[row][max(c0, 0):min(c1, 1024), max(rb - F.HALF, 0):rb + F.HALF + 1], np.float32) / 255.0
        out[r["id"]] = (float(w.max()), float(w.mean()))
    return out


def block_ids(rows: list, T: dict) -> list:
    return [f'{r["trace"]}:{int((T[r["trace"]]["ts"][int(r["row"])] - T[r["trace"]]["ts"][0]) // 10)}' for r in rows]


def auc_row(rows: list, score: str, a_lab, p_lab, platform, tol: float, T: dict, seed: int = SEED, match_also: tuple | None = None, minv: float = -1.0):
    """Pair-level AUC of `score` (rows carry the score values) for a_lab (non-person side) vs p_lab (pedestrian) on a platform."""
    sel = lambda labs: [r for r in rows if r["label"] in labs and (platform == "all" or r["platform"] == platform) and r["v_ego_slam"] >= minv]
    a, p = sel(a_lab), sel(p_lab)
    if len(a) < 10 or len(p) < 10:
        return {"n_a": len(a), "n_p": len(p), "pairs": 0, "auc": None}
    A = F.pair_matrix([r["range"] for r in a], [r["trace"] for r in a], [r["range"] for r in p], [r["trace"] for r in p], tol)
    if match_also:                                           # post-hoc: also require |difference of this score| <= tolerance
        k, t2 = match_also
        A &= np.abs(np.array([r[k] for r in a], float)[:, None] - np.array([r[k] for r in p], float)[None, :]) <= t2
    sa, sp = np.array([r[score] for r in a], float), np.array([r[score] for r in p], float)
    auc, lo, hi = F.block_bootstrap_auc(sa, sp, A, block_ids(a, T), block_ids(p, T), seed=seed)
    return {"n_a": len(a), "n_p": len(p), "pairs": int(A.sum()), "auc": auc, "lo": lo, "hi": hi}


def rate_row(rows: list, labs, platform: str, thr: float, T: dict, n_boot: int = 2000) -> dict:
    sel = [r for r in rows if r["label"] in labs and (platform == "all" or r["platform"] == platform) and not np.isnan(r["S2"])]
    if len(sel) < 10:
        return {"n": len(sel), "rate": None}
    x = np.array([r["S2"] >= thr for r in sel], float)
    blk = np.array(block_ids(sel, T))
    ub = np.unique(blk)
    idx = {b: np.flatnonzero(blk == b) for b in ub}
    rng = np.random.default_rng(SEED)
    vals = []
    for _ in range(n_boot):
        draw = rng.choice(ub, len(ub))
        ii = np.concatenate([idx[b] for b in draw])
        vals.append(x[ii].mean())
    return {"n": len(sel), "rate": float(x.mean()), "lo": float(np.percentile(vals, 2.5)), "hi": float(np.percentile(vals, 97.5))}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    lab = [r for r in csv.DictReader(open(LABELS)) if r["label"] in ("pedestrian", "reflection", "depiction", "other")]
    lab += list(csv.DictReader(open(VEHICLES)))                # the vehicle reference class (addendum 1 B); never mixed into N, P or K
    traces = sorted({r["trace"] for r in lab})
    refuse_final(traces)
    T = {t: trace_setup(t) for t in traces}
    for r in lab:
        r["range"], r["az"], r["row"] = float(r["range"]), float(r["az"]), int(r["row"])
    for t in traces:
        occ = occ_scores(t, [r for r in lab if r["trace"] == t])
        for r in lab:
            if r["trace"] == t:
                r["S5"], r["S6"] = occ[r["id"]]
    variants = {"slam": {}, "vel": {}, "tau0.3": {"tau_fixed": 0.3}, "tau0.5": {"tau_fixed": 0.5}, "tau1.0": {"tau_fixed": 1.0}, "az3": {"nbins": 3}}
    for r in lab:
        t = T[r["trace"]]
        base = box_scores(t, r, "slam")
        r.update({k: base[k] for k in ("S1", "S2", "S3", "S4", "S7", "S8", "S9", "S2pt")})
        r["v_ego_slam"] = base["v_ego"]
        r["v_ego_vel"] = float(t["vel"][t["pos"][r["row"]]])
        r["S2_vel"] = box_scores(t, r, "vel")["S2"]
        for k in ("tau0.3", "tau0.5", "tau1.0", "az3"):
            r["S2_" + k] = box_scores(t, r, "slam", **variants[k])["S2"]
    res = {"setup": {t: {k: T[t][k] for k in ("sigma", "votes", "vel_scale", "vel_mae", "n_cal")} for t in traces}, "auc": {}, "rate": {}, "sens": {}, "desc": {}}
    groups = {"N": NP, "reflection": ("reflection",), "depiction": ("depiction",), "K_other": ("other",), "V": ("vehicle",)}
    P_ = ("pedestrian",)
    for plat in ("handheld", "bike", "all"):
        for g, labs in groups.items():
            for s in SCORES:
                res["auc"][f"{plat}|{g}|{s}"] = auc_row(lab, s, labs, P_, plat, 1.0, T)
        for g in ("N", "K_other", "V"):
            res["auc"][f"{plat}|{g}|S2_vel"] = auc_row(lab, "S2_vel", groups[g], P_, plat, 1.0, T)
    # multi-score M, held-out
    for plat in ("handheld", "all"):
        for g in ("N", "K_other"):
            sub = [r for r in lab if r["label"] in groups[g] + P_ and (plat == "all" or r["platform"] == plat)]
            X = np.array([[r["S1"], r["S2"], r["S3"], np.log1p(r["S4"]), r["S5"]] for r in sub], float)    # pre-registered M: S1-S5
            keep = ~np.isnan(X).any(1)
            sub, X = [r for r, k in zip(sub, keep) if k], X[keep]
            y = np.array([r["label"] == "pedestrian" for r in sub], float)
            sc = F.logistic_cv_scores(X, y, block_ids(sub, T))
            for r, v in zip(sub, sc):
                r["M"] = float(v)
            res["auc"][f"{plat}|{g}|M"] = auc_row(sub, "M", groups[g], P_, plat, 1.0, T)
    for tau_name in ("tau0.3", "tau0.5", "tau1.0", "az3"):
        res["sens"][f"S2_{tau_name}"] = auc_row(lab, "S2_" + tau_name, NP, P_, "handheld", 1.0, T)
    for tol in (0.5, 2.0):
        res["sens"][f"tol{tol}"] = auc_row(lab, "S2", NP, P_, "handheld", tol, T)
    res["sens"]["moving_v>=1"] = auc_row(lab, "S2", NP, P_, "handheld", 1.0, T, minv=1.0)
    res["sens"]["moving_v>=1_K"] = auc_row(lab, "S2", ("other",), P_, "handheld", 1.0, T, minv=1.0)
    res["posthoc"] = {"S2_matched_S1_2dB": auc_row(lab, "S2", NP, P_, "handheld", 1.0, T, match_also=("S1", 2.0)),
                      "S2_matched_S1_2dB_K": auc_row(lab, "S2", ("other",), P_, "handheld", 1.0, T, match_also=("S1", 2.0)),
                      "S2_matched_S1_2dB_V": auc_row(lab, "S2", ("vehicle",), P_, "handheld", 1.0, T, match_also=("S1", 2.0)),
                      "S2pt": auc_row(lab, "S2pt", NP, P_, "handheld", 1.0, T), "S2pt_K": auc_row(lab, "S2pt", ("other",), P_, "handheld", 1.0, T),
                      "S1_matched_S1_n/a": None}
    res["posthoc"].pop("S1_matched_S1_n/a")
    ped = [r for r in lab if r["label"] == "pedestrian" and r["platform"] == "handheld"]
    s2p = np.array([r["S2"] for r in ped], float)
    res["posthoc"]["ped_handheld_S2_pctiles"] = {str(q): float(np.nanpercentile(s2p, q)) for q in (10, 25, 50, 75, 90)}
    res["posthoc"]["ped_handheld_corr_S2_S1"] = float(np.corrcoef(s2p[~np.isnan(s2p)], np.array([r["S1"] for r in ped], float)[~np.isnan(s2p)])[0, 1])
    for plat in ("handheld", "bike"):
        for g, labs in {**groups, "pedestrian": P_}.items():
            res["rate"][f"{plat}|{g}"] = rate_row(lab, labs, plat, 0.2, T)
            sel = [r for r in lab if r["label"] in labs and r["platform"] == plat]
            if sel:
                q = lambda k: [float(np.nanmedian([r[k] for r in sel]))]
                res["desc"][f"{plat}|{g}"] = {"n": len(sel), "range_med": q("range")[0], "v_ego_med": q("v_ego_slam")[0], "S1_med": q("S1")[0], "S2_med": q("S2")[0],
                                              "S3_med": q("S3")[0], "S4_med": q("S4")[0], "S5_med": q("S5")[0], "S6_med": q("S6")[0], "frac_moving": float(np.mean([r["v_ego_slam"] >= 1 for r in sel]))}
    out = Path(a.out)
    cols = ["id", "label", "trace", "row", "platform", "range", "az", "v_ego_slam", "v_ego_vel", "S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8", "S9", "S2pt", "S2_vel", "S2_tau0.3", "S2_tau0.5", "S2_tau1.0", "S2_az3"]
    with open(out / "features.csv", "w", newline="") as f:
        w = csv.DictWriter(f, cols, extrasaction="ignore")
        w.writeheader()
        for r in lab:
            w.writerow({k: (f"{r[k]:.5g}" if isinstance(r.get(k), float) else r.get(k, "")) for k in cols})
    json.dump(res, open(out / "results.json", "w"), indent=1)
    print("wrote", out / "features.csv", out / "results.json")


if __name__ == "__main__":
    main()
