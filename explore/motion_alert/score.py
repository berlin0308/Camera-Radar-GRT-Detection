"""explore/motion-alert: scoring of parts 1 and 2 (8) from closing.py's outputs, as pre-registered (docs/explore/motion-alert-prereg.md). CPU only.

  IQ1M_DATA=<root>/data_s4 python explore/motion_alert/score.py --out docs/explore/motion-alert-assets
"""
import argparse
import json
import math
import pickle
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from iq1m_paths import SWEEP_DATA  # noqa: E402

D = SWEEP_DATA / "explore/motion-alert"
FOLDS = ("fifth", "central", "ptbreeze")
KILL_MPS, C_MIN, T_MAIN, T_SENS = 0.7, 0.5, 3.0, 5.0
EGO_BINS = [("< 0.3", 0.0, 0.3), ("0.3 to 1.2", 0.3, 1.2), (">= 1.2", 1.2, math.inf)]
MIN_BOX, MIN_BLOCK = 40, 15
NRES, SEED = 2000, 0


def wquant(x: np.ndarray, w: np.ndarray, q: float) -> float:
    m = w > 0
    if not m.any():
        return float("nan")
    x, w = x[m], w[m]
    o = np.argsort(x)
    c = np.cumsum(w[o])
    return float(x[o][min(np.searchsorted(c, q * c[-1]), len(c) - 1)])


class Boot:
    """Block bootstrap over the pooled (fold, 10 s block) ids of the boxes: one weight matrix for every statistic."""

    def __init__(self, keys: list):
        u = sorted(set(keys))
        self.idx = {k: i for i, k in enumerate(u)}
        rng = np.random.default_rng(SEED)
        self.W = rng.multinomial(len(u), np.full(len(u), 1.0 / len(u)), size=NRES).astype(float)

    def ci(self, keys: list, stat) -> list:
        """stat(weights per item) -> float; point (unit weights) and 95 % percentile interval."""
        b = np.array([self.idx[k] for k in keys], int)
        pt = stat(np.ones(len(b)))
        vs = np.array([stat(w[b]) for w in self.W]) if len(b) else np.array([np.nan])
        vs = vs[np.isfinite(vs)]
        return [pt, *(np.percentile(vs, [2.5, 97.5]).tolist() if len(vs) else [np.nan, np.nan])]


def load() -> tuple:
    boxes, sweeps = [], []
    for f in FOLDS:
        p = D / f"closing_{f}.pkl"
        if p.exists():
            d = pickle.load(open(p, "rb"))
            boxes += d["boxes"]
            sweeps += d["sweeps"]
    return boxes, sweeps


def sign_from_sweeps(sweeps: list) -> float:
    """Pre-registered convention: from the static-world fit against the SLAM ego velocity (sensor frame), never from the object reference.
    fit ~ -v_ego means the Doppler value is the range rate (positive = receding) and the residual is the object's own radial velocity."""
    a = np.array([[s["fit_vx"], s["fit_vy"], s["ego_sx"], s["ego_sy"]] for s in sweeps], float)
    ok = np.isfinite(a).all(1) & (np.hypot(a[:, 2], a[:, 3]) > 0.5)
    r = (a[ok, 0] * a[ok, 2] + a[ok, 1] * a[ok, 3]) / (a[ok, 2] ** 2 + a[ok, 3] ** 2)
    med = float(np.median(r))
    assert abs(abs(med) - 1) < 0.1, med
    return -1.0 if med > 0 else 1.0, med, int(ok.sum())


def fmt(v, p=2, sign=False):
    if v is None or not np.isfinite(v[0]):
        return "n/a"
    f = (lambda x: f"{x:+.{p}f}") if sign else (lambda x: f"{x:.{p}f}")
    return f"{f(v[0])} [{f(v[1])}, {f(v[2])}]"


def err_row(B: Boot, rows: list, name: str, use: str = "vr_rad") -> dict:
    """n boxes (with a reference), blocks, coverage, and on boxes with a reading: MAE, bias, p90 |e|."""
    n, blocks = len(rows), len({(r["fold"], r["block"]) for r in rows})
    keys = [(r["fold"], r["block"]) for r in rows]
    has = np.array([np.isfinite(r[use]) for r in rows], bool)
    out = {"name": name, "n": n, "blocks": blocks, "small": n < MIN_BOX or blocks < MIN_BLOCK}
    if not n:
        return out
    out["coverage"] = B.ci(keys, lambda w: float((w * has).sum() / w.sum()))
    rr = [r for r, h in zip(rows, has) if h]
    if rr:
        ref = "vrel_ref" if use == "vrel_rad" else "vr_ref"
        e = np.array([r[use] - r[ref] for r in rr])
        k2 = [(r["fold"], r["block"]) for r in rr]
        out["n_read"] = len(rr)
        out["mae"] = B.ci(k2, lambda w: wquant(np.abs(e), w, 0.5))
        out["bias"] = B.ci(k2, lambda w: wquant(e, w, 0.5))
        out["p90"] = B.ci(k2, lambda w: wquant(np.abs(e), w, 0.9))
    return out


def pr(B: Boot, rows: list, fired, positive) -> dict:
    keys = [(r["fold"], r["block"]) for r in rows]
    f = np.array([bool(fired(r)) for r in rows])
    p = np.array([bool(positive(r)) for r in rows])
    return {"n": len(rows), "pos": int(p.sum()), "fired": int(f.sum()), "tp": int((f & p).sum()),
            "precision": B.ci(keys, lambda w: float((w * (f & p)).sum() / (w * f).sum()) if (w * f).sum() > 0 else np.nan),
            "recall": B.ci(keys, lambda w: float((w * (f & p)).sum() / (w * p).sum()) if (w * p).sum() > 0 else np.nan)}


def approaching(v, rng, T=None):
    """Closing speed c = -v_r; approaching if c >= 0.5 m/s; alert if also range / c <= T."""
    if v is None or not np.isfinite(v):
        return False
    c = -v
    return c >= C_MIN and (T is None or rng / c <= T)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    boxes, sweeps = load()
    sgn, med, nsw = sign_from_sweeps(sweeps)
    R = {"sign": {"factor_on_residual": sgn, "median_fit_dot_ego_over_ego2": med, "sweeps": nsw}}
    for b in boxes:
        b["vr_rad"] = sgn * b["res_w"] if b["n_pts"] else np.nan
        b["vr_strong"] = sgn * b["res_strong"] if b["n_pts"] else np.nan
        b["vrel_rad"] = sgn * (b["res_w"] + b["static"]) if b["n_pts"] else np.nan
    ref = [b for b in boxes if b["ref_n"] >= 7 and np.isfinite(b["vr_ref"])]
    B = Boot([(b["fold"], b["block"]) for b in boxes])
    R["counts"] = {"near_boxes": len(boxes), "with_reference": len(ref)}
    # ---- error rows
    rows = []
    for g in ("vru", "vehicle"):
        for st in ("all", "moving", "stopped"):
            sel = [b for b in ref if b["group"] == g and (st == "all" or b["motion"] == st)]
            rows.append(err_row(B, sel, f"{g} {st}, pooled"))
            for f in FOLDS:
                rows.append(err_row(B, [b for b in sel if b["fold"] == f], f"{g} {st}, {f}"))
        for lo, hi in ((0, 5), (5, 10)):
            rows.append(err_row(B, [b for b in ref if b["group"] == g and lo <= b["range"] < hi], f"{g} all, range {lo} to {hi} m"))
            rows.append(err_row(B, [b for b in ref if b["group"] == g and b["motion"] == "moving" and lo <= b["range"] < hi], f"{g} moving, range {lo} to {hi} m"))
        for name, lo, hi in EGO_BINS:
            rows.append(err_row(B, [b for b in ref if b["group"] == g and lo <= b["slam_speed"] < hi], f"{g} all, ego {name} m/s"))
            rows.append(err_row(B, [b for b in ref if b["group"] == g and b["motion"] == "moving" and lo <= b["slam_speed"] < hi], f"{g} moving, ego {name} m/s"))
    vm = [b for b in ref if b["group"] == "vehicle"]
    rows.append(err_row(B, [b for b in vm if abs(b["vr_ref"]) <= b["v_max"]], "vehicle all, |ref v_r| <= v_max"))
    rows.append(err_row(B, [b for b in vm if abs(b["vr_ref"]) > b["v_max"]], "vehicle all, |ref v_r| > v_max (aliased)"))
    R["error_rows"] = rows
    sens = [err_row(B, [b for b in ref if b["group"] == g and b["motion"] == "moving"], f"{g} moving, pooled, strongest point", "vr_strong") for g in ("vru", "vehicle")]
    sens += [err_row(B, [b for b in ref if b["group"] == g and b["motion"] == "moving"], f"{g} moving, pooled, relative range rate", "vrel_rad") for g in ("vru", "vehicle")]
    R["sensitivity_rows"] = sens
    kill = next(r for r in rows if r["name"] == "vru moving, pooled")
    R["kill"] = {"population": "vru moving, pooled", "mae": kill.get("mae"), "threshold": KILL_MPS, "time_to_reach_built": bool(kill["mae"][0] <= KILL_MPS)}
    # ---- flags
    R["flags"] = {}
    for g in ("vru", "vehicle"):
        sel = [b for b in ref if b["group"] == g]
        R["flags"][f"{g} approaching"] = pr(B, sel, lambda b: approaching(b["vr_rad"], b["range"]), lambda b: approaching(b["vr_ref"], b["range"]))
        ms = [b for b in sel if b["motion"] in ("moving", "stopped")]
        R["flags"][f"{g} moving (|v_r| >= 0.5) vs motion-v5 moving"] = pr(B, ms, lambda b: np.isfinite(b["vr_rad"]) and abs(b["vr_rad"]) >= C_MIN,
                                                                           lambda b: b["motion"] == "moving")
    # ---- alert + lead time
    if R["kill"]["time_to_reach_built"]:
        R["alert"] = {}
        for g in ("vru", "vehicle", "both"):
            sel = [b for b in ref if g == "both" or b["group"] == g]
            for T in (T_MAIN, T_SENS):
                pos = lambda b, T=T: approaching(b["vr_ref"], b["range"], T)
                R["alert"][f"{g} T={T:g}"] = {m: pr(B, sel, lambda b, m=m, T=T: approaching(b[m], b["range"], T), pos)
                                              for m in ("vr_rad", "k5", "k3")}
        R["lead"] = {}
        for T in (T_MAIN, T_SENS):
            ev = {}
            for b in ref:
                if approaching(b["vr_ref"], b["range"], T) and b.get("track_start") is not None:
                    ev.setdefault((b["trace"], b["group"], b["track_start"], tuple(b["track_start_xy"])), []).append(b)
            res = []
            for k, bs in ev.items():
                bs.sort(key=lambda b: b["t"])
                tr = next((b["t"] for b in bs if approaching(b["vr_rad"], b["range"], T)), None)
                tl = next((b["t"] for b in bs if approaching(b["k5"], b["range"], T)), None)
                res.append({"group": bs[0]["group"], "n_boxes": len(bs), "radar": tr, "lidar_k5": tl, "lead": None if tr is None or tl is None else tl - tr,
                            "first_k5_ready": bool(np.isfinite(bs[0]["k5"]))})
            leads = np.array([r["lead"] for r in res if r["lead"] is not None])
            R["lead"][f"T={T:g}"] = {"events": len(res), "radar_fires": sum(r["radar"] is not None for r in res),
                                     "lidar_k5_fires": sum(r["lidar_k5"] is not None for r in res),
                                     "both": int(len(leads)), "radar_only": sum(r["radar"] is not None and r["lidar_k5"] is None for r in res),
                                     "lidar_only": sum(r["radar"] is None and r["lidar_k5"] is not None for r in res),
                                     "lead_median_s": float(np.median(leads)) if len(leads) else None,
                                     "radar_first": int((leads > 0).sum()), "same_row": int((leads == 0).sum()), "lidar_first": int((leads < 0).sum()),
                                     "k5_not_ready_at_first_box": sum(not r["first_k5_ready"] for r in res)}
        # first look: reference-positive boxes the radar flags while the LiDAR k5 track is too young
        posb = [b for b in ref if approaching(b["vr_ref"], b["range"], T_MAIN)]
        R["first_look"] = {"ref_positive": len(posb), "radar_fires": sum(approaching(b["vr_rad"], b["range"], T_MAIN) for b in posb),
                           "radar_fires_k5_not_ready": sum(approaching(b["vr_rad"], b["range"], T_MAIN) and not np.isfinite(b["k5"]) for b in posb)}
    # ---- cr_tok detections (fifth)
    pd_ = D / "dets_cr_tok_fifth.pkl"
    if pd_.exists():
        dd = pickle.load(open(pd_, "rb"))
        bx = {(b["trace"], b["row"], b["ti"]): b for b in boxes if b["fold"] == "fifth"}
        dets = dd["dets"]
        for d in dets:
            d["fold"] = "fifth"
            d["vr_rad"] = sgn * d["res_w"] if d["n_pts"] else np.nan
            b = bx.get((d["trace"], d["row"], d["ti"])) if d["out"] == "tp" else None
            d["vr_ref"] = b["vr_ref"] if b is not None and b["ref_n"] >= 7 else np.nan
            d["motion"] = b["motion"] if b is not None else None
        tp = [d for d in dets if d["out"] == "tp" and np.isfinite(d["vr_ref"])]
        C = {"thresholds": dd["thr"], "nms": dd["nms"], "near_dets": len(dets), "tp": sum(d["out"] == "tp" for d in dets),
             "tp_with_reference": len(tp), "rows": []}
        for g in ("vru", "vehicle"):
            for st in ("all", "moving", "stopped"):
                sel = [d for d in tp if d["g"] == g and (st == "all" or d["motion"] == st)]
                for d in sel:
                    d["group"] = g
                C["rows"].append(err_row(B, sel, f"cr_tok TP {g} {st}"))
        if R["kill"]["time_to_reach_built"]:
            C["alert"] = {}
            for g in ("vru", "vehicle"):
                for T in (T_MAIN, T_SENS):
                    pos_boxes = [b for b in ref if b["fold"] == "fifth" and b["group"] == g and approaching(b["vr_ref"], b["range"], T)]
                    fired = [d for d in dets if d["g"] == g and approaching(d["vr_rad"], d["range"], T)]
                    hit = {(d["trace"], d["row"], d["ti"]) for d in fired if d["out"] == "tp" and np.isfinite(d["vr_ref"]) and approaching(d["vr_ref"], d["range"], T)}
                    unk = [d for d in fired if d["out"] == "tp" and not np.isfinite(d["vr_ref"])]
                    fa = [d for d in fired if not (d["out"] == "tp" and np.isfinite(d["vr_ref"]) and approaching(d["vr_ref"], d["range"], T)) and d not in unk]
                    C["alert"][f"{g} T={T:g}"] = {"ref_positive_boxes": len(pos_boxes), "recall": len({(b["trace"], b["row"], b["ti"]) for b in pos_boxes} & hit) / max(len(pos_boxes), 1),
                                                  "fired": len(fired), "fired_true": len(hit), "fired_on_box_without_reference": len(unk), "false_alarms": len(fa),
                                                  "precision": len(hit) / max(len(hit) + len(fa), 1), "false_alarm_kinds": {k: sum(d["out"] == k for d in fa) for k in {d["out"] for d in fa}}}
        R["cr_tok"] = C
    # ---- part 2 (8): radar-only ego speed
    E = {}
    for f in FOLDS + ("pooled",):
        ss = [s for s in sweeps if (f == "pooled" or s["fold"] == f) and np.isfinite(s["free_vx"])]
        if not ss:
            continue
        rs = np.hypot([s["free_vx"] for s in ss], [s["free_vy"] for s in ss])
        sl = np.array([s["slam_speed"] for s in ss])
        e = rs - sl
        keys = [(s["fold"], s["block"]) for s in ss]
        Bs = Boot(keys)
        stop_r, stop_s = rs < 0.3, sl < 0.3
        E[f] = {"sweeps": len(ss), "of": sum(1 for s in sweeps if f == "pooled" or s["fold"] == f), "mae": Bs.ci(keys, lambda w: wquant(np.abs(e), w, 0.5)),
                "bias": Bs.ci(keys, lambda w: wquant(e, w, 0.5)), "p90": Bs.ci(keys, lambda w: wquant(np.abs(e), w, 0.9)),
                "slam_stopped": int(stop_s.sum()), "radar_stopped": int(stop_r.sum()), "both_stopped": int((stop_r & stop_s).sum()),
                "stopped_precision": float((stop_r & stop_s).sum() / max(stop_r.sum(), 1)), "stopped_recall": float((stop_r & stop_s).sum() / max(stop_s.sum(), 1)),
                "v_max": "/".join(sorted({f"{s['v_max']:.2f}" for s in ss})), "slam_speed_median": float(np.median(sl)), "frac_slam_above_vmax": float(np.mean([s["slam_speed"] > s["v_max"] for s in ss]))}
        if E[f]["slam_stopped"]:
            E[f]["stopped_precision_ci"] = Bs.ci(keys, lambda w: float((w * (stop_r & stop_s)).sum() / max((w * stop_r).sum(), 1e-9)))
            E[f]["stopped_recall_ci"] = Bs.ci(keys, lambda w: float((w * (stop_r & stop_s)).sum() / max((w * stop_s).sum(), 1e-9)))
    R["ego_speed"] = E
    (out / "part1_part2ego.json").write_text(json.dumps(R, indent=1, default=float))
    render(R, out)


def render(R: dict, out: Path) -> None:
    M = ["# Part 1 and part 2 (radar ego speed), generated by explore/motion_alert/score.py", ""]
    M += [f"Doppler sign from the static-world fit: fit . v_ego / |v_ego|^2 median {R['sign']['median_fit_dot_ego_over_ego2']:.3f} over "
          f"{R['sign']['sweeps']} sweeps, so the residual is used with factor {R['sign']['factor_on_residual']:+.0f} (v_r > 0 = receding).", ""]
    M += ["## Radial-speed error (m/s; radar - LiDAR track reference), boxes with a reference", "",
          "| row | n (blocks) | share with a reading | n read | median abs error | bias | p90 abs error |", "|---|---|---|---|---|---|---|"]
    for r in R["error_rows"] + R["sensitivity_rows"]:
        tag = " (n too small)" if r["small"] else ""
        M.append(f"| {r['name']}{tag} | {r['n']} ({r['blocks']}) | {fmt(r.get('coverage'))} | {r.get('n_read', 0)} | {fmt(r.get('mae'))} | "
                 f"{fmt(r.get('bias'), sign=True)} | {fmt(r.get('p90'))} |")
    k = R["kill"]
    M += ["", f"**Kill criterion:** {k['population']} median absolute error {fmt(k['mae'])} m/s against {k['threshold']} m/s: "
          f"time to reach {'BUILT' if k['time_to_reach_built'] else 'NOT built (flag only)'}.", ""]
    M += ["## Flags (precision, recall)", "", "| flag | n | positives | fired | precision | recall |", "|---|---|---|---|---|---|"]
    for name, v in R["flags"].items():
        M.append(f"| {name} | {v['n']} | {v['pos']} | {v['fired']} | {fmt(v['precision'])} | {fmt(v['recall'])} |")
    if "alert" in R:
        M += ["", "## Alert: approaching and will reach within T s (per box)", "", "| class, T | method | positives | fired | precision | recall |", "|---|---|---|---|---|---|"]
        for name, ms in R["alert"].items():
            for m, v in ms.items():
                M.append(f"| {name} | {dict(vr_rad='radar, 1 sweep', k5='LiDAR track, k = 5', k3='LiDAR track, k = 3')[m]} | {v['pos']} | {v['fired']} | "
                         f"{fmt(v['precision'])} | {fmt(v['recall'])} |")
        M += ["", "## Lead time over events (reference-positive track), radar at label rows vs LiDAR k = 5", "", "```", json.dumps(R["lead"], indent=1),
              json.dumps(R["first_look"], indent=1), "```"]
    if "cr_tok" in R:
        C = R["cr_tok"]
        M += ["", "## cr_tok (C+R-GRT) detections on fifth", "", f"thresholds {C['thresholds']}, NMS {C['nms']}; near detections {C['near_dets']}, TP {C['tp']}, "
              f"TP on a box with a reference {C['tp_with_reference']}", "", "| row | n (blocks) | share with a reading | n read | median abs error | bias | p90 |", "|---|---|---|---|---|---|---|"]
        for r in C["rows"]:
            M.append(f"| {r['name']}{' (n too small)' if r['small'] else ''} | {r['n']} ({r['blocks']}) | {fmt(r.get('coverage'))} | {r.get('n_read', 0)} | "
                     f"{fmt(r.get('mae'))} | {fmt(r.get('bias'), sign=True)} | {fmt(r.get('p90'))} |")
        if "alert" in C:
            M += ["", "```", json.dumps(C["alert"], indent=1), "```"]
    M += ["", "## Part 2: radar-only ego speed (no SLAM prior) against SLAM", "",
          "| fold | sweeps fitted / all | v_max | SLAM median | share SLAM > v_max | median abs error | bias | p90 | stopped (SLAM / radar / both) | stopped precision | stopped recall |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for f, e in R["ego_speed"].items():
        M.append(f"| {f} | {e['sweeps']} / {e['of']} | {e['v_max']} | {e['slam_speed_median']:.2f} | {e['frac_slam_above_vmax']:.3f} | {fmt(e['mae'])} | "
                 f"{fmt(e['bias'], sign=True)} | {fmt(e['p90'])} | {e['slam_stopped']} / {e['radar_stopped']} / {e['both_stopped']} | "
                 f"{fmt(e.get('stopped_precision_ci')) if e['slam_stopped'] else 'n/a'} | {fmt(e.get('stopped_recall_ci')) if e['slam_stopped'] else 'n/a'} |")
    (out / "part1_part2ego.md").write_text("\n".join(M) + "\n")
    print("\n".join(M))


if __name__ == "__main__":
    main()
