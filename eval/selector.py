"""Frame-level selector D (Phase 1b S0.3, 10/09): the floor every Stage 1 run must beat.

Per frame, pick one mode of the reference run from the measured availability (eval/availability.py) with one fixed
rule and no learned parameter: a sensor is dropped when its frame-mean availability u is below TAU = 0.5 (half the
clean median). With LiDAR present: u_L >= TAU_L -> C+L+R, else u_C >= TAU_C -> C+R, else the radar alone (GRT at its
validation threshold, `R_t_*`: the honest fallback, not the head's R mode). Without LiDAR: u_C >= TAU_C -> C+R, else
radar. Scored from the stored per-frame metrics (no prediction), frames paired by timestamp; the oracle = per-frame
best mode is the ceiling. TAU_C / TAU_L come from eval/availability.py (clean validation 10th percentiles).
Writes results/sweep/selector_<run>.md.

  python eval/selector.py --run avail_resid_g1 [--hahner pp_g1_hahner]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from eval.availability import FOV, TAU_C, TAU_L, frame_u  # noqa: E402
from iq1m_paths import DATA  # noqa: E402

TRACE = "outdoor/fifth"  # overridden by --trace (fold ptbreeze: run once per test trace)
ROWS16 = ["clean"] + [f"{c}_s{l}" for c in ("night", "rain", "snow", "smoke", "mud") for l in (1, 2, 3)]
ROWS21 = ["clean"] + [f"{c}_s{l}" for c in ("night", "rain", "snow", "smoke", "mud") for l in (1, 2, 3, 4)]
LROWS = ["lsector_s2", "lsector_s3", "lsector_s4", "lidar_dropout", "smoke_s2", "smoke_s3", "smoke_s4",
         "smokeplume_s4", "mud_s3", "rain_s3", "night4_lsector3"]


def chamfer(name: str):
    f = DATA / "results/chamfer" / name / TRACE / "metrics.npz"
    if not f.exists():
        return None
    d = np.load(f)
    return d["chamfer_m"], d["ts"]


def select(run: str, scen: str, spec: dict, with_lidar: bool):
    names = {"CLR": f"fusion_{run}_{scen}_CLR", "CR": f"fusion_{run}_{scen}_CR", "R": f"R_t_{spec['radar']}_fov56"}
    if not with_lidar:
        del names["CLR"]
    m = {k: chamfer(v) for k, v in names.items()}
    if any(v is None for v in m.values()):
        return None
    ts = m["R"][1]
    for v in m.values():
        ts = np.intersect1d(ts, v[1])
    ch = {k: v[0][np.searchsorted(v[1], ts)] for k, v in m.items()}
    idx = np.searchsorted(m["CR"][1], ts)                      # rows of the fusion caches = rows of the aux caches
    uc = frame_u("C", spec["camera"], TRACE)[idx]
    pick = np.where(uc >= TAU_C, ch["CR"], ch["R"])
    if with_lidar:
        ul = frame_u("L", spec["lidar"], TRACE)[idx]
        pick = np.where(ul >= TAU_L, ch["CLR"], pick)
    return pick.mean(), np.minimum.reduce(list(ch.values())).mean(), {k: v.mean() for k, v in ch.items()}


# --- D-v2 (10/14): radar health added, rule fixed before any test number was seen -------------------------------
ALL7 = ["outdoor/fifth", "outdoor/shadyside.central", "outdoor/shadyside.west", "bike/edgewood.back",
        "bike/edgewood.out", "bike/ptbreeze.back", "bike/ptbreeze.out"]
V_OK = 0.2   # radar keeps its Doppler-angle cue above 20 % of v_max (eval/ego_speed_curve.py: the penalty sits below)
H_Q = 99     # radar healthy while the frame-mean Doppler entropy <= clean p99 over the fold's training traces


def h_cut(trace: str) -> float:
    train = [t for t in ALL7 if t.split(".")[0] != trace.split(".")[0]]
    h = np.concatenate([np.load(DATA / "cache/radar_bev/clean" / t / "cube_frame.npy")[:, 2].astype(np.float64) for t in train])
    return float(np.percentile(h, H_Q))


def pick_v2(ch: dict, uc, ul, radar_ok):
    """One mode per frame. LiDAR healthy -> C+L+R. Else camera healthy -> C+R if the radar is healthy, else C alone.
    Else (camera blind) -> R if the radar is healthy, else C+R (both degraded: let the head combine them)."""
    cam = np.where(radar_ok, ch["CR"], ch["C"])
    blind = np.where(radar_ok, ch["R"], ch["CR"])
    pick = np.where(uc >= TAU_C, cam, blind)
    return pick if ul is None else np.where(ul >= TAU_L, ch["CLR"], pick)


def pick_override(ch: dict, uc, ul, radar_ok):
    """Post hoc (10/14, designed after D-v2's result): the trained C+R by default; R only when the camera is unhealthy
    AND the radar is healthy; LiDAR healthy -> C+L+R. Never the camera alone."""
    pick = np.where((uc < TAU_C) & radar_ok, ch["R"], ch["CR"])
    return pick if ul is None else np.where(ul >= TAU_L, ch["CLR"], pick)


def select_v2(run: str, scen: str, spec: dict, with_lidar: bool, hcut: float):
    names = {"CLR": f"fusion_{run}_{scen}_CLR", "CR": f"fusion_{run}_{scen}_CR", "R": f"R_t_{spec['radar']}_fov56",
             "C": f"C_{spec['camera']}_fov56"}
    if not with_lidar:
        del names["CLR"]
    m = {k: chamfer(v) for k, v in names.items()}
    cube = DATA / "cache/radar_bev" / spec["radar"] / TRACE / "cube_frame.npy"
    if any(v is None for v in m.values()) or not cube.exists():
        return None
    ts = m["R"][1]
    for v in m.values():
        ts = np.intersect1d(ts, v[1])
    ch = {k: v[0][np.searchsorted(v[1], ts)] for k, v in m.items()}
    idx = np.searchsorted(m["CR"][1], ts)
    uc = frame_u("C", spec["camera"], TRACE)[idx]
    ul = frame_u("L", spec["lidar"], TRACE)[idx] if with_lidar else None
    sp = DATA / "cache/radar_bev/clean" / TRACE
    v_ok = (np.load(sp / "speed.npy") >= V_OK * json.load(open(sp / "speed_meta.json"))["v_max"])[idx]
    h_ok = (np.load(cube)[:, 2] <= hcut)[idx]
    variants = {"D": np.ones_like(h_ok), "D+V": v_ok, "D+H": h_ok, "D+HV": h_ok & v_ok}
    frames = {k: pick_v2(ch, uc, ul, ok) for k, ok in variants.items()}
    frames["override"] = pick_override(ch, uc, ul, h_ok)
    frames["D (original)"] = (np.where(ul >= TAU_L, ch["CLR"], np.where(uc >= TAU_C, ch["CR"], ch["R"])) if with_lidar
                              else np.where(uc >= TAU_C, ch["CR"], ch["R"]))
    out = {k: v.mean() for k, v in frames.items()}
    return out, np.minimum.reduce(list(ch.values())).mean(), {k: v.mean() for k, v in ch.items()}, float((~h_ok).mean()), float((~v_ok).mean()), (ts, frames, ch)


def main_v2(args, scen) -> None:
    hc = h_cut(TRACE)
    keys = ["D (original)", "D", "D+V", "D+H", "D+HV", "override"]
    rng_res = json.load(open(DATA / "iq1m" / TRACE / "radar/radar.json"))["range_resolution"]
    dumped: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    def dump(row: str, ts, frames, ch) -> None:
        if not args.dump:
            return
        d = DATA / "results/chamfer" / f"sel_override_{args.run}_{row}" / TRACE
        d.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(d / "metrics.npz", chamfer_m=frames["override"], chamfer_bins=frames["override"] / rng_res, ts=ts)
        dumped[row] = (ts, frames["override"], ch["CR"])
    out = [f"# Selector D-v2 on `{args.run}`, `{TRACE}`: radar health from cube entropy (H) and ego-speed (V)\n",
           f"Rule fixed 10/14 before scoring. Radar healthy: frame-mean Doppler entropy <= {hc:.4f} (clean p{H_Q} of the fold's "
           f"training traces) and / or SLAM speed >= {V_OK} v_max. Camera healthy u_C >= {TAU_C}, LiDAR u_L >= {TAU_L}. "
           "D = new rule with the radar always healthy (adds the camera-alone mode only); D (original) = selector of 10/09. "
           "override = C+R by default, R only when the camera is unhealthy and the radar healthy (post hoc, 10/14). "
           "Oracle = best of the scored modes per frame.\n",
           "## C+R rows\n", "| row | " + " | ".join(keys) + " | oracle | C+R | R | C | radar flagged | slow |",
           "|---|" + "---|" * (len(keys) + 6)]
    agg = {k: [] for k in keys + ["oracle", "CR"]}
    for r in ROWS21:
        res = select_v2(args.run, r, scen[r], False, hc)
        if res is None:
            continue
        s, o, m, fh, fv, (ts, frames, ch) = res
        out.append(f"| {r} | " + " | ".join(f"{s[k]:.3f}" for k in keys) + f" | {o:.3f} | {m['CR']:.3f} | {m['R']:.3f} | {m['C']:.3f} | {fh:.2f} | {fv:.2f} |")
        if r in ROWS16:
            dump(r, ts, frames, ch)
            for k in keys:
                agg[k].append(s[k])
            agg["oracle"].append(o); agg["CR"].append(m["CR"])
    n = len(agg["CR"])
    out.append(f"\n**{n} trained rows, mean:** " + ", ".join(f"{k} {np.mean(agg[k]):.3f}" for k in keys)
               + f", oracle {np.mean(agg['oracle']):.3f}, **C+R always {np.mean(agg['CR']):.3f}**\n")
    out += ["## C+L+R rows\n", "| row | " + " | ".join(keys) + " | oracle | C+L+R | C+R | R | C |", "|---|" + "---|" * (len(keys) + 5)]
    rows = [(r, scen[r], args.run) for r in LROWS]
    if args.hahner:
        rows += [(r, sp, args.hahner) for r, sp in yaml.safe_load(open(REPO / f"configs/fusion/{args.hahner}.yaml"))["eval_scenarios"].items()]
    for r, sp, run in rows:
        res = select_v2(run, r, sp, True, hc)
        if res is None:
            continue
        s, o, m, _, _, (ts, frames, ch) = res
        out.append(f"| {r} | " + " | ".join(f"{s[k]:.3f}" for k in keys) + f" | {o:.3f} | {m['CLR']:.3f} | {m['CR']:.3f} | {m['R']:.3f} | {m['C']:.3f} |")
        if args.dump:
            d = DATA / "results/chamfer" / f"sel_override_{run}_{r}" / TRACE
            d.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(d / "metrics.npz", chamfer_m=frames["override"], chamfer_bins=frames["override"] / rng_res, ts=ts)
    if args.dump and len(dumped) == len(ROWS16):   # 16-row mean per frame, for one paired CI of the headline number
        common = dumped[ROWS16[0]][0]
        for ts, _, _ in dumped.values():
            common = np.intersect1d(common, ts)
        sel = np.mean([v[1][np.searchsorted(v[0], common)] for v in dumped.values()], axis=0)
        cr = np.mean([v[2][np.searchsorted(v[0], common)] for v in dumped.values()], axis=0)
        for name, arr in ((f"sel_override_{args.run}_mean16", sel), (f"cr_{args.run}_mean16", cr)):
            d = DATA / "results/chamfer" / name / TRACE
            d.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(d / "metrics.npz", chamfer_m=arr, chamfer_bins=arr / rng_res, ts=common)
        print(f"dumped per-frame override Chamfer for {len(dumped)} rows + mean16 ({len(common)} frames)")
    path = DATA / "results/sweep" / f"selector_v2_{args.run}_{TRACE.replace('/', '_')}.md"
    path.write_text("\n".join(out) + "\n")
    print("\n".join(out)); print("->", path)


def main() -> None:
    global TRACE
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--run", default="avail_resid_g1")
    p.add_argument("--hahner", help="prediction-only run with hsmoke_s* scenarios (same checkpoint)")
    p.add_argument("--config", default="configs/fusion/avail_resid_g.yaml")
    p.add_argument("--trace", default=TRACE)
    p.add_argument("--v2", action="store_true", help="D-v2: radar health (cube entropy, ego-speed) + camera-alone mode")
    p.add_argument("--dump", action="store_true", help="with --v2: write the override's per-frame Chamfer to results/chamfer/sel_override_<run>_<row>")
    args = p.parse_args()
    TRACE = args.trace
    cfg = yaml.safe_load(open(REPO / args.config))
    scen = cfg["scenarios"] | cfg["eval_scenarios"]
    if args.v2:
        return main_v2(args, scen)
    out = [f"# Frame-level selector D on `{args.run}` (TAU_C = {TAU_C}, TAU_L = {TAU_L}, fifth; floor for Stage 1)\n",
           "R = GRT radar alone at its validation threshold (the fallback the selector uses).\n",
           "Selected = one mode per frame from measured availability; oracle = best mode per frame (ceiling).\n",
           "## C+R rows (no LiDAR: C+R vs R per frame)\n", "| row | selected | oracle | C+R | R |", "|---|---|---|---|---|"]
    sel, orc, ref = [], [], []
    for r in ROWS21:
        res = select(args.run, r, scen[r], False)
        if res is None:
            continue
        s, o, m = res
        out.append(f"| {r} | {s:.3f} | {o:.3f} | {m['CR']:.3f} | {m['R']:.3f} |")
        if r in ROWS16:
            sel.append(s); orc.append(o); ref.append(m["CR"])
    out += [f"\n16 trained rows, mean: selected **{np.mean(sel):.3f}**, oracle {np.mean(orc):.3f}, C+R always {np.mean(ref):.3f}\n",
            "## C+L+R rows (C+L+R vs C+R vs R per frame)\n", "| row | selected | oracle | C+L+R | C+R | R |", "|---|---|---|---|---|---|"]
    for r in LROWS:
        res = select(args.run, r, scen[r], True)
        if res is None:
            continue
        s, o, m = res
        out.append(f"| {r} | {s:.3f} | {o:.3f} | {m['CLR']:.3f} | {m['CR']:.3f} | {m['R']:.3f} |")
    if args.hahner:
        hcfg = yaml.safe_load(open(REPO / f"configs/fusion/{args.hahner}.yaml"))["eval_scenarios"]
        out += ["\n## Hahner LiDAR rows (same checkpoint, `%s`)\n" % args.hahner, "| row | selected | oracle | C+L+R | C+R | R |", "|---|---|---|---|---|---|"]
        for r, spec in hcfg.items():
            res = select(args.hahner, r, spec, True)
            if res is not None:
                s, o, m = res
                out.append(f"| {r} | {s:.3f} | {o:.3f} | {m['CLR']:.3f} | {m['CR']:.3f} | {m['R']:.3f} |")
    path = DATA / "results/sweep" / f"selector_{args.run}{'' if TRACE == 'outdoor/fifth' else '_' + TRACE.replace('/', '_')}.md"
    path.write_text("\n".join(out) + "\n")
    print("\n".join(out)); print("->", path)


if __name__ == "__main__":
    main()
