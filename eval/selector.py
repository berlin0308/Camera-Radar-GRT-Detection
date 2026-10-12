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


def main() -> None:
    global TRACE
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--run", default="avail_resid_g1")
    p.add_argument("--hahner", help="prediction-only run with hsmoke_s* scenarios (same checkpoint)")
    p.add_argument("--config", default="configs/fusion/avail_resid_g.yaml")
    p.add_argument("--trace", default=TRACE)
    args = p.parse_args()
    TRACE = args.trace
    cfg = yaml.safe_load(open(REPO / args.config))
    scen = cfg["scenarios"] | cfg["eval_scenarios"]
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
