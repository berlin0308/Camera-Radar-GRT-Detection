"""Pass / fail report of the availability-aware fusion runs against the criteria fixed in the plan
(2026-10-03, section 1.6), on the held-out location with validation thresholds.

  python eval/avail_report.py --run avail_gated_v1 --ref sweep_tc_gated_v1t
Reads <root>/results/fusion/<run>/fold_<fold>/test_summary.json, <root>/results/sweep/single_<trace>.json
Writes <root>/results/sweep/avail_report_<run>.md
"""
import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402

from iq1m_paths import DATA  # noqa: E402

RES = 0.08737720774357578


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--run", required=True)
    p.add_argument("--ref", default="sweep_tc_gated_v1t", help="run the no-regression rows are compared with")
    p.add_argument("--fold", default="fifth")
    p.add_argument("--trace", default="outdoor/fifth")
    args = p.parse_args()
    load = lambda run: json.load(open(DATA / "results/fusion" / run / f"fold_{args.fold}/test_summary.json"))["test"]  # noqa: E731
    new, ref = load(args.run), load(args.ref)
    single = json.load(open(DATA / "results/sweep" / f"single_{args.trace.replace('/', '_')}.json"))
    m = lambda d, k: d[k]["mean_m"]  # noqa: E731
    traces = new["clean/CLR"]["traces"]
    tr = args.trace if args.trace in traces else next(iter(traces))  # fold-level --trace (ptbreeze): weights of its first trace
    w = lambda k: new[k]["traces"][tr].get("weights_R_L_C")  # noqa: E731
    radar = single["R/t_clean"]["mean_m"]
    lines = [f"# Availability criteria, run `{args.run}` (reference `{args.ref}`), fold `{args.fold}`\n",
             "| # | criterion | value | limit | reference run | pass |", "|---|---|---|---|---|---|"]

    def row(n, text, value, limit, refv, ok):
        lines.append(f"| {n} | {text} | {value:.3f} | {limit} | {refv if isinstance(refv, str) else f'{refv:.3f}'} | {'yes' if ok else '**no**'} |")
        return ok

    passed = []
    for s in ("night_s3", "night_s4"):
        v = m(new, f"{s}/CR")
        passed.append(row(1, f"{s}: C+R <= 1.10 x R ({radar:.3f})", v, f"{1.1 * radar:.3f}", m(ref, f"{s}/CR"), v <= 1.1 * radar))
    v, cr = m(new, "smoke_s4/CLR"), m(new, "smoke_s4/CR")
    passed.append(row(2, "smoke S4: C+L+R <= 1.10 x C+R", v, f"{1.1 * cr:.3f}", m(ref, "smoke_s4/CLR"), v <= 1.1 * cr))
    v, cr = m(new, "lsector_s4/CLR"), m(new, "lsector_s4/CR")
    passed.append(row(3, "LiDAR sector 180 deg: C+L+R <= C+R", v, f"{cr:.3f}", m(ref, "lsector_s4/CLR"), v <= cr))
    keep = [("clean", "CR")] + [(f"{c}_s{l}", "CR") for c in ("rain", "snow") for l in (1, 2, 3)] + [
        ("lsector_s2", "CLR"), ("lsector_s3", "CLR"), ("lidar_dropout", "CLR")]
    for s, mode in keep:
        v, r = m(new, f"{s}/{mode}"), m(ref, f"{s}/{mode}")
        passed.append(row(4, f"no regression: {s} {mode}", v, f"{1.03 * r:.3f}", r, v <= 1.03 * r))
    if w("clean/CLR") and "by_range" in w("clean/CLR"):
        for s in ("lsector_s2", "lsector_s3", "lsector_s4"):
            v = w(f"{s}/CLR")["region"]["inside"][1]
            passed.append(row(5, f"{s}: LiDAR weight inside the blocked sector", v, "0.05", "—", v <= 0.05))
        if "smokeplume_s4/CLR" in new:
            vis = 5.0  # smoke S4 visibility (configs/degradation.yaml)
            inside = np.array(w("smokeplume_s4/CLR")["region"]["inside_by_range"])[1]
            v = float(inside[int(2 * vis / RES):].mean())
            passed.append(row(5, "smoke plume S4: LiDAR weight inside, beyond 2 x visibility", v, "0.20", "—", v <= 0.2))
        v = w("night_s4/CR")["fov"][2]
        passed.append(row(5, "night S4, C+R: camera weight (FOV cells)", v, "0.05", "—", v <= 0.05))
    lines.append(f"\n{sum(passed)} of {len(passed)} rows pass.\n")
    extra = [k for k in ("smokeplume_s4/CLR", "smokeplume_s4/CR", "night4_lsector3/CLR", "night4_lsector3/CR", "night4_lsector3/R")
             if k in new]
    if extra:
        lines += ["## Held-out local / double failures (mean Chamfer, m)\n", "| scenario / mode | value |", "|---|---|"]
        lines += [f"| {k} | {m(new, k):.3f} |" for k in extra]
    out = DATA / "results/sweep" / f"avail_report_{args.run}.md"
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("->", out)


if __name__ == "__main__":
    main()
