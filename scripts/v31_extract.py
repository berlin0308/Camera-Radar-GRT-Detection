"""Protocol v3.1 numbers for the Notebook (2026-11-06): Chamfer at `cd_min` and F@0.5 at F-max, every method, three development folds,
seed 0, plus the paired CAPRA - GRLF differences with block-bootstrap CIs.

  SCOREBOARD_ROOT=<v3.1 store> SCOREBOARD_PROFILE=v31 python -I scripts/v31_extract.py --code <export of the v3.1 code> --out <new folder>

`--code` is a `git archive` of eng/baselines-clean-split at the commit that wrote the store (its scoreboard, fusion, eval, scripts,
configs), imported read only, so records, frames and the bootstrap are the report's own (`scoreboard/v31_report.py`: blocks of 10 s,
the same resample weights, 95 % percentile intervals). Reads the store's reports/long.csv and per-frame records; writes <out>/v31.json only.
Reading rule of the report: Chamfer at `cd_min`, F at F-max (R1 favours radar-anchored heads). Development folds only; no GPU.
"""
import argparse
import csv
import json
import os
import subprocess
import sys
from pathlib import Path

PAIRS = {"R+C": (("raa_rc", "CR"), ("ralf", "CR")), "R+C+L": (("raa_rcl", "CLR"), ("ralf", "CLR"))}   # (CAPRA, GRLF)
METRIC_OP = {"cd": ("cdmin", "chamfer_m"), "f": ("fmax", "f05")}
KEEP = ("cd", "cd_lo", "cd_hi", "f05", "f05_lo", "f05_hi", "gate", "reference_only", "nc_derived", "frames", "blocks")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--code", required=True, help="export of the v3.1 code (read only)")
    ap.add_argument("--commit", required=True, help="the commit --code was exported from")
    ap.add_argument("--out", required=True, help="a new folder")
    a = ap.parse_args()
    if os.environ.get("SCOREBOARD_PROFILE") != "v31" or not os.environ.get("SCOREBOARD_ROOT"):
        raise SystemExit("set SCOREBOARD_ROOT to the v3.1 store and SCOREBOARD_PROFILE=v31")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    sys.path.insert(0, str(Path(a.code).resolve()))

    import numpy as np

    from scoreboard.defs import DATA, FOLDS, ROOT, SCEN
    from scoreboard.load import records
    from scripts.protocol_v3_report import blocks, boot_means, ci, resample_weights

    st = json.load(open(ROOT / "plan.json"))["stride"]
    old = DATA / "scoreboard"
    res = {"commit": a.commit, "store": str(ROOT), "stride": st, "rows": list(SCEN), "folds": list(FOLDS), "long": {}, "paired": {}, "fixed": {}}

    # every column at every operating point, seed 0 (the report's long table)
    with open(ROOT / "reports/long.csv") as f:
        for r in csv.DictReader(f):
            if r["seed"] != "0":
                continue
            res["long"][f"{r['column']}|{r['row']}|{r['fold']}|{r['op']}"] = {k: (r[k] if k == "gate" else r[k] == "True" if k in ("reference_only", "nc_derived") else float(r[k])) for k in KEEP}

    # paired CAPRA - GRLF on the same frames, each metric at its reading operating point
    W = {}
    for fold in FOLDS:
        for sensors, ((ma, oa), (mb, ob)) in PAIRS.items():
            for row in SCEN:
                for metric, (op, col) in METRIC_OP.items():
                    x = records(ma, oa, row, fold, 0, op=op, columns=[col])
                    y = records(mb, ob, row, fold, 0, op=op, columns=[col])
                    j = x.merge(y[["trace", "frame", col]].rename(columns={col: "b"}), on=["trace", "frame"])
                    assert len(j) == len(x) == len(y), (fold, row, metric)
                    bid, nb = blocks({t: g["ts"].to_numpy() for t, g in j.groupby("trace", sort=False)})
                    if nb not in W:
                        W[nb] = resample_weights(nb)
                    v = np.stack([j[col].to_numpy(np.float64), j["b"].to_numpy(np.float64)])
                    b = boot_means(v, bid, W[nb])
                    lo, hi = ci(b[:, 0] - b[:, 1])
                    res["paired"][f"{sensors}|{row}|{fold}|{metric}"] = {"capra": float(v[0].mean()), "grlf": float(v[1].mean()), "d": float(v[0].mean() - v[1].mean()), "lo": lo, "hi": hi, "frames": len(j), "blocks": int(nb)}
        # no-sensor fixed maps on the same frames (old store: their definition did not change)
        cd = records("baseline", "fixed_cd", None, fold, split="test", columns=["chamfer_m"], root=old)
        fx = records("baseline", "fixed_f", None, fold, split="test", columns=["f05"], root=old)
        res["fixed"][fold] = {"cd": float(cd[cd["frame"] % st == 0]["chamfer_m"].mean()), "f05": float(fx[fx["frame"] % st == 0]["f05"].mean())}
        print(fold, "done", flush=True)

    # how far the corrected split moved CAPRA and GRLF (the store's own old-against-new table, same frames)
    ovn = json.load(open(ROOT / "reports/old_vs_new.json"))
    res["old_vs_new"] = [{k: r[k] for k in ("fold", "method", "mode", "row", "cd_old", "cd_new", "d_cd", "d_cd_lo", "d_cd_hi", "f_old", "f_new", "d_f")}
                         for r in ovn if r["seed"] == 0 and (r["method"], r["mode"]) in (("raa_rc", "CR"), ("ralf", "CR"))]
    res["store_status_head"] = subprocess.run(["head", "-3", str(ROOT / "STATUS.md")], capture_output=True, text=True).stdout
    json.dump(res, open(out / "v31.json", "w"), indent=1)
    print(len(res["long"]), "long cells,", len(res["paired"]), "paired")


if __name__ == "__main__":
    main()
