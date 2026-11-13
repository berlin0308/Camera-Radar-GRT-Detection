"""B1 on Po-Lin's red-rover captures (design section 9, descriptive): per-frame records of the gated frames and the comparison with the stored real-world records.

  records  python -m explore.gate.b1_realworld records    # offline records of the B1 forward's shards (split `realworld`) at fold fifth's C+R-GRT cd_min
  report   python -m explore.gate.b1_realworld report     # gate behaviour and C+R-GRT+B1 against C+R-GRT and C+R-CFAR on the primary windows -> <OUT>/b1/realworld.json

Needs IQ1M_DATA = the capture data root (`data_s4/realworld_v4`, stride 4), SCOREBOARD_PROFILE=v31 and SCOREBOARD_ROOT = V4_ROOT = <OUT>/b1/v4 of that root for `records`; for
`report` SCOREBOARD_ROOT = the capture store `<root>/scoreboard_v4` (the stored records and the opoints). CPU only. Frames and windows: `realworld/v4_score.py`.
"""
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402

from iq1m_paths import DATA  # noqa: E402

OUT = DATA / "explore/classical-learned"
B1 = OUT / "b1"
CAPTURES = {"2026-10-29.15-49-40": "day", "2026-10-29.16-12-38": "day", "2026-10-29.16-27-55": "day", "2026-11-03.17-11-37": "dusk", "2026-11-05.19-11-08": "night"}
SEG_DIR = DATA.parent.parent / "data/results/realworld_v4/segments/captures"
COND_SEED = {"day": 0, "dusk": 1, "night": 2}


def stage_records() -> None:
    from scoreboard import offline
    from scoreboard.defs import ROOT
    op = json.load(open(DATA.parent / "scoreboard_v4/opoints.json"))["fifth"]["s0"]["sbev_grt_CR"]["cdmin"]
    n = 0
    for fold, seed, col, key, name, f in offline.shards("realworld"):
        offline.record_task(("realworld", fold, seed, col, key, name, str(f), "cdmin", op))
        n += 1
    print("records:", n, "shards at cd_min", op, "->", ROOT / "records/realworld", flush=True)


def stage_report() -> None:
    from explore.gate.normaliser import load_ref  # noqa: F401
    from realworld import v4_score as vs
    from scoreboard.defs import ROOT
    tau = json.load(open(B1 / "gate.json"))["tau_db"]
    store_b1 = B1 / "v4"
    out = {"tau_db": tau, "conditions": {}}
    for cond in ("day", "dusk", "night"):
        caps = [c for c, k in CAPTURES.items() if k == cond]
        cd = {"b1": [], "G": [], "C": []}
        fv = {"b1": [], "G": [], "C": []}
        gated, kept_n, ts = 0, 0, {}
        per_cap = {}
        for c in caps:
            t = f"realworld/{c}"
            seg = json.load(open(SEG_DIR / f"{c}.json"))
            ref = vs.load("sbev_c", t)
            keep = vs.primary_mask(ref["ts"], seg, "primary")
            g = np.load(B1 / "gate/clean" / (t.replace("/", "_") + ".npz"))
            assert np.array_equal(g["rows"], ref["row"])
            mask = g["g_near"] > tau
            series = {}
            for key, col in (("G", "sbev_grt"), ("C", "sbev_cfar")):
                d = vs.load(col, t)
                assert np.array_equal(d["row"], ref["row"])
                series[key] = (d["cd"].astype(np.float64), d["f"].astype(np.float64))
            cdb, fb = series["G"][0].copy(), series["G"][1].copy()
            if mask.any():
                z = np.load(store_b1 / "records/realworld/fifth/s0/sbev_grt_CR__cdmin" / f"c-clean__r-clean__{t.replace('/', '_')}.npz")
                gr = np.load(B1 / "data/cache/radar_bev/clean" / t / "gated_rows.npy")
                assert np.array_equal(z["row"], gr) and np.array_equal(g["rows"][mask], gr)
                from scoreboard.metrics import COLUMNS
                pos = np.flatnonzero(mask)
                cdb[pos], fb[pos] = z["rec"][:, COLUMNS.index("chamfer_m")], z["rec"][:, COLUMNS.index("f05")]
            cd["b1"].append(cdb[keep]); fv["b1"].append(fb[keep])
            for k in ("G", "C"):
                cd[k].append(series[k][0][keep]); fv[k].append(series[k][1][keep])
            ts[t] = ref["ts"][keep]
            per_cap[c] = {"kept": int(keep.sum()), "gated_kept": int((mask & keep).sum()), "gated_all": int(mask.sum()), "rows_all": int(len(mask)), "g_near_median": float(np.median(g["g_near"]))}
            gated += int((mask & keep).sum()); kept_n += int(keep.sum())
        ts = {k: v for k, v in ts.items() if len(v)}
        if not ts:
            continue
        cd = {k: np.concatenate(v) for k, v in cd.items()}
        fv = {k: np.concatenate(v) for k, v in fv.items()}
        c_ = vs.Cond(ts, COND_SEED[cond])
        dr = c_.boot([cd["b1"], cd["G"], cd["C"], fv["b1"], fv["G"], fv["C"]])
        ci = lambda x: [float(v) for v in np.percentile(x, [2.5, 97.5])]
        res = {"frames": int(c_.n), "blocks": int(c_.nblocks), "gated_frames": gated, "gated_share": gated / max(kept_n, 1), "per_capture": per_cap,
               "means": {k: [float(cd[k].mean()), float(fv[k].mean())] for k in cd},
               "b1_minus_G": [float((cd["b1"] - cd["G"]).mean()), *ci(dr[:, 0] - dr[:, 1])], "b1_minus_C": [float((cd["b1"] - cd["C"]).mean()), *ci(dr[:, 0] - dr[:, 2])],
               "f_b1_minus_G": [float((fv["b1"] - fv["G"]).mean()), *ci(dr[:, 3] - dr[:, 4])], "f_b1_minus_C": [float((fv["b1"] - fv["C"]).mean()), *ci(dr[:, 3] - dr[:, 5])]}
        out["conditions"][cond] = res
        print(cond, {k: v for k, v in res.items() if k != "per_capture"}, flush=True)
    (B1 / "realworld.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    {"records": stage_records, "report": stage_report}[sys.argv[1]]()
