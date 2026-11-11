"""Real-world sanity check of the selectors (design 3.9): the final selectors (fitted on the three development folds, 23 rows) applied to Po-Lin's red-rover captures
(day, dusk, night; no weather), on the primary windows of docs/designs/v4-realworld.md. Descriptive.

Stages (the real-world data root is `data_s4/realworld_v4`, stride 1):
  cues   IQ1M_DATA=<realworld root> IQ1M_STRIDE=1 python -m explore.gate.realworld cues     # radar I/Q + cache cues of each capture, then the cue matrix
  score  SCOREBOARD_PROFILE=v31 SCOREBOARD_ROOT=<realworld root>/scoreboard_v4 IQ1M_DATA=<realworld root> IQ1M_STRIDE=1 python -m explore.gate.realworld score
"""
import json
import pickle
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402

from explore.gate.paths import OUT  # noqa: E402
from iq1m_paths import DATA  # noqa: E402

CAPTURES = {"2026-10-29.15-49-40": "day", "2026-10-29.16-12-38": "day", "2026-10-29.16-27-55": "day", "2026-11-03.17-11-37": "dusk", "2026-11-05.19-11-08": "night"}
SEG_DIR = Path(DATA).parent.parent / "data/results/realworld_v4/segments/captures"
DEV_OUT = Path(DATA).parent / "explore/classical-learned"           # the final selectors, written by explore.gate.analysis in the development root
COND_SEED = {"day": 0, "dusk": 1, "night": 2}


def stage_cues() -> None:
    from explore.gate import cues_other, cues_radar
    from explore.gate.table import assemble, trace_reference
    traces = [f"realworld/{c}" for c in CAPTURES]
    for t in traces:
        cues_radar.run("clean", t, 16, 4)
    cams = {}
    for t, c in zip(traces, CAPTURES):
        rows = np.load(cues_other.V4 / "cache/rows/test" / (t + ".npy"))
        tag = t.replace("/", "_")
        z = np.load(OUT / "radar/clean" / f"{tag}.npz")
        assert np.array_equal(z["rows"], rows)
        ref = trace_reference(z["floor"], z["cube"])          # the capture's own median: every real frame is "clean" here
        n_det = cues_other.run_cfar("clean", t, rows)[:, 0]
        grt = cues_other.run_grt("clean", t, rows)
        cam = cues_other.run_cam("clean", t, rows)
        speed = cues_other.pose_speed(DATA / "iq1m" / t / "_radar/pose.npz", z["ts"])
        X = assemble(z["floor"], z["cube"], ref, speed, n_det, grt, cam)
        cams[c] = {"rows": rows, "ts": z["ts"], "X": X}
        print(c, X.shape, X.mean(0).round(2).tolist(), flush=True)
    with open(OUT / "realworld_cues.pkl", "wb") as fh:
        pickle.dump(cams, fh)


def stage_score() -> None:
    from explore.gate import oracle, selector
    from explore.gate.analysis import IDX, SELECTORS
    from realworld import v4_score as vs
    with open(DEV_OUT / "final_selectors.pkl", "rb") as fh:
        fin = pickle.load(fh)
    with open(OUT / "realworld_cues.pkl", "rb") as fh:
        cues = pickle.load(fh)
    out = {}
    for cond in ("day", "dusk", "night"):
        caps = [c for c, k in CAPTURES.items() if k == cond]
        cd = {"G": [], "C": [], "Rg": [], "Cam": []}
        fv = {"G": [], "C": [], "Rg": [], "Cam": []}
        X, ts = [], {}
        for c in caps:
            seg = json.load(open(SEG_DIR / f"{c}.json"))
            t = f"realworld/{c}"
            ref = vs.load("sbev_c", t)
            keep = vs.primary_mask(ref["ts"], seg, "primary")
            assert np.allclose(ref["ts"], cues[c]["ts"][: len(ref["ts"])]) and len(ref["ts"]) == len(cues[c]["ts"]), c
            for key, col in (("G", "sbev_grt"), ("C", "sbev_cfar"), ("Rg", "rgrt"), ("Cam", "sbev_c")):
                d = vs.load(col, t)
                assert np.array_equal(d["row"], ref["row"])
                cd[key].append(d["cd"][keep])
                fv[key].append(d["f"][keep])
            X.append(cues[c]["X"][keep])
            ts[t] = ref["ts"][keep]
        if not X or not sum(len(v) for v in ts.values()):
            continue
        X = np.concatenate(X)
        cd = {k: np.concatenate(v) for k, v in cd.items()}
        fv = {k: np.concatenate(v) for k, v in fv.items()}
        cond_obj = vs.Cond(ts, COND_SEED[cond])
        res = {"frames": int(len(X)), "blocks": int(cond_obj.nblocks), "G": [float(cd["G"].mean()), float(fv["G"].mean())], "C": [float(cd["C"].mean()), float(fv["C"].mean())],
               "Rg": [float(cd["Rg"].mean()), float(fv["Rg"].mean())], "Cam": [float(cd["Cam"].mean()), float(fv["Cam"].mean())], "sel": {}}
        series = {"cd": (cd["G"], cd["C"]), "f": (-fv["G"], -fv["C"])}      # cost form
        of = {m: oracle.frame_oracle(a, b) for m, (a, b) in series.items()}
        res["Of"] = [float(of["cd"].mean()), float(-of["f"].mean())]
        y, w = selector.target(cd["G"], cd["C"])
        res["y_rate"] = float((y * w).sum() / max(w.sum(), 1))
        res["auc"] = {c: selector.auc(X[:, IDX[c]], y, w) for c in IDX}
        for name, f in fin.items():
            Z = f["pre"](X[:, [IDX[c] for c in f["cols"]]])
            ch = f["m"].choose(Z)
            s_cd = np.where(ch, cd["G"], cd["C"])
            s_f = np.where(ch, fv["G"], fv["C"])
            best = "G" if cd["G"].mean() <= cd["C"].mean() else "C"
            draws = cond_obj.boot([s_cd, cd["G"], cd["C"], of["cd"], -s_f, -fv["G"], -fv["C"], -(-of["f"])])
            lo = lambda a, b: [float(v) for v in np.percentile(a - b, [2.5, 97.5])]
            B = draws[:, 1] if best == "G" else draws[:, 2]
            res["sel"][name] = {"to_grt": float(ch.mean()), "cd": float(s_cd.mean()), "f": float(s_f.mean()), "best_fixed": best,
                                "d_best": [float(s_cd.mean() - cd[best].mean()), *lo(draws[:, 0], B)],
                                "d_G": [float(s_cd.mean() - cd["G"].mean()), *lo(draws[:, 0], draws[:, 1])],
                                "d_C": [float(s_cd.mean() - cd["C"].mean()), *lo(draws[:, 0], draws[:, 2])],
                                "share": float(oracle.share_recovered(cd[best].mean(), s_cd.mean(), of["cd"].mean())),
                                "share_ci": [float(v) for v in np.nanpercentile(oracle.share_recovered(B, draws[:, 0], draws[:, 3]), [2.5, 97.5])]}
        out[cond] = res
        print(cond, {k: (v if not isinstance(v, dict) else None) for k, v in res.items()}, flush=True)
    with open(OUT / "realworld_result.json", "w") as fh:
        json.dump(out, fh, indent=1)


if __name__ == "__main__":
    {"cues": stage_cues, "score": stage_score}[sys.argv[1]]()
