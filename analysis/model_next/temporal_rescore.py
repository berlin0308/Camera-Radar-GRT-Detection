"""CPU-only counterfactual for 'temporal information': late score fusion of R-tok detections across neighbouring test rows (0.2 s apart), no retraining.

For each post-NMS detection, find the best same-class detection of the previous (causal) or previous and next (two-sided) test row within a world-frame gate
(ego pose compensated), and add beta x that score. AP in [0, 10) m (S0, det-v1 matching, scorer's own `match_frame` on the new scores) is compared with the
unfused AP of the same detections. This is a LATE fusion of detections: it tests whether flicker (isolated misses/false positives) costs AP, not what a model
that integrates the signal over time could do. Dev folds only, seed 0, clean.

  IQ1M_DATA=<root>/data_s4 IQ1M_STRIDE=4 nice -n 19 python analysis/model_next/temporal_rescore.py --out docs/explore/model-next-assets
"""
import argparse
import math
import pickle
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

import failure_lib as FL  # noqa: E402
from eval import det_score as S  # noqa: E402
from iq1m_paths import DATA  # noqa: E402

GATE = {"vru": 1.0, "vehicle": 2.5}


def run_fold(fold: str, kind: str, betas: list) -> dict:
    P = pickle.load(open(DATA / f"explore/model-next/dets/clean_{fold}_s0.pkl", "rb"))
    keys = list(P["dets"][kind])
    ctx = FL.Context(fold, keys, DATA)
    post = {k: S.nms(P["dets"][kind][k], P["nms"][kind]) for k in keys}
    nbp = DATA / f"explore/model-next/dets/nb_{fold}_s0.pkl"
    if nbp.exists():                                   # detections on the cache rows next to the test rows (0.2 s)
        N = pickle.load(open(nbp, "rb"))
        post.update({k: S.nms(v, N["nms"]) for k, v in N["dets"].items()})
    world = {}
    for (t, r), ds in list(post.items()):
        ok = ctx.pose_valid(t, r)
        world[(t, r)] = np.array([ctx.world(t, r, d[2], d[3]) for d in ds]) if (ds and ok) else np.zeros((0, 2))
    keyset = set(post)

    def nb_score(key, d_idx, g, rows):
        t, r = key
        best = 0.0
        w = world[key]
        if not len(w) or d_idx >= len(w):
            return 0.0
        for dr in rows:
            k2 = (t, r + dr)
            if k2 not in keyset or not len(world[k2]):
                continue
            for j, d2 in enumerate(post[k2]):
                if d2[0] == g and j < len(world[k2]) and math.hypot(*(w[d_idx] - world[k2][j])) < GATE[g]:
                    best = max(best, d2[1])
        return best

    from eval.det_rescore import frame_blocks
    blocks = frame_blocks(keys, FL.FOLD_TRACES[fold])
    W = S.boot_weights(max(blocks.values()) + 1)
    nb = max(blocks.values()) + 1
    out, ser_all = {}, {}
    variants = [("none", (), 0.0)]
    for b in betas:
        variants += [(f"0.2 s causal b={b}", (-1,), b), (f"0.2 s two-sided b={b}", (-1, 1), b), (f"0.8 s causal b={b}", (-4,), b), (f"0.8 s two-sided b={b}", (-4, 4), b)]
    for name, rows, beta in variants:
        ent = {g: ([], []) for g in S.GROUPS}
        nt = {g: 0 for g in S.GROUPS}
        ser = {g: S.Series(nb) for g in S.GROUPS}
        for key in keys:
            ds = post[key]
            new = [(d[0], d[1] + beta * nb_score(key, i, d[0], rows), *d[2:]) for i, d in enumerate(ds)] if rows else ds
            m = S.match_frame(new, ctx.truth[key], bucket="near")
            for g in S.GROUPS:
                ser[g].add(m[g], m["n"][g], blocks[key], key)
                nt[g] += m["n"][g]
                for s, tp in m[g]:
                    ent[g][0].append(s)
                    ent[g][1].append(tp)
        out[name] = {}
        ser_all[name] = {g: ser[g].freeze() for g in S.GROUPS}
        for g in S.GROUPS:
            sc, tp = np.array(ent[g][0]), np.array(ent[g][1], bool)
            o = np.argsort(-sc, kind="stable")
            out[name][g] = S.ap(sc[o], tp[o], float(nt[g]))
    for name in out:
        if name != "none":
            for g in S.GROUPS:
                out[name][g + "_paired"] = S.paired(ser_all[name][g], ser_all["none"][g], W)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--kind", default="rtok")
    ap.add_argument("--betas", type=float, nargs="+", default=[0.5, 1.0])
    a = ap.parse_args()
    lines = ["| fold | fusion | VRU AP 0-10 m | vehicle AP 0-10 m |", "|---|---|---|---|"]
    for fold in ("fifth", "central", "ptbreeze"):
        res = run_fold(fold, a.kind, a.betas)
        base = res["none"]
        for name, v in res.items():
            d = "" if name == "none" else f" ({v['vru_paired']['diff']:+.3f} [{v['vru_paired']['ci'][0]:+.3f}, {v['vru_paired']['ci'][1]:+.3f}]) "
            dv = "" if name == "none" else f" ({v['vehicle_paired']['diff']:+.3f} [{v['vehicle_paired']['ci'][0]:+.3f}, {v['vehicle_paired']['ci'][1]:+.3f}])"
            lines.append(f"| {fold} | {name} | {v['vru']:.3f}{d} | {v['vehicle']:.3f}{dv} |")
        print("\n".join(lines[-len(res):]), flush=True)
    Path(a.out, "tables_temporal_rescore.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
