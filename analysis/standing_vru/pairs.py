"""Stage 3b (explore/standing-vru): layer-by-layer numbers for standing-missed vs walking-found pedestrians on fifth (CPU, dev fold, seed 0).

Selection (fixed before C / C+R scores were looked at):
  base       fifth near VRU (0-10 m, in region) with Claude confidence high, OpenBox source, no other counted VRU within 2 m, ego >= 1.2 m/s (as the slide pair).
  standing   motion label stopped and R-tok finds nothing: no R-tok VRU detection >= 0.10 (the validation-chosen operating point of the R-tok example) within the match radius.
  walking    motion label moving, R-tok finds it (detection >= 0.10).
  episodes   consecutive standing rows (gap <= 12 rows) are one episode (one person); one row per episode, the one with range closest to 6 m; the episode that holds
             row 10368 is the slide's own example and is shown separately. Each standing row is paired with the walking row of smallest |range difference| (<= 1.0 m)
             in another 10 s block than all earlier choices.
Per row, the layers of slide 23: (1) range-Doppler at the box (GRT's cube): peak Doppler minus the static-clutter line, share of the box's power off the line;
(2) GRT occupancy map maximum in the box; (3) decoder token: of the 25 nearest tokens (cosine, mean-centred on the other two folds' tokens) how many are people;
(4) R-tok VRU score at the box (largest detection within the match radius, before NMS); then C and C+R-GRT scores at the box (same definition) and whether they are found.
The population version of each layer (every standing / walking near VRU of fifth) is computed too, so the pairs are not the only evidence.
Token vectors come from the oral session's tokens.npz (presentation/oral-1120/vru_pair_tokens.py, branch design/oral-1120): their kNN method is reproduced and
checked against their numbers for rows 5820 and 10368.

  python analysis/standing_vru/pairs.py --out docs/explore/standing-vru-assets
"""
import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import svru_lib as L  # noqa: E402
from explore.radar_reflection import features as Fe  # noqa: E402
from iq1m_paths import DATA  # noqa: E402

TRACE = "outdoor/fifth"
EXAMPLES = {"walking": 5820, "standing": 10368}
RTOK_OP = 0.10
PEOPLE = ("walking VRU", "standing VRU", "VRU, motion unknown")


def select(T: pd.DataFrame) -> list:
    ts = np.load(DATA / "cache/radar_bev/clean" / TRACE / "ts.npy")
    T = T.assign(t=ts[T.row] - ts[0], blk=(ts[T.row] - ts[0]) // 10)
    base = T[T.near_vru & (T.conf == "high") & (T.source == "openbox") & (T.crowd == 0) & (T.ego_v >= 1.2)]
    walk = base[(base.motion == "moving") & base.rtok_hit.fillna(False).astype(bool) & (base.rtok_score >= RTOK_OP)]
    stand = base[(base.motion == "stopped") & ~(base.rtok_cand >= RTOK_OP)].sort_values("row")
    ep, cur, last = [], [], None
    for r in stand.itertuples():
        if last is not None and r.row - last > 12:
            ep.append(cur)
            cur = []
        cur.append(r.Index)
        last = r.row
    ep.append(cur)
    pairs, used_blk = [], set()
    for e in ep:
        g = stand.loc[e]
        if (g.row == EXAMPLES["standing"]).any():
            continue
        s = g.iloc[(g.range - 6.0).abs().argmin()]
        w = walk[(walk.range - s.range).abs() <= 1.0]
        w = w[~w.blk.isin(used_blk | {s.blk})]
        if w.empty:
            continue
        w = w.iloc[(w.range - s.range).abs().argmin()]
        used_blk |= {s.blk, w.blk}
        pairs.append({"standing_row": int(s.row), "standing_ti": int(s.ti), "walking_row": int(w.row), "walking_ti": int(w.ti), "episode_rows": [int(g.row.min()), int(g.row.max())]})
    return pairs


class Layers:
    def __init__(self, T: pd.DataFrame) -> None:
        z = np.load(DATA / "explore/standing-vru/cubes/outdoor_fifth__svru.npz")
        self.cube_rows, self.P = list(z["rows"]), z["P"]
        import json as js
        self.dres = js.load(open(DATA / "iq1m" / TRACE / "radar/radar.json"))["doppler_resolution"]
        self.vax = Fe.v_axis(self.dres)
        self.period = len(self.vax) * self.dres
        tk = np.load(DATA / "explore/oral-vru-pair/tokens.npz")
        self.X = tk["X"].astype(np.float32)
        self.M = pd.DataFrame(json.loads(str(tk["meta"])))
        tr = (self.M.fold != "fifth").to_numpy()
        Xc = self.X - self.X[tr].mean(0)
        self.Xn = Xc / np.linalg.norm(Xc, axis=1, keepdims=True)
        self.tr, self.T = tr, T

    def rd(self, t) -> dict:
        P = Fe.dc_mask(self.P[self.cube_rows.index(int(t.row))])
        ab, rb = Fe.az_bin(t.az), Fe.rng_bin(t.range)
        vs = Fe.v_static(t.ego_v, t.az, -1)
        X = Fe.window(P, ab, rb)
        vpk = float(self.vax[int(X.sum(1).argmax())])
        return {"peak_mps": vpk, "static_line_mps": vs, "peak_minus_static_mps": float(Fe.wrap(vpk - vs, self.period)),
                "share_off_static_line": Fe.s2_nonstatic(X, Fe.residual(self.vax, vs), Fe.tau(t.ego_v))}

    def knn(self, t) -> dict:
        cand = self.M[(self.M.fold == "fifth") & (self.M.row == int(t.row)) & (self.M.kind == "vru")]
        i = int(cand.index[((cand.x - t.x) ** 2 + (cand.y - t.y) ** 2).argmin()])
        nn = np.argsort(-(self.Xn[self.tr] @ self.Xn[i]))[:25]
        Lb = self.M[self.tr].iloc[nn]
        mix = {"walking VRU": int(((Lb.kind == "vru") & (Lb.motion == "moving")).sum()), "standing VRU": int(((Lb.kind == "vru") & (Lb.motion == "stopped")).sum()),
               "VRU, motion unknown": int(((Lb.kind == "vru") & (Lb.motion == "unknown")).sum()), "vehicle": int((Lb.kind == "vehicle").sum()),
               "static clutter": int((Lb.kind == "clutter").sum()), "decoy": int((Lb.kind == "decoy").sum())}
        mix["people"] = sum(mix[k] for k in PEOPLE)
        mix["static"] = mix["static clutter"] + mix["decoy"]
        return mix

    def row(self, t) -> dict:
        d = {"row": int(t.row), "range_m": float(t.range), "az_deg": float(t.az), "ego_mps": float(t.ego_v), "motion": t.motion, "rd": self.rd(t),
             "grt_map_max": float(t.map_max), "token_knn25": self.knn(t), "rtok_score_at_box": float(t.rtok_cand_raw)}
        for c in ("c", "cr_grt"):
            tag = f"{c}|clean"
            d[c] = {"found": bool(t[f"{tag}_hit"] and t[f"{tag}_score"] >= self.thr[c]), "score_at_box": float(t[f"{tag}_cand_raw"])}
        return d


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--oral-json", help="presentation/oral-1120/figs/vru_pair.json of branch design/oral-1120 (optional): cross-check of the two slide rows")
    a = ap.parse_args()
    out = Path(a.out)
    from fusion.dev_split import refuse_final
    refuse_final([TRACE])
    T = L.truths("fifth")
    L.rtok_tag(T)
    for c in ("c", "cr_grt"):
        L.attach(T, "fifth", c, "clean")
    nfr = int(T.groupby(["trace", "row"]).ngroups)
    LY = Layers(T)
    LY.thr = {c: L.op_threshold(L.det_table("fifth", c, "clean"), nfr) for c in ("c", "cr_grt")}
    # reproduce the oral session's numbers for its two rows
    ref = json.load(open(a.oral_json))["samples"] if a.oral_json else None
    res = {"thresholds": LY.thr, "rtok_op": RTOK_OP, "examples": {}, "pairs": [], "check_vs_oral": {}}
    one = lambda r, ti=None: (T[(T.row == r) & T.near_vru] if ti is None else T[(T.row == r) & (T.ti == ti)]).iloc[0]       # noqa: E731
    for k, r in EXAMPLES.items():
        res["examples"][k] = LY.row(one(r))
        if ref is None:
            continue
        o = ref["easy" if k == "walking" else "hard"]
        mine = res["examples"][k]
        res["check_vs_oral"][k] = {"rd_peak": (mine["rd"]["peak_mps"], o["rd"]["roi_peak_mps"]), "static_line": (mine["rd"]["static_line_mps"], o["rd"]["static_line_mps"]),
                                   "token_people": (mine["token_knn25"]["people"], sum(o["token"]["knn25"][x] for x in PEOPLE)),
                                   "grt_map": (mine["grt_map_max"], o["grt_map_max_in_box"])}
    for p in select(T):
        res["pairs"].append({"standing": LY.row(one(p["standing_row"], p["standing_ti"])), "walking": LY.row(one(p["walking_row"], p["walking_ti"])), "episode_rows": p["episode_rows"]})
    # population versions of every layer (fifth, near VRU, walking and standing)
    pop = {}
    for mo in ("moving", "stopped"):
        g = T[T.near_vru & (T.motion == mo)]
        rows = [LY.row(g.loc[i]) for i in g.index]
        pop[mo] = {"n": len(rows),
                   "rd_share_off_static_median": float(np.median([r["rd"]["share_off_static_line"] for r in rows])),
                   "rd_abs_peak_minus_static_median": float(np.median([abs(r["rd"]["peak_minus_static_mps"]) for r in rows])),
                   "grt_map_median": float(np.median([r["grt_map_max"] for r in rows])),
                   "token_people_of_25_median": float(np.median([r["token_knn25"]["people"] for r in rows])),
                   "token_static_of_25_median": float(np.median([r["token_knn25"]["static"] for r in rows])),
                   "rtok_score_median": float(np.median([r["rtok_score_at_box"] for r in rows])),
                   "c_score_median": float(np.median([r["c"]["score_at_box"] for r in rows])),
                   "cr_grt_score_median": float(np.median([r["cr_grt"]["score_at_box"] for r in rows])),
                   "per_row": rows}
    res["population"] = pop
    json.dump(res, open(out / "pairs.json", "w"), indent=1, default=float)

    def line(tag, r):
        k = r["token_knn25"]
        return [tag, r["row"], f"{r['range_m']:.1f}", f"{r['rd']['peak_minus_static_mps']:+.2f}", f"{100 * r['rd']['share_off_static_line']:.0f} %", f"{r['grt_map_max']:.2f}",
                f"{k['people']} / {k['static']}", f"{r['rtok_score_at_box']:.3f}", f"{r['c']['score_at_box']:.2f}{'' if r['c']['found'] else ' (below thr)'}",
                f"{r['cr_grt']['score_at_box']:.2f}{'' if r['cr_grt']['found'] else ' (below thr)'}"]
    rows = [line("walking (example)", res["examples"]["walking"]), line("standing (example)", res["examples"]["standing"])]
    for i, p in enumerate(res["pairs"], 1):
        rows += [line(f"walking, pair {i}", p["walking"]), line(f"standing, pair {i}", p["standing"])]
    hdr = ["", "row", "range m", "Doppler peak - static line (m/s)", "box power off the line", "GRT map max", "25 nearest tokens: people / static", "R-tok VRU score", "C score",
           "C+R-GRT score"]
    M = ["### G. Layer by layer, example pair and four more pairs (fifth, seed 0; thresholds C %.3f, C+R-GRT %.3f; R-tok 0.10)" % (LY.thr["c"], LY.thr["cr_grt"]), "",
         "| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)] + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows] + [""]
    rows = []
    for mo, lab in (("moving", "walking"), ("stopped", "standing")):
        q = pop[mo]
        rows.append([lab, q["n"], f"{q['rd_share_off_static_median']:.2f}", f"{q['rd_abs_peak_minus_static_median']:.2f}", f"{q['grt_map_median']:.2f}",
                     f"{q['token_people_of_25_median']:.0f} / {q['token_static_of_25_median']:.0f}", f"{q['rtok_score_median']:.3f}", f"{q['c_score_median']:.2f}",
                     f"{q['cr_grt_score_median']:.2f}"])
    M += ["### H. The same layers over every near VRU of fifth (medians)", "",
          "| pedestrian | n | box power off the static line | abs(Doppler peak - static line) m/s | GRT map max | tokens: people / static (of 25) | R-tok score | C score | C+R-GRT score |",
          "|" + "---|" * 9] + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows] + [""]
    (out / "tables_layers.md").write_text("\n".join(M))
    print("\n".join(M))
    print(json.dumps(res["check_vs_oral"], indent=1, default=float))


if __name__ == "__main__":
    main()
