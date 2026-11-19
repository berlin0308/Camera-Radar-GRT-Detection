"""explore/motion-audit, DESCRIPTIVE: near AP by motion stratum (moving / stopped) on the v5 dev-fold test rows, under two motion readings:
  auto = Amendment A labels only; v5 = auto, with consensus moving / stopped filling the unknown boxes (VRU and vehicle; 6.1 bar passed after Po-Lin's post-hoc
  adjudication). Label hashes were pinned first (docs/explore/motion-audit-assets/label_pin.json).
A stratum keeps the det-v1-dev S0 counted truths whose motion is that stratum; every other counted truth becomes an ignore region (as Amendment A / v5 Fold.truth
with a source filter). Primary scoring S0 only, clean row, seed 0, each column's validation-chosen NMS radius (precomputed by sbev.gate_v5.choose_nms from the
main checkout: this worktree has no nrdk submodule). Pairs: fusion C+R-GRT - C+R-CFAR (fifth only; v5 Table v5-5), C+R-GRT - C; radar-only R-GRT - R-CFAR-5 (all
three folds); attribution R-CFAR-5 - R-CFAR-occ (Doppler + power). DiD_M = delta(moving) - delta(stopped) with eval/v5_score.did_m; outcome words only where the fold
is eligible (unknown share <= 0.40 on the S0 counted near truths, both cells >= 40 boxes in >= 15 blocks); never a claim.

  IQ1M_DATA=<root>/data_s4 IQ1M_STRIDE=4 SCOREBOARD_ROOT=V5_ROOT=<root>/data_s4/scoreboard_v5 SCOREBOARD_PROFILE=v31 \
    python explore/motion_strata.py --nms <nms_radii_v5_s0.json> --out docs/explore/motion-audit-assets
"""
import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402

from detect.gt_build import truth_from_records  # noqa: E402
from eval import det_score as S  # noqa: E402
from eval import strata_score as ST  # noqa: E402
from eval import v5_score as V  # noqa: E402
from iq1m_paths import DATA  # noqa: E402

VERSION = "det-gt-v1-dev"
AUTO = Path(DATA) / "results/v4_amend/motion_labels"
MV = Path(DATA) / "labels/motion_v5"
COLS = {"fifth": ["c", "cr_grt", "cr_cfar", "cr_cfar_1", "cr_tok", "r_grt", "r_cfar_5", "r_cfar_occ"], "central": ["r_grt", "r_cfar_5", "r_cfar_occ"],
        "ptbreeze": ["r_grt", "r_cfar_5", "r_cfar_occ"]}
PAIRS = [("cr_grt", "cr_cfar", "fusion pair"), ("cr_grt", "c", "fusion gain over C"), ("cr_cfar_1", "c", "CFAR-1 fusion gain over C"),
         ("r_grt", "r_cfar_5", "radar-only pair"), ("r_cfar_5", "r_cfar_occ", "attribution: Doppler + power"),
         # v5 extra 1 column (decoder-token fusion, fifth only; sbev/train_v5x.py): intervals only, not registered
         ("cr_tok", "cr_cfar_1", "token fusion vs CFAR-1 fusion"), ("cr_tok", "cr_cfar", "token fusion vs CFAR fusion"), ("cr_tok", "c", "token fusion gain over C"),
         ("cr_tok", "cr_grt", "token fusion vs occupancy-map fusion")]
NAMES = {"c": "C", "cr_grt": "C+R-GRT", "cr_cfar": "C+R-CFAR", "cr_cfar_1": "C+R-CFAR-1", "cr_tok": "C+R-tok", "r_grt": "R-GRT head", "r_cfar_5": "R-CFAR-5 head", "r_cfar_occ": "R-CFAR occ-only"}


def motion_maps() -> dict:
    """{reading: {(trace, row, source, src_idx): moving / stopped / unknown}}."""
    key = json.load(open(MV / "key.json"))["items"]
    con = json.load(open(MV / "consensus.json"))
    cons = {(r["trace"], r["row"], r["source"], r["src_idx"]): con[i]["label"] for i, r in key.items()}
    auto = {}
    for f in COLS:
        for r in json.load(open(AUTO / f"{f}.json"))["labels"]:
            auto[(r["trace"], r["row"], r["source"], r["src_idx"])] = r["motion"]
    v5 = {k: (m if m != "unknown" else (cons.get(k) if cons.get(k) in ("moving", "stopped") else "unknown")) for k, m in auto.items()}
    return {"auto": auto, "v5": v5}


def md(rows, header):
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--nms", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--render-only", action="store_true", help="rebuild motion_strata.md from motion_strata.json")
    a = ap.parse_args()
    if a.render_only:
        render(json.load(open(Path(a.out) / "motion_strata.json")), Path(a.out))
        return
    nms = {tuple(k.split("|")): v for k, v in json.load(open(a.nms)).items()}
    c = V.constants()
    recs, labels = V.label_set(VERSION)
    maps = motion_maps()
    kf = lambda b: (b["trace"], b["row"], b["source"], b["src_idx"])
    R = {"labels": labels, "nms": {f"{f}|{col}": v for (f, col), v in nms.items()}}
    for f, cols in COLS.items():
        F = V.Fold(f, recs, VERSION, nms={(col, 0): nms[(f, col)] for col in cols})
        frames = {col: F.frames(col, 0, "clean") for col in cols}
        for reading, mm in maps.items():
            for g in ("vru", "vehicle"):
                truths, sup = {}, {}
                for st in ("moving", "stopped", "unknown"):
                    truths[st] = truth_from_records(F.recs, "S0", F.rows, lambda b, st=st: mm.get(kf(b), "unknown") != st)
                    sup[st] = ST.cell_support(truths[st], F.blocks, g, "near")
                total = sum(sup[st][0] for st in sup)
                elig = V.motion_eligible(sup["unknown"][0], total, sup["moving"], sup["stopped"], c)
                ser = {col: {st: V.series_for(frames[col], truths[st], F.blocks, F.nb, g, "near") for st in ("moving", "stopped")} for col in cols}
                cell = {"support": sup, "unknown_share": sup["unknown"][0] / max(total, 1), "eligible": elig, "ap": {}, "pairs": {}}
                for col in cols:
                    cell["ap"][col] = {st: [ser[col][st].value(), *S.ci([ser[col][st].value(w) for w in F.W])] for st in ("moving", "stopped")}
                for x, y, name in PAIRS:
                    if x not in cols or y not in cols:
                        continue
                    d = {}
                    for st in ("moving", "stopped"):
                        pt = ser[x][st].value() - ser[y][st].value()
                        d[st] = [pt, *S.ci([ser[x][st].value(w) - ser[y][st].value(w) for w in F.W])]
                    d["did_m"] = V.did_m(ser[x], ser[y], F.W, elig)
                    cell["pairs"][f"{x}-{y}"] = d
                R.setdefault(f, {}).setdefault(reading, {})[g] = cell
                print(f, reading, g, "support", sup, "eligible", elig, flush=True)
    out = Path(a.out)
    (out / "motion_strata.json").write_text(json.dumps(R, indent=1, default=str))
    render(json.loads(json.dumps(R, default=str)), out)


REGISTERED = ("cr_grt-cr_cfar", "r_grt-r_cfar_5")       # v5 Table v5-5's fusion and radar-only pairs: delta = GRT - CFAR, H_M says DiD_M < 0


def render(R: dict, out: Path) -> None:
    M = ["# Motion strata (DESCRIPTIVE; explore/motion_strata.py)", "",
         "Outcome words (supported: DiD_M upper bound < 0, i.e. CFAR's Doppler side gains more on movers; contradicted: lower bound > 0) are given only for the two "
         "registered pairs and only where the fold is eligible; other pairs show the interval only.", ""]
    fm = lambda v: f"{v[0]:.2f} [{v[1]:.2f}, {v[2]:.2f}]"
    fd = lambda v: f"{v[0]:+.2f} [{v[1]:+.2f}, {v[2]:+.2f}]"
    for g in ("vru", "vehicle"):
        rows = []
        for f in COLS:
            for reading in ("auto", "v5"):
                cl = R[f][reading][g]
                s = cl["support"]
                rows.append([f, reading, f"{s['moving'][0]} ({s['moving'][1]})", f"{s['stopped'][0]} ({s['stopped'][1]})", f"{s['unknown'][0]}",
                             f"{cl['unknown_share']:.2f}", "yes" if cl["eligible"] else "no"])
        M += [f"## {g.upper()} near: counted S0 truths in the evaluation region, boxes (10 s blocks)", "",
              *md(rows, ["fold", "reading", "moving", "stopped", "unknown", "unknown share", "H_M eligible"]), ""]
        rows = []
        for f, cols in COLS.items():
            for col in cols:
                rows.append([f, NAMES[col]] + [fm(R[f][rd][g]["ap"][col][st]) for rd in ("auto", "v5") for st in ("moving", "stopped")])
        M += [f"### {g.upper()} near AP by motion (S0, clean, seed 0; 10 s block bootstrap)", "",
              *md(rows, ["fold", "column", "moving, auto", "stopped, auto", "moving, v5", "stopped, v5"]), ""]
        rows = []
        for f, cols in COLS.items():
            for x, y, name in PAIRS:
                if x not in cols or y not in cols:
                    continue
                for rd in ("auto", "v5"):
                    p = R[f][rd][g]["pairs"][f"{x}-{y}"]
                    dm = p["did_m"]
                    words = dm["words"] if f"{x}-{y}" in REGISTERED else ""
                    rows.append([f, f"{NAMES[x]} - {NAMES[y]} ({name})", rd, fd(p["moving"]), fd(p["stopped"]),
                                 f"{dm['did_m']:+.2f} [{dm['ci'][0]:+.2f}, {dm['ci'][1]:+.2f}] {words}".strip()])
        M += [f"### {g.upper()} near: paired AP differences by motion, DiD_M = delta(moving) - delta(stopped)", "",
              *md(rows, ["fold", "difference", "reading", "moving", "stopped", "DiD_M (words: registered pairs, eligible folds)"]), ""]
    (out / "motion_strata.md").write_text("\n".join(M) + "\n")
    print("\n".join(M))


if __name__ == "__main__":
    main()
