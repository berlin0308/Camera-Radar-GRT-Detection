"""Interim v5 regime contrast (docs/designs/v5-detection-first.md section 17.2) on ONE fold and ONE seed: descriptive only, no outcome word.

Library use of eval/v5_score.py's Fold (det-v1 matching, 101-point AP, paired 10 s block bootstrap, per-column NMS chosen on validation). eval/v5_score.score()
cannot run before every column of Phase 1a exists (it needs C+R-CFAR), so this script scores the columns that exist and prints no D1-D3 word.

Per row r, VRU near, scorings S0-S3, one set of bootstrap weights:
  F - C                      for F in {cr_grt, cr_grt_5}
  F - max(C, R_F)            section 17.2's c(F, r), max per resample (as D3); R_F = the radar-only head of F's front end (r_grt; r_grt_5_mean, GRT-5 = logit mean)
  cr_grt - cr_grt_5          which GRT front end is ahead (C+R-CFAR not trained yet)
Row mapping: C on `<family>_s<k>_rc` reads `<family>_s<k>` (C has no radar); R_F on an `_rc` row reads `clean` (its radar input is the clean one).
Failure rows: camera_absent against R_F clean, radar_absent against C clean (the sensor that is present), shown apart.
Run: nice -n 19 python scripts/v5_interim_contrast.py --fold fifth --out $V5_ROOT/results/interim/<name>.json   (CPU only)
"""
import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402

from eval import det_score as S  # noqa: E402
from eval import v5_score as V  # noqa: E402

FAMS_W = ("rain", "snow", "smoke", "mud")
REGIMES = [("clean", ["clean"]),
           ("camera degraded, radar clean", [f"night_s{k}" for k in (1, 2, 3, 4)] + [f"{f}_s{k}_rc" for f in FAMS_W for k in (1, 2, 3, 4)]),
           ("camera and radar degraded", [f"{f}_s{k}" for f in FAMS_W for k in (1, 2, 3, 4)]),
           ("one sensor absent", ["camera_absent", "radar_absent"])]
FUSION = {"cr_grt": "r_grt", "cr_grt_5": "r_grt_5_mean"}
LABEL = "interim: one fold, one seed, descriptive"


def c_row(row: str) -> str | None:
    if row == "camera_absent":
        return None
    if row == "radar_absent":
        return "clean"
    return row[:-3] if row.endswith("_rc") else row


def r_row(row: str) -> str | None:
    if row == "radar_absent":
        return None
    if row in ("camera_absent",) or row.endswith("_rc"):
        return "clean"
    return row


def diff(a: dict, b: dict, W: np.ndarray, pick=None) -> dict:
    """a, b {scoring: Series} (b may be a pair for max) -> {scoring: {diff, ci, a, b}}."""
    out = {}
    for sc in a:
        A = a[sc]
        if pick is None:
            B = b[sc]
            d = np.array([A.value(w) - B.value(w) for w in W])
            bp = B.value()
        else:
            B1, B2 = b[sc]
            d = np.array([A.value(w) - max(B1.value(w), B2.value(w)) for w in W])
            bp = max(B1.value(), B2.value())
        lo, hi = S.ci(d)
        out[sc] = {"diff": A.value() - bp, "ci": [lo, hi], "a": A.value(), "b": bp}
    return out


def _cell(rec: dict, key: str) -> str:
    """S0 point [S0 CI], then the range of the S0-S3 points; '-' where the comparison does not apply."""
    if key not in rec:
        return "-"
    v = rec[key]
    s0, pts = v["S0"], [v[sc]["diff"] for sc in V.SCORINGS]
    return f"{s0['diff']:+.3f} [{s0['ci'][0]:+.3f}, {s0['ci'][1]:+.3f}] ({min(pts):+.3f}..{max(pts):+.3f})"


def render(d: dict) -> str:
    """Markdown table of a contrast JSON: per row the S0 APs, then each contrast as S0 point [S0 95 % CI] (range of S0-S3 points)."""
    floor = d["prior_ap_s0"] + V.CLAIMS["skill_guard_ap_above_prior"]
    ap = lambda rec, col: f"{rec['ap'][col]['S0']:.3f}" if col in rec["ap"] else "-"      # noqa: E731
    lines = [f"**{d['label']}.** Fold {d['fold']}, seed {d['seed']}, VRU near, labels {d['provenance']['labels']['version']}; "
             f"{d['n_blocks']} blocks of 10 s, {d['resamples']} resamples; prior AP {d['prior_ap_s0']:.3f} (S0), so the skill floor is {floor:.3f}. "
             "Contrasts: S0 point [S0 95 % CI] (range of the S0-S3 points). `*` = every column of the row is below the skill floor.", "",
             "| Regime | Row | AP C | AP C+R-GRT | AP C+R-GRT-5 | AP R-GRT | AP R-GRT-5 | C+R-GRT - C | C+R-GRT - max(C, R-GRT) | C+R-GRT-5 - C | "
             "C+R-GRT-5 - max(C, R-GRT-5) | C+R-GRT - C+R-GRT-5 |", "|" + "---|" * 12]
    for row, rec in d["rows"].items():
        star = " *" if max(v["S0"] for v in rec["ap"].values()) < floor else ""
        absent = row in ("camera_absent", "radar_absent")
        lines.append(f"| {rec['regime']} | {row}{star} | {ap(rec, 'c')} | {ap(rec, 'cr_grt')} | {ap(rec, 'cr_grt_5')} | {ap(rec, 'r_grt')} | "
                     f"{ap(rec, 'r_grt_5_mean')} | {_cell(rec, 'cr_grt-c')} | "
                     f"{_cell(rec, 'cr_grt-r_grt') if absent else _cell(rec, 'cr_grt-max(c,r_grt)')} | {_cell(rec, 'cr_grt_5-c')} | "
                     f"{_cell(rec, 'cr_grt_5-r_grt_5_mean') if absent else _cell(rec, 'cr_grt_5-max(c,r_grt_5_mean)')} | {_cell(rec, 'cr_grt-cr_grt_5')} |")
    lines += ["", "On the absent rows the max column is against the sensor that is present (camera_absent: the radar-only head on clean; radar_absent: "
              "C on clean, in the minus-C column). C on `_rc` rows is C on the full row (C reads no radar); the radar-only heads on `_rc` rows are their clean row."]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--fold", default="fifth")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--version", default="det-gt-v1-dev")
    ap.add_argument("--out", required=True)
    ap.add_argument("--render", action="store_true", help="only write the markdown table of an existing --out JSON")
    a = ap.parse_args()
    if a.render:
        Path(a.out).with_suffix(".md").write_text(render(json.loads(Path(a.out).read_text())) + "\n")
        print(Path(a.out).with_suffix(".md").read_text())
        return
    from fusion.dev_split import refuse_final
    c = V.constants()
    recs, labels = V.label_set(a.version)
    F = V.Fold(a.fold, recs, a.version)
    refuse_final(list(F.traces))
    sd = a.seed
    ser = lambda col, row: {sc: F.series(col, sd, row, sc) for sc in V.SCORINGS}     # noqa: E731
    out = {"label": LABEL, "fold": a.fold, "seed": sd, "group": "vru", "bucket": "near", "provenance": V.provenance(labels, c),
           "n_blocks": F.nb, "resamples": int(F.W.shape[0]), "prior_ap_s0": F.prior_ap(), "nms": {}, "rows": {}}
    for col in ("c", *FUSION, *FUSION.values()):
        out["nms"][col] = F.nms(col, sd)
    for regime, rows in REGIMES:
        for row in rows:
            rec = {"regime": regime, "ap": {}}
            cr, rr = c_row(row), r_row(row)
            for fcol, rcol in FUSION.items():
                A = ser(fcol, row)
                rec["ap"][fcol] = {sc: s.value() for sc, s in A.items()}
                Cs = ser("c", cr) if cr else None
                Rs = ser(rcol, rr) if rr else None
                if Cs:
                    rec["ap"]["c"] = {sc: s.value() for sc, s in Cs.items()}
                if Rs:
                    rec["ap"][rcol] = {sc: s.value() for sc, s in Rs.items()}
                if Cs:
                    rec[f"{fcol}-c"] = diff(A, Cs, F.W)
                if Rs:
                    rec[f"{fcol}-{rcol}"] = diff(A, Rs, F.W)
                if Cs and Rs:
                    rec[f"{fcol}-max(c,{rcol})"] = diff(A, {sc: (Rs[sc], Cs[sc]) for sc in Cs}, F.W, pick=max)
            rec["cr_grt-cr_grt_5"] = diff(ser("cr_grt", row), ser("cr_grt_5", row), F.W)
            out["rows"][row] = rec
            print(row, {k: round(v["S0"]["diff"], 3) for k, v in rec.items() if k not in ("regime", "ap")}, flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1, default=float))
    Path(a.out).with_suffix(".md").write_text(render(out) + "\n")
    print("wrote", a.out, "and its .md table")


if __name__ == "__main__":
    main()
