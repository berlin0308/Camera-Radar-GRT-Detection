"""v5 extra 2, C+L alone (docs/designs/v5-extra-lidar.md): descriptive AP of C+L beside the camera-radar columns, fold fifth, one seed, before C+L+R exists.

Interim: one fold, one seed, descriptive. AP points only (eval/v5_score.py's Fold: det-v1 matching, per-column NMS radius chosen on validation), S0 for the
table and, in the near bucket, the S0-S3 range of each C+L point; classes VRU and vehicle; buckets near (0-10 m), far (10-22.37 m) and all (0-22.37 m), as configs/det_protocol.yaml.
No contrast, no CI and no words: the pre-registered C+L+R - C+L cells come from scripts/v5x_lidar_contrast.py once C+L+R is trained.
Rows: scripts/v5x_lidar_contrast.py's (rule 1: clean and night are reference only, since the GT is LiDAR); the camera-radar columns read their own row for each
table row (row_for there: full_dropout and sector rows read clean, C reads the full row on _rc rows).

  python scripts/v5x_cl_descriptive.py --out $V5_ROOT/v5x/results/cl_fifth_s0_descriptive.json
"""
import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from eval import v5_score as V  # noqa: E402
from scripts.v5x_lidar_contrast import GROUPS, rows_in_order, row_for  # noqa: E402

BUCKETS = ("near", "far", "all")
REFS = ("c", "cr_grt", "cr_cfar", "cr_cfar_1", "cr_tok")
NAMES = {"c_l": "C+L", "c": "C", "cr_grt": "C+R-GRT", "cr_cfar": "C+R-CFAR", "cr_cfar_1": "C+R-CFAR-1", "cr_tok": "C+R-tok"}
LABEL = "interim: one fold, one seed, descriptive (AP points only)"


def render(d: dict) -> str:
    cols = ["c_l"] + d["reference_columns"]
    out = [f"**{LABEL}.** Fold {d['fold']}, seed {d['seed']}, labels {d['provenance']['labels']['version']}. S0 AP; near: C+L's S0-S3 range in brackets. "
           "Clean and night are reference only (rule 1). No contrast or CI here: the C+L+R - C+L table follows once C+L+R is trained."]
    for g in GROUPS:
        for b in BUCKETS:
            out += ["", f"### {g} {b} (prior AP {d['prior_ap_s0'][g][b]:.3f})", "",
                    "| Kind | Row | " + " | ".join(f"AP {NAMES[c]}" for c in cols) + " |", "|" + "---|" * (2 + len(cols))]
            for kind, row in rows_in_order():
                r = d["rows"][g][b][row]
                cl = f"{r['ap']['c_l']:.3f}" + (f" ({min(r['c_l_range']):.3f}..{max(r['c_l_range']):.3f})" if b == "near" else "")
                out.append(f"| {kind} | {row} | {cl} | " + " | ".join("-" if r["ap"].get(c) is None else f"{r['ap'][c]:.3f}" for c in cols[1:]) + " |")
    out += ["", "The camera-radar columns read their own rows (full_dropout and sector rows: clean; C on `_rc` rows: the full row); C has no camera_absent row."]
    return "\n".join(out)


_F = None                                   # the Fold, built before the workers fork (they share its truths, NMS radii and blocks)


def _unit(job: tuple) -> tuple:
    """(column, det row) -> {(scoring, bucket, group): AP}: one NMS pass, both classes per matching pass (eval/det_rescore.series_of, as Fold.series)."""
    from eval.det_rescore import series_of
    col, row, seed = job
    frames = _F.frames(col, seed, row)
    out = {}
    for b in BUCKETS:
        for sc in (V.SCORINGS if (col == "c_l" and b == "near") else V.SCORINGS[:1]):
            for g, ser in series_of(frames, _F.truth(sc), _F.blocks, _F.nb, b).items():
                out[(sc, b, g)] = ser.value()
    return job, out


def main() -> None:
    global _F
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--fold", default="fifth")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--version", default="det-gt-v1-dev")
    ap.add_argument("--workers", type=int, default=4, help="processes (rule 15 CPU limits: 8 threads, 8 GB in all)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from multiprocessing import get_context
    from fusion.dev_split import refuse_final
    c = V.constants()
    recs, labels = V.label_set(a.version)
    F = _F = V.Fold(a.fold, recs, a.version)
    refuse_final(list(F.traces))
    if not F.has("c_l", a.seed, "clean"):
        raise SystemExit("c_l has no detections on this fold")
    refs = [col for col in REFS if F.has(col, a.seed, "clean")]
    for sc in V.SCORINGS:
        F.truth(sc)
    nms = {col: F.nms(col, a.seed) for col in ["c_l"] + refs}
    d = {"label": LABEL, "fold": a.fold, "seed": a.seed, "provenance": V.provenance(labels, c), "n_blocks": F.nb, "reference_columns": refs, "nms": nms,
         "prior_ap_s0": {g: {b: F.prior_ap(g, b) for b in BUCKETS} for g in GROUPS}, "rows": {g: {b: {} for b in BUCKETS} for g in GROUPS}}
    jobs = sorted({(col, row_for(col, row), a.seed) for _, row in rows_in_order() for col in ["c_l"] + refs if F.has(col, a.seed, row_for(col, row))})
    res = {}
    with get_context("fork").Pool(a.workers) as pool:
        for job, out in pool.imap_unordered(_unit, jobs):
            res[job[:2]] = out
            print(f"{len(res)}/{len(jobs)}", job[0], job[1], flush=True)
    for g in GROUPS:
        for b in BUCKETS:
            for kind, row in rows_in_order():
                aps = {col: res[(col, row_for(col, row))][("S0", b, g)] for col in ["c_l"] + refs if (col, row_for(col, row)) in res}
                rng = [res[("c_l", row)][(sc, b, g)] for sc in V.SCORINGS] if b == "near" else [aps["c_l"]]
                d["rows"][g][b][row] = {"kind": kind, "ap": aps, "c_l_range": rng}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(d, indent=1, default=float))
    Path(a.out).with_suffix(".md").write_text(render(d) + "\n")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
