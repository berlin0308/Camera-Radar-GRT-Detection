"""Is everything a v4 stage reads on disk? Exit 0 if so, 1 and a list of what is missing otherwise (a file marks a finished cache: rows.npy, or ts.npy for GRT's).

  python -m sbev.ready --stage train  --column sbev_cfar --fold fifth     # training and validation inputs: CFAR clean meta of the fold's rows, clean images
  python -m sbev.ready --stage test   --column sbev_cfar --fold fifth     # test inputs: camera images, v3.2 radar caches (GRT maps or CFAR meta) of the fold's test traces
"""
import argparse
import sys

from iq1m_paths import DATA
from scoreboard.defs import FOLDS
from sbev.common import COLUMNS, CONDITIONS, sb_root_v4

DEV = ["outdoor/fifth", "outdoor/shadyside.central", "bike/ptbreeze.back", "bike/ptbreeze.out"]
VARIANTS = [f"{c}_s{l}" for c in CONDITIONS for l in (1, 2, 3, 4)]


def missing(stage: str, column: str, fold: str) -> list:
    v4, kind, out = sb_root_v4(), COLUMNS[column][1], []
    if stage == "train":
        if kind in ("cfar", "cfar1", "ra"):
            from sbev.v4_rows import fold_rows
            folder = "ra" if kind == "ra" else "cfar_meta"
            for t in fold_rows(fold):
                if not (v4 / "cache" / folder / "clean" / t / "rows.npy").exists():
                    out.append(f"{folder}/clean/{t}")
        for t in DEV:
            if not (v4 / "cache/frames/clean" / t / "rows.npy").exists():
                out.append(f"frames/clean/{t}")
        return out
    traces = FOLDS[fold]
    if column != "rgrt":
        for t in traces:
            for v in ["clean"] + VARIANTS:
                if not (v4 / "cache/frames" / v / t / "rows.npy").exists():
                    out.append(f"frames/{v}/{t}")
    for t in traces:
        for v in [x for x in VARIANTS if not x.startswith("night")]:
            if kind in ("cfar", "cfar1") and not (v4 / "cache/cfar_meta" / v / t / "rows.npy").exists():
                out.append(f"cfar_meta/{v}/{t}")
            if kind == "grt" and not (v4 / "cache/radar_bev" / v / t / "ts.npy").exists():
                out.append(f"radar_bev/{v}/{t}")
            if kind == "ra" and not (v4 / "cache/ra" / v / t / "rows.npy").exists():
                out.append(f"ra/{v}/{t}")
        if kind in ("cfar", "cfar1") and not (v4 / "cache/cfar_meta/clean" / t / "rows.npy").exists():
            out.append(f"cfar_meta/clean/{t}")
        if kind == "ra" and not (v4 / "cache/ra/clean" / t / "rows.npy").exists():
            out.append(f"ra/clean/{t}")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--stage", required=True, choices=["train", "test"])
    ap.add_argument("--column", required=True, choices=sorted(COLUMNS))
    ap.add_argument("--fold", required=True)
    a = ap.parse_args()
    m = missing(a.stage, a.column, a.fold)
    if m:
        print(f"{len(m)} missing, e.g. {m[:3]}")
        sys.exit(1)
    print("ready")
