"""C+L+R's radar front end, by the rule pre-registered in docs/designs/v5-extra-lidar.md section 2.3 (Po-Lin, 2026-11-15, via main), evaluated when C+L+R
is due to start: tokens (cl_r_tok) if C+R-tok's clean VRU near S0 AP on fifth seed 0 is above C+R-GRT's at the point estimate; GRT (cl_r_grt) otherwise;
tokens if C+R-tok has no scored clean detections yet (Po-Lin's stated default). Prints the column on the last line and writes the decision with its
numbers to --out. CPU only: one cell of eval/v5_score.py's Fold (det-v1 matching, NMS radius per column on its validation rows).

  python scripts/v5x_frontend.py --out $V5_ROOT/v5x/results/frontend.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))


def decide(ap_tok, ap_grt) -> tuple:
    if ap_tok is None:
        return "cl_r_tok", "C+R-tok has no clean detections and validation forward yet: tokens by default"
    if ap_tok > ap_grt:
        return "cl_r_tok", f"C+R-tok {ap_tok:.3f} > C+R-GRT {ap_grt:.3f} (clean VRU near S0, fifth s0): tokens"
    return "cl_r_grt", f"C+R-tok {ap_tok:.3f} <= C+R-GRT {ap_grt:.3f} (clean VRU near S0, fifth s0): GRT"


def main() -> None:
    from eval import v5_score as V
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--version", default="det-gt-v1-dev")
    a = ap.parse_args()
    recs, _ = V.label_set(a.version)
    F = V.Fold("fifth", recs, a.version)
    ap_grt = F.series("cr_grt", 0, "clean", "S0").value()
    ap_tok = F.series("cr_tok", 0, "clean", "S0").value() if F.has("cr_tok", 0, "clean") else None
    col, why = decide(ap_tok, ap_grt)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({"column": col, "reason": why, "ap_cr_tok": ap_tok, "ap_cr_grt": ap_grt, "fold": "fifth", "same_dev_fold": True,
                                       "decided_at": time.strftime("%Y-%m-%d %H:%M %Z")}, indent=1))
    print(why)
    print(col)


if __name__ == "__main__":
    main()
