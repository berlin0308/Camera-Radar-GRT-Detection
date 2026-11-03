"""Pool the single-sensor scores of a multi-trace fold (Stage 2, 10/11): single_<trace>.json x N -> single_<fold>.json.

eval/claim_report.py and eval/avail_report.py read one results/sweep/single_<trace>.json; fold `ptbreeze` has two test
traces, so their files are pooled here, frame-weighted. mean_m is exact (frame-weighted); median_m / p90_m are the
frame-weighted averages of the per-trace values (approximate, marked in the output) because the per-frame arrays are
not reloaded. `--trace ptbreeze` in the report scripts then resolves to this file.

  python eval/merge_single.py --fold ptbreeze --traces bike/ptbreeze.back bike/ptbreeze.out
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from iq1m_paths import DATA  # noqa: E402


def merge(parts: list[dict]) -> dict:
    out = {}
    for key in set().union(*parts):
        rows = [p[key] for p in parts if key in p]
        if len(rows) != len(parts):
            continue  # a variant missing on one trace is not reported
        n = sum(r["frames"] for r in rows)
        out[key] = {"frames": n} | {k: sum(r[k] * r["frames"] for r in rows) / n
                                    for k in ("mean_bins", "median_bins", "mean_m", "median_m", "p90_m") if k in rows[0]}
        out[key]["note"] = "pooled over traces: means exact, medians / p90 frame-weighted averages"
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--fold", required=True)
    p.add_argument("--traces", nargs="+", required=True)
    a = p.parse_args()
    parts = [json.load(open(DATA / "results/sweep" / f"single_{t.replace('/', '_')}.json")) for t in a.traces]
    out = merge(parts)
    assert merge([{"R/x": {"frames": 1, "mean_m": 1.0}}, {"R/x": {"frames": 3, "mean_m": 3.0}}])["R/x"]["mean_m"] == 2.5
    path = DATA / "results/sweep" / f"single_{a.fold}.json"
    json.dump(out, open(path, "w"), indent=2)
    print(len(out), "variants ->", path)
