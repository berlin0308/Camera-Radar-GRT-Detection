"""Scores Yihao's export of the motion sheet against Claude's answers: agreement per class (VRU, vehicle) and overall with Wilson 95% bounds, the bar of v5 6.1
(agreement >= 0.85 and Wilson lower bound >= 0.75), per Claude answer, the confusion matrix, and the gold gate. Reads the audit key written by detect/motion_sheet.py.

  python detect/motion_score.py export.json [export2.json ...] --key $IQ1M_DATA/labels/motion_v5/sheet/audit_key.json [--out report.md]

The sample is stratified by class x Claude's answer, so a class rate is the rate over the sampled items, not an estimate of the population rate; the per-stratum table shows where it comes from.
"""
import argparse
import json
import math
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

ANSWERS = ("moving", "stopped", "unsure", "ignore")
BAR_RATE, BAR_LOWER = 0.85, 0.75
Z = 1.959964


def wilson(k: int, n: int, z: float = Z) -> tuple:
    """Wilson score interval for k successes in n trials -> (lower, upper); (nan, nan) for n = 0."""
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def merge_exports(exports: list) -> dict:
    """Later exports win per item; the gate result and rater of the last export that has them."""
    out = {"audit": {}, "gold": {}, "gate": None, "raters": []}
    for e in exports:
        out["audit"].update(e.get("audit", {}))
        out["gold"].update(e.get("gold", {}))
        out["gate"] = e.get("gate") or out["gate"]
        if e.get("rater"):
            out["raters"].append(e["rater"])
    return out


def rate(k: int, n: int) -> dict:
    lo, hi = wilson(k, n)
    return {"n": n, "agree": k, "rate": k / n if n else None, "wilson_lo": lo, "wilson_hi": hi,
            "bar": bool(n and k / n >= BAR_RATE and lo >= BAR_LOWER)}


def score(exp: dict, key: dict) -> dict:
    rows = [(key[i], v["answer"]) for i, v in exp["audit"].items() if i in key and v["answer"] in ANSWERS]
    unknown = [i for i in exp["audit"] if i not in key]
    out = {"answered": len(rows), "items_in_key": len(key), "unanswered": len(key) - len(rows), "unknown_ids": unknown, "gate": exp["gate"], "raters": exp["raters"]}
    out["overall"] = rate(sum(k["claude"] == a for k, a in rows), len(rows))
    out["by_class"] = {g: rate(sum(k["claude"] == a for k, a in rows if k["group"] == g), sum(k["group"] == g for k, _ in rows)) for g in ("vru", "vehicle")}
    out["by_stratum"] = {f"{g}/{c}": rate(sum(k["claude"] == a for k, a in rows if k["group"] == g and k["claude"] == c), sum(k["group"] == g and k["claude"] == c for k, _ in rows))
                         for g in ("vru", "vehicle") for c in ANSWERS}
    out["confusion"] = {c: {a: sum(k["claude"] == c and a == y for k, y in rows) for a in ANSWERS} for c in ANSWERS}
    return out


def fmt(r: dict) -> str:
    if not r["n"]:
        return "n = 0"
    return f"{r['agree']}/{r['n']} = {r['rate']:.3f}, Wilson 95% [{r['wilson_lo']:.3f}, {r['wilson_hi']:.3f}]" + ("  BAR MET" if r["bar"] else "")


def report(s: dict) -> str:
    md = ["# Motion audit: Yihao vs Claude", "", f"Rater(s): {', '.join(s['raters']) or '?'}. Answered {s['answered']} of {s['items_in_key']} items ({s['unanswered']} left).", ""]
    g = s["gate"]
    md += [f"Gold gate: {g['correct']}/10, {'PASS' if g['passed'] else 'FAIL'}" if g else "Gold gate: not submitted", "",
           f"Bar (v5 6.1): agreement >= {BAR_RATE} and Wilson lower >= {BAR_LOWER}.", "", "| group | agreement |", "|---|---|", f"| overall | {fmt(s['overall'])} |"]
    md += [f"| {k} | {fmt(v)} |" for k, v in s["by_class"].items()]
    md += ["", "Per stratum (class / Claude's answer):", "", "| stratum | agreement |", "|---|---|"] + [f"| {k} | {fmt(v)} |" for k, v in s["by_stratum"].items() if v["n"]]
    md += ["", "Confusion (rows Claude, columns Yihao):", "", "| Claude \\ Yihao | " + " | ".join(ANSWERS) + " |", "|---|" + "---|" * len(ANSWERS)]
    md += [f"| {c} | " + " | ".join(str(s['confusion'][c][a]) for a in ANSWERS) + " |" for c in ANSWERS]
    if s["unknown_ids"]:
        md += ["", f"Ids not in the key (ignored): {len(s['unknown_ids'])}"]
    return "\n".join(md) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("exports", nargs="+")
    ap.add_argument("--key", required=True)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    s = score(merge_exports([json.load(open(f)) for f in a.exports]), json.load(open(a.key)))
    md = report(s)
    print(md)
    if a.out:
        Path(a.out).write_text(md)
        Path(a.out).with_suffix(".json").write_text(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
