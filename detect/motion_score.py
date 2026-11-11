"""Scores Yihao's export of the motion sheet against the Opus / Fable consensus label and against each model on its own: agreement per class (VRU, vehicle), agreed vs disagreed
items and per stratum with Wilson 95% bounds, the bar of v5 6.1 (agreement >= 0.85 and Wilson lower bound >= 0.75), who is right where the models disagree, and the gold gate. Reads the audit key written by detect/motion_sheet.py.

  python detect/motion_score.py export.json [export2.json ...] --key $IQ1M_DATA/labels/motion_v5/sheet/audit_key.json [--out report.md]
  python detect/motion_score.py --rows <dir of ArtifactData documents> --rater yihao --key ... [--out report.md]   # the Artifact version's database rows (collection motion_ratings)

The sample is stratified and oversamples the disagreements, so a rate over items is a rate over the sample; the weighted line re-weights the strata to the pass.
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


def rows_to_exports(docs: list) -> dict:
    """Rows of the Artifact page's `motion_ratings` collection -> {rater: export in the shape of the offline sheet's Export JSON}. A row is {rater, kind, id, ...}:
    kind "a" audit item (answer, comment), "g" gold answer, "gate" the gate result. Rows may come wrapped as {"data": {...}} (ArtifactData's out_dir files)."""
    out = {}
    for d in docs:
        d = d.get("data", d) if isinstance(d.get("data"), dict) else d
        r, kind = d.get("rater"), d.get("kind")
        if not r or kind not in ("a", "g", "gate"):
            continue
        e = out.setdefault(r, {"rater": r, "audit": {}, "gold": {}, "gate": None})
        if kind == "a" and d.get("answer"):
            e["audit"][d["id"]] = {"answer": d["answer"], "comment": d.get("comment", "")}
        elif kind == "g" and d.get("answer"):
            e["gold"][d["id"]] = d["answer"]
        elif kind == "gate":
            e["gate"] = {"correct": d["correct"], "passed": bool(d["passed"])}
    return out


def load_rows(path: str) -> list:
    """A folder of document files (ArtifactData out_dir, searched recursively) or one JSON file holding a list of documents."""
    p = Path(path)
    if p.is_file():
        x = json.loads(p.read_text())
        return x if isinstance(x, list) else x.get("documents", x.get("docs", [x]))
    return [json.loads(f.read_text()) for f in sorted(p.rglob("*.json"))]


def rate(k: int, n: int) -> dict:
    lo, hi = wilson(k, n)
    return {"n": n, "agree": k, "rate": k / n if n else None, "wilson_lo": lo, "wilson_hi": hi,
            "bar": bool(n and k / n >= BAR_RATE and lo >= BAR_LOWER)}


COLUMNS = ("consensus", "opus", "fable")


def score(exp: dict, keyfile: dict) -> dict:
    """Yihao's answers against the consensus label and against each model on its own. `keyfile` = {"items": {id: {group, consensus, disagree, opus, fable, stratum}}, "strata": {name: {pop, n}}}."""
    key, strata = keyfile["items"], keyfile.get("strata", {})
    done = {i: v["answer"] for i, v in exp["audit"].items() if i in key and v["answer"] in ANSWERS}
    out = {"answered": len(done), "items_in_key": len(key), "unanswered": len(key) - len(done), "unknown_ids": [i for i in exp["audit"] if i not in key], "gate": exp["gate"], "raters": exp["raters"]}
    sel = {"all": lambda k: True, "vru": lambda k: k["group"] == "vru", "vehicle": lambda k: k["group"] == "vehicle",
           "agreed": lambda k: not k["disagree"], "disagreed": lambda k: k["disagree"]}
    out["rates"] = {col: {name: rate(sum(key[i][col] == y for i, y in done.items() if f(key[i])), sum(1 for i in done if f(key[i]))) for name, f in sel.items()} for col in COLUMNS}
    out["by_stratum"] = {st: {col: rate(sum(key[i][col] == y for i, y in done.items() if key[i]["stratum"] == st), sum(1 for i in done if key[i]["stratum"] == st)) for col in COLUMNS}
                         for st in sorted({key[i]["stratum"] for i in done})}
    # which model is closer to Yihao where they disagree
    dis = [(i, y) for i, y in done.items() if key[i]["disagree"]]
    out["on_disagreements"] = {"n": len(dis), "opus_only_right": sum(key[i]["opus"] == y != key[i]["fable"] for i, y in dis), "fable_only_right": sum(key[i]["fable"] == y != key[i]["opus"] for i, y in dis),
                               "neither": sum(y not in (key[i]["opus"], key[i]["fable"]) for i, y in dis)}
    # population-weighted point estimate (each stratum counts as many items as it has in the pass); no interval: the strata are small
    w = {st: (strata[st]["pop"] / max(sum(1 for i in done if key[i]["stratum"] == st), 1)) if st in strata else None for st in {key[i]["stratum"] for i in done}}
    out["weighted"] = {col: (sum(w[key[i]["stratum"]] * (key[i][col] == y) for i, y in done.items() if w[key[i]["stratum"]] is not None) /
                             max(sum(w[key[i]["stratum"]] for i in done if w[key[i]["stratum"]] is not None), 1e-9)) for col in COLUMNS} if strata else None
    out["confusion_consensus"] = {c: {a: sum(key[i]["consensus"] == c and y == a for i, y in done.items()) for a in ANSWERS} for c in ANSWERS}
    return out


def fmt(r: dict) -> str:
    if not r["n"]:
        return "n = 0"
    return f"{r['agree']}/{r['n']} = {r['rate']:.3f} [{r['wilson_lo']:.3f}, {r['wilson_hi']:.3f}]" + (" BAR" if r["bar"] else "")


def report(s: dict) -> str:
    md = ["# Motion audit: Yihao vs the Opus / Fable consensus", "", f"Rater(s): {', '.join(s['raters']) or '?'}. Answered {s['answered']} of {s['items_in_key']} items ({s['unanswered']} left).", ""]
    g = s["gate"]
    md += [f"Gold gate: {g['correct']}/10, {'PASS' if g['passed'] else 'FAIL'}" if g else "Gold gate: not submitted", "",
           f"Agreement with Yihao, Wilson 95% in brackets; BAR = agreement >= {BAR_RATE} and lower bound >= {BAR_LOWER} (v5 6.1).",
           "The sample oversamples the disagreements: a row over all items is a rate over the sample, the weighted line below re-weights it to the pass.", "",
           "| items | consensus | Opus | Fable |", "|---|---|---|---|"]
    for name in ("all", "vru", "vehicle", "agreed", "disagreed"):
        md.append(f"| {name} | " + " | ".join(fmt(s["rates"][c][name]) for c in COLUMNS) + " |")
    if s["weighted"]:
        md += ["", "Weighted to the pass (point estimate): " + ", ".join(f"{c} {v:.3f}" for c, v in s["weighted"].items())]
    d = s["on_disagreements"]
    md += ["", f"Where Opus and Fable disagree ({d['n']} audited): only Opus right {d['opus_only_right']}, only Fable right {d['fable_only_right']}, neither {d['neither']}.",
           "", "Per stratum:", "", "| stratum | consensus | Opus | Fable |", "|---|---|---|---|"]
    md += [f"| {st} | " + " | ".join(fmt(v[c]) for c in COLUMNS) + " |" for st, v in s["by_stratum"].items()]
    md += ["", "Confusion (rows consensus, columns Yihao):", "", "| consensus \\ Yihao | " + " | ".join(ANSWERS) + " |", "|---|" + "---|" * len(ANSWERS)]
    md += [f"| {c} | " + " | ".join(str(s['confusion_consensus'][c][a]) for a in ANSWERS) + " |" for c in ANSWERS]
    if s["unknown_ids"]:
        md += ["", f"Ids not in the key (ignored): {len(s['unknown_ids'])}"]
    return "\n".join(md) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("exports", nargs="*")
    ap.add_argument("--rows", default=None, help="database rows of the Artifact version: a folder of document files or one JSON list")
    ap.add_argument("--rater", action="append", default=None, help="with --rows: score only this rater (repeatable); default every rater found")
    ap.add_argument("--key", required=True)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    exports = [json.load(open(f)) for f in a.exports]
    if a.rows:
        by = rows_to_exports(load_rows(a.rows))
        print("raters in the rows:", {r: len(e["audit"]) for r, e in by.items()}, file=sys.stderr)
        exports += [e for r, e in by.items() if not a.rater or r in a.rater]
    if not exports:
        ap.error("give export files or --rows")
    s = score(merge_exports(exports), json.load(open(a.key)))
    md = report(s)
    print(md)
    if a.out:
        Path(a.out).write_text(md)
        Path(a.out).with_suffix(".json").write_text(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
