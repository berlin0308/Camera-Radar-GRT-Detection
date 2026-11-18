"""The frozen `motion-v5` label set (Protocol v5 section 6.1; freeze approved by Po-Lin 2026-11-18, via main): build it once, and load it with a hash check.

Rule (as approved):
  1. motion-v5 = the Amendment A automatic label; where that is unknown, the Opus + Fable consensus moving / stopped, for VRU and for vehicles;
     consensus unsure and ignore stay unknown. Only near boxes (< 10 m) got consensus labels; far boxes keep the automatic label.
  2. No Claude answer is edited. The adjudication file is recorded in the manifest as audit evidence only and changes no label
     (audited item p8b5678: consensus moving, Po-Lin unsure, stays moving).
  3. Every motion cell is still reported twice: automatic only (`auto`) and automatic + motion-v5 (`motion`).

Files: $IQ1M_DATA/labels/motion_v5/motion-v5/{labels.json, MANIFEST.json}. labels.json holds every Amendment A record of the three development folds
(fifth, central, ptbreeze; final folds have no record) with its key (trace, row, source, src_idx), group, range, counted, `auto`, `motion` and `from`
(auto / consensus / none) plus the opaque item id where one exists. Inputs are only read.

  IQ1M_DATA=.../data_s4 IQ1M_STRIDE=4 envs/grt/bin/python detect/motion_v5.py freeze --pin docs/explore/motion-audit-assets/label_pin.json
  python detect/motion_v5.py check                                    # re-hash the frozen file and every input against the manifest
"""
import argparse
import hashlib
import json
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from iq1m_paths import DATA  # noqa: E402

VERSION = "motion-v5"
MV = Path(DATA) / "labels/motion_v5"
OUT = MV / VERSION
AUTO = Path(DATA) / "results/v4_amend/motion_labels"
FOLDS = ("fifth", "central", "ptbreeze")
NEAR = 10.0
DEFINITE = ("moving", "stopped")
ADJ = "audit_yihao/adjudication_polin_2026-11-18.json"
EXPORT = "audit_yihao/motion_audit_yihao-zhao_export_2026-11-17.json"
RULE = ("motion-v5 = the Amendment A automatic label; where that is unknown, the Opus + Fable consensus moving / stopped, for VRU and for vehicles; "
        "consensus unsure and ignore stay unknown. Near boxes (< 10 m) only got consensus labels; far boxes keep the automatic label. "
        "No Claude answer is edited. The adjudication file is recorded here as audit evidence only; it changes no label "
        "(audited item p8b5678, consensus moving, Po-Lin unsure, stays moving). "
        "Every motion cell is still reported twice: automatic only, and automatic + motion-v5 (v5 section 6.1).")
# paths relative to IQ1M_DATA; the label pin (docs/explore/motion-audit-assets/label_pin.json) uses the same form
INPUTS = ["labels/motion_v5/consensus.json", "labels/motion_v5/key.json", "labels/motion_v5/items.json", "labels/motion_v5/sheet/audit_key.json",
          f"labels/motion_v5/{EXPORT}", f"labels/motion_v5/{ADJ}",
          "labels/motion_v5/claude/opus/claude.json", "labels/motion_v5/claude/fable/claude.json", "labels/motion_v5/claude/example_files.json",
          *[f"results/v4_amend/motion_labels/{f}.json" for f in FOLDS], "labels/det_gt/det-gt-v1-dev/MANIFEST.json"]
CODE = ["detect/motion_v5.py", "detect/motion_pass.py", "detect/motion_rubric_v1.py", "detect/motion_labels.py", "docs/designs/motion-rubric/rubric.md"]


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def key_of(r: dict) -> tuple:
    return (r["trace"], r["row"], r["source"], r["src_idx"])


def build() -> list:
    """The motion-v5 records (rule 1), in Amendment A file order per fold."""
    key = json.load(open(MV / "key.json"))["items"]
    con = json.load(open(MV / "consensus.json"))
    item = {key_of(r): i for i, r in key.items()}
    out = []
    for f in FOLDS:
        for r in json.load(open(AUTO / f"{f}.json"))["labels"]:
            i = item.get(key_of(r))
            if i is not None:
                k = key[i]
                assert (k["group"], k["motion"], k["fold"]) == (r["group"], "unknown", f) and k["range"] < NEAR, f"item {i} does not match its Amendment A record"
            m, src = r["motion"], "auto"
            if m == "unknown":
                c = con[i]["label"] if i is not None else None
                m, src = (c, "consensus") if c in DEFINITE else ("unknown", "none")
            out.append({"fold": f, "trace": r["trace"], "row": r["row"], "source": r["source"], "src_idx": r["src_idx"], "group": r["group"],
                        "range": r["range"], "counted": r["counted"], "auto": r["motion"], "motion": m, "from": src, "item": i})
    return out


def truth_group():
    """(trace, row, source, src_idx) -> group of the det-v1-dev S0 counted truth the box became (None: no counted truth)."""
    from detect.gt_build import ROOT, state
    recs = json.load(open(ROOT / "det-gt-v1-dev/boxes.json"))
    tg = {(b["trace"], b["row"], b["source"], b["src_idx"]): next((t.group for t in state(b, b["final"], "S0") if t.kind == "counted"), None) for b in recs}
    return lambda r: tg.get(key_of(r))


def counts(recs: list, truths_only: bool) -> dict:
    """{fold|group|near-or-far: {auto: [moving, stopped, unknown], motion-v5: [...]}} over counted boxes in [0, 22.37) m (motion-audit.md section 2 / tables F)."""
    tg = truth_group() if truths_only else None
    c = Counter()
    for r in recs:
        if not r["counted"] or r["range"] >= 22.37 or (tg and tg(r) != r["group"]):
            continue
        b = "near" if r["range"] < NEAR else "far"
        for reading, m in (("auto", r["auto"]), ("motion-v5", r["motion"])):
            c[(f"{r['fold']}|{r['group']}|{b}", reading, m)] += 1
    cells = sorted({k[0] for k in c})
    return {cell: {rd: [c[(cell, rd, m)] for m in ("moving", "stopped", "unknown")] for rd in ("auto", "motion-v5")} for cell in cells}


def audit_bar() -> dict:
    """The registered 6.1 bar raw and with the post-hoc adjudication (audit evidence only; no label depends on it)."""
    from detect.motion_score import BAR_LOWER, BAR_RATE, merge_exports, wilson
    items = json.load(open(MV / "sheet/audit_key.json"))["items"]
    y = {i: v["answer"] for i, v in merge_exports([json.load(open(MV / EXPORT))])["audit"].items()}
    adj = json.load(open(MV / ADJ))
    assert set(y) == set(items)
    out = {}
    for reading, ans in (("raw", y), ("adjudicated", {**y, **adj["answers"]})):
        out[reading] = {}
        for g in ("vru", "vehicle"):
            ids = [i for i, k in items.items() if k["group"] == g and k["consensus"] in DEFINITE]
            k_ = sum(ans[i] == items[i]["consensus"] for i in ids)
            lo, hi = wilson(k_, len(ids))
            out[reading][g] = {"agree": k_, "n": len(ids), "rate": round(k_ / len(ids), 4), "wilson95": [round(lo, 4), round(hi, 4)],
                               "pass": bool(k_ / len(ids) >= BAR_RATE and lo >= BAR_LOWER)}
    out["bar"] = f"agreement >= {BAR_RATE} and Wilson 95 % lower bound >= {BAR_LOWER}, per class, on items both models call moving or stopped (v5 6.1)"
    out["adjudication"] = {"file": f"labels/motion_v5/{ADJ}", "adjudicator": adj["adjudicator"], "date": adj["date"], "answers": adj["answers"],
                           "use": "POST-HOC audit evidence only (decided after the raw VRU FAIL); changes no label",
                           "label_kept": {i: items[i]["consensus"] for i in adj["answers"]}}
    return out


def cmd_freeze(a) -> None:
    if OUT.exists():
        raise SystemExit(f"{OUT} exists: a frozen set is never rewritten")
    head = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", str(REPO), "status", "--porcelain", "--", *CODE], capture_output=True, text=True, check=True).stdout.strip()
    if dirty:
        raise SystemExit(f"commit the freeze code first: {dirty}")
    from detect.motion_rubric_v1 import system_prompt
    recs = build()
    body = json.dumps({"version": VERSION, "rule": RULE, "labels": recs}, indent=0).encode()
    pin = json.load(open(a.pin))["sha256"] if a.pin else {}
    ins = {p: sha(Path(DATA) / p) for p in INPUTS}
    man = {"version": VERSION, "protocol": "v5 section 6.1 (docs/designs/v5-detection-first.md)", "commit": head,
           "time": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "approved": "Po-Lin 2026-11-18 about 12:25 CST, '冻结' (via main)",
           "rule": RULE, "labels_sha256": hashlib.sha256(body).hexdigest(), "n_records": len(recs),
           "from": dict(Counter(r["from"] for r in recs)), "consensus_used": dict(Counter(f"{r['group']}|{r['motion']}" for r in recs if r["from"] == "consensus")),
           "inputs_sha256": ins, "code_sha256": {p: sha(REPO / p) for p in CODE},
           "prompt_sha256": hashlib.sha256(system_prompt().encode()).hexdigest(),
           "label_pin": {"file": "docs/explore/motion-audit-assets/label_pin.json", "same": sorted(p for p in pin if ins.get(p) == pin[p]),
                         "differ": sorted(p for p in pin if p in ins and ins[p] != pin[p]), "not_rehashed": sorted(p for p in pin if p not in ins)},
           "audit": audit_bar(), "counts_counted_candidates": counts(recs, False), "counts_s0_counted_truths": counts(recs, True),
           "reporting": "every motion cell twice: automatic only (field auto) and automatic + motion-v5 (field motion)"}
    OUT.mkdir()
    (OUT / "labels.json").write_bytes(body)
    (OUT / "MANIFEST.json").write_text(json.dumps(man, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps({k: man[k] for k in ("labels_sha256", "n_records", "from", "consensus_used", "label_pin")}, indent=1))


def load(version: str = VERSION) -> dict:
    """{(trace, row, source, src_idx): record} of the frozen set; SystemExit unless labels.json matches its manifest."""
    d = MV / version
    man = json.load(open(d / "MANIFEST.json"))
    if sha(d / "labels.json") != man["labels_sha256"]:
        raise SystemExit(f"{d}/labels.json does not match its MANIFEST")
    return {key_of(r): r for r in json.load(open(d / "labels.json"))["labels"]}


def cmd_check(a) -> None:
    man = json.load(open(OUT / "MANIFEST.json"))
    bad = [p for p, h in man["inputs_sha256"].items() if sha(Path(DATA) / p) != h]
    if sha(OUT / "labels.json") != man["labels_sha256"]:
        bad.append("labels.json")
    print("OK" if not bad else f"DIFFER: {bad}")
    sys.exit(1 if bad else 0)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=["freeze", "check"])
    ap.add_argument("--pin", default=None, help="label_pin.json to compare the input hashes with")
    a = ap.parse_args()
    {"freeze": cmd_freeze, "check": cmd_check}[a.cmd](a)


if __name__ == "__main__":
    main()
