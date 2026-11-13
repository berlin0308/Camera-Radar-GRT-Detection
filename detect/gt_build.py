"""det-v1 label set (docs/designs/detection-protocol.md §2.3, §3.3-3.8): final state of every candidate box, the review queue,
and a versioned, hash-checked label set that the scorer reads.

  queue    Claude's answers -> work/queue.json: non-high VRU within 10 m (teacher boxes and candidates), seeded, capped (D3: 800)
  freeze   -> data_s4/labels/det_gt/<version>/: boxes.json (one record per candidate with its final state), prompt files,
           MANIFEST.json (sha256 of every input and output). Refuses an existing version.
Readers: truth(version, scoring) -> {(trace, row): [Truth]} for every label row, after verify().

  IQ1M_DATA=.../data_s4 python detect/gt_build.py queue
  IQ1M_DATA=.../data_s4 python detect/gt_build.py freeze --version det-gt-v1-dev --human <po-lin labels.json> --audit <box_result.json> <frame_result.json>
      --long-vru-fix work/long_vru_fix.json
"""
import argparse
import hashlib
import json
import math
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402

from eval import det_score as S  # noqa: E402
from iq1m_paths import DATA  # noqa: E402

CFG = S.CFG
ROOT = DATA / "labels/det_gt"
WORK = ROOT / "work"
REMOVED = {"depiction", "reflection", "other"}
CLASS_OF = {"pedestrian": "vru", "vehicle": "vehicle"}


def near_vru(b: dict) -> bool:
    """Queue-eligible: VRU in the queue bucket and not occluded (§3.3: occluded pedestrians are labelled but never queued)."""
    lo, hi = CFG["buckets"][CFG["routing"]["queue_bucket"]]
    return b["group"] == "vru" and lo <= b["range"] < hi and b["e"] >= CFG["occluded_extent_m"]


def primary(b: dict) -> bool:
    """Amendment 1's primary bucket: VRU, range < 10 m, not in a vehicle, e >= 0.5 m."""
    p = CFG["second_rater"]["bucket"]
    return b["group"] == p["group"] and b["range"] < p["range_max_m"] and not b["in_vehicle"] and b["e"] >= p["min_extent_m"]


def route(b: dict, ans: dict | None, high_only_candidates: bool = False, second: dict | None = None) -> str:
    """§3.3 -> "accepted", "agreed", "queue" or "unresolved". A missing answer after the re-ask counts as low. high_only_candidates: the A2
    pilot-check fallback (candidates routed like near VRU, `high` included). second: Amendment 1's routing entry for a primary-bucket
    item in a valid second-rater batch (agree -> "agreed", whatever Claude's confidence; else the queue)."""
    if b["source"] == "openbox" and b["group"] == "vru" and b["in_vehicle"]:
        return "geometry"                                    # §2.3: ignored by geometry, never labelled
    if second is not None and primary(b):
        return "agreed" if second["route"] == "accepted" else "queue"
    conf = ans["confidence"] if ans else "low"
    if high_only_candidates and b["source"] == "voxelnext":
        return "queue"
    if conf in CFG["routing"]["accept"]:
        return "accepted"
    return "queue" if near_vru(b) else "unresolved"


def final_label(b: dict, ans: dict | None, human: dict | None, routing: str) -> str | None:
    """Po-Lin's label replaces Claude's; None = unresolved (queue item nobody reviewed, or skipped)."""
    if routing == "geometry":
        return "in_vehicle"
    if human and human.get("label"):
        return human["label"]
    if routing == "accepted":
        return ans["label"]
    if routing == "agreed":
        return ans["label"]                                  # Claude and the second rater gave this same label
    return None


def state(b: dict, label: str | None, scoring: str = "S0") -> list:
    """§2.3 under a scoring (S0 primary; S1 occluded counted; S2 removed as ignore; S3 unresolved candidates as ignore) ->
    [Truth] (zero, one or, for a class change, one box in the new class)."""
    sc = CFG["scorings"][scoring]
    cap = CFG["ignore_capacity"]
    T = lambda g, kind, c, tag: S.Truth(g, b["x"], b["y"], b["l"], b["w"], b["yaw"], kind, c, tag)
    if label in CLASS_OF:
        g = CLASS_OF[label]
        lf = b.get("long_fix")
        if g == "vru" and lf and lf["action"] == "ignore":           # detect/gt_longbox.py: a long box that could not be refitted
            return [S.Truth("vru", float(x), float(y), 0.0, 0.0, 0.0, "ignore", cap, "long_box") for x, y in lf["centres"]]
        if g == "vru" and b["e"] < CFG["occluded_extent_m"] and sc.get("occluded") != "counted":
            return [T(g, "ignore", cap, "occluded")]
        return [T(g, "counted", S.group_cap(b["l"], b["w"]) if g == "vehicle" else 0, "counted")]
    if label == "in_vehicle":
        return [T("vru", "ignore", cap, "in_vehicle")]
    if label == "pending":                                   # provisional scoring only: a queue item before review, ignore in any source
        return [T(b["group"], "ignore", cap, "pending")]
    if label in REMOVED:
        return [T(b["group"], "ignore", cap, "removed")] if sc.get("removed") == "ignore" else []
    # unclear or unresolved
    if b["source"] == "openbox" or sc.get("unresolved_candidate") == "ignore":
        return [T(b["group"], "ignore", cap, label or "unresolved")]
    return []


def dedup(truths: list, recs: list) -> list:
    """§3.1: two counted boxes of one class that match each other under §4.1 -> keep the OpenBox one, else the higher score."""
    keep = [True] * len(truths)
    order = sorted(range(len(truths)), key=lambda i: (recs[i]["source"] != "openbox", -recs[i]["score"]))
    for a_, i in enumerate(order):
        if not keep[i] or truths[i].kind != "counted":
            continue
        for j in order[a_ + 1:]:
            if keep[j] and truths[j].kind == "counted" and truths[j].group == truths[i].group and \
                    S.distance(truths[i].group, truths[j].x, truths[j].y, truths[i]) < S.radii()[truths[i].group]:
                keep[j] = False
    return [t for t, k in zip(truths, keep) if k]


def load_work() -> tuple:
    recs = []
    for f in sorted(WORK.glob("candidates__*.json")) + sorted(WORK.glob("candidates_val__*.json")):   # test rows, then the val row set
        recs += json.load(open(f))["boxes"]
    key = json.load(open(WORK / "key.json"))["items"]
    idx = {(b["trace"], b["row"], b["source"], b["src_idx"]): i for i, b in key.items()}
    for b in recs:
        b["id"] = idx.get((b["trace"], b["row"], b["source"], b["src_idx"]))
    claude = json.load(open(WORK / "claude/claude.json")) if (WORK / "claude/claude.json").exists() else {}
    return recs, claude


def second_routing() -> dict:
    f = WORK / "second/routing.json"
    return json.load(open(f)) if f.exists() else {}


def cmd_queue(a) -> None:
    recs, claude = load_work()
    sec = second_routing()
    q = [b["id"] for b in recs if b["id"] and route(b, claude.get(b["id"]), a.candidates_high, sec.get(b["id"])) == "queue"]
    rng = np.random.default_rng(CFG["routing"]["queue_seed"])
    q = [q[i] for i in rng.permutation(len(q))]
    cap = CFG["routing"]["queue_cap"]
    json.dump({"items": q[:cap], "overflow": q[cap:], "cap": cap}, open(WORK / "queue.json", "w"))
    print(f"queue {min(len(q), cap)} items, overflow {max(len(q) - cap, 0)} (unresolved)")


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def assign_final(recs: list, claude: dict, sec: dict, human: dict, inq: set, candidates_high: bool = False) -> None:
    """Set each record's claude, human, routing and final label in place (what freeze writes)."""
    for b in recs:
        r = route(b, claude.get(b["id"]), candidates_high, sec.get(b["id"]))
        if r == "queue" and b["id"] not in inq:
            r = "unresolved"                                 # overflow beyond the cap
        b["claude"] = claude.get(b["id"])
        b["human"] = human.get(b["id"]) if b["id"] in inq else None
        b["routing"] = r
        b["final"] = final_label(b, b["claude"], b["human"], r)


def cmd_freeze(a) -> None:
    out = ROOT / a.version
    if out.exists():
        sys.exit(f"{out} exists: versions are never edited (make a new one)")
    recs, claude = load_work()
    if not a.long_vru_fix:
        sys.exit("Amendment 5: pass --long-vru-fix work/long_vru_fix.json (detect/gt_longbox.py plan)")
    from detect.gt_longbox import apply, load_plan
    human = json.load(open(a.human)) if a.human else {}
    queue = json.load(open(WORK / "queue.json"))
    inq = set(queue["items"])
    sec = second_routing()
    assign_final(recs, claude, sec, human, inq, a.candidates_high)
    n_fix = apply(recs, load_plan(a.long_vru_fix))         # after routing: items are routed on the geometry they were labelled under
    out.mkdir(parents=True)
    (out / "boxes.json").write_text(json.dumps(recs))
    for f in ("prompt_openbox.txt", "prompt_voxelnext.txt"):
        (out / f).write_text((WORK / "claude" / f).read_text())
    commit = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    inputs = sorted({str(p) for p in (WORK.glob("candidates__*.json"))} | {str(p) for p in WORK.glob("candidates_val__*.json")} | {str(WORK / "key.json"), str(WORK / "claude/claude.json"), str(WORK / "queue.json")}
                    | ({str(WORK / "second/routing.json"), str(WORK / "second/plan.json")} if sec else set())
                    | ({str(Path(a.human))} if a.human else set()) | {str(Path(f)) for f in a.audit}
                    | ({str(Path(a.long_vru_fix))} if a.long_vru_fix else set()))
    man = {"version": a.version, "protocol": CFG["version"], "commit": commit, "time": time.strftime("%Y-%m-%d %H:%M:%S"),
           "model": "claude-opus-5-5 (Claude Code agents)", "config_sha256": sha(REPO / "configs/det_protocol.yaml"),
           "inputs": {p: sha(Path(p)) for p in inputs}, "outputs": {f: sha(out / f) for f in ("boxes.json", "prompt_openbox.txt", "prompt_voxelnext.txt")},
           "audit": {Path(f).name: json.load(open(f)) for f in a.audit} or None, "candidates_high_fallback": a.candidates_high,
           "second_rater": bool(sec),
           "long_vru_fix": {"amendment": "5", "rule": CFG["long_vru_fix"], "boxes": n_fix,
                            "refit": sum(b.get("long_fix", {}).get("action") == "refit" for b in recs)},
           "counts": {r: sum(b["routing"] == r for b in recs) for r in ("accepted", "agreed", "queue", "unresolved", "geometry")}}
    (out / "MANIFEST.json").write_text(json.dumps(man, indent=1))
    print(json.dumps(man["counts"]), "->", out)


def verify(version: str) -> list:
    """Problems with a frozen label set: missing files or hash mismatches (empty = OK)."""
    d = ROOT / version
    man = json.load(open(d / "MANIFEST.json"))
    bad = [f for f, h in man["outputs"].items() if not (d / f).exists() or sha(d / f) != h]
    if sha(REPO / "configs/det_protocol.yaml") != man["config_sha256"]:
        bad.append("configs/det_protocol.yaml changed since the freeze")
    return bad


def provisional_records(queue_as: str = "ignore") -> list:
    """PROVISIONAL (pre-review, pre-audit, not a label set): the working records with final labels from Claude's answers and the
    frozen routing, without the second rater. Queue items are "pending" (ignore regions, any source) or, with queue_as="accept",
    take Claude's label. Never written as a version."""
    assert queue_as in ("ignore", "accept"), queue_as
    recs, claude = load_work()
    for b in recs:
        ans = claude.get(b["id"])
        r = route(b, ans)
        b["routing"] = r
        b["final"] = final_label(b, ans, None, r)
        if r == "queue":
            b["final"] = "pending" if queue_as == "ignore" else ans["label"]
    return recs


def demoted(t: "S.Truth") -> "S.Truth":
    """A counted box as an ignore region: a detection on it is neither right nor wrong. It absorbs its match plus the group extras (cap + 1), which is
    deliberately not CFG["ignore_capacity"]: the box is a real object of another stratum, not an uncertain label."""
    return t if t.kind != "counted" else S.Truth(t.group, t.x, t.y, t.l, t.w, t.yaw, "ignore", t.cap + 1, "stratum")


def truth_from_records(recs: list, scoring: str, rows: dict, demote=None) -> dict:
    """{(trace, row): [Truth]} for every (trace, row) in rows (trace -> label rows), deduplicated.
    demote(record) -> True turns that record's counted boxes into ignore regions (a stratum scores only the boxes it keeps; Amendment A)."""
    out = {(t, int(r)): ([], []) for t, rs in rows.items() for r in rs}
    for b in recs:
        if (b["trace"], b["row"]) not in out:
            continue
        for tr in state(b, b["final"], scoring):
            out[(b["trace"], b["row"])][0].append(tr)
            out[(b["trace"], b["row"])][1].append(b)
    res = {}
    for k, (ts, rs) in out.items():
        kept = dedup(ts, rs)                                  # deduplicate first: a stratum must not resurrect a twin that the full set drops
        if demote is not None:
            by_id = {id(t): b for t, b in zip(ts, rs)}
            kept = [demoted(t) if demote(by_id[id(t)]) else t for t in kept]
        res[k] = kept
    return res


def truth(version: str, scoring: str = "S0") -> dict:
    """{(trace, row): [Truth]} for every label row and every validation shard row (decision (a)) of a frozen, verified label set,
    deduplicated. A row without a record is a labelled empty frame."""
    bad = verify(version)
    if bad:
        raise ValueError(f"label set {version} does not verify: {bad}")
    recs = json.load(open(ROOT / version / "boxes.json"))
    from detect.gt_candidates import label_rows_with_teacher, val_label_rows
    rows = {t: [int(r) for r in list(label_rows_with_teacher(t)[0]) + list(val_label_rows(t)[0])] for t in sorted({b["trace"] for b in recs})}
    return truth_from_records(recs, scoring, rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=["queue", "freeze"])
    ap.add_argument("--version", default="det-gt-v1-dev")
    ap.add_argument("--human", default=None)
    ap.add_argument("--audit", nargs="*", default=[], help="A5 results: work/audit/box_result.json work/audit/frame_result.json")
    ap.add_argument("--long-vru-fix", default=None, help="Amendment 5: the detect/gt_longbox.py plan (required by freeze)")
    ap.add_argument("--candidates-high", action="store_true", help="A2 fallback: route every VoxelNeXt candidate to the queue")
    a = ap.parse_args()
    {"queue": cmd_queue, "freeze": cmd_freeze}[a.cmd](a)


if __name__ == "__main__":
    main()
