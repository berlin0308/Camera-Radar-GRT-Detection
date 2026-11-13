"""det-v1 step A5, the parts that need no human (docs/designs/detection-protocol.md §3.6; constants configs/det_protocol.yaml `audit`). CPU only.

  draw   box audit: 6 strata x 30 accepted boxes (accepted = final label from Claude without Po-Lin: route "accepted", or "agreed" with the
         second rater, Amendment 1), at most one item per 10 s block within a stratum, seeded -> work/audit/box_sample.json;
         frame audit: 60 label frames, 15 per development trace, one per 10 s block, seeded -> work/audit/frame_sample.json.
         Refuses to redraw (the draw is fixed once Po-Lin has seen any item).
  page   the box audit page: the 180 items shuffled together (no stratum shown), blind; Claude's answer and the source appear after a save
         (detect/gt_review_page.shard_page). The frame audit page needs the final GT boxes, so it is built after Po-Lin's queue is done.

IMPLEMENTATION CHOICES (the design does not fix them): "accepted" includes the second rater's agreed items; strata take boxes inside the
scoring region from the test-row and validation-row candidates alike; the frame audit is 15 frames per trace (the design says "stratified by
trace"), drawn from the test label rows. Final-fold traces are never opened (only the development candidates exist in work/).

  IQ1M_DATA=.../data_s4 python detect/gt_audit.py draw
  IQ1M_DATA=.../data_s4 python detect/gt_audit.py page --out <dir>
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402

from detect import gt_build as GB  # noqa: E402
from eval import det_score as S  # noqa: E402
from iq1m_paths import DATA  # noqa: E402

A = GB.CFG["audit"]
AUD = GB.WORK / "audit"
DEV_TRACES = ["outdoor/fifth", "outdoor/shadyside.central", "bike/ptbreeze.back", "bike/ptbreeze.out"]
FAR_M = 22.4


def stratum(b: dict, label: str) -> str | None:
    """The §3.6 box-audit stratum of an accepted box with this final label, or None."""
    occl = b["e"] < GB.CFG["occluded_extent_m"]
    if label == "pedestrian" and occl:
        return "occluded"
    if label in GB.REMOVED:
        return "removal"
    if b["source"] == "voxelnext":
        return "vxn_added" if label in GB.CLASS_OF else None
    if label == "pedestrian" and b["group"] == "vru":
        return "ob_vru_near" if b["range"] < 10.0 else "ob_vru_far" if b["range"] < FAR_M else None
    if label == "vehicle" and b["group"] == "vehicle":
        return "ob_vehicle"
    return None


def pools(recs: list, claude: dict, sec: dict) -> dict:
    """stratum -> [(id, trace, row)] of accepted boxes inside the scoring region."""
    out = {s: [] for s in A["box_strata"]}
    for b in recs:
        if not b["id"] or not S.in_region(b["x"], b["y"]):
            continue
        ans = claude.get(b["id"])
        r = GB.route(b, ans, False, sec.get(b["id"]))
        if r not in ("accepted", "agreed"):
            continue
        s = stratum(b, ans["label"])
        if s:
            out[s].append((b["id"], b["trace"], int(b["row"])))
    return out


def one_per_block(items: list, block: dict, n: int, rng: np.random.Generator) -> list:
    """Seeded order, keep an item only if its 10 s block has none yet; the first n."""
    items = sorted(items)
    seen, out = set(), []
    for j in rng.permutation(len(items)):
        i, t, r = items[j]
        if block[(t, r)] in seen:
            continue
        seen.add(block[(t, r)])
        out.append(i)
        if len(out) == n:
            break
    return out


def blocks_for(keys: list) -> dict:
    from eval.det_rescore import frame_blocks
    return frame_blocks(sorted(set(keys)), sorted({t for t, _ in keys}))


def cmd_draw(a) -> None:
    for f in ("box_sample.json", "frame_sample.json"):
        if (AUD / f).exists() and not a.force:
            raise SystemExit(f"{AUD / f} exists; the draw is fixed (pass --force only if no one has seen an item)")
    recs, claude = GB.load_work()
    sec = GB.second_routing()
    assert sec, "work/second/routing.json is missing: run detect/gt_second.py merge first"
    pl = pools(recs, claude, sec)
    block = blocks_for([(t, r) for v in pl.values() for _, t, r in v])
    box, n_pool = {}, {}
    for k, s in enumerate(A["box_strata"]):
        box[s] = one_per_block(pl[s], block, A["box_per_stratum"], np.random.default_rng(A["seed"] + k))
        n_pool[s] = len(pl[s])
        if len(box[s]) < A["box_per_stratum"]:
            print(f"WARNING stratum {s}: only {len(box[s])} items (pool {len(pl[s])}, one per block)")
    from detect.gt_candidates import label_rows_with_teacher
    per = A["frames"] // len(DEV_TRACES)
    frames = {}
    for k, t in enumerate(DEV_TRACES):
        rows = [int(r) for r in label_rows_with_teacher(t)[0]]
        fb = blocks_for([(t, r) for r in rows])
        frames[t] = sorted(one_per_block([(f"{t}:{r}", t, r) for r in rows], fb, per, np.random.default_rng(A["seed"] + 100 + k)))
        frames[t] = sorted(int(x.split(":")[1]) for x in frames[t])
    AUD.mkdir(parents=True, exist_ok=True)
    meta = {"seed": A["seed"], "design": "docs/designs/detection-protocol.md §3.6", "routing_sha256": GB.sha(GB.WORK / "second/routing.json")}
    json.dump({**meta, "strata": box, "pool": n_pool}, open(AUD / "box_sample.json", "w"), indent=1)
    json.dump({**meta, "frames": frames}, open(AUD / "frame_sample.json", "w"), indent=1)
    print("box audit:", {s: f"{len(v)} of {n_pool[s]}" for s, v in box.items()})
    print("frame audit:", {t: len(v) for t, v in frames.items()})


def cmd_page(a) -> None:
    from detect.gt_review_page import shard_page
    smp = json.load(open(AUD / "box_sample.json"))
    ids = [i for s in A["box_strata"] for i in smp["strata"][s]]
    rng = np.random.default_rng(A["seed"] + 1000)
    ids = [ids[j] for j in rng.permutation(len(ids))]
    page, n = shard_page(ids, Path(a.out), "Box Audit A5",
                         f"{len(ids)} boxes for the label audit (fifth, shadyside.central, ptbreeze), in random order. "
                         "Label each one as you would in the queue; Claude's answer and the source appear after you save.", a.shard_mb)
    print(page, len(ids), "items,", n, "shards;", Counter(s for s in A["box_strata"] for _ in smp["strata"][s]))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=["draw", "page"])
    ap.add_argument("--out", default=None)
    ap.add_argument("--shard-mb", type=float, default=12.0)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    {"draw": cmd_draw, "page": cmd_page}[a.cmd](a)


if __name__ == "__main__":
    main()
