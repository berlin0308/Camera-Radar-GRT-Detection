"""det-v1 Amendment 1: a second rater (Yihao) for the primary bucket (docs/designs/detection-protocol.md §8, configs/det_protocol.yaml
`second_rater`). CPU only.

  plan    primary-bucket items (VRU, < 10 m, not in a vehicle, e >= 0.5 m) -> seeded batches of about 450, with gold items from the
          claude-label-check set (Po-Lin's labels) mixed in unmarked under fresh opaque ids -> work/second/plan.json (the gold key stays
          here, never in a page)
  page    one batch -> a static page directory: index.html (detect/gt_second_page.html) + data/shard_NN.json (the item images, base64,
          byte for byte what Claude saw). The page shows no Claude answer, source or bucket. Answers save in the browser; the
          rater downloads or copies yihao_batch<k>.json.
  merge   the rater's JSON files -> gold accuracy and the gate, agreement and Cohen's kappa against Claude per source and trace,
          and work/second/routing.json: item -> {"second": label, "route": "accepted" | "queue"} for items in valid batches.

  IQ1M_DATA=.../data_s4 python detect/gt_second.py plan
  IQ1M_DATA=.../data_s4 python detect/gt_second.py page --batch 1 --out <dir>
  IQ1M_DATA=.../data_s4 python detect/gt_second.py merge yihao_batch1.json [...]
"""
import argparse
import base64
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402

from detect.gt_build import primary  # noqa: E402
from eval.det_score import CFG  # noqa: E402
from iq1m_paths import DATA  # noqa: E402

SR = CFG["second_rater"]
WORK = DATA / "labels/det_gt/work"
SEC = WORK / "second"
GOLD_SRC = DATA / "explore/claude-label-check"
GOLD_LABELS = GOLD_SRC / "po_lin_labels_snapshot_2026-11-06.json"
PAGE_VERSION = "second-v1"
BOX_NOTE = {"openbox": "Box height is the visible LiDAR extent, so it can be much shorter than the object.",
            "voxelnext": "The box is a full-size detector box placed on the ground."}


def gold_pool() -> dict:
    """claude-label-check id -> Po-Lin's label, his clear labels only (no unclear, no skip)."""
    po = json.load(open(GOLD_LABELS))
    return {i: v["label"] for i, v in po.items() if v.get("label") and v["label"] != "unclear"}


def make_plan(items: list, pool: dict, seed: int, batch_size: int, gold_first: int, gold_later: int, taken: set) -> dict:
    """Pure: items (ids) and a gold pool -> {"batches": [{"batch", "ids"}], "gold": {page_id: {"src", "label"}}}. Gold is drawn
    without replacement, about 60 % pedestrians (the pool's share), each gold item under a fresh 6-hex id not in `taken`."""
    rng = np.random.default_rng(seed)
    items = [items[i] for i in rng.permutation(len(items))]
    n_b = 1 + max(0, math.ceil((len(items) - (batch_size - gold_first)) / (batch_size - gold_later)))
    ped = sorted(i for i, v in pool.items() if v == "pedestrian")
    non = sorted(i for i, v in pool.items() if v != "pedestrian")
    ped, non = [ped[i] for i in rng.permutation(len(ped))], [non[i] for i in rng.permutation(len(non))]
    need = gold_first + gold_later * (n_b - 1)
    assert need <= len(pool), f"{need} gold items needed, pool has {len(pool)}"
    used, gold, out, k0 = set(taken), {}, [], 0
    for b in range(n_b):
        ng = gold_first if b == 0 else gold_later
        n_ped = round(ng * len(ped) / max(len(ped) + len(non), 1)) if b == 0 else round(ng * 0.6)
        srcs = [ped.pop() for _ in range(min(n_ped, len(ped)))]
        srcs += [non.pop() for _ in range(ng - len(srcs))]
        ids = []
        for s in srcs:
            while True:
                g = f"{int(rng.integers(16 ** 6)):06x}"
                if g not in used:
                    break
            used.add(g)
            gold[g] = {"src": s, "label": pool[s]}
            ids.append(g)
        n_items = (batch_size - ng)
        ids += items[k0:k0 + n_items]
        k0 += n_items
        ids = [ids[i] for i in rng.permutation(len(ids))]
        out.append({"batch": b + 1, "ids": ids})
    assert k0 >= len(items)
    return {"batches": out, "gold": gold, "version": PAGE_VERSION, "seed": seed}


def cmd_plan(a) -> None:
    from fusion.dev_split import refuse_final
    key = json.load(open(WORK / "key.json"))["items"]
    prim = sorted(i for i, b in key.items() if primary(b))
    refuse_final(sorted({key[i]["trace"] for i in prim}))
    plan = make_plan(prim, gold_pool(), SR["seed"], SR["batch_size"], SR["gold_first"], SR["gold_later"], set(key))
    plan["n_primary"] = len(prim)
    SEC.mkdir(parents=True, exist_ok=True)
    if (SEC / "plan.json").exists() and not a.force:
        sys.exit(f"{SEC / 'plan.json'} exists (pages may already be out): pass --force only if no page was shared")
    json.dump(plan, open(SEC / "plan.json", "w"), indent=0)
    print(len(prim), "primary items,", len(plan["batches"]), "batches:", [len(b["ids"]) for b in plan["batches"]], "gold", len(plan["gold"]))


def cmd_page(a) -> None:
    sys.path.insert(0, str(REPO))
    from detect.gt_review_page import build
    plan = json.load(open(SEC / "plan.json"))
    key = json.load(open(WORK / "key.json"))["items"]
    b = next(x for x in plan["batches"] if x["batch"] == a.batch)
    out = Path(a.out)
    (out / "data").mkdir(parents=True, exist_ok=True)
    items, shard, size, k = [], {}, 0, 0
    for i in b["ids"]:
        if i in plan["gold"]:
            src, note, d = plan["gold"][i]["src"], BOX_NOTE["openbox"], GOLD_SRC / "images"
        else:
            src, note, d = i, BOX_NOTE[key[i]["source"]], WORK / "images"
        imgs = {v: "data:image/jpeg;base64," + base64.b64encode((d / f"{src}_{v}.jpg").read_bytes()).decode() for v in ("close", "wide", "bev")}
        n = sum(len(x) for x in imgs.values())
        if shard and size + n > a.shard_mb * 2 ** 20:
            (out / "data" / f"shard_{k:02d}.json").write_text(json.dumps(shard))
            shard, size, k = {}, 0, k + 1
        shard[i], size = imgs, size + n
        items.append({"id": i, "shard": f"{k:02d}", "boxNote": note})
    if shard:
        (out / "data" / f"shard_{k:02d}.json").write_text(json.dumps(shard))
    cfg = {"title": f"Box Labels, Batch {a.batch}", "batch": a.batch, "version": plan["version"], "rater": SR["rater"], "shardPath": "data/shard_{k}.json",
           "sub": f"{len(items)} boxes from a fisheye camera and LiDAR. For each, say what the yellow box marks and how sure you are. "
                  "Your answers stay in this browser until you download them."}
    page = (REPO / "detect/gt_second_page.html").read_text()
    for t in ("/*__TITLE__*/", "/*__CONFIG__*/{}", "/*__DATA__*/[]"):
        assert page.count(t) == 1, t
    page = page.replace("/*__TITLE__*/", cfg["title"]).replace("/*__CONFIG__*/{}", json.dumps(cfg)).replace("/*__DATA__*/[]", json.dumps(items, separators=(",", ":")))
    (out / "index.html").write_text(page)
    print(out / "index.html", len(items), "items,", k + 1, "shards", f"{sum(p.stat().st_size for p in (out / 'data').glob('*.json')) / 2**20:.1f} MB")


def kappa(a: list, b: list) -> float | None:
    """Cohen's kappa of two label lists."""
    n = len(a)
    if not n:
        return None
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / n ** 2
    return (po - pe) / (1 - pe) if pe < 1 else None


def gate(plan: dict, answers: dict, waive_first: bool = SR.get("gold_first_waived", False)) -> dict:
    """Gold accuracy per batch and validity: batch 1 needs gold_first_min_correct of its gold items, else every batch is void;
    a later batch needs gold_later_min_acc, else it is void. answers: page id -> answer (all batches).
    Amendment 4 (`gold_first_waived`): batch 1's failed gate is recorded (`first_gate_passed`) but does not void the batches; the
    later batches still need their own gold accuracy."""
    out, ok1 = {}, None
    for b in plan["batches"]:
        g = [i for i in b["ids"] if i in plan["gold"]]
        right = sum(answers.get(i, {}).get("label") == plan["gold"][i]["label"] for i in g)
        missing = sum(i not in answers for i in g)
        if b["batch"] == 1:
            passed = right >= SR["gold_first_min_correct"]
            valid = passed or waive_first
            ok1 = valid
        else:
            valid = bool(g) and right / len(g) >= SR["gold_later_min_acc"]
        out[b["batch"]] = {"gold": len(g), "correct": right, "missing": missing, "answered": sum(i in answers for i in b["ids"]), "valid": valid}
        if b["batch"] == 1:
            out[1]["first_gate_passed"], out[1]["waived"] = passed, bool(waive_first and not passed)
    for v in out.values():
        if ok1 is False:
            v["valid"] = False
            v["void_reason"] = "batch 1 gold gate failed: second rater not used"
    return out


def route_item(second: str, claude: str | None) -> str:
    """Amendment 1: same label as Claude -> accepted; different, or either unclear -> queue."""
    if claude is None or second == "unclear" or claude == "unclear" or second != claude:
        return "queue"
    return "accepted"


def cmd_merge(a) -> None:
    plan = json.load(open(SEC / "plan.json"))
    key = json.load(open(WORK / "key.json"))["items"]
    claude = json.load(open(WORK / "claude/claude.json"))
    answers, files = {}, []
    for f in a.files:
        d = json.load(open(f))
        assert d.get("page_version") == plan["version"], f"{f}: page version {d.get('page_version')} != {plan['version']}"
        for it in d["items"]:
            answers[it["id"]] = {**it, "batch": d["batch"]}
        files.append({"file": str(f), "batch": d["batch"], "answered": len(d["items"]), "exported": d.get("exported")})
    if 1 not in {f["batch"] for f in files}:
        sys.exit("batch 1's file is required: its gold gate decides whether any of the second rater's labels are used")
    g = gate(plan, answers)
    batch_of = {i: b["batch"] for b in plan["batches"] for i in b["ids"]}
    routing, pairs = {}, defaultdict(list)
    for i, ans in answers.items():
        if i in plan["gold"] or i not in key:
            continue
        if not g[batch_of[i]]["valid"]:
            continue
        c = claude.get(i, {}).get("label")
        routing[i] = {"second": ans["label"], "second_confidence": ans.get("confidence"), "claude": c, "route": route_item(ans["label"], c), "batch": batch_of[i]}
        if c is not None:
            for grp in ("all", key[i]["source"], key[i]["trace"]):
                pairs[grp].append((ans["label"], c))
    stats = {k: {"n": len(v), "agree": sum(x == y for x, y in v) / len(v), "kappa": kappa([x for x, _ in v], [y for _, y in v])} for k, v in pairs.items()}
    SEC.mkdir(parents=True, exist_ok=True)
    json.dump(routing, open(SEC / "routing.json", "w"))
    rep = {"files": files, "gate": g, "agreement_vs_claude": stats, "routed": Counter(r["route"] for r in routing.values())}
    json.dump(rep, open(SEC / "merge_report.json", "w"), indent=1)
    print(json.dumps(rep, indent=1, default=str))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=["plan", "page", "merge"])
    ap.add_argument("files", nargs="*")
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--out", default=None)
    ap.add_argument("--shard-mb", type=float, default=12.0)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    {"plan": cmd_plan, "page": cmd_page, "merge": cmd_merge}[a.cmd](a)


if __name__ == "__main__":
    main()
