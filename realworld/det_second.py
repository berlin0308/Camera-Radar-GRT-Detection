"""Real capture batch A: Yihao's pages (second rater on every item, D1) and Po-Lin's 40-item pilot page (docs/designs/realworld-det-labels.md
§4.5, §6). Constants: configs/det_protocol_rw.yaml `second_rater`, `pilot`. CPU only.

  plan    every item with views -> seeded pages of `batch_size`, each with `gold_per_page` slots -> work/second/plan.json.
          Page 1's gold is drawn now from det-v1's gold pool (Po-Lin's claude-label-check labels, clear ones only) minus the 35 items
          det-v1's pages already used; later pages get their gold from `gold` once Po-Lin's pilot is labelled. Gold ids are fresh
          6-hex ids that collide with no item; the gold key stays in plan.json, never in a page.
  gold    pages without gold <- the pilot items Po-Lin labelled with a clear label (real-world gold), then the rest of the det-v1 pool
  page    one page -> a directory: index.html (realworld/det_second_page.html) + data/shard_NNN.json (the item images, base64, byte for
          byte what Claude saw; 4 items per shard). Blind: no Claude answer, source or bucket. Rows: collection `collection`,
          one doc per rater x page id (`<rater>__<id>`); download / copy of the JSON as the fallback.
          Publish with capabilities {"db": {}, "user": {}, "downloads": true}.
  pilot   Po-Lin's pilot: 20 day / dusk and 20 night items, stratified by source x range band, seeded -> work/second/pilot.json and a
          page directory (detect/gt_review_page.py shard_page: blind, Claude's answer shown after he saves; collection `labels`)

  IQ1M_DATA=$CAPSTONE_ROOT/data_s4/realworld_v4 envs/grt/bin/python realworld/det_second.py plan
  ... realworld/det_second.py page --batch 1 --out <dir>
  ... realworld/det_second.py pilot --out <dir>          (after the Claude pass: the page reveals Claude's answer)
"""
import argparse
import base64
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import yaml  # noqa: E402

from iq1m_paths import DATA, SWEEP_DATA  # noqa: E402

from realworld.rw_protocol import load as load_protocol  # noqa: E402
RW = load_protocol()                                     # configs/det_protocol_rw.yaml (batch A) unless RW_PROTOCOL names another batch
SR = RW.get("second_rater") or {}                      # batch B has no second rater (owner review only)
WORK = DATA / "labels/det_gt/work"
SEC = WORK / "second"
GOLD_SRC = SWEEP_DATA / "explore/claude-label-check"                         # det-v1's gold pool (development folds, Po-Lin's labels)
GOLD_LABELS = GOLD_SRC / "po_lin_labels_snapshot_2026-11-06.json"          # = detect/gt_second.py GOLD_LABELS under data_s4
DETV1_PLAN = SWEEP_DATA / "labels/det_gt/work/second/plan.json"             # gold items det-v1's pages already showed Yihao
PAGE_VERSION = "rw-second-v1"
BOX_NOTE = {"openbox": "Box height is the visible LiDAR extent, so it can be much shorter than the object.",
            "voxelnext": "The box is a full-size detector box placed on the ground."}
PER_SHARD = 4


def detv1_pool() -> dict:
    """det-v1 gold pool: claude-label-check id -> Po-Lin's label, clear labels only (as detect/gt_second.gold_pool)."""
    po = json.load(open(GOLD_LABELS))
    return {i: v["label"] for i, v in po.items() if v.get("label") and v["label"] != "unclear"}


def detv1_pool_unused() -> dict:
    """det-v1's gold pool minus the items det-v1's second-rater pages already showed Yihao."""
    pool = detv1_pool()
    used = {g["src"] for g in json.load(open(DETV1_PLAN))["gold"].values()}
    return {i: v for i, v in pool.items() if i not in used}


def fresh_ids(rng, n: int, taken: set) -> list:
    out = []
    while len(out) < n:
        g = f"{int(rng.integers(16 ** 6)):06x}"
        if g not in taken:
            taken.add(g)
            out.append(g)
    return out


def draw_gold(pool: dict, n: int, rng) -> list:
    """n pool ids, about 60 % pedestrians where the pool allows, without replacement (det-v1's mix)."""
    ped = sorted(i for i, v in pool.items() if v == "pedestrian")
    non = sorted(i for i, v in pool.items() if v != "pedestrian")
    ped, non = [ped[i] for i in rng.permutation(len(ped))], [non[i] for i in rng.permutation(len(non))]
    k = min(round(0.6 * n), len(ped))
    out = ped[:k] + non[:n - k]
    out += ped[k:k + n - len(out)]
    assert len(out) == n, f"gold pool too small: {len(out)} of {n}"
    return out


def make_pages(items: list, batch_size: int, gold_per_page: int, seed: int) -> list:
    """Pure: item ids -> pages [{"batch", "ids"}] of batch_size - gold_per_page items each (last page shorter), seeded shuffle."""
    rng = np.random.default_rng(seed)
    items = [items[i] for i in rng.permutation(len(items))]
    per = batch_size - gold_per_page
    return [{"batch": k + 1, "ids": items[s:s + per]} for k, s in enumerate(range(0, len(items), per))]


def gate(answers: dict, gold: dict, n_min: int) -> dict:
    """Pure: one page's answers {page id: label} and its gold {page id: label} -> correct count and pass (>= n_min of the page's gold)."""
    ok = sum(answers.get(g) == lab for g, lab in gold.items())
    return {"gold": len(gold), "correct": ok, "pass": len(gold) > 0 and ok >= n_min}


def cmd_plan(a) -> None:
    if (SEC / "plan.json").exists() and not a.force:
        sys.exit(f"{SEC / 'plan.json'} exists (a page may be out): pass --force only if no page was shared")
    key = json.load(open(WORK / "key.json"))["items"]
    missing = set(json.load(open(WORK / "render_missing.json")))
    items = sorted(i for i in key if i not in missing)
    pages = make_pages(items, SR["batch_size"], SR["gold_per_page"], SR["seed"])
    rng = np.random.default_rng(SR["seed"] + 1)
    pool = detv1_pool_unused()
    taken = set(key)
    gold = {}
    srcs = draw_gold(pool, SR["gold_per_page"], rng)
    for g, s in zip(fresh_ids(rng, len(srcs), taken), srcs):
        gold[g] = {"src": s, "label": pool[s], "from": "detv1_pool", "batch": 1}
    plan = {"version": PAGE_VERSION, "label_set": RW["version"], "seed": SR["seed"], "n_items": len(items), "pages": pages, "gold": gold}
    SEC.mkdir(parents=True, exist_ok=True)
    json.dump(plan, open(SEC / "plan.json", "w"), indent=0)
    print(len(items), "items,", len(pages), "pages:", [len(p["ids"]) for p in pages], "| page 1 gold", len(gold), "| det-v1 pool left", len(pool) - len(gold))


def page_items(plan: dict, batch: int, seed: int) -> list:
    """The page's ids in display order: its items and its gold, shuffled with a seed per page (stable across rebuilds)."""
    p = next(x for x in plan["pages"] if x["batch"] == batch)
    gold = [g for g, v in plan["gold"].items() if v["batch"] == batch]
    ids = p["ids"] + gold
    rng = np.random.default_rng(seed * 1000 + batch)
    return [ids[i] for i in rng.permutation(len(ids))]


def image_dir_of(plan: dict, i: str) -> tuple:
    """(folder, file stem, box note) of a page id: an item, a det-v1 gold item or a real-world gold item."""
    g = plan["gold"].get(i)
    if g is None:
        return WORK / "images", i, None
    if g["from"] == "detv1_pool":
        return GOLD_SRC / "images", g["src"], BOX_NOTE["openbox"]
    return WORK / "images", g["src"], None


def cmd_page(a) -> None:
    plan = json.load(open(SEC / "plan.json"))
    key = json.load(open(WORK / "key.json"))["items"]
    want = sum(v["batch"] == a.batch for v in plan["gold"].values())
    if want < SR["gold_per_page"]:
        sys.exit(f"page {a.batch} has {want} gold items of {SR['gold_per_page']}: run `gold` first")
    out = Path(a.out)
    (out / "data").mkdir(parents=True, exist_ok=True)
    items, shard, k = [], {}, 0
    for i in page_items(plan, a.batch, SR["seed"]):
        d, stem, note = image_dir_of(plan, i)
        src_key = key.get(stem) if note is None else None
        imgs = {v: "data:image/jpeg;base64," + base64.b64encode((d / f"{stem}_{v}.jpg").read_bytes()).decode() for v in ("close", "wide", "bev")}
        if len(shard) == PER_SHARD:
            (out / "data" / f"shard_{k:03d}.json").write_text(json.dumps(shard))
            shard, k = {}, k + 1
        shard[i] = imgs
        items.append({"id": i, "shard": f"{k:03d}", "boxNote": note or BOX_NOTE[src_key["source"]]})
    if shard:
        (out / "data" / f"shard_{k:03d}.json").write_text(json.dumps(shard))
    cfg = {"title": f"Real-world Box Labels, Page {a.batch}", "batch": a.batch, "label_set_batch": RW["batch"], "version": plan["version"],
           "rater": SR["rater"], "collection": SR["collection"], "shardPath": "data/shard_{k}.json",
           "sub": f"{len(items)} boxes from a fisheye camera and LiDAR on the CMU campus, day and night (night images are brightened). "
                  "For each, say what the yellow box marks and how sure you are."}
    page = (REPO / "realworld/det_second_page.html").read_text()
    for t in ("/*__TITLE__*/", "/*__CONFIG__*/{}", "/*__DATA__*/[]"):
        assert page.count(t) == 1, t
    page = page.replace("/*__TITLE__*/", cfg["title"]).replace("/*__CONFIG__*/{}", json.dumps(cfg)).replace("/*__DATA__*/[]", json.dumps(items, separators=(",", ":")))
    (out / "index.html").write_text(page)
    p = next(x for x in plan["pages"] if x["batch"] == a.batch)
    p["order"] = [it["id"] for it in items]
    json.dump(plan, open(SEC / "plan.json", "w"), indent=0)
    mb = sum(f.stat().st_size for f in (out / "data").glob("*.json")) / 2 ** 20
    print(out / "index.html", len(items), "items,", k + 1, "shards,", f"{mb:.1f} MB")


def condition_of_trace() -> dict:
    from realworld.curate import load
    rj = json.load(open(WORK / "rows.json"))
    out = {}
    for t in rj["traces"]:
        conds = {w["condition"] for w in load(t.split("/")[1])["windows"] if w["keep"]}
        out[t] = "night" if conds == {"night"} else "day_dusk"
    return out


def draw_pilot(key: dict, cond: dict, missing: set, per: dict, seed: int) -> list:
    """Pure: per condition, items stratified by source x range band (near < 10 m), equal shares where the strata allow, seeded."""
    rng = np.random.default_rng(seed)
    out = []
    for c, n in per.items():
        strata = defaultdict(list)
        for i in sorted(key):
            b = key[i]
            if i in missing or cond[b["trace"]] != c:
                continue
            strata[(b["source"], "near" if b["range"] < 10 else "far")].append(i)
        names = sorted(strata)
        for s in names:
            strata[s] = [strata[s][j] for j in rng.permutation(len(strata[s]))]
        take = {s: 0 for s in names}
        while sum(take.values()) < n and any(take[s] < len(strata[s]) for s in names):
            for s in names:
                if sum(take.values()) < n and take[s] < len(strata[s]):
                    take[s] += 1
        for s in names:
            out += strata[s][:take[s]]
    return [out[j] for j in rng.permutation(len(out))]


def cmd_pilot(a) -> None:
    from detect.gt_review_page import shard_page
    key = json.load(open(WORK / "key.json"))["items"]
    missing = set(json.load(open(WORK / "render_missing.json")))
    f = SEC / "pilot.json"
    if f.exists():
        ids = json.load(open(f))["ids"]
    else:
        ids = draw_pilot(key, condition_of_trace(), missing, RW["pilot"]["per_condition"], RW["pilot"]["seed"])
        SEC.mkdir(parents=True, exist_ok=True)
        json.dump({"ids": ids, "seed": RW["pilot"]["seed"], "per_condition": RW["pilot"]["per_condition"]}, open(f, "w"), indent=0)
    page, n = shard_page(ids, Path(a.out), "Real-World Pilot Check",
                         f"{len(ids)} boxes from your batch A captures: 20 day or dusk, 20 night (night images brightened). "
                         "Label first; Claude's answer and the source appear after you save.")
    print(page, len(ids), "items,", n, "shards")


def cmd_gold(a) -> None:
    """Fill the pages that have no gold: real-world gold from Po-Lin's clear pilot labels first, then the rest of the det-v1 pool."""
    plan = json.load(open(SEC / "plan.json"))
    labels = json.load(open(a.pilot_labels))                   # {item id: {"label": ...}} as read back from the pilot page's `labels`
    used = {v["src"] for v in plan["gold"].values()}
    rw = sorted(i for i, v in labels.items() if v.get("label") and v["label"] != "unclear" and i not in used)
    pool = {i: v for i, v in detv1_pool_unused().items() if i not in used}
    lab_of = dict(pool)
    rng = np.random.default_rng(SR["seed"] + 2)
    rw = [rw[j] for j in rng.permutation(len(rw))]
    taken = set(json.load(open(WORK / "key.json"))["items"]) | set(plan["gold"])
    for p in plan["pages"]:
        have = sum(v["batch"] == p["batch"] for v in plan["gold"].values())
        need = SR["gold_per_page"] - have
        if need <= 0:
            continue
        take_rw = min(len(rw), math.ceil(need / 2))
        srcs = [(s, labels[s]["label"], "realworld_pilot") for s in rw[:take_rw]]
        rw = rw[take_rw:]
        dv = draw_gold(pool, need - len(srcs), rng)
        for s in dv:
            pool.pop(s)
        srcs += [(s, lab_of[s], "detv1_pool") for s in dv]
        for g, (s, lab, frm) in zip(fresh_ids(rng, len(srcs), taken), srcs):
            plan["gold"][g] = {"src": s, "label": lab, "from": frm, "batch": p["batch"]}
    json.dump(plan, open(SEC / "plan.json", "w"), indent=0)
    print("gold per page:", {p["batch"]: sum(v["batch"] == p["batch"] for v in plan["gold"].values()) for p in plan["pages"]})


def main() -> None:
    from iq1m_paths import DATA as _DATA
    from realworld.rw_protocol import check_root, load as _load
    check_root(_load(), _DATA)
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("cmd", choices=["plan", "gold", "page", "pilot"])
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--out")
    p.add_argument("--pilot-labels", help="gold: Po-Lin's pilot labels as JSON {id: {label}}")
    p.add_argument("--force", action="store_true")
    a = p.parse_args()
    {"plan": cmd_plan, "gold": cmd_gold, "page": cmd_page, "pilot": cmd_pilot}[a.cmd](a)


if __name__ == "__main__":
    main()
