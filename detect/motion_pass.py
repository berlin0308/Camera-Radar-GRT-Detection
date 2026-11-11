"""Claude motion pass over the Amendment A "unknown" boxes (Protocol v5 motion labels; rubric docs/designs/motion-rubric/rubric.md). Main's brief 11/11.

Items: every counted box with motion "unknown" (detect/motion_labels.py output) within 10 m, VRU and vehicle, on the three development folds (fifth, central,
ptbreeze; final folds never). Rendered as the cards of detect/motion_rubric.py: camera crops at t-1 s / t / t+1 s and the ego-compensated BEV track. The automatic speed,
radar and Doppler are never an input. det-v1 label files are not touched; everything is under $IQ1M_DATA/labels/motion_v5/.

  items     ids (seeded, opaque) -> items.json (id, trace, row) and key.json (id -> record, for main; never shown to a labeller)
  render    images/<id>_cam.jpg, images/<id>_bev.png, render_missing.json
  submit    Message Batches (model claude-opus-5-5): rubric + ten worked examples as a cached prefix; --first N for the cost probe; refuses above --cap
  collect   poll, parse, write claude.json (id -> answer, displacement_m, reason), usage.jsonl
  cost      tokens and USD so far

  IQ1M_DATA=.../data_s4 IQ1M_STRIDE=4 envs/grt/bin/python detect/motion_pass.py items
"""
import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402

from iq1m_paths import DATA  # noqa: E402

OUTD = Path(DATA) / "labels/motion_v5"
IMG = OUTD / "images"
FOLDS = {"fifth": ["outdoor/fifth"], "central": ["outdoor/shadyside.central"], "ptbreeze": ["bike/ptbreeze.back", "bike/ptbreeze.out"]}
NEAR_M = 10.0
ID_SEED = 53


def cmd_items(a) -> None:
    """The counted unknown boxes within 10 m. Existing ids never change (items.json is written once)."""
    if (OUTD / "items.json").exists() and not a.force:
        raise SystemExit("items.json exists; pass --force to rebuild (ids would change)")
    from detect.motion_labels import strata_config
    strata_config()                                                     # refuses a config that is not the registered one
    cand = {}
    for fold, traces in FOLDS.items():
        for t in traces:
            for b in json.load(open(Path(DATA) / "labels/det_gt/work" / f"candidates__{t.replace('/', '_')}.json"))["boxes"]:
                cand[(t, b["row"], b["source"], b["src_idx"])] = b
    recs = []
    for fold in FOLDS:
        for r in json.load(open(Path(DATA) / f"results/v4_amend/motion_labels/{fold}.json"))["labels"]:
            if r["motion"] == "unknown" and r["counted"] and r["range"] < NEAR_M:
                recs.append({**r, "fold": fold, "box": cand[(r["trace"], r["row"], r["source"], r["src_idx"])]})
    rng = np.random.default_rng(ID_SEED)
    order = rng.permutation(len(recs))
    ids = [f"p{v:06x}" for v in rng.choice(16 ** 6, len(recs), replace=False)]
    key = {ids[j]: recs[i] for j, i in enumerate(order)}
    OUTD.mkdir(parents=True, exist_ok=True)
    json.dump([{"id": i, "trace": r["trace"], "row": r["row"]} for i, r in key.items()], open(OUTD / "items.json", "w"))
    json.dump({"seed": ID_SEED, "items": key}, open(OUTD / "key.json", "w"))
    from collections import Counter
    print(len(key), "items;", dict(Counter((r["fold"], r["group"], r["source"]) for r in key.values())))


def render_one_trace(args) -> list:
    import os
    trace, ids = args
    os.nice(5)
    import cv2
    cv2.setNumThreads(1)
    from detect import motion_rubric as MR
    from detect.motion_labels import strata_config
    cfg, _ = strata_config()
    key = json.load(open(OUTD / "key.json"))["items"]
    T = MR.load_trace(trace)
    todo = []
    for i in ids:
        if (IMG / f"{i}_bev.png").exists():
            continue
        r, b0 = key[i]["row"], key[i]["box"]
        if b0["source"] == "voxelnext":
            b0 = {**b0, "z": -T["lidar_h"] + b0["h"] / 2}               # a VoxelNeXt box stands on the ground (its z is unreliable under the domain shift), as in detect/gt_views.py
        smp = {r: b0}
        if key[i]["source"] == "openbox" and T["pose"].valid[r] and r in T["world"]:
            idx = next((k for k, o in enumerate(T["boxes"][r]) if o["src_idx"] == b0["src_idx"]), None)
            if idx is not None:
                tr = MR.track_of(r, idx, T["boxes"], T["world"], T["pose"].valid, cfg["motion"]["gate_m"][b0["group"]])
                smp = {rr: T["boxes"][rr][k] for rr, k, _ in tr}
        todo.append({"id": i, "trace": trace, "row": r, "samples": smp})
    done = []
    for k in range(0, len(todo), 200):                                     # chunks: the video is re-read per chunk, but no frame or crop outlives its chunk
        done += MR.render_trace(trace, todo[k:k + 200], IMG, T)
        print(trace, len(done), "/", len(todo), flush=True)
    return done


def cmd_render(a) -> None:
    from fusion.dev_split import refuse_final
    items = json.load(open(OUTD / "items.json"))
    by = {}
    for it in items:
        by.setdefault(it["trace"], []).append(it["id"])
    refuse_final(list(by))
    IMG.mkdir(parents=True, exist_ok=True)
    shards = [(t, ids[k:k + a.shard]) for t, ids in by.items() for k in range(0, len(ids), a.shard)]      # a trace is split over several workers; finished items are skipped
    with Pool(min(a.jobs, len(shards))) as p:
        p.map(render_one_trace, shards, chunksize=1)
    missing = [it["id"] for it in items if not (IMG / f"{it['id']}_bev.png").exists()]
    json.dump(missing, open(OUTD / "render_missing.json", "w"))
    print(len(missing), "items without views (the box does not project into the camera)")
    print("MOTION RENDER DONE")


# ---------------------------------------------------------------- Claude pass (Message Batches, two models)

# USD per M tokens from shared/models.md and shared/prompt-caching.md of the claude-api skill (11/11): Opus 5.5 $4 / $20, cache read $0.20; Fable 5.1 $10 / $50, cache read $0.25.
# The skill lists no Fable 5.2: claude-fable-5-1 is the newest Fable. Batches halve input and output; the cache terms are priced WITHOUT the discount (an over-estimate, on purpose).
MODELS = {"opus": {"id": "claude-opus-5-5", "in": 4.0, "out": 20.0, "read": 0.20}, "fable": {"id": "claude-fable-5-1", "in": 10.0, "out": 50.0, "read": 0.25}}
BATCH_DISCOUNT = 0.5
CACHE_WRITE_1H = 2.0                                          # x the input price (1-hour TTL, the one to use for Batches)
CAP_USD = 200.0
PRIOR_SPEND_USD = 1.36                                        # the 11/11 pilot (detect/motion_rubric.py pilot), already spent
MAX_TOKENS = 6000
MAX_BATCH_BYTES = 150 * 2 ** 20                               # under the 256 MB limit of one Message Batch
KEY_FILE = Path.home() / ".config/anthropic/api_key"
CL = OUTD / "claude"
CARDS = REPO / "docs/designs/motion-rubric/candidates"


def mdir(model: str) -> Path:
    return CL / model


def client():
    import anthropic
    key = KEY_FILE.read_text().strip()
    assert key, f"{KEY_FILE} is empty"
    return anthropic.Anthropic(api_key=key)


def b64_block(path: Path, media: str) -> dict:
    import base64
    return {"type": "image", "source": {"type": "base64", "media_type": media, "data": base64.b64encode(path.read_bytes()).decode()}}


def example_files(cl) -> dict:
    """The twenty example images, uploaded once through the Files API (a request would carry 2.7 MB of them otherwise): name -> file_id. Deleted by `cleanup`."""
    from detect.motion_rubric_v1 import EXAMPLES
    f = CL / "example_files.json"
    if f.exists():
        return json.load(open(f))
    CL.mkdir(parents=True, exist_ok=True)
    ids = {}
    for cid, _, _ in EXAMPLES:
        for v in ("cam.jpg", "bev.png"):
            ids[f"{cid}_{v}"] = cl.files.upload(file=CARDS / f"{cid}_{v}").id
    json.dump(ids, open(f, "w"))
    return ids


def prefix_blocks(files: dict, ttl: str | None = "1h") -> list:
    """The worked examples (images by file id), the last block marked as the end of the cached prefix (1-hour TTL: a batch can run for a long time)."""
    from detect.motion_rubric_v1 import EXAMPLE_D, EXAMPLES
    out = [{"type": "text", "text": "Ten worked examples follow, each with the two images and the correct reply."}]
    for k, (cid, ans, why) in enumerate(EXAMPLES, 1):
        out += [{"type": "text", "text": f"Example {k}. Camera crops (t-1 s, t, t+1 s):"}, {"type": "image", "source": {"type": "file", "file_id": files[f"{cid}_cam.jpg"]}},
                {"type": "text", "text": "Top-down map:"}, {"type": "image", "source": {"type": "file", "file_id": files[f"{cid}_bev.png"]}},
                {"type": "text", "text": "Reply: " + json.dumps({"answer": ans, "displacement_m": EXAMPLE_D[cid], "reason": why})}]
    cc = {"type": "ephemeral", **({"ttl": ttl} if ttl else {})}
    out[-1] = {**out[-1], "cache_control": cc}
    return out


def request(cid: str, files: dict, model: str) -> dict:
    """Identical for both models except the model id: rubric v1 as the system prompt, ten examples, then the item (camera crops and BEV track only)."""
    from detect.motion_rubric_v1 import system_prompt
    content = prefix_blocks(files) + [{"type": "text", "text": "Now the item to label. Camera crops (t-1 s, t, t+1 s):"}, b64_block(IMG / f"{cid}_cam.jpg", "image/jpeg"),
                                      {"type": "text", "text": "Top-down map:"}, b64_block(IMG / f"{cid}_bev.png", "image/png")]
    return {"custom_id": cid, "params": {"model": MODELS[model]["id"], "max_tokens": MAX_TOKENS, "system": system_prompt(), "output_config": {"effort": "medium"},
                                         "messages": [{"role": "user", "content": content}]}}


def usd(model: str, inp: int, out: int, cache_read: int = 0, cache_write: int = 0) -> float:
    m = MODELS[model]
    return (BATCH_DISCOUNT * (m["in"] * inp + m["out"] * out) + m["read"] * cache_read + m["in"] * CACHE_WRITE_1H * cache_write) / 1e6


def load_json(f: Path, default):
    return json.load(open(f)) if f.exists() else default


def spent(model: str | None = None) -> float:
    """USD from the stored token counts (recomputed, so a price fix applies to the past) of one model, or everything including the pilot."""
    tot = 0.0 if model else PRIOR_SPEND_USD
    for m in ([model] if model else MODELS):
        f = mdir(m) / "usage.jsonl"
        for ln in (f.read_text().splitlines() if f.exists() else []):
            d = json.loads(ln)
            tot += usd(m, d["in"], d["out"], d["cr"], d["cw"])
    return tot


def todo_ids(model: str, group: str, like: str | None, first: int) -> list:
    items = [it["id"] for it in json.load(open(OUTD / "items.json"))]
    key = json.load(open(OUTD / "key.json"))["items"]
    missing = set(load_json(OUTD / "render_missing.json", []))
    done = {i for b in load_json(mdir(model) / "submitted.json", []) for i in b["ids"]} | set(load_json(mdir(model) / "claude.json", {}))
    ok = [i for i in items if i not in done and i not in missing and (IMG / f"{i}_bev.png").exists() and (group == "all" or key[i]["group"] == group)]
    if like:                                                          # the same items as another model's probe
        want = {i for b in load_json(mdir(like) / "submitted.json", []) if b["probe"] for i in b["ids"]}
        return [i for i in ok if i in want]
    if first:
        rng = np.random.default_rng(ID_SEED + 1)
        return [ok[j] for j in rng.permutation(len(ok))[:first]]
    return ok


def projection(model: str, group: str, n: int) -> float | None:
    """USD for n more items of this class from the probe's per-item usage of this model (x 1.15 for the spread), or None without a probe."""
    probe = load_json(mdir(model) / "claude.json", {})
    key = json.load(open(OUTD / "key.json"))["items"]
    xs = [usd(model, v["usage"]["in"], v["usage"]["out"], v["usage"]["cr"], v["usage"]["cw"]) for i, v in probe.items() if "usage" in v and (group == "all" or key[i]["group"] == group)]
    return None if len(xs) < 5 else float(np.mean(xs)) * n * 1.15


def cmd_submit(a) -> None:
    model = a.model
    todo = todo_ids(model, a.group, a.like, a.first)
    if not todo:
        raise SystemExit("nothing to submit")
    if not a.first and not a.like:
        proj = projection(model, a.group, len(todo))
        if proj is None:
            raise SystemExit(f"no probe usage for {model}/{a.group}: run the probe first (submit --first N, collect)")
        if spent() + proj > a.cap and not a.force:
            raise SystemExit(f"spent {spent():.2f} + projected {proj:.2f} for {len(todo)} {a.group} items on {model} is above the cap {a.cap:.0f}; not submitting")
        print(f"projected {proj:.2f} USD for {len(todo)} {a.group} items on {model}; spent so far {spent():.2f}", flush=True)
    cl = client()
    files = example_files(cl)
    mdir(model).mkdir(parents=True, exist_ok=True)
    subs = load_json(mdir(model) / "submitted.json", [])
    group, size = [], 0

    def flush():
        nonlocal group, size
        if not group:
            return
        b = cl.messages.batches.create(requests=[request(i, files, model) for i in group])
        subs.append({"batch_id": b.id, "ids": list(group), "probe": bool(a.first or a.like), "collected": False, "group": a.group})
        json.dump(subs, open(mdir(model) / "submitted.json", "w"))
        print("batch", b.id, model, len(group), "requests", flush=True)
        group, size = [], 0
    for i in todo:
        sz = ((IMG / f"{i}_cam.jpg").stat().st_size + (IMG / f"{i}_bev.png").stat().st_size) * 4 // 3 + 6000
        if size + sz > MAX_BATCH_BYTES:
            flush()
        group.append(i)
        size += sz
    flush()
    print("SUBMITTED", model, len(todo))


def cmd_collect(a) -> None:
    import time
    from detect.motion_rubric import parse_answer
    cl = client()
    d = mdir(a.model)
    subs = load_json(d / "submitted.json", [])
    out = load_json(d / "claude.json", {})
    (d / "raw").mkdir(exist_ok=True)
    for s in subs:
        if s["collected"]:
            continue
        while True:
            b = cl.messages.batches.retrieve(s["batch_id"])
            if b.processing_status == "ended":
                break
            print(a.model, s["batch_id"], b.request_counts, flush=True)
            time.sleep(a.poll)
        tot = {"in": 0, "out": 0, "cr": 0, "cw": 0}
        errs = 0
        for r in cl.messages.batches.results(s["batch_id"]):
            if r.result.type != "succeeded":
                errs += 1
                out.pop(r.custom_id, None)
                continue
            m = r.result.message
            text = "\n".join(x.text for x in m.content if x.type == "text")
            (d / "raw" / f"{r.custom_id}.txt").write_text(text)
            u = m.usage
            use = {"in": u.input_tokens, "out": u.output_tokens, "cr": getattr(u, "cache_read_input_tokens", 0) or 0, "cw": getattr(u, "cache_creation_input_tokens", 0) or 0}
            out[r.custom_id] = {**parse_answer(text), "usage": use}
            for k in tot:
                tot[k] += use[k]
        c = usd(a.model, **{"inp": tot["in"], "out": tot["out"], "cache_read": tot["cr"], "cache_write": tot["cw"]})
        with open(d / "usage.jsonl", "a") as f:
            f.write(json.dumps({"batch": s["batch_id"], "requests": len(s["ids"]), "errors": errs, **tot, "usd": round(c, 4)}) + "\n")
        s["collected"] = True
        if s.get("canceled"):                                         # only what finished stays; the rest can be submitted again
            s["ids"] = [i for i in s["ids"] if i in out]
        json.dump(subs, open(d / "submitted.json", "w"))
        json.dump(out, open(d / "claude.json", "w"))
        hit = tot["cr"] / max(tot["cr"] + tot["cw"] + tot["in"], 1)
        print(f"{a.model} {s['batch_id']}: {len(s['ids'])} requests, {errs} errors, ${c:.2f}, cache-read share of input {hit:.2f}", flush=True)
    print("COLLECTED", a.model, len(out), "answers; spent on this model $%.2f, in total $%.2f" % (spent(a.model), spent()))


def cmd_plan(a) -> None:
    """Projection of the whole pass from the probes' per-item usage, per model and class; the plan that fits the cap (VRU with both models, then vehicles with both if it fits, else the cheaper model)."""
    key = json.load(open(OUTD / "key.json"))["items"]
    missing = set(load_json(OUTD / "render_missing.json", []))
    n = {g: sum(1 for i, k in key.items() if k["group"] == g and i not in missing) for g in ("vru", "vehicle")}
    cost = {}
    for m in MODELS:
        for g in n:
            cost[(m, g)] = projection(m, g, n[g])
    for (m, g), v in cost.items():
        print(f"{m:6s} {g:8s} {n[g]:5d} items  projected {('%.2f' % v) if v is not None else 'n/a':>8s} USD")
    if any(v is None for v in cost.values()):
        return
    left = a.cap - spent()
    both = sum(cost.values())
    cheaper = min(MODELS, key=lambda m: cost[(m, "vru")] + cost[(m, "vehicle")])
    print(f"both models on everything: {both:.2f} USD; budget left {left:.2f} (cap {a.cap:.0f} - spent {spent():.2f})")
    if both <= left:
        print("PLAN: both models on every item")
    else:
        print(f"PLAN: VRU with both models ({cost[('opus', 'vru')] + cost[('fable', 'vru')]:.2f}), vehicles with {cheaper} only ({cost[(cheaper, 'vehicle')]:.2f})")


def cmd_cancel(a) -> None:
    """Cancel this model's batches of one class that are still running (requests that already finished stay billed and are collected); the canceled ids are dropped from
    submitted.json by `collect`, so they can be submitted again."""
    cl = client()
    subs = load_json(mdir(a.model) / "submitted.json", [])
    for s in subs:
        if s["group"] == a.group and not s["collected"] and not s["probe"]:
            b = cl.messages.batches.cancel(s["batch_id"])
            s["canceled"] = True
            print("cancel", a.model, s["batch_id"], b.processing_status, flush=True)
    json.dump(subs, open(mdir(a.model) / "submitted.json", "w"))


def cmd_consensus(a) -> None:
    """Both models agree -> that label; they disagree (or one reply could not be parsed) -> unsure with a disagree flag; both answers and displacements are stored. A box one model has not labelled has no consensus."""
    ans = {m: load_json(mdir(m) / "claude.json", {}) for m in MODELS}
    key = json.load(open(OUTD / "key.json"))["items"]
    out = {}
    for i in key:
        have = {m: ans[m][i] for m in MODELS if i in ans[m]}
        if not have:
            continue
        rec = {"group": key[i]["group"], **{m: {"answer": v["answer"], "displacement_m": v.get("displacement_m")} for m, v in have.items()}}
        if len(have) == len(MODELS):
            same = len({v["answer"] for v in have.values()}) == 1 and all(v["answer"] in ("moving", "stopped", "unsure", "ignore") for v in have.values())
            rec["label"] = next(iter(have.values()))["answer"] if same else "unsure"
            rec["disagree"] = not same
        else:
            rec["label"], rec["disagree"] = None, None
            rec["only"] = next(iter(have))
        out[i] = rec
    (OUTD / "consensus.json").write_text(json.dumps(out))
    from collections import Counter
    both = [r for r in out.values() if r["label"] is not None]
    print(len(out), "items with an answer;", len(both), "with both models;", sum(r["disagree"] for r in both), "disagree")
    print(dict(Counter((r["group"], r["label"], r["disagree"]) for r in both)))


def cmd_disagree(a) -> None:
    """Where Opus and Fable differ, over the items both have labelled (optionally one class): answer pairs, unsure shares, range and source, displacement estimates."""
    from collections import Counter
    key = json.load(open(OUTD / "key.json"))["items"]
    A = {m: load_json(mdir(m) / "claude.json", {}) for m in MODELS}
    ids = [i for i in A["opus"] if i in A["fable"] and (a.group == "all" or key[i]["group"] == a.group)]
    dis = [i for i in ids if A["opus"][i]["answer"] != A["fable"][i]["answer"]]
    print(f"{len(ids)} items with both models ({a.group}); {len(dis)} disagree ({len(dis) / max(len(ids), 1):.1%})")
    print("answer pairs (opus -> fable) over all items:", dict(Counter((A["opus"][i]["answer"], A["fable"][i]["answer"]) for i in ids)))
    print("disagreeing pairs:", dict(Counter((A["opus"][i]["answer"], A["fable"][i]["answer"]) for i in dis)))
    for m in MODELS:
        print(f"{m}: " + ", ".join(f"{w} {sum(A[m][i]['answer'] == w for i in ids) / max(len(ids), 1):.2f}" for w in ("moving", "stopped", "unsure", "ignore", "?")))
    for g in ("vru", "vehicle"):
        gi = [i for i in ids if key[i]["group"] == g]
        if gi:
            print(f"{g}: {len(gi)} items, disagree {sum(i in set(dis) for i in gi) / len(gi):.1%}")
    for lo, hi in ((0, 3), (3, 6), (6, 10)):
        ri = [i for i in ids if lo <= key[i]["range"] < hi]
        if ri:
            print(f"range {lo}-{hi} m: {len(ri)} items, disagree {sum(i in set(dis) for i in ri) / len(ri):.1%}")
    for src in ("openbox", "voxelnext"):
        si = [i for i in ids if key[i]["source"] == src]
        if si:
            print(f"source {src}: {len(si)} items, disagree {sum(i in set(dis) for i in si) / len(si):.1%}")
    dd = [(A["opus"][i].get("displacement_m"), A["fable"][i].get("displacement_m"), A["opus"][i]["answer"], A["fable"][i]["answer"]) for i in dis]
    both = [(o, f) for o, f, _, _ in dd if isinstance(o, (int, float)) and isinstance(f, (int, float))]
    if both:
        o, f = np.array(both).T
        print(f"disagreements with both displacement estimates: {len(both)}; median opus {np.median(o):.2f} m, median fable {np.median(f):.2f} m, median |difference| {np.median(np.abs(o - f)):.2f} m")
    for pair in sorted({(x[2], x[3]) for x in dd}):
        sel = [(x[0], x[1]) for x in dd if (x[2], x[3]) == pair and isinstance(x[0], (int, float)) and isinstance(x[1], (int, float))]
        if sel:
            o, f = np.array(sel).T
            print(f"  {pair[0]} / {pair[1]}: n {len(sel)}, displacement opus {np.median(o):.2f} (range {o.min():.1f}-{o.max():.1f}), fable {np.median(f):.2f} ({f.min():.1f}-{f.max():.1f})")
    # the same two answers when one of them is unsure: is it a one-sided calibration gap?
    one = sum((A["opus"][i]["answer"] == "unsure") != (A["fable"][i]["answer"] == "unsure") for i in dis)
    print(f"{one} of {len(dis)} disagreements are 'unsure' against a definite answer; "
          f"opus unsure / fable definite {sum(A['opus'][i]['answer'] == 'unsure' and A['fable'][i]['answer'] != 'unsure' for i in dis)}, "
          f"fable unsure / opus definite {sum(A['fable'][i]['answer'] == 'unsure' and A['opus'][i]['answer'] != 'unsure' for i in dis)}, "
          f"opposite definite answers {sum(A['opus'][i]['answer'] != 'unsure' and A['fable'][i]['answer'] != 'unsure' for i in dis)}")


def cmd_cost(a) -> None:
    for m in MODELS:
        f = mdir(m) / "usage.jsonl"
        for ln in (f.read_text().splitlines() if f.exists() else []):
            d = json.loads(ln)
            print(m, d["batch"], d["requests"], "req", d["errors"], "err", f"in {d['in']} cache_read {d['cr']} cache_write {d['cw']} out {d['out']}", f"${usd(m, d['in'], d['out'], d['cr'], d['cw']):.2f}")
        print(f"  {m}: ${spent(m):.2f}")
    print(f"pilot ${PRIOR_SPEND_USD:.2f}; total spent ${spent():.2f} of ${a.cap:.0f}")


def cmd_cleanup(a) -> None:
    cl = client()
    f = CL / "example_files.json"
    for fid in load_json(f, {}).values():
        cl.files.delete(fid)
    f.unlink(missing_ok=True)
    print("example files deleted")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=["items", "render", "submit", "collect", "cost", "cleanup", "plan", "consensus", "cancel", "disagree"])
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--shard", type=int, default=120, help="render: items per worker task")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--model", choices=list(MODELS), default="opus")
    ap.add_argument("--group", choices=["vru", "vehicle", "all"], default="all", help="submit: which class")
    ap.add_argument("--like", default=None, help="submit: the probe items of this other model (same items, other model)")
    ap.add_argument("--first", type=int, default=0, help="submit: a probe batch of N random items (cost check)")
    ap.add_argument("--cap", type=float, default=CAP_USD, help="submit / plan: total budget in USD, the pilot included")
    ap.add_argument("--poll", type=int, default=60)
    a = ap.parse_args()
    {"items": cmd_items, "render": cmd_render, "submit": cmd_submit, "collect": cmd_collect, "cost": cmd_cost, "cleanup": cmd_cleanup, "plan": cmd_plan, "consensus": cmd_consensus, "cancel": cmd_cancel, "disagree": cmd_disagree}[a.cmd](a)


if __name__ == "__main__":
    main()
