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


# ---------------------------------------------------------------- Claude pass (Message Batches)

MODEL = "claude-opus-5-5"
PRICE_IN, PRICE_OUT, BATCH_DISCOUNT = 4.0, 20.0, 0.5          # USD per M tokens, Claude Opus 5.5 (shared/models.md of the claude-api skill, 11/11); Batches halve them
CAP_USD = 100.0
MAX_TOKENS = 6000
MAX_BATCH_BYTES = 150 * 2 ** 20                               # under the 256 MB limit of one Message Batch
KEY_FILE = Path.home() / ".config/anthropic/api_key"
CL = OUTD / "claude"
CARDS = REPO / "docs/designs/motion-rubric/candidates"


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


def prefix_blocks(files: dict) -> list:
    """The worked examples (images by file id), the last block marked as the end of the cached prefix."""
    from detect.motion_rubric_v1 import EXAMPLE_D, EXAMPLES
    out = [{"type": "text", "text": f"Ten worked examples follow, each with the two images and the correct reply."}]
    for k, (cid, ans, why) in enumerate(EXAMPLES, 1):
        out += [{"type": "text", "text": f"Example {k}. Camera crops (t-1 s, t, t+1 s):"}, {"type": "image", "source": {"type": "file", "file_id": files[f"{cid}_cam.jpg"]}},
                {"type": "text", "text": "Top-down map:"}, {"type": "image", "source": {"type": "file", "file_id": files[f"{cid}_bev.png"]}},
                {"type": "text", "text": "Reply: " + json.dumps({"answer": ans, "displacement_m": EXAMPLE_D[cid], "reason": why})}]
    out[-1] = {**out[-1], "cache_control": {"type": "ephemeral"}}
    return out


def request(cid: str, files: dict) -> dict:
    from detect.motion_rubric_v1 import system_prompt
    content = prefix_blocks(files) + [{"type": "text", "text": "Now the item to label. Camera crops (t-1 s, t, t+1 s):"}, b64_block(IMG / f"{cid}_cam.jpg", "image/jpeg"),
                                      {"type": "text", "text": "Top-down map:"}, b64_block(IMG / f"{cid}_bev.png", "image/png")]
    return {"custom_id": cid, "params": {"model": MODEL, "max_tokens": MAX_TOKENS, "system": system_prompt(), "output_config": {"effort": "medium"},
                                         "messages": [{"role": "user", "content": content}]}}


def usd(inp: int, out: int, cache_read: int = 0, cache_write: int = 0) -> float:
    return BATCH_DISCOUNT * (PRICE_IN * (inp + cache_write * 1.25 + cache_read * 0.1) + PRICE_OUT * out) / 1e6


def spent() -> float:
    f = CL / "usage.jsonl"
    return sum(json.loads(ln)["usd"] for ln in f.read_text().splitlines()) if f.exists() else 0.0


def load_json(f: Path, default):
    return json.load(open(f)) if f.exists() else default


def cmd_submit(a) -> None:
    items = [it["id"] for it in json.load(open(OUTD / "items.json"))]
    missing = set(load_json(OUTD / "render_missing.json", []))
    done = {i for b in load_json(CL / "submitted.json", []) for i in b["ids"]}
    todo = [i for i in items if i not in done and i not in missing and (IMG / f"{i}_bev.png").exists()]
    if a.first:
        rng = np.random.default_rng(ID_SEED + 1)
        todo = [todo[j] for j in rng.permutation(len(todo))[:a.first]]
    probe = load_json(CL / "probe.json", None)
    if not a.first:
        if probe is None:
            raise SystemExit("run the cost probe first: submit --first N, collect, then submit")
        if probe["projected_usd"] > a.cap and not a.force:
            raise SystemExit(f"projected {probe['projected_usd']:.0f} USD from the probe is above the cap {a.cap:.0f}; not submitting")
    cl = client()
    files = example_files(cl)
    subs = load_json(CL / "submitted.json", [])
    group, size = [], 0
    def flush():
        nonlocal group, size
        if not group:
            return
        b = cl.messages.batches.create(requests=[request(i, files) for i in group])
        subs.append({"batch_id": b.id, "ids": list(group), "probe": bool(a.first), "collected": False})
        json.dump(subs, open(CL / "submitted.json", "w"))
        print("batch", b.id, len(group), "requests", flush=True)
        group, size = [], 0
    for i in todo:
        sz = ((IMG / f"{i}_cam.jpg").stat().st_size + (IMG / f"{i}_bev.png").stat().st_size) * 4 // 3 + 6000
        if size + sz > MAX_BATCH_BYTES:
            flush()
        group.append(i)
        size += sz
    flush()
    print("SUBMITTED", len(todo))


def cmd_collect(a) -> None:
    import time
    from detect.motion_rubric import parse_answer
    cl = client()
    subs = load_json(CL / "submitted.json", [])
    out = load_json(CL / "claude.json", {})
    (CL / "raw").mkdir(exist_ok=True)
    for s in subs:
        if s["collected"]:
            continue
        while True:
            b = cl.messages.batches.retrieve(s["batch_id"])
            if b.processing_status == "ended":
                break
            print(s["batch_id"], b.request_counts, flush=True)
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
            (CL / "raw" / f"{r.custom_id}.txt").write_text(text)
            out[r.custom_id] = parse_answer(text)
            u = m.usage
            tot["in"] += u.input_tokens
            tot["out"] += u.output_tokens
            tot["cr"] += getattr(u, "cache_read_input_tokens", 0) or 0
            tot["cw"] += getattr(u, "cache_creation_input_tokens", 0) or 0
        c = usd(tot["in"], tot["out"], tot["cr"], tot["cw"])
        with open(CL / "usage.jsonl", "a") as f:
            f.write(json.dumps({"batch": s["batch_id"], "requests": len(s["ids"]), "errors": errs, **tot, "usd": round(c, 4)}) + "\n")
        s["collected"] = True
        json.dump(subs, open(CL / "submitted.json", "w"))
        json.dump(out, open(CL / "claude.json", "w"))
        print(f"{s['batch_id']}: {len(s['ids'])} requests, {errs} errors, ${c:.2f}", flush=True)
        if s["probe"]:
            n = len(s["ids"])
            total_items = len(json.load(open(OUTD / "items.json"))) - len(load_json(OUTD / "render_missing.json", []))
            proj = c / n * total_items
            json.dump({"probe_items": n, "probe_usd": round(c, 4), "projected_usd": round(proj, 2), "tokens": tot}, open(CL / "probe.json", "w"))
            print(f"probe: ${c:.3f} for {n} items, projected ${proj:.0f} for {total_items} (cap ${a.cap:.0f})", flush=True)
    print("COLLECTED", len(out), "answers, spent $%.2f" % spent())


def cmd_cost(a) -> None:
    f = CL / "usage.jsonl"
    for ln in (f.read_text().splitlines() if f.exists() else []):
        d = json.loads(ln)
        print(d["batch"], d["requests"], "req", d["errors"], "err", f"in {d['in']} cache_read {d['cr']} cache_write {d['cw']} out {d['out']}", f"${d['usd']:.2f}")
    print("spent $%.2f" % spent(), "| probe:", load_json(CL / "probe.json", None))


def cmd_cleanup(a) -> None:
    cl = client()
    f = CL / "example_files.json"
    for fid in load_json(f, {}).values():
        cl.files.delete(fid)
    f.unlink(missing_ok=True)
    print("example files deleted")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=["items", "render", "submit", "collect", "cost", "cleanup"])
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--shard", type=int, default=120, help="render: items per worker task")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--first", type=int, default=0, help="submit: a probe batch of N random items (cost check)")
    ap.add_argument("--cap", type=float, default=CAP_USD, help="submit: refuse when the probe projects above this many USD")
    ap.add_argument("--poll", type=int, default=60)
    a = ap.parse_args()
    {"items": cmd_items, "render": cmd_render, "submit": cmd_submit, "collect": cmd_collect, "cost": cmd_cost, "cleanup": cmd_cleanup}[a.cmd](a)


if __name__ == "__main__":
    main()
