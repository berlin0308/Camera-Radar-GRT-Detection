"""det-v1 Amendment 2: Claude labels through the Message Batches API (docs/designs/detection-protocol.md §8). Env: envs/claudeapi.

Same model, items per request, images and parser as the agent path (detect/gt_claude.py). The prompt text is the agent prompt
with one sentence changed: instead of reading the files with the Read tool, the images follow inline, each after its file name.
The API key is read from ~/.config/anthropic/api_key and never printed or written anywhere.

  check     re-label 50 agent-labelled items (5 requests, stratified by source and bucket) -> work/claude/api/check.json
  submit    every batch without a raw reply -> Message Batches of <= MAX_BATCH_BYTES each -> work/claude/api/submitted.json
  collect   poll the submitted batches; each succeeded request -> raw/batch_KKKK.txt (verbatim) and api/via.json; usage -> api/usage.jsonl
  reask     items still without a usable answer -> asked once more (one request per source) -> raw/batch_KKKK_reask.txt
  cost      tokens and USD so far (Batches price: half of $4 / $20 per M)

  IQ1M_DATA=.../data_s4 envs/claudeapi/bin/python detect/gt_claude_api.py check
"""
import argparse
import base64
import json
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402

from detect.gt_claude import BOX_SENTENCE, PROMPT, parse_text  # noqa: E402
from iq1m_paths import DATA  # noqa: E402

MODEL = "claude-opus-5-5"
MAX_TOKENS = 16000
PRICE_IN, PRICE_OUT, BATCH_DISCOUNT = 4.0, 20.0, 0.5          # USD per M tokens, Claude Opus 5.5; the Batches API halves them
MAX_BATCH_BYTES = 200 * 2 ** 20                               # under the 256 MB request-body limit of one Message Batch
CAP_USD = 200.0
WORK = DATA / "labels/det_gt/work"
CL = WORK / "claude"
API = CL / "api"
KEY_FILE = Path.home() / ".config/anthropic/api_key"
READ_SENTENCE = ("Look at all three images of every item with the Read tool. Read only the image files listed here; do not open any other file, "
                 "list directories or run commands. Judge each item on its own images.")
INLINE_SENTENCE = "The three images of every item follow below, each after its file name. Judge each item on its own images."
FOLDER_LINE_START = "Items (folder "


def client():
    import anthropic
    key = KEY_FILE.read_text().strip()
    assert key, f"{KEY_FILE} is empty"
    return anthropic.Anthropic(api_key=key)


def api_text(batch: dict) -> str:
    """The agent prompt for this batch with the Read-tool sentence replaced; asserts the agent text is otherwise unchanged."""
    t = PROMPT.format(box=BOX_SENTENCE[batch["source"]], folder="<inline>", ids=", ".join(batch["ids"]))
    assert t.count(READ_SENTENCE) == 1, "agent prompt changed: the Read-tool sentence is not where it was"
    t = t.replace(READ_SENTENCE, INLINE_SENTENCE)
    t = t.replace("Items (folder <inline>/; each id has <id>_close.jpg, <id>_wide.jpg, <id>_bev.jpg):", "Items (each id has <id>_close.jpg, <id>_wide.jpg, <id>_bev.jpg):")
    return t


def content(batch: dict, img_dir: Path = WORK / "images") -> list:
    blocks = [{"type": "text", "text": api_text(batch)}]
    for i in batch["ids"]:
        for v in ("close", "wide", "bev"):
            blocks.append({"type": "text", "text": f"{i}_{v}.jpg"})
            blocks.append({"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                                      "data": base64.b64encode((img_dir / f"{i}_{v}.jpg").read_bytes()).decode()}})
    return blocks


def request(custom_id: str, batch: dict) -> dict:
    return {"custom_id": custom_id, "params": {"model": MODEL, "max_tokens": MAX_TOKENS, "messages": [{"role": "user", "content": content(batch)}]}}


def text_of(msg) -> str:
    return "\n".join(b.text for b in msg.content if b.type == "text")


def usd(inp: int, out: int, cache_read: int = 0, cache_write: int = 0) -> float:
    return BATCH_DISCOUNT * (PRICE_IN * (inp + cache_write * 1.25 + cache_read * 0.1) + PRICE_OUT * out) / 1e6


def spent() -> float:
    f = API / "usage.jsonl"
    return sum(json.loads(ln)["usd"] for ln in f.read_text().splitlines()) if f.exists() else 0.0


def log_usage(kind: str, custom_id: str, u) -> float:
    API.mkdir(parents=True, exist_ok=True)
    c = usd(u.input_tokens, u.output_tokens, getattr(u, "cache_read_input_tokens", 0) or 0, getattr(u, "cache_creation_input_tokens", 0) or 0)
    with open(API / "usage.jsonl", "a") as f:
        f.write(json.dumps({"kind": kind, "id": custom_id, "in": u.input_tokens, "out": u.output_tokens, "usd": c}) + "\n")
    return c


def wait(cl, bid: str, poll_s: int = 30):
    while True:
        b = cl.messages.batches.retrieve(bid)
        if b.processing_status == "ended":
            return b
        time.sleep(poll_s)


def cmd_check(a) -> None:
    """50 agent-labelled items in 5 requests: 2 of OpenBox near VRU, 1 of OpenBox vehicles, 1 of OpenBox far VRU, 1 of VoxelNeXt."""
    sys.path.insert(0, str(REPO))
    from detect.gt_build import primary
    key = json.load(open(WORK / "key.json"))["items"]
    claude = json.load(open(CL / "claude.json"))
    rng = np.random.default_rng(61)
    strata = {"ob_vru_near": lambda b: b["source"] == "openbox" and primary(b),
              "ob_vehicle": lambda b: b["source"] == "openbox" and b["group"] == "vehicle",
              "ob_vru_far": lambda b: b["source"] == "openbox" and b["group"] == "vru" and b["range"] >= 10,
              "vxn": lambda b: b["source"] == "voxelnext"}
    want = {"ob_vru_near": 20, "ob_vehicle": 10, "ob_vru_far": 10, "vxn": 10}
    reqs, meta = [], {}
    for s, f in strata.items():
        pool = sorted(i for i in claude if f(key[i]))
        pick = [pool[j] for j in rng.choice(len(pool), want[s], replace=False)]
        for c0 in range(0, len(pick), 10):
            ids = pick[c0:c0 + 10]
            src = key[ids[0]]["source"]
            cid = f"check_{s}_{c0 // 10}"
            reqs.append(request(cid, {"source": src, "ids": ids}))
            meta[cid] = {"stratum": s, "ids": ids}
    cl = client()
    b = cl.messages.batches.create(requests=reqs)
    API.mkdir(parents=True, exist_ok=True)
    json.dump({"batch_id": b.id, "meta": meta}, open(API / "check_submitted.json", "w"))
    print("check batch submitted:", b.id, len(reqs), "requests", flush=True)
    wait(cl, b.id, 20)
    rows, cost = [], 0.0
    (API / "check_raw").mkdir(exist_ok=True)
    for r in cl.messages.batches.results(b.id):
        m = meta[r.custom_id]
        if r.result.type != "succeeded":
            rows.append({"cid": r.custom_id, "error": r.result.type})
            continue
        txt = text_of(r.result.message)
        (API / "check_raw" / f"{r.custom_id}.txt").write_text(txt)
        cost += log_usage("check", r.custom_id, r.result.message.usage)
        got, bad = parse_text(txt, m["ids"])
        for i in m["ids"]:
            g = got.get(i)
            rows.append({"cid": r.custom_id, "stratum": m["stratum"], "id": i, "agent": claude[i], "api": g})
    ok = [x for x in rows if x.get("api")]
    agree = sum(x["api"]["label"] == x["agent"]["label"] for x in ok)
    conf = {c: (sum(x["agent"]["confidence"] == c for x in ok), sum(x["api"]["confidence"] == c for x in ok)) for c in ("high", "medium", "low")}
    per = {}
    for s in strata:
        xs = [x for x in ok if x["stratum"] == s]
        per[s] = {"n": len(xs), "agree": sum(x["api"]["label"] == x["agent"]["label"] for x in xs)}
    n_req = len(reqs)
    rep = {"batch_id": b.id, "answered": len(ok), "of": 50, "label_agreement": agree / max(len(ok), 1), "confidence_agent_vs_api": conf,
           "per_stratum": per, "usd": cost, "usd_per_request": cost / n_req,
           "disagreements": [{k: x[k] for k in ("id", "stratum")} | {"agent": x["agent"]["label"], "api": x["api"]["label"]} for x in ok if x["api"]["label"] != x["agent"]["label"]]}
    json.dump({"report": rep, "rows": rows}, open(API / "check.json", "w"), indent=1)
    print(json.dumps(rep, indent=1))


def todo_batches() -> list:
    out = []
    for f in sorted((CL / "batches").glob("batch_*.json")):
        b = json.load(open(f))
        if not (CL / "raw" / f"batch_{b['batch']:04d}.txt").exists():
            out.append(b)
    return out


def cmd_submit(a) -> None:
    todo = todo_batches()
    sub = json.load(open(API / "submitted.json")) if (API / "submitted.json").exists() else {"batches": []}
    pending = {c for s in sub["batches"] for c in s["custom_ids"]}
    todo = [b for b in todo if f"batch_{b['batch']:04d}" not in pending]
    est = a.usd_per_request * len(todo)
    print(f"{len(todo)} requests to submit, estimated USD {est:.2f}; spent so far {spent():.2f}; cap {CAP_USD}", flush=True)
    if spent() + est > CAP_USD:
        sys.exit("estimate exceeds the cap: not submitted")
    if a.dry:
        return
    cl = client()
    chunk, size = [], 0
    for b in todo + [None]:
        r = request(f"batch_{b['batch']:04d}", b) if b else None
        n = len(json.dumps(r)) if r else 0
        if chunk and (r is None or size + n > MAX_BATCH_BYTES):
            mb = cl.messages.batches.create(requests=chunk)
            sub["batches"].append({"id": mb.id, "custom_ids": [x["custom_id"] for x in chunk], "created": time.strftime("%Y-%m-%d %H:%M:%S")})
            json.dump(sub, open(API / "submitted.json", "w"), indent=0)
            print("submitted", mb.id, len(chunk), "requests", f"{size / 2**20:.0f} MB", flush=True)
            chunk, size = [], 0
        if r:
            chunk.append(r)
            size += n


def cmd_collect(a) -> None:
    cl = client()
    sub = json.load(open(API / "submitted.json"))
    via = json.load(open(API / "via.json")) if (API / "via.json").exists() else {}
    logged = {json.loads(ln)["id"] for ln in (API / "usage.jsonl").read_text().splitlines()} if (API / "usage.jsonl").exists() else set()
    for s in sub["batches"]:
        b = cl.messages.batches.retrieve(s["id"])
        if b.processing_status != "ended":
            if a.wait:
                b = wait(cl, s["id"])
            else:
                print(s["id"], b.processing_status, dict(b.request_counts), flush=True)
                continue
        n = {"succeeded": 0, "other": 0}
        for r in cl.messages.batches.results(s["id"]):
            out = CL / "raw" / f"{r.custom_id}.txt"
            if r.result.type != "succeeded":
                n["other"] += 1
                continue
            n["succeeded"] += 1
            if not out.exists():
                out.write_text(text_of(r.result.message))
                via[r.custom_id] = "batch_api"
            if r.custom_id not in logged:
                log_usage("label", r.custom_id, r.result.message.usage)
        print(s["id"], "ended", n, flush=True)
    json.dump(via, open(API / "via.json", "w"))
    print(f"spent USD {spent():.2f}")


def cmd_reask(a) -> None:
    """§3.3: items with no usable answer (work/claude/reask.json, from gt_claude parse) asked once more, one request per source;
    the reply goes to raw/batch_KKKK_reask.txt of every batch involved (parse reads it after the first reply). Still missing = low."""
    import glob
    bad = json.load(open(CL / "reask.json"))
    if not bad:
        print("nothing to re-ask")
        return
    where = {}
    for f in glob.glob(str(CL / "batches/batch_*.json")):
        b = json.load(open(f))
        for i in b["ids"]:
            where[i] = (b["batch"], b["source"])
    by = {}
    for i in bad:
        by.setdefault(where[i][1], []).append(i)
    reqs = [request(f"reask_{src}", {"source": src, "ids": ids}) for src, ids in sorted(by.items())]
    cl = client()
    mb = cl.messages.batches.create(requests=reqs)
    print("re-ask batch", mb.id, {s_: len(v) for s_, v in by.items()}, flush=True)
    wait(cl, mb.id, 20)
    via = json.load(open(API / "via.json")) if (API / "via.json").exists() else {}
    for r in cl.messages.batches.results(mb.id):
        if r.result.type != "succeeded":
            print(r.custom_id, r.result.type)
            continue
        txt = text_of(r.result.message)
        log_usage("reask", r.custom_id, r.result.message.usage)
        src = r.custom_id[len("reask_"):]
        for k in sorted({where[i][0] for i in by[src]}):
            out = CL / "raw" / f"batch_{k:04d}_reask.txt"
            if not out.exists():
                out.write_text(txt)
                via[out.stem] = "batch_api"
    json.dump(via, open(API / "via.json", "w"))
    print(f"spent USD {spent():.2f}")


def cmd_cost(a) -> None:
    f = API / "usage.jsonl"
    rows = [json.loads(ln) for ln in f.read_text().splitlines()] if f.exists() else []
    print(json.dumps({"requests": len(rows), "in": sum(r["in"] for r in rows), "out": sum(r["out"] for r in rows), "usd": round(sum(r["usd"] for r in rows), 2)}))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=["check", "submit", "collect", "reask", "cost"])
    ap.add_argument("--usd-per-request", type=float, default=0.0)
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--wait", action="store_true")
    a = ap.parse_args()
    os.umask(0o077)
    {"check": cmd_check, "submit": cmd_submit, "collect": cmd_collect, "reask": cmd_reask, "cost": cmd_cost}[a.cmd](a)


if __name__ == "__main__":
    main()
