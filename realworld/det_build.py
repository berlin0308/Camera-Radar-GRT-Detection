"""Real capture batch A with one human rater, Po-Lin (docs/designs/realworld-det-labels.md, Amendment 2026-11-15: "Only unsure + audit").
Constants: configs/det_protocol_rw.yaml `owner_review`, `audit`, `pilot`. CPU only. Run with IQ1M_DATA = the batch's data root.

Routing of an item (`route`, pure):
  geometry   an OpenBox VRU box inside an OpenBox vehicle: in_vehicle, never labelled (det-v1 §2.3)
  owner      Po-Lin labelled it (on his owner pages or the pilot page): his label is final, whatever Claude said
  skipped    he skipped it (the pilot page's Skip): unresolved, as a skipped det-v1 queue item, unless Claude's `high` stands
  accepted   Claude answered `high`, and neither the pilot rule (night) nor a failed audit stratum sends it to him
  dropped    its row's window was dropped from the curated set after the pages were built (realworld/curate.py overrides; the
             sculpture windows, Po-Lin 11/15): not in the label set. Audit statistics still use every audit item, dropped or not,
             so a drop never changes an audit result already read.
  pending    everything else: it needs his label. At freeze an item still pending is unresolved (det-v1 §2.3: a teacher box becomes an
             ignore region, a candidate adds nothing); `freeze` refuses unless --accept-pending, and records the count
Pilot rule (det-v1 A2): 2 or more errors among Claude's night `high` answers on the pilot -> every night `high` item goes to him.
Box audit: 3 strata x 30 accepted `high` items, mixed blind into his pages; an error is a change of det-v1 §2.3 state between Claude's
label and his (detect/gt_audit.state_sig); more than `max_errors` in a stratum -> that stratum's `high` items go to him.

  plan     -> labels/det_gt/work/owner/plan.json: the pilot items are left out (labelled on the pilot page); his items = every non-`high`
           item + the audit draw; seeded shuffle; round(N / page_size) pages. Also draws the frame audit rows (15 day/dusk, 15 night).
           Refuses to redraw once made.
  extra    a targeted check page appended to the plan (never a redraw of pages 1-4), e.g. `--rule sculpture`: Claude `high`
           pedestrian answers in windows where Claude itself described 3 or more statue / sculpture / figure depictions, not yet on a
           page of his (Po-Lin, 11/15: "加页，我来看"). His labels there override Claude as on any page; these items stay out of the
           audit statistics, which use only the random audit draw.
           `--rule manual-<name> --ids ... --why ...`: named items he asked to see (each must be on no page yet), with his reason.
           `--rule failed-strata --owner <dir> --pilot <dir>`: the registered audit consequence, every item a failed stratum (or the
           pilot rule) sends to him that is on no page yet.
  prune    a page nobody has labelled yet, rebuilt without the items of dropped windows (audit items stay); --confirm-empty
  page     one owner page -> a directory (realworld/det_second_page.html; blind; rows `polin__<id>` in `rw_owner_labels`)
  status   the labels read back so far -> pilot result, audit result per stratum, items still pending, the extra items a failed
           check sends to him (written to owner/extra.json for a further page)
  freeze   -> labels/det_gt/<version>/{boxes.json, MANIFEST.json, prompts}: final labels, Amendment 5's long-box fix, input hashes

Labels are read from ArtifactData exports (`out_dir` reads): one JSON file per document.
  IQ1M_DATA=$CAPSTONE_ROOT/data_s4/realworld_v4 envs/grt/bin/python realworld/det_build.py plan
  ... realworld/det_build.py page --page 1 --out <dir>
  ... realworld/det_build.py status --owner <export dir> --pilot <export dir>
  ... realworld/det_build.py freeze --version det-gt-rw-A-v1 --owner <dir> --pilot <dir> --long-vru-fix <work/long_vru_fix.json>
"""
import argparse
import base64
import json
import math
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import yaml  # noqa: E402

from iq1m_paths import DATA  # noqa: E402

RW = yaml.safe_load(open(REPO / "configs/det_protocol_rw.yaml"))
OR, AU = RW["owner_review"], RW["audit"]
WORK = DATA / "labels/det_gt/work"
OWN = WORK / "owner"
BOX_NOTE = {"openbox": "Box height is the visible LiDAR extent, so it can be much shorter than the object.",
            "voxelnext": "The box is a full-size detector box placed on the ground."}


# ----- pure rules (tests/test_realworld_det.py) -----

def is_geometry(b: dict) -> bool:
    return b["source"] == "openbox" and b["group"] == "vru" and bool(b.get("in_vehicle"))


def stratum(b: dict, ans: dict | None, cond: str) -> str | None:
    """The audit stratum of an item Claude answered `high`, from Claude's label and the capture's condition; None if not audited."""
    if not ans or ans.get("confidence") != "high" or is_geometry(b):
        return None
    if ans["label"] == "pedestrian":
        return "high_vru_night" if cond == "night" else "high_vru_day_dusk"
    if ans["label"] == "vehicle":
        return "high_vehicle"
    return None


def route(b: dict, ans: dict | None, human: dict | None, cond: str, pilot_night_failed: bool, failed_strata: set) -> str:
    """human: his row for the item ({"label": ...}, or {"skipped": true} for an explicit skip), or None."""
    if is_geometry(b):
        return "geometry"
    if human and human.get("label"):
        return "owner"
    send = not (ans and ans.get("confidence") == "high") or (cond == "night" and pilot_night_failed) or stratum(b, ans, cond) in failed_strata
    if not send:
        return "accepted"
    return "skipped" if human and human.get("skipped") else "pending"


def final_label(b: dict, ans: dict | None, human: dict | None, routing: str) -> str | None:
    if routing == "geometry":
        return "in_vehicle"
    if routing == "owner":
        return human["label"]
    if routing == "accepted":
        return ans["label"]
    return None                                           # skipped, or pending at freeze: unresolved


def is_error(b: dict, claude_label: str, po_label: str) -> bool:
    from detect.gt_audit import state_sig
    return state_sig(b, po_label) != state_sig(b, claude_label)


def check(ids: list, key: dict, claude: dict, human: dict, max_errors: int) -> dict:
    """Errors of Claude's labels against Po-Lin's on the items he labelled -> {n, skipped, errors, pass, items}."""
    items = []
    for i in ids:
        po = (human.get(i) or {}).get("label")
        items.append({"id": i, "claude": claude[i]["label"], "po_lin": po, "error": None if po is None else is_error(key[i], claude[i]["label"], po)})
    n = sum(x["error"] is not None for x in items)
    e = sum(bool(x["error"]) for x in items)
    return {"n": n, "skipped": len(items) - n, "errors": e, "pass": e <= max_errors, "items": items}


def split_pages(ids: list, page_size: int) -> list:
    """Pure: ids in their (already shuffled) order -> round(N / page_size) pages (at least one) of near-equal size, i.e. pages of
    about page_size."""
    n = max(1, round(len(ids) / page_size))
    bounds = [round(k * len(ids) / n) for k in range(n + 1)]
    return [ids[bounds[k]:bounds[k + 1]] for k in range(n)]


# ----- data -----

def condition_of() -> dict:
    """trace -> day_dusk | night (the curated set's window conditions of the kept windows)."""
    from realworld.curate import load
    rj = json.load(open(WORK / "rows.json"))
    out = {}
    for t in rj["traces"]:
        conds = {w["condition"] for w in load(t.split("/")[1])["windows"] if w["keep"]}
        out[t] = "night" if conds == {"night"} else "day_dusk"
    return out


def load() -> tuple:
    key = json.load(open(WORK / "key.json"))["items"]
    claude = json.load(open(WORK / "claude/claude.json"))
    pilot = json.load(open(WORK / "second/pilot.json"))["ids"]
    return key, claude, pilot, condition_of()


def labels_from_dir(d: str | None, prefix: str = "", keep_skips: bool = False) -> dict:
    """An ArtifactData out_dir export (one <doc_id>.json per document, possibly under a collection folder) -> {item id: document}.
    prefix: the rater part of owner doc ids (`polin__`); other raters' rows are ignored. keep_skips: also return explicit skips
    ({"skipped": true}, the review page's Skip); otherwise only labelled rows."""
    if not d:
        return {}
    out = {}
    for f in sorted(Path(d).rglob("*.json")):
        doc = json.load(open(f))
        doc = doc.get("data", doc)
        stem = f.stem
        if prefix:
            if not stem.startswith(prefix):
                continue
            stem = stem[len(prefix):]
        if doc.get("label") or (keep_skips and doc.get("skipped")):
            out[stem] = doc
    return out


def one_per_block(items: list, n: int, seed: int) -> list:
    """Seeded order; at most one item per (trace, 10 s block) until n, then fill from the rest (a small pool)."""
    from detect.gt_audit import blocks_for
    block = blocks_for([(t, r) for _, t, r in items])
    rng = np.random.default_rng(seed)
    items = sorted(items)
    order = [items[j] for j in rng.permutation(len(items))]
    seen, out = set(), []
    for i, t, r in order:
        if block[(t, r)] not in seen:
            seen.add(block[(t, r)])
            out.append(i)
        if len(out) == n:
            return out
    return out + [i for i, _, _ in order if i not in out][:n - len(out)]


def cmd_plan(a) -> None:
    if (OWN / "plan.json").exists() and not a.force:
        sys.exit(f"{OWN / 'plan.json'} exists: the pages and the audit draw are fixed once made")
    key, claude, pilot, cond = load()
    pset = set(pilot)
    missing = set(json.load(open(WORK / "render_missing.json")))
    pool = {s: [] for s in AU["strata"]}
    nonhigh = []
    for i, b in key.items():
        if i in pset or i in missing or is_geometry(b):
            continue
        ans = claude[i]
        if ans["confidence"] != "high":
            nonhigh.append(i)
        else:
            s = stratum(b, ans, cond[b["trace"]])
            if s:
                pool[s].append((i, b["trace"], b["row"]))
    audit = {s: one_per_block(pool[s], AU["per_stratum"], AU["seed"] + k) for k, s in enumerate(AU["strata"])}
    ids = sorted(nonhigh) + sorted(i for v in audit.values() for i in v)
    rng = np.random.default_rng(OR["seed"])
    ids = [ids[j] for j in rng.permutation(len(ids))]
    pages = [{"page": k + 1, "ids": p} for k, p in enumerate(split_pages(ids, OR["page_size"]))]
    frames = {}
    rj = json.load(open(WORK / "rows.json"))
    for k, (c, n) in enumerate(AU["frames"].items()):
        rows = [(f"{t}:{r}", t, r) for t, rs in rj["traces"].items() if cond[t] == c for r in rs]
        frames[c] = sorted(one_per_block(rows, n, AU["seed"] + 100 + k))
    plan = {"version": RW["version"], "scope": OR["scope"], "seed": OR["seed"], "pilot_excluded": len(pset), "n_nonhigh": len(nonhigh),
            "audit": audit, "audit_pool": {s: len(v) for s, v in pool.items()}, "pages": pages, "frames": frames}
    OWN.mkdir(parents=True, exist_ok=True)
    json.dump(plan, open(OWN / "plan.json", "w"), indent=0)
    print(json.dumps({"non_high": len(nonhigh), "audit": {s: f"{len(v)} of {len(pool[s])}" for s, v in audit.items()},
                      "pages": [len(p["ids"]) for p in pages], "frames": {c: len(v) for c, v in frames.items()}}))


STATUE_WORDS = ("statue", "sculpture", "figure")


def sculpture_windows(key: dict, claude: dict, window_of, min_depictions: int = 3) -> set:
    """Pure: (trace, window) pairs where Claude answered `depiction` with a statue / sculpture / figure reason at least min_depictions times."""
    from collections import Counter
    c = Counter()
    for i, b in key.items():
        ans = claude.get(i) or {}
        if ans.get("label") == "depiction" and any(w in ans.get("reason", "").lower() for w in STATUE_WORDS):
            c[(b["trace"], window_of(b))] += 1
    return {k for k, n in c.items() if n >= min_depictions}


def sculpture_items(key: dict, claude: dict, window_of, seen: set, min_depictions: int = 3) -> list:
    """Pure: Claude `high` pedestrian items in sculpture windows that are on no page of his yet, sorted."""
    ws = sculpture_windows(key, claude, window_of, min_depictions)
    return sorted(i for i, b in key.items() if i not in seen and (b["trace"], window_of(b)) in ws
                  and (claude.get(i) or {}).get("label") == "pedestrian" and claude[i].get("confidence") == "high")


def cmd_extra(a) -> None:
    from realworld.curate import load as load_keep
    key, claude, pilot, cond = load()
    plan = json.load(open(OWN / "plan.json"))
    if any(p.get("rule") == a.rule for p in plan["pages"]):
        sys.exit(f"a page for rule {a.rule!r} exists already: pages are fixed once made")
    seen = {i for p in plan["pages"] for i in p["ids"]} | set(pilot)
    keep, ts = {}, {}
    for t in {b["trace"] for b in key.values()}:
        keep[t] = load_keep(t.split("/")[1])
        ts[t] = np.load(DATA / "cache/lidar_bev/clean" / t / "ts.npy")
    window_of = lambda b: int((ts[b["trace"]][b["row"]] - keep[b["trace"]]["t0_unix"]) // keep[b["trace"]]["window_s"])
    if a.rule == "sculpture":
        ids = sculpture_items(key, claude, window_of, seen)
        ws = sorted(f"{t.split('/')[1]}:{w}" for t, w in sculpture_windows(key, claude, window_of))
        title, why = "Batch A Box Labels, Sculpture Check", "Po-Lin 11/15, after page 1's audit error 903831 (a sculpture called a child, Claude high): \"加页，我来看\""
    elif a.rule == "failed-strata":
        r = evaluate(a)
        if not r["failed_strata"]:
            sys.exit("no audit stratum has failed")
        ids = sorted(r["extra"])
        ws = []
        title, why = "Batch A Box Labels, Audit Follow-up", f"registered rule: audit stratum {', '.join(r['failed_strata'])} failed (more than {AU['max_errors']} error in {AU['per_stratum']}); its Claude-high items not yet on a page"
    elif a.rule.startswith("manual"):
        if not (a.ids and a.why):
            sys.exit("a manual page needs --ids and --why")
        bad = [i for i in a.ids if i not in key or i in seen]
        if bad:
            sys.exit(f"not items, or already on a page of his: {bad}")
        ids, ws, title, why = sorted(a.ids), sorted({f"{key[i]['trace'].split('/')[1]}:{window_of(key[i])}" for i in a.ids}), "Batch A Box Labels, Extra Check", a.why
    else:
        sys.exit(f"unknown rule {a.rule!r}")
    rng = np.random.default_rng(OR["seed"] + len(plan["pages"]))
    ids = [ids[j] for j in rng.permutation(len(ids))]
    plan["pages"].append({"page": len(plan["pages"]) + 1, "ids": ids, "rule": a.rule, "windows": ws, "title": title, "why": why})
    json.dump(plan, open(OWN / "plan.json", "w"), indent=0)
    print(json.dumps({"page": len(plan["pages"]), "items": len(ids), "windows": ws}))


def cmd_page(a) -> None:
    plan = json.load(open(OWN / "plan.json"))
    key = json.load(open(WORK / "key.json"))["items"]
    p = next(x for x in plan["pages"] if x["page"] == a.page)
    out = Path(a.out)
    (out / "data").mkdir(parents=True, exist_ok=True)
    items, shard, k = [], {}, 0
    for i in p["ids"]:
        imgs = {v: "data:image/jpeg;base64," + base64.b64encode((WORK / "images" / f"{i}_{v}.jpg").read_bytes()).decode() for v in ("close", "wide", "bev")}
        if len(shard) == 4:
            (out / "data" / f"shard_{k:03d}.json").write_text(json.dumps(shard))
            shard, k = {}, k + 1
        shard[i] = imgs
        items.append({"id": i, "shard": f"{k:03d}", "boxNote": BOX_NOTE[key[i]["source"]]})
    if shard:
        (out / "data" / f"shard_{k:03d}.json").write_text(json.dumps(shard))
    n_main = sum(1 for x in plan["pages"] if not x.get("rule"))
    cfg = {"title": p.get("title") or f"Batch A Box Labels, Page {a.page} of {n_main}", "batch": a.page, "label_set_batch": RW["batch"], "version": "rw-owner-v1",
           "rater": OR["rater"], "autoRater": OR["rater"], "collection": OR["collection"], "shardPath": "data/shard_{k}.json",
           "sub": f"{len(items)} boxes from your batch A captures, day and night (night images brightened). Blind: Claude's answer is not shown. "
                  "Each answer saves to this page as you go."}
    page = (REPO / "realworld/det_second_page.html").read_text()
    for t in ("/*__TITLE__*/", "/*__CONFIG__*/{}", "/*__DATA__*/[]"):
        assert page.count(t) == 1, t
    page = page.replace("/*__TITLE__*/", cfg["title"]).replace("/*__CONFIG__*/{}", json.dumps(cfg)).replace("/*__DATA__*/[]", json.dumps(items, separators=(",", ":")))
    (out / "index.html").write_text(page)
    print(out / "index.html", len(items), "items,", k + 1, "shards,", f"{sum(f.stat().st_size for f in (out / 'data').glob('*.json')) / 2 ** 20:.1f} MB")


def evaluate(a) -> dict:
    key, claude, pilot, cond = load()
    plan = json.load(open(OWN / "plan.json"))
    owner = labels_from_dir(a.owner, OR["rater"] + "__")
    pil = labels_from_dir(a.pilot, keep_skips=True)
    human = {**owner, **{i: v for i, v in pil.items() if i in set(pilot)}}
    night_high = [i for i in pilot if cond[key[i]["trace"]] == "night" and claude[i]["confidence"] == "high" and not is_geometry(key[i])]
    pc = check(night_high, key, claude, human, RW["pilot"]["max_high_errors_night"])
    pilot_done = sum(i in pil for i in pilot)                 # labelled or explicitly skipped
    pilot_failed = pilot_done == len(pilot) and not pc["pass"]
    audits = {s: check(v, key, claude, human, AU["max_errors"]) for s, v in plan["audit"].items()}
    failed = {s for s, r in audits.items() if not r["pass"]}       # more than max_errors already: fails whatever the unlabelled rest says
    routes = {i: route(b, claude.get(i), human.get(i), cond[b["trace"]], pilot_failed, failed) for i, b in key.items()}
    for i in dropped_items(key):
        routes[i] = "dropped"
    on_pages = {i for p in plan["pages"] for i in p["ids"]} | set(pilot)
    extra = sorted(i for i, r in routes.items() if r == "pending" and i not in on_pages)
    return {"key": key, "claude": claude, "human": human, "routes": routes, "pilot": {"done": pilot_done, "labelled": sum(bool(pil.get(i, {}).get("label")) for i in pilot),
            "skipped": sum(bool(pil.get(i, {}).get("skipped")) and not pil[i].get("label") for i in pilot), "of": len(pilot), "night_high": pc,
            "failed": pilot_failed}, "audit": audits, "failed_strata": sorted(failed), "extra": extra}


def dropped_items(key: dict) -> set:
    """Items whose row lies in a window the curated set no longer keeps (realworld/curate.py keep_mask on the row's radar time)."""
    out = set()
    for t in {b["trace"] for b in key.values()}:
        ids = [i for i, b in key.items() if b["trace"] == t]
        keep = kept_rows_mask(t, [key[i]["row"] for i in ids])
        out |= {i for i, k in zip(ids, keep) if not k}
    return out


def kept_rows_mask(trace: str, rows: list) -> np.ndarray:
    from realworld.curate import keep_mask
    ts = np.load(DATA / "cache/lidar_bev/clean" / trace / "ts.npy")
    return keep_mask(trace.split("/")[1], ts[np.asarray(rows, int)])


def prune_ids(ids: list, dropped: set, audit: set) -> list:
    """Pure: a page's ids without its dropped items, keeping every audit item (the registered draw stays complete), order kept."""
    return [i for i in ids if i not in dropped or i in audit]


def cmd_prune(a) -> None:
    """Rebuild the plan entry of a page nobody has labelled yet without its dropped items. --confirm-empty: the caller checked the page's
    `rw_owner_labels` collection is empty (this script cannot read the page database)."""
    if not a.confirm_empty:
        sys.exit("pass --confirm-empty after checking that the page's rw_owner_labels collection is empty")
    key, claude, pilot, cond = load()
    plan = json.load(open(OWN / "plan.json"))
    p = next(x for x in plan["pages"] if x["page"] == a.page)
    audit = {i for v in plan["audit"].values() for i in v}
    new = prune_ids(p["ids"], dropped_items(key), audit)
    p.setdefault("pruned", []).append({"removed": [i for i in p["ids"] if i not in set(new)], "why": "rows in windows dropped from the curated set"})
    p["ids"] = new
    p.pop("order", None)
    json.dump(plan, open(OWN / "plan.json", "w"), indent=0)
    print(json.dumps({"page": a.page, "items": len(new), "removed": len(p["pruned"][-1]["removed"])}))


def cmd_status(a) -> None:
    r = evaluate(a)
    c = Counter(r["routes"].values())
    print(json.dumps({"pilot": {k: v for k, v in r["pilot"].items() if k != "night_high"} | {"night_high_errors": r["pilot"]["night_high"]["errors"]},
                      "audit": {s: {k: v[k] for k in ("n", "skipped", "errors", "pass")} for s, v in r["audit"].items()},
                      "routes": dict(c), "extra_items_for_a_new_page": len(r["extra"])}, indent=1))
    OWN.mkdir(parents=True, exist_ok=True)
    json.dump({"extra": r["extra"], "failed_strata": r["failed_strata"], "pilot_failed": r["pilot"]["failed"]}, open(OWN / "extra.json", "w"))


def sha(p: Path) -> str:
    import hashlib
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def cmd_freeze(a) -> None:
    from detect.gt_build import ROOT, load_work
    from detect.gt_longbox import apply, load_plan
    out = ROOT / a.version
    if out.exists():
        sys.exit(f"{out} exists: versions are never edited (make a new one)")
    r = evaluate(a)
    if r["pilot"]["done"] < r["pilot"]["of"]:
        sys.exit(f"pilot not finished ({r['pilot']['done']} of {r['pilot']['of']} labelled or skipped)")
    if any(v["skipped"] for v in r["audit"].values()):
        sys.exit("box audit not finished: " + json.dumps({s: v["skipped"] for s, v in r["audit"].items()}))
    pend = [i for i, x in r["routes"].items() if x == "pending"]
    if pend and not a.accept_pending:
        sys.exit(f"{len(pend)} items still need Po-Lin's label ({len(r['extra'])} on no page yet): pass --accept-pending to freeze them as unresolved")
    recs, _ = load_work()
    n_drop = sum(r["routes"][b["id"]] == "dropped" for b in recs)
    recs = [b for b in recs if r["routes"][b["id"]] != "dropped"]
    for b in recs:
        i = b["id"]
        b["claude"], b["human"], b["routing"] = r["claude"].get(i), r["human"].get(i), ("unresolved" if r["routes"][i] in ("pending", "skipped") else r["routes"][i])
        b["final"] = final_label(b, b["claude"], b["human"], r["routes"][i])
    n_fix = apply(recs, load_plan(a.long_vru_fix))
    out.mkdir(parents=True)
    (out / "boxes.json").write_text(json.dumps(recs))
    rj = json.load(open(WORK / "rows.json"))
    kept = {t: [int(x) for x, k in zip(rows, kept_rows_mask(t, rows)) if k] for t, rows in rj["traces"].items()}
    (out / "rows.json").write_text(json.dumps({"version": a.version, "traces": kept}))
    for f in ("prompt_openbox.txt", "prompt_voxelnext.txt"):
        (out / f).write_text((WORK / "claude" / f).read_text())
    inputs = sorted({str(p) for p in WORK.glob("candidates__*.json")} | {str(WORK / f) for f in ("key.json", "claude/claude.json", "rows.json", "owner/plan.json", "second/pilot.json")}
                    | {str(p) for d in (a.owner, a.pilot) if d for p in Path(d).rglob("*.json")} | {str(Path(a.long_vru_fix))})
    commit = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    man = {"version": a.version, "protocol": "det-v1 + docs/designs/realworld-det-labels.md (owner review)", "batch": RW["batch"], "commit": commit,
           "time": time.strftime("%Y-%m-%d %H:%M:%S"), "model": "claude-opus-5-5 (Message Batches API)", "rater": "owner only (Po-Lin)",
           "config_sha256": {f: sha(REPO / f) for f in ("configs/det_protocol.yaml", "configs/det_protocol_rw.yaml")},
           "inputs": {p: sha(Path(p)) for p in inputs}, "outputs": {f: sha(out / f) for f in ("boxes.json", "rows.json", "prompt_openbox.txt", "prompt_voxelnext.txt")},
           "dropped_items": n_drop, "curate_config_sha256": sha(REPO / "configs/realworld_curate.yaml"),
           "pilot": {k: v for k, v in r["pilot"].items()}, "audit": r["audit"], "failed_strata": r["failed_strata"],
           "long_vru_fix": {"rule": "det-v1 Amendment 5", "boxes": n_fix, "refit": sum(b.get("long_fix", {}).get("action") == "refit" for b in recs)},
           "counts": dict(Counter(b["routing"] for b in recs))}
    (out / "MANIFEST.json").write_text(json.dumps(man, indent=1))
    print(json.dumps(man["counts"]), "->", out)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("cmd", choices=["plan", "extra", "prune", "page", "status", "freeze"])
    p.add_argument("--confirm-empty", action="store_true")
    p.add_argument("--rule", default="sculpture", help="extra: sculpture, or manual-<name> with --ids and --why")
    p.add_argument("--ids", nargs="*")
    p.add_argument("--why")
    p.add_argument("--page", type=int, default=1)
    p.add_argument("--out")
    p.add_argument("--owner", help="ArtifactData export of the owner pages' `rw_owner_labels`")
    p.add_argument("--pilot", help="ArtifactData export of the pilot page's `labels`")
    p.add_argument("--version", default=RW["version"])
    p.add_argument("--long-vru-fix")
    p.add_argument("--accept-pending", action="store_true")
    p.add_argument("--force", action="store_true")
    a = p.parse_args()
    if a.cmd == "freeze" and not a.long_vru_fix:
        sys.exit("Amendment 5: pass --long-vru-fix (detect/gt_longbox.py plan)")
    {"plan": cmd_plan, "extra": cmd_extra, "prune": cmd_prune, "page": cmd_page, "status": cmd_status, "freeze": cmd_freeze}[a.cmd](a)


if __name__ == "__main__":
    main()
