"""det-v1 Claude labels (docs/designs/detection-protocol.md §3.2-3.3, decision D4: Claude Code agents, about 10 items per agent).

  batches   items with views -> work/claude/batches/batch_<n>.json, 10 per batch, one source per batch (OpenBox batches get the
            label check's prompt verbatim, VoxelNeXt batches the pilot's one changed sentence), items shuffled within a source
  prompt    print one batch's prompt (what a labelling agent receives)
  parse     work/claude/raw/batch_<n>.txt (the agents' replies, verbatim) -> work/claude/claude.json; lists missing / malformed ids
            in work/claude/reask.json (asked once more in a new agent; still missing = low, §3.3)
  status    batches done / to do, and the agent-call count

  IQ1M_DATA=.../data_s4 python detect/gt_claude.py batches
"""
import argparse
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402

from eval.det_score import CFG  # noqa: E402
from iq1m_paths import DATA  # noqa: E402

WORK = DATA / "labels/det_gt/work"
CL = WORK / "claude"
BATCH_SEED = 53
BOX_SENTENCE = {
    "openbox": "The camera-LiDAR calibration is accurate to about 1 degree, so the box can be slightly offset from the object it marks. "
               "The box height is the visible LiDAR extent, so a box can be much shorter than the object.",
    "voxelnext": "The camera-LiDAR calibration is accurate to about 1 degree, so the box can be slightly offset from the object it marks. "
                 "The box is drawn standing on the ground at its detected footprint and full detected height.",
}
PROMPT = """You are labelling objects for a perception dataset. For each item below there are three images of the same moment from a vehicle- or bike-mounted fisheye camera and LiDAR:
1. `<id>_close.jpg`: a close-up camera crop. A yellow 3D box (curved by the fisheye lens) marks a detected object.
2. `<id>_wide.jpg`: a wider camera crop of the same moment, with the same yellow box; the white square is the close-up's region.
3. `<id>_bev.jpg`: a 10 m × 10 m bird's-eye view of LiDAR returns between 0.8 and 1.7 m above the ground, centred on the box. The sensor is straight below (green arrow); the yellow outline is the box footprint; rings are 1 m apart.

{box}

Question: what is the object the yellow box marks? Choose exactly one label:
- `pedestrian`: a real person (walking, standing, sitting; a rider on a bike or scooter counts)
- `vehicle`: a real car, van, truck or bus
- `depiction`: a picture of a person or vehicle that is not real: poster, ad, mural, sign, statue, mannequin
- `in_vehicle`: a real person inside a vehicle (driver or passenger)
- `reflection`: a reflection of a person or vehicle in glass, a window or a car body
- `other`: another real thing: pole, sign post, tree, hedge, bike with no rider, bin, wall
- `unclear`: wrong box or cannot tell: empty space, too dark, too far, or the box does not land on any identifiable thing

Also give your confidence (`high`, `medium` or `low`) and a one-line reason. If the label is `pedestrian`, also say whether the person is riding or walking a bike, scooter or similar (`rider`: true or false).

Look at all three images of every item with the Read tool. Read only the image files listed here; do not open any other file, list directories or run commands. Judge each item on its own images.

Items (folder {folder}/; each id has <id>_close.jpg, <id>_wide.jpg, <id>_bev.jpg):
{ids}

Reply with only one JSON line per item, nothing else: `{{"id": "...", "label": "...", "confidence": "...", "rider": false, "reason": "..."}}`"""


def prompt_for(batch: dict) -> str:
    return PROMPT.format(box=BOX_SENTENCE[batch["source"]], folder=str(WORK / "images"), ids=", ".join(batch["ids"]))


def cmd_batches(a) -> None:
    if a.append:
        return batches_append()
    key = json.load(open(WORK / "key.json"))["items"]
    missing = set(json.load(open(WORK / "render_missing.json")))
    n = CFG["routing"]["items_per_call"]
    rng = np.random.default_rng(BATCH_SEED)
    (CL / "batches").mkdir(parents=True, exist_ok=True)
    k = 0
    for src in ("openbox", "voxelnext"):
        ids = [i for i, b in key.items() if b["source"] == src and i not in missing]
        ids = [ids[j] for j in rng.permutation(len(ids))]
        for s in range(0, len(ids), n):
            b = {"batch": k, "source": src, "ids": ids[s:s + n]}
            json.dump(b, open(CL / "batches" / f"batch_{k:04d}.json", "w"))
            k += 1
    (CL / "prompt_openbox.txt").write_text(prompt_for({"source": "openbox", "ids": ["<ids>"]}))
    (CL / "prompt_voxelnext.txt").write_text(prompt_for({"source": "voxelnext", "ids": ["<ids>"]}))
    print(k, "batches ->", CL / "batches")


def batches_append() -> None:
    """Items in no batch yet -> new batches numbered after the last one, one source per batch, shuffled (decision (a))."""
    key = json.load(open(WORK / "key.json"))["items"]
    missing = set(json.load(open(WORK / "render_missing.json")))
    done = set()
    last = -1
    for f in (CL / "batches").glob("batch_*.json"):
        b = json.load(open(f))
        done |= set(b["ids"])
        last = max(last, b["batch"])
    n = CFG["routing"]["items_per_call"]
    rng = np.random.default_rng(BATCH_SEED + 1)
    k = last + 1
    for src in ("openbox", "voxelnext"):
        ids = sorted(i for i, b in key.items() if b["source"] == src and i not in done and i not in missing)
        ids = [ids[j] for j in rng.permutation(len(ids))]
        for s in range(0, len(ids), n):
            json.dump({"batch": k, "source": src, "ids": ids[s:s + n]}, open(CL / "batches" / f"batch_{k:04d}.json", "w"))
            k += 1
    print(k - last - 1, "batches appended, numbers", last + 1, "to", k - 1)


def _objects(text: str):
    """Every top-level {...} object in the text, braces inside JSON strings allowed."""
    dec = json.JSONDecoder()
    i = text.find("{")
    while i >= 0:
        try:
            d, end = dec.raw_decode(text, i)
            yield d
            i = text.find("{", end)
        except json.JSONDecodeError:
            i = text.find("{", i + 1)


def parse_text(text: str, ids: list) -> tuple:
    """-> ({id: answer}, malformed ids). An answer needs a known id, a label in the set and a confidence in high / medium / low."""
    labels, conf = set(CFG["routing"]["labels"]), {"high", "medium", "low"}
    got = {}
    for d in _objects(text):
        if not isinstance(d, dict):
            continue
        if d.get("id") in ids and d.get("label") in labels and d.get("confidence") in conf:
            got[d["id"]] = {"label": d["label"], "confidence": d["confidence"], "rider": d.get("rider") is True or str(d.get("rider")).lower() == "true", "reason": str(d.get("reason", ""))}
    return got, [i for i in ids if i not in got]


def cmd_parse(a) -> None:
    via_f = CL / "api/via.json"
    via = json.load(open(via_f)) if via_f.exists() else {}
    out, bad, nb = {}, [], 0
    for f in sorted((CL / "batches").glob("batch_*.json")):
        b = json.load(open(f))
        raws = sorted((CL / "raw").glob(f"batch_{b['batch']:04d}*.txt"))
        if not raws:
            continue
        nb += 1
        pending = list(b["ids"])
        for r in raws:                                    # batch_0001.txt, then batch_0001_reask.txt
            got, pending = parse_text(r.read_text(), pending)
            for g in got.values():
                g["via"] = via.get(r.stem, "agent")       # Amendment 2: agent or batch_api
            out.update(got)
        bad += pending
    json.dump(out, open(CL / "claude.json", "w"))
    json.dump(bad, open(CL / "reask.json", "w"))
    print(f"{nb} batches parsed, {len(out)} answers, {len(bad)} missing or malformed")


def cmd_status(a) -> None:
    nb = len(list((CL / "batches").glob("batch_*.json")))
    raw = list((CL / "raw").glob("batch_*.txt")) if (CL / "raw").exists() else []
    print(json.dumps({"batches": nb, "raw_files": len(raw), "to_do": nb - len({p.name[:10] for p in raw})}))


def cmd_prompt(a) -> None:
    print(prompt_for(json.load(open(CL / "batches" / f"batch_{a.batch:04d}.json"))))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=["batches", "prompt", "parse", "status"])
    ap.add_argument("--batch", type=int, default=0)
    ap.add_argument("--append", action="store_true", help="batches: add batches for items in no batch yet")
    a = ap.parse_args()
    {"batches": cmd_batches, "prompt": cmd_prompt, "parse": cmd_parse, "status": cmd_status}[a.cmd](a)


if __name__ == "__main__":
    main()
