"""det-v1 review pages for Po-Lin (docs/designs/detection-protocol.md §3.4, §3.6): the label check's blind labelling bench
(`detect/gt_review_page.html`, ported from explore/claude-label-check) filled with one item set.

  pilot   the 40 VoxelNeXt-only pilot candidates (§1.4), step A2's check of Claude on the candidate population
  queue   Po-Lin's review queue (§3.4), images in JSON shards
  (the A5 box audit page is built by detect/gt_audit.py page, with shard_page)

Images are published next to the page as img/<id>_{close,wide,bev}.jpg; labels go to the page's `labels` collection
(Editors and up), read back with ArtifactData.

  IQ1M_DATA=.../data_s4 python detect/gt_review_page.py pilot --out <dir>
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from iq1m_paths import DATA  # noqa: E402

LABEL_OF = {"pedestrian": "pedestrian", "bicycle": "pedestrian", "car": "vehicle", "truck": "vehicle"}
NO_ANSWER = {"label": "unclear", "confidence": "low", "reason": "Claude gave no usable answer (counted as low)"}
BOX_NOTE = {"openbox": "Box height is the visible LiDAR extent, so it can be much shorter than the object.",
            "voxelnext": "The box is a full-size detector box placed on the ground."}


def build(items: list, config: dict, out: Path) -> Path:
    """items: [{id, img: {close, wide, bev}, claude: {label, confidence, reason}, src: {label, text}, boxNote}] -> out/index.html."""
    page = (REPO / "detect/gt_review_page.html").read_text()
    for k in ("/*__TITLE__*/", "/*__CONFIG__*/{}", "/*__DATA__*/[]"):
        assert page.count(k) == 1, k
    page = page.replace("/*__TITLE__*/", config["title"]).replace("/*__CONFIG__*/{}", json.dumps(config)).replace(
        "/*__DATA__*/[]", json.dumps(items, separators=(",", ":")))
    out.mkdir(parents=True, exist_ok=True)
    (out / "index.html").write_text(page)
    return out / "index.html"


def cmd_pilot(a) -> None:
    root = DATA / "explore/det-protocol"
    key = json.load(open(root / "pilot_key.json"))["items"]
    claude = json.load(open(root / "pilot_claude.json"))
    order = [it["id"] for it in json.load(open(root / "pilot_items.json"))]
    out = Path(a.out)
    (out / "img").mkdir(parents=True, exist_ok=True)
    items = []
    for i in order:
        k = key[i]
        for v in ("close", "wide", "bev"):
            shutil.copy(root / "images" / f"{i}_{v}.jpg", out / "img" / f"{i}_{v}.jpg")
        items.append({"id": i, "img": {v: f"img/{i}_{v}.jpg" for v in ("close", "wide", "bev")},
                      "claude": {x: claude[i][x] for x in ("label", "confidence", "reason")},
                      "src": {"label": LABEL_OF[k["cls"]],
                              "text": f"VoxelNeXt (LiDAR only) {k['cls']}, score {k['score']:.2f}, {k['range']:.1f} m; OpenBox has no box of this class nearby"},
                      "boxNote": BOX_NOTE["voxelnext"]})
    cfg = {"title": "Missed-Box Pilot Check", "collection": "labels",
           "sub": f"{len(items)} boxes a LiDAR detector found and the camera teacher did not (fifth, shadyside.central, ptbreeze). "
                  "Label first; Claude's answer and the source appear after you save."}
    print(build(items, cfg, out), len(items), "items")


def src_of(k: dict) -> dict:
    if k["source"] == "openbox":
        return {"label": LABEL_OF.get(k["src_cls"], k["src_cls"]), "text": f"OpenBox (camera teacher) {k['src_cls']}, {k['range']:.1f} m"}
    return {"label": LABEL_OF[k["src_cls"]], "text": f"VoxelNeXt (LiDAR only) {k['src_cls']}, score {k['score']:.2f}, {k['range']:.1f} m; no OpenBox box of this class nearby"}


def shard_page(ids: list, out: Path, title: str, sub: str, per_shard: int = 2) -> tuple:
    """A blind labelling page for these item ids, in this order: images as base64 in small JSON shards of `per_shard` items (~250 KB for 2),
    so a page opens on the current item without loading megabytes (11/14: 12 MB shards stopped Po-Lin's queue from opening). One file per
    image would exceed the 511 files an artifact version holds.
    Claude's answer and the source appear only after a label is saved. -> (index.html, number of shards)."""
    import base64
    work = DATA / "labels/det_gt/work"
    key = json.load(open(work / "key.json"))["items"]
    claude = json.load(open(work / "claude/claude.json"))
    (out / "data").mkdir(parents=True, exist_ok=True)
    items, shard, k = [], {}, 0
    for i in ids:
        imgs = {v: "data:image/jpeg;base64," + base64.b64encode((work / "images" / f"{i}_{v}.jpg").read_bytes()).decode() for v in ("close", "wide", "bev")}
        if len(shard) == per_shard:
            (out / "data" / f"shard_{k:03d}.json").write_text(json.dumps(shard))
            shard, k = {}, k + 1
        shard[i] = imgs
        kk = key[i]
        items.append({"id": i, "shard": f"{k:03d}", "claude": {x: claude.get(i, NO_ANSWER)[x] for x in ("label", "confidence", "reason")}, "src": src_of(kk),
                      "boxNote": BOX_NOTE[kk["source"]]})
    if shard:
        (out / "data" / f"shard_{k:03d}.json").write_text(json.dumps(shard))
    cfg = {"title": title, "collection": "labels", "shardPath": "data/shard_{k}.json", "sub": sub}
    return build(items, cfg, out), k + 1


def cmd_queue(a) -> None:
    """Po-Lin's review queue (§3.4): the queued items in queue order."""
    q = json.load(open(DATA / "labels/det_gt/work/queue.json"))["items"]
    page, n = shard_page(q, Path(a.out), "Near-VRU Review Queue",
                         f"{len(q)} pedestrian boxes within 10 m that Claude was not sure about (fifth, shadyside.central, ptbreeze). "
                         "Label first; Claude's answer and the source appear after you save.")
    print(page, len(q), "items,", n, "shards")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=["pilot", "queue"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    {"pilot": cmd_pilot, "queue": cmd_queue}[a.cmd](a)


if __name__ == "__main__":
    main()
