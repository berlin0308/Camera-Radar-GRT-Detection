"""Yihao's motion sheet as a Claude Artifact: the same content and order as the offline sheet (detect/motion_sheet.py: rubric, ten worked examples, ten-item gold gate,
the 200 audit items of audit_key.json in the same order), but the images are separate files next to index.html and answers go to the page database, not to localStorage.

  IQ1M_DATA=.../data_s4 envs/grt/bin/python detect/motion_sheet_artifact.py build --out <dir>

Writes <dir>/index.html, <dir>/img/<id>_cam.jpg and <dir>/img/<id>_bev.png and <dir>/publish_plan.json (the files in two batches: an artifact publish takes at most 255 files).
Blind: the page and its files carry the item ids and images only; nothing from audit_key.json (no model answer, no consensus, no stratum).
Capabilities to declare: {"db": {}, "user": {}, "downloads": true}. Rows: collection `motion_ratings`, one doc per rater x item (`<rater>__a__<id>`, `<rater>__g__<id>`, `<rater>__gate__gate`).
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from detect.motion_rubric_v1 import ANSWERS, EXAMPLE_D, EXAMPLES, GLOSS  # noqa: E402
from detect.motion_sheet import DOC, GATE_MIN, SALT, SHEET_VERSION, gold_hash, rubric_html  # noqa: E402

COLLECTION = "motion_ratings"
BATCH = 250                                   # files per publish call (the page is one more; the limit is 255)
CAPABILITIES = {"db": {}, "user": {}, "downloads": True}
TEMPLATE = REPO / "detect/motion_sheet_page.html"


def img_urls(item_id: str) -> dict:
    return {"cam": f"img/{item_id}_cam.jpg", "bev": f"img/{item_id}_bev.png"}


def sources(audit_ids: list, audit_dir: Path) -> dict:
    """published path -> source file, for the examples, the gold items and the audit items."""
    src = {}
    for cid, _, _ in EXAMPLES:
        for k, name in (("cam", f"{cid}_cam.jpg"), ("bev", f"{cid}_bev.png")):
            src[img_urls(cid)[k]] = DOC / "candidates" / name
    for r in json.load(open(DOC / "gold_chosen.json")):
        for k, name in (("cam", f"{r['id']}_cam.jpg"), ("bev", f"{r['id']}_bev.png")):
            src[img_urls(r["id"])[k]] = DOC / "gold" / name
    for i in audit_ids:
        for k, name in (("cam", f"{i}_cam.jpg"), ("bev", f"{i}_bev.png")):
            src[img_urls(i)[k]] = audit_dir / name
    return src


def payload(audit_ids: list) -> dict:
    """Page data. The gold key is the hashed one of the offline sheet (answers as confirmed in gold/CONFIRMED.md)."""
    examples = [{"id": cid, **img_urls(cid), "answer": ans, "reason": why, "d": EXAMPLE_D[cid]} for cid, ans, why in EXAMPLES]
    gold = [{"id": r["id"], **img_urls(r["id"]), "h": gold_hash(r["id"], r["proposed"])} for r in json.load(open(DOC / "gold_chosen.json"))]
    audit = [{"id": i, **img_urls(i)} for i in audit_ids]
    return {"sheet_id": SHEET_VERSION + "-audit-artifact", "gate_min": GATE_MIN, "salt": SALT, "answers": list(ANSWERS), "gloss": GLOSS,
            "examples": examples, "gold": gold, "audit": audit, "rubric": rubric_html(), "collection": COLLECTION}


def build(out: Path, key_path: Path, audit_dir: Path) -> dict:
    audit_ids = list(json.load(open(key_path))["items"])          # same ids, same order as the offline sheet; never resampled
    src = sources(audit_ids, audit_dir)
    page = TEMPLATE.read_text()
    assert page.count("/*__DATA__*/null") == 1
    page = page.replace("/*__DATA__*/null", json.dumps(payload(audit_ids), ensure_ascii=False).replace("</", "<\\/"))
    (out / "img").mkdir(parents=True, exist_ok=True)
    for pub, s in src.items():
        shutil.copyfile(s, out / pub)
    (out / "index.html").write_text(page)
    paths = sorted(src)
    batches = [paths[k:k + BATCH] for k in range(0, len(paths), BATCH)]
    total = sum((out / p).stat().st_size for p in paths) + (out / "index.html").stat().st_size
    plan = {"page": "index.html", "capabilities": CAPABILITIES, "n_files": len(paths) + 1, "total_bytes": total, "batches": batches}
    (out / "publish_plan.json").write_text(json.dumps(plan))
    print(out / "index.html", f"page {(out / 'index.html').stat().st_size / 1e3:.0f} kB,", len(paths), "images,", f"{total / 1e6:.1f} MB total,", len(batches), "batches;",
          len(audit_ids), "audit,", len(payload(audit_ids)["gold"]), "gold,", len(EXAMPLES), "examples")
    return plan


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=["build"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--key", default=None, help="audit_key.json (default: $IQ1M_DATA/labels/motion_v5/sheet/audit_key.json)")
    ap.add_argument("--images", default=None, help="audit images folder (default: $IQ1M_DATA/labels/motion_v5/images)")
    a = ap.parse_args()
    from iq1m_paths import DATA
    base = Path(DATA) / "labels/motion_v5"
    build(Path(a.out), Path(a.key) if a.key else base / "sheet/audit_key.json", Path(a.images) if a.images else base / "images")


if __name__ == "__main__":
    main()
