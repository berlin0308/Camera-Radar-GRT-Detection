"""Label table for the radar reflection check (docs/explore/radar-reflection-check-prereg.md): one row per det-v1 near-VRU queue box that
Po-Lin labelled, joined to its candidate record. Reads labels and candidate metadata only; no radar, LiDAR or camera data.

  IQ1M_DATA=.../data_s4 python -m explore.radar_reflection.build_table --labels <dir of <id>.json from the review page's `labels` collection> \
      --out docs/explore/radar-reflection-check/labels.csv

Final-fold traces are refused (fusion.dev_split.refuse_final).
"""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from fusion.dev_split import refuse_final  # noqa: E402
from iq1m_paths import DATA  # noqa: E402

WORK = DATA / "labels/det_gt/work"
COLS = ["id", "label", "trace", "row", "platform", "source", "range", "az", "x", "y", "l", "w", "yaw", "e", "in_vehicle"]


def platform(trace: str) -> str:
    return {"outdoor": "handheld", "bike": "bike"}[trace.split("/")[0]]


def build(labels_dir: Path) -> list:
    queue = json.load(open(WORK / "queue.json"))["items"]
    key = json.load(open(WORK / "key.json"))["items"]
    rows = []
    for i in queue:
        f = labels_dir / f"{i}.json"
        lab = json.load(open(f)).get("label") if f.exists() else None
        if lab is None:
            continue
        b = key[i]
        refuse_final(b["trace"])
        rows.append({"id": i, "label": lab, "trace": b["trace"], "row": b["row"], "platform": platform(b["trace"]), "source": b["source"],
                     "range": round(b["range"], 4), "az": round(b["az"], 4), "x": round(b["x"], 4), "y": round(b["y"], 4), "l": round(b["l"], 4),
                     "w": round(b["w"], 4), "yaw": round(b["yaw"], 4), "e": round(b["e"], 4), "in_vehicle": int(b["in_vehicle"])})
    return rows


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--labels", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    rows = build(Path(a.labels))
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, COLS)
        w.writeheader()
        w.writerows(rows)
    from collections import Counter
    print(len(rows), dict(Counter(r["label"] for r in rows)), "sha256", hashlib.sha256(Path(a.out).read_bytes()).hexdigest()[:16])


if __name__ == "__main__":
    main()
