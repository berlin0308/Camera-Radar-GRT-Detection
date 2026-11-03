"""Which object classes are in our data? (10/16, for the Oshkosh class question.) Grounding DINO base with a wide
open-vocabulary prompt on the staged OpenBox pilot frames (detect/openbox_pilot.py stage); counts per class, frames
with >= 1, and range from the staged LiDAR points inside the 2D box. No SAM2, no 3D boxes: a census, not a teacher.

  IQ1M_DATA=.../data_s4 envs/openbox/bin/python detect/openbox_classes.py --device cuda:3
"""
import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from detect.openbox_pilot import STAGE  # noqa: E402
from iq1m_paths import DATA  # noqa: E402

VOCAB = ["person", "car", "truck", "bus", "bicycle", "motorcycle", "scooter", "stroller", "dog", "traffic cone", "barrier",
         "bollard", "pole", "construction vehicle", "trailer", "dumpster", "fire hydrant", "sign", "bench", "tree"]
PROMPT = " . ".join(VOCAB) + " ."


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--trace", default="outdoor/fifth")
    p.add_argument("--device", default="cuda:3")
    p.add_argument("--thr", type=float, default=0.35)
    args = p.parse_args()
    from PIL import Image  # noqa: PLC0415
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor  # noqa: PLC0415
    proc = AutoProcessor.from_pretrained("IDEA-Research/grounding-dino-base")
    gd = AutoModelForZeroShotObjectDetection.from_pretrained("IDEA-Research/grounding-dino-base").to(args.device).eval()
    sd = STAGE / args.trace
    rows = json.load(open(sd / "rows.json"))["rows"]
    n, frames, rng, preview = Counter(), defaultdict(set), defaultdict(list), {}
    out_dir = DATA / "results/det3d/openbox_classes"
    out_dir.mkdir(parents=True, exist_ok=True)
    for row in rows:
        f = sd / f"{row:05d}.npz"
        if not f.exists():
            continue
        z = np.load(f)
        pts, uv, ok = z["pts"], z["uv"], z["ok"]
        r = np.hypot(pts[:, 0], pts[:, 1])
        img = cv2.cvtColor(cv2.imread(str(sd / f"{row:05d}.jpg")), cv2.COLOR_BGR2RGB)
        inputs = proc(images=Image.fromarray(img), text=PROMPT, return_tensors="pt").to(args.device)
        with torch.no_grad():
            res = proc.post_process_grounded_object_detection(gd(**inputs), inputs.input_ids, threshold=args.thr, text_threshold=0.25,
                                                              target_sizes=[img.shape[:2]])[0]
        labels = res.get("text_labels", res.get("labels"))
        for lab, s, b in zip(labels, res["scores"].cpu().numpy(), res["boxes"].cpu().numpy()):
            cls = next((v for v in VOCAB if v in str(lab)), None)   # DINO may glue neighbouring words together
            if cls is None:
                continue
            n[cls] += 1; frames[cls].add(row)
            x0, y0, x1, y1 = b
            m = ok & (uv[:, 0] >= x0) & (uv[:, 0] <= x1) & (uv[:, 1] >= y0) & (uv[:, 1] <= y1)
            if m.sum() >= 3:
                rng[cls].append(float(np.percentile(r[m], 10)))
            if cls not in preview or len(preview[cls]) < 4:
                x0, y0, x1, y1 = map(int, b)
                crop = img[max(0, y0 - 40):y1 + 40, max(0, x0 - 40):x1 + 40].copy()
                preview.setdefault(cls, []).append((float(s), row, crop))
    tab = ["| class | boxes | frames with ≥ 1 (of %d) | median range m | ≥ 10 m |" % len(rows), "|---|---|---|---|---|"]
    for cls in VOCAB:
        rr = np.array(rng[cls])
        tab.append(f"| {cls} | {n[cls]} | {len(frames[cls])} | {np.median(rr) if len(rr) else float('nan'):.1f} | {(rr >= 10).sum() if len(rr) else 0} |")
    (out_dir / "counts.md").write_text(f"# Open-vocabulary census, `{args.trace}` pilot rows, Grounding DINO base, box score ≥ {args.thr}\n\n" + "\n".join(tab) + "\n")
    print("\n".join(tab))
    for cls, crops in preview.items():
        for k, (s, row, crop) in enumerate(crops):
            if crop.size:
                cv2.imwrite(str(out_dir / f"{cls.replace(' ', '_')}_{k}_row{row}_{s:.2f}.jpg"), cv2.cvtColor(crop, cv2.COLOR_RGB2BGR))
    print("OBCLASS_DONE ->", out_dir)


if __name__ == "__main__":
    main()
