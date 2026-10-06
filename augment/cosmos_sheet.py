"""Contact sheet of a Cosmos / Wan trial: rows = input + each output video, columns = chosen frames.

  python augment/cosmos_sheet.py --inputs <dir with <clip>_rgb.mp4> --outputs <dir with <name>/*.mp4 or *.mp4>
      --clip church --frames 0 45 90 --out sheet.png
"""
import argparse
from pathlib import Path

import cv2
import numpy as np


def grab(path: Path, idx: list[int], size: tuple[int, int]) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    out = []
    for i in idx:
        cap.set(cv2.CAP_PROP_POS_FRAMES, min(i, max(n - 1, 0)))
        ok, f = cap.read()
        out.append(cv2.resize(f, size) if ok else np.zeros((size[1], size[0], 3), np.uint8))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", required=True)
    ap.add_argument("--outputs", required=True)
    ap.add_argument("--clip", default="church")
    ap.add_argument("--frames", type=int, nargs="+", default=[0, 45, 90])
    ap.add_argument("--width", type=int, default=480)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    size = (a.width, round(a.width * 704 / 1280))
    rows = [("input (fifth preview, fisheye crop)", Path(a.inputs) / f"{a.clip}_rgb.mp4")]
    for p in sorted(Path(a.outputs).rglob("*.mp4")):
        if a.clip in p.as_posix() and not any(k in p.name for k in ("_rgb", "_canny", "_control_", "_mask_")):
            rows.append((p.parent.name if p.parent.name != Path(a.outputs).name else p.stem, p))
    tiles = []
    for label, path in rows:
        frames = grab(path, a.frames, size)
        strip = np.hstack(frames)
        bar = np.full((28, strip.shape[1], 3), 20, np.uint8)
        cv2.putText(bar, f"{label}   frames {a.frames}", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(np.vstack([bar, strip]))
    sheet = np.vstack(tiles)
    cv2.imwrite(a.out, sheet)
    print(a.out, sheet.shape, "rows:", [r[0] for r in rows])


if __name__ == "__main__":
    main()
