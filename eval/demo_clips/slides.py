"""Composite clips for the 11/20 oral slides: one mp4 per beat with its panels already frame-synced (Google Slides cannot sync several videos).

From the rendered bare views of $CAPSTONE_ROOT/demo_clips/<segment>/ (eval/demo_clips/demo_clips.py), into $CAPSTONE_ROOT/demo_clips/slides/<segment>/:
  beat1.mp4                 the problem: camera_bare, copied unchanged
  beat2.mp4                 the truth: camera with labels (night: the brightened camera) | LiDAR BEV with labels
  beat3.mp4                 the comparison, camera: C detections | C+R-GRT detections (night: brightened camera), dashed model boxes + solid labels
  beat3_bev.mp4             the comparison, BEV: the v5 C map + detections | the v5 C+R-GRT map + detections
Layout: 1920 x 1080, 30 fps, H.264 yuv420p, exactly the 300 frames of the sources (panel k = source frame k of every input, so frame-synced). The top 140 px
stay black for the slide title. Two 944 x 531 panels, centred in the rest, a 2 px divider, and a small clock (t = s) at the bottom right; no other text.
BEV panels show a 16:9 window around the ego (bottom centre): 23.9 m wide x 13.4 m forward for segment 04, 27.9 x 15.7 m for 01.
A PNG of each beat at the segment's key frame (KEY_T) sits beside it.

  python eval/demo_clips/slides.py --jobs 4
"""
import os

os.environ.setdefault("OPENCV_NUM_THREADS", "1")

import argparse  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
from multiprocessing import get_context  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import demo_clips as D  # noqa: E402

SRC, OUT = D.OUT, D.OUT / "slides"
N, TOP = 300, 140
PW, PH = 944, 531
X0 = (8, 968)
Y0 = TOP + (D.H - TOP - PH) // 2
# BEV window per segment: crop_w x crop_w * 9 / 16 pixels of the BEV frame (40.2 px/m), ego at the bottom centre; the same window for every BEV panel of a segment
SEGMENTS = {"04_night_bus-and-people": {"cam_truth": "camera_lifted_boxes_bare", "cam_det": "camera_lifted_det_{}_bare", "key_t": 1.86, "crop_w": 960},
            "01_day_crosswalk-people-car": {"cam_truth": "camera_boxes_bare", "cam_det": "camera_det_{}_bare", "key_t": 4.25, "crop_w": 1120}}


def bev_crop(w: int) -> tuple:
    h = w * 9 // 16
    return D.APEX[0] - w // 2, D.APEX[1] + 10 - h, w, h


def beats(seg: str, cfg: dict) -> dict:
    out = {"beat2": [(cfg["cam_truth"], False), ("bev_lidar_boxes_bare", True)],
           "beat3": [(cfg["cam_det"].format("c"), False), (cfg["cam_det"].format("cr_grt"), False)],
           "beat3_bev": [("bev_v5_c_det_bare", True), ("bev_v5_cr_grt_det_bare", True)]}
    if seg.startswith("04"):        # Po-Lin 2026-11-18: beat 3 on the camera as recorded (not brightened), boxes kept, C+R-GRT = the token model (11/17 naming)
        out["beat3_raw"] = [("camera_det_c_bare", False), ("camera_det_cr_tok_bare", False)]
    return out


def read_all(path: Path) -> "cv2.VideoCapture":
    import cv2
    cap = cv2.VideoCapture(str(path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if n != N:
        raise ValueError(f"{path}: {n} frames, expected {N}")
    return cap


def panel(frame: np.ndarray, bev: bool, crop: tuple) -> np.ndarray:
    import cv2
    if bev:
        x, y, w, h = crop
        frame = frame[y:y + h, x:x + w]
    return cv2.resize(frame, (PW, PH), interpolation=cv2.INTER_AREA)


def render(task) -> str:
    seg, name, inputs, key_t, crop_w = task
    crop = bev_crop(crop_w)
    import cv2
    from PIL import Image, ImageDraw, ImageFont
    os.nice(19)
    cv2.setNumThreads(1)
    d = OUT / seg
    out = d / f"{name}.mp4"
    if out.exists():
        return f"{out}: exists"
    caps = [(read_all(SRC / seg / f"{v}.mp4"), bev) for v, bev in inputs]
    font = ImageFont.truetype(D.FONT_M, 24)
    tmp = d / f".{name}.part.mp4"
    enc = subprocess.Popen([D.ffmpeg(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{D.W}x{D.H}", "-r", str(D.FPS), "-i", "-",
                            "-frames:v", str(N), "-c:v", "libx264", "-profile:v", "high", "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "medium",
                            "-threads", "1", "-movflags", "+faststart", str(tmp)], stdin=subprocess.PIPE)
    key = int(round(key_t * D.FPS))
    for k in range(N):
        canvas = np.zeros((D.H, D.W, 3), np.uint8)
        for (cap, bev), x0 in zip(caps, X0):
            ok, fr = cap.read()
            if not ok:
                raise RuntimeError(f"{seg} {name}: frame {k} unreadable")
            canvas[Y0:Y0 + PH, x0:x0 + PW] = panel(fr, bev, crop)
        canvas[Y0:Y0 + PH, 959:961] = 110
        im = Image.fromarray(canvas)
        dr = ImageDraw.Draw(im)
        s = f"t = {k / D.FPS:5.2f} s"
        dr.text((D.W - 24 - dr.textlength(s, font=font), D.H - 44), s, font=font, fill=(200, 200, 200))
        frame = np.asarray(im)
        enc.stdin.write(frame.tobytes())
        if k == key:
            cv2.imwrite(str(d / f"{name}.png"), frame)
    enc.stdin.close()
    if enc.wait():
        raise RuntimeError(f"ffmpeg failed on {out}")
    os.replace(tmp, out)
    return f"{out}: {N} frames"


def main() -> None:
    import cv2
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--jobs", type=int, default=4)
    a = p.parse_args()
    tasks = []
    for seg, cfg in SEGMENTS.items():
        d = OUT / seg
        d.mkdir(parents=True, exist_ok=True)
        src = SRC / seg / "camera_bare.mp4"
        read_all(src)
        if not (d / "beat1.mp4").exists():
            shutil.copyfile(src, d / "beat1.mp4")
        cap = cv2.VideoCapture(str(src))
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(cfg["key_t"] * D.FPS)))
        ok, fr = cap.read()
        cv2.imwrite(str(d / "beat1.png"), fr)
        for name, inputs in beats(seg, cfg).items():
            tasks.append((seg, name, inputs, cfg["key_t"], cfg["crop_w"]))
    with get_context("spawn").Pool(a.jobs) as pool:
        for msg in pool.imap_unordered(render, tasks):
            print(msg, flush=True)
    print("SLIDES DONE", flush=True)


if __name__ == "__main__":
    main()
