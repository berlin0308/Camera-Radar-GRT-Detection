"""Contact sheet of promo-video candidates (batch A and B, curated 10 s windows): middle frame of the camera (display gamma when dark) and the raw LiDAR BEV.

Raw data only (data/iq1m/realworld, read only); no model. One PNG: $CAPSTONE_ROOT/demo_clips/promo/candidates.png (rank, window, reason per row).

  IQ1M_DATA=$CAPSTONE_ROOT/data python eval/demo_clips/promo_sheet.py
"""
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import demo_clips as D  # noqa: E402

OUT = D.OUT / "promo" / "candidates.png"
# (rank, capture, window, reason): ranked after looking at the frames, the label / detector counts of the curated index and the v5 demo detections
CANDIDATES = [
    (1, "2026-11-15.19-13-54", 1, "B night: rig low and still at the Chase intersection, cars cross close in front. Forwarded: C+R-GRT boxes the crossing cars in most frames, C drops them often. Promo P3."),
    (2, "2026-11-05.19-11-08", 44, "A night: people beside a passing lit bus, camera near-black. Forwarded: C+R-GRT boxes the people near the rig early on; the bus itself is missed. Promo P1."),
    (3, "2026-11-15.19-02-00", 0, "B night: two pedestrians walk at the rig across a lit crosswalk. Forwarded: C+R-GRT picks them up around t = 5 s, C does not; a few false boxes very close to the rig. Promo P2."),
    (4, "2026-11-05.19-11-08", 68, "A night crosswalk: people crossing under street lights, headlights behind. Rich LiDAR scene; forwarded (demo segment 05), not rendered as a grid."),
    (5, "2026-11-15.19-10-22", 0, "B night: Chase corner, parked cars close, pedestrians crossing at ~8 s. Forwarded: few detections from any model. Promo P4."),
    (6, "2026-11-05.19-11-08", 42, "A night: people and moving cars along the sidewalk and street (17 pedestrian, 15 vehicle labels). Not forwarded."),
    (7, "2026-11-15.19-19-42", 0, "B night: a pedestrian walks right past the rig at a corner crosswalk. Not forwarded."),
    (8, "2026-11-15.19-07-00", 0, "B night: two pedestrians ahead on a lit shopping street, SUV parked close. Not forwarded."),
    (9, "2026-10-29.16-12-38", 14, "A day contrast: crosswalk, people waiting and a car crossing (demo segment 01, forwarded)."),
    (10, "2026-11-15.19-26-49", 5, "B night: signalised intersection, crossing traffic far-mid; very dark (grey level 10). Not forwarded."),
]
TW, TH = 640, 360


def lidar_bev(cap: str, t: float, fan) -> np.ndarray:
    import detect.iq1m_lidar as IL
    IL.DATA = D.FULL_DATA
    lf = IL.LidarFrames(f"realworld/{cap}", with_rfl=False)
    i = int(np.clip(np.searchsorted(lf.ts, t), 0, len(lf) - 1))
    p = lf.points(i)
    m = (p[:, 2] >= -0.3) & (p[:, 2] <= 0.6) & (p[:, 0] > 0)
    r = np.hypot(p[m, 0], p[m, 1])
    az = -np.degrees(np.arctan2(p[m, 1], p[m, 0]))
    ok = r < D.RMAX
    grid = np.zeros((D.N_AZ, D.N_RNG), bool)
    grid[np.rint((az[ok] + 90) / 180 * (D.N_AZ - 1)).astype(int), (r[ok] / D.RES).astype(int)] = True
    import cv2
    g = cv2.dilate(grid.astype(np.uint8), np.ones((2, 2), np.uint8)) > 0
    img = fan.base(False, False)
    m = g[fan.j, fan.ir]
    fan.paint(img, np.broadcast_to(np.array((235, 235, 235), np.uint8), (len(m), 3)), m)
    w = 1120
    h = w * 9 // 16
    x0, y0 = D.APEX[0] - w // 2, D.APEX[1] + 10 - h
    return cv2.resize(img[y0:y0 + h, x0:x0 + w], (TW, TH), interpolation=cv2.INTER_AREA)


def camera(cap: str, t: float) -> tuple:
    import cv2
    cdir = D.FULL_DATA / "iq1m/realworld" / cap / "camera"
    cts = np.fromfile(cdir / "ts", "f8")
    v = cv2.VideoCapture(str(cdir / "video.avi"))
    v.set(cv2.CAP_PROP_POS_FRAMES, int(np.argmin(np.abs(cts - t))))
    ok, f = v.read()
    luma = float(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).mean())
    g = 1.0
    if luma < 60:
        from realworld.det_stage import gamma_for
        g = gamma_for(luma)
        f = np.clip(255.0 * (f / 255.0) ** g, 0, 255).astype(np.uint8)
    return cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2RGB), (TW, TH), interpolation=cv2.INTER_AREA), g


def main() -> None:
    import cv2
    from PIL import Image, ImageDraw, ImageFont
    win = {(r["capture"], int(r["window"])): r for r in csv.DictReader(open(D.CURATED))}
    fan = D.Fan()
    f_b, f_s = ImageFont.truetype(D.FONT_B, 30), ImageFont.truetype(D.FONT, 21)
    rows = []
    for rank, cap, w, why in CANDIDATES:
        r = win[(cap, w)]
        t = (float(r["t0"]) + float(r["t1"])) / 2
        cam, g = camera(cap, t)
        bev = lidar_bev(cap, t, fan)
        txt = Image.new("RGB", (TW, TH), (14, 15, 18))
        d = ImageDraw.Draw(txt)
        d.text((20, 18), f"#{rank}  batch {r['batch']}, {r['condition']}", font=f_b, fill=(255, 255, 255))
        d.text((20, 62), f"{cap}  window {w} ({w * 10}-{w * 10 + 10} s)", font=f_s, fill=(190, 195, 205))
        d.text((20, 92), f"kept {r['keep']} ({r['reason'] or 'ok'}), static {r['static']}, pitch {float(r['pitch']):.1f} deg", font=f_s, fill=(190, 195, 205))
        d.text((20, 122), f"camera detector: {r['n_person']} persons, {r['n_vehicle']} vehicles", font=f_s, fill=(190, 195, 205))
        d.text((20, 150), f"grey level {r['luma']}" + (f", shown with gamma {g:.2f}" if g != 1 else ""), font=f_s, fill=(190, 195, 205))
        y = 192
        words, line = why.split(), ""
        for wd in words:
            if d.textlength(line + " " + wd, font=f_s) > TW - 40:
                d.text((20, y), line, font=f_s, fill=(235, 235, 235))
                y, line = y + 28, wd
            else:
                line = (line + " " + wd).strip()
        d.text((20, y), line, font=f_s, fill=(235, 235, 235))
        rows.append(np.hstack([np.asarray(txt), cam, bev]))
        print(rank, cap, w, flush=True)
    sheet = np.vstack([np.vstack([r, np.full((6, r.shape[1], 3), 40, np.uint8)]) for r in rows])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(OUT), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
