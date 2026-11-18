"""Promo grid video in the style of the GRT project video: 3 x 3 or 3 x 4 time-synced tiles in one 1920 x 1080 mp4 (H.264, yuv420p, 30 fps, 10 s).

Segments: eval/demo_clips/promo.yaml (data root: promo_prep.PROMO, IQ1M_DATA). Every tile is drawn from its source at the same output time t (the latest source
frame at or before t, as the per-view clips), cropped to the tile's aspect on the dark background (never stretched), with a short caption. Tiles:
  info            title, capture, condition, frame counters (radar / LiDAR / camera index at t), the demo-only and nominal-size notes
  camera          raw fisheye video; "brightened" = the det-gt-rw-A display gamma (batch B: the same rule on the window's grey level)
  camera + boxes  the camera with one model's detections (dashed: magenta pedestrian, yellow vehicle; nominal sizes), no labels
  LiDAR BEV       clean single-frame LiDAR in GRT's height band (the GT export), white
  radar spectrum  the frozen RA chain, each range's median over azimuth removed (display only), radar red ramp
  GRT occupancy   GRT occ2d probability above its operating threshold (logit -4.0), radar red ramp
  CFAR points     single-frame CFAR-CASO detections, radar red
  <model> BEV     the model's own occupancy channel (above logit -3.5, display only) with its detections
Models (Po-Lin, 2026-11-17): "C+R-GRT" = the decoder-token model (v5 extra 1, cr_tok); "C+R-CFAR" = the 1-frame CFAR model (cr_cfar_1); "C" = camera only;
fold fifth seed 0 checkpoints, demo-only forwards (eval/demo_clips/v5_demo_det.py), thresholds and NMS from fifth validation.

  IQ1M_DATA=$CAPSTONE_ROOT/data_s4/realworld_v4/explore/promo_root python eval/demo_clips/promo.py [--only P1] [--grids 3x3 3x4]
"""
import os

os.environ.setdefault("OPENCV_NUM_THREADS", "1")

import argparse  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from datetime import datetime  # noqa: E402
from multiprocessing import get_context  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import demo_clips as D  # noqa: E402
import promo_prep as PP  # noqa: E402

OUT = D.OUT / "promo"
BG = (11, 12, 15)
GAP = 2
CROP_W = {"P1": 960, "P2": 960, "P3": 1120, "P4": 1120, "F1": 1120, "F2": 960, "F3": 960, "F4": 1120, "F5": 1120,
          "F6": 1120, "F7": 960, "F8": 960, "F9": 1120}        # BEV window width in BEV-frame pixels (40.2 px/m), per segment; ego at the bottom centre
MODEL = {"c": "C", "cr_tok": "C+R-GRT", "cr_cfar_1": "C+R-CFAR", "c_l": "C+L", "r_grt": "R-GRT", "r_cfar_1": "R-CFAR"}
SBEV = ("c", "cr_tok", "cr_cfar_1", "c_l")                     # Simple-BEV models (own occupancy channel, nominal box sizes); r_*: radar-only heads
MODEL_KEY = "C = camera only;  C+R-GRT = camera + GRT radar tokens;  C+R-CFAR = camera + CFAR radar points"
PROJECT = "MSCV Capstone: GRT radar fusion for adverse driving"
CARD_S = 2.0                                                   # title and end card length of the final cut
VEH_STYLE = os.environ.get("PROMO_VEH_STYLE", "box")           # "box" (nominal footprint) or "marker" (centre ring): display only, same detections
MODEL_COL = {"c": "#1D68FF", "cr_tok": "#8B4DC3", "cr_cfar_1": "#8B4DC3", "c_l": "#5996D6"}   # eval/style.py: camera blue, radar + camera purple, C+L


def hexrgb(h: str) -> np.ndarray:
    return np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)], np.float64)


def ramp(top: str) -> np.ndarray:
    """256 x 3 uint8: near-black -> the colour -> a light tint of it (the radar red family when top = eval/style.py R)."""
    c = hexrgb(top)
    k = np.array([[14, 15, 18], c * 0.35, c, c + (255 - c) * 0.65])
    x = np.linspace(0, 1, 256)
    out = np.stack([np.interp(x, [0, 0.3, 0.7, 1.0], k[:, i]) for i in range(3)], 1)
    return np.clip(out, 0, 255).astype(np.uint8)


RED = ramp("#F0505A")
RA_FLOOR = 15                     # RA tile: levels above each range's median that stay dark (15 levels = 2.8 dB), display only
RED_RGB = tuple(int(v) for v in hexrgb("#F0505A"))

GRIDS = {"3x3": (3, 3, ["info", "ra", "grt", "cam_lift", "lidar", "cfar", "cam_det:cr_tok", "bev_det:cr_tok", "bev_det:c"]),
         "3x4": (3, 4, ["info", "cam_raw", "ra", "grt", "cam_lift", "lidar", "cfar", "bev_det:cr_cfar_1", "cam_det:c", "cam_det:cr_tok", "bev_det:c",
                        "bev_det:cr_tok"]),
         # Po-Lin's final layout (2026-11-17): rows = camera / CFAR / GRT families, columns = sensor view, single sensor, fusion, LiDAR reference
         "final": (3, 4, ["info", "cam_det:c", "bev_det:c", "lidar",
                          "ra", "rbev_det:r_cfar_1", "bev_det:cr_cfar_1", "bev_feat:c_l",
                          "grt_front", "rbev_det:r_grt", "bev_det:cr_tok", "gt"])}
FINAL_CAPTION = {"cam_det:c": "C", "bev_det:c": "C (BEV)", "lidar": "L", "ra": "R (range x azimuth)", "rbev_det:r_cfar_1": "R-CFAR",
                 "bev_det:cr_cfar_1": "C+R-CFAR", "bev_feat:c_l": "C+L", "grt_front": "R-GRT (front view)", "rbev_det:r_grt": "R-GRT",
                 "bev_det:cr_tok": "C+R-GRT", "gt": "GT"}
FINAL_KEY = "Boxes: model predictions; GT: labels. C camera, L LiDAR, R radar. Demo only; C / C+L / C+R box sizes nominal"


def caption(tile: str, lifted: bool, grid: str = "", gt: bool = False) -> str:
    if grid == "final":
        return FINAL_CAPTION.get(tile, "")
    if tile == "lidar" and gt:
        return "LiDAR BEV + GT"
    kind, _, col = tile.partition(":")
    return {"info": "", "cam_raw": "Camera, as recorded", "cam_lift": "Camera (brightened)" if lifted else "Camera",
            "lidar": "LiDAR BEV", "ra": "Radar spectrum (range x azimuth)", "grt": "Radar occupancy (GRT)", "cfar": "Radar points (CFAR)",
            "cam_det": f"{MODEL.get(col, col)} detections", "bev_det": f"{MODEL.get(col, col)} BEV + detections"}[kind]


class Seg:
    """Per-process sources of one promo segment."""

    def __init__(self, s: dict) -> None:
        import cv2
        self.s, self.trace = s, s["trace"]
        self.T = s["t0"] + np.arange(int(round((s["t1"] - s["t0"]) * D.FPS))) / D.FPS
        self.fan = D.Fan()
        self.base = self.fan.base(False, False)
        self.base_fov = self.fan.base(True, False)
        gt = D.DATA / "cache/lidar_bev/clean" / self.trace
        self.gt_ts, self.occ = np.load(gt / "ts.npy"), np.load(gt / "occ.npy", mmap_mode="r")
        rb = D.DATA / "cache/radar_bev/clean" / self.trace
        self.grt_ts, self.prob = np.load(rb / "ts.npy"), np.load(rb / "prob.npy", mmap_mode="r")
        r = np.load(D.WORK / s["name"] / "radar.npz")
        self.r_ts, self.r_frames, self.cfar, self.ra = r["ts"], r["frames"], r["cfar"], r["ra"]
        cdir = D.DATA / "iq1m" / self.trace / "camera"
        self.cts = np.fromfile(cdir / "ts", "f8")
        self.cap = cv2.VideoCapture(str(cdir / "video.avi"))
        self.cam_idx = D.hold(self.cts, self.T)
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, int(self.cam_idx[0]))
        self.pos, self.frame = int(self.cam_idx[0]) - 1, None
        self.gamma = self._gamma()
        self.lidar_h = self._lidar_h()
        tag = self.trace.replace("/", "__")
        self.dets = {c: D.Dets(self.trace, c, self.lidar_h) for c in MODEL if (D.DET_STORE / "det" / c / f"{tag}.npz").exists()}
        self.occ5 = {c: np.load(D.DET_STORE / "occ" / c / f"{tag}.npz") for c in SBEV if (D.DET_STORE / "occ" / c / f"{tag}.npz").exists()}
        ff = D.DET_STORE / "feat/c_l" / f"{tag}.npz"
        self.feat = np.load(ff) if ff.exists() else None             # C+L's BEV feature map (promo_extra.stage_cl_feat), Cartesian 0.1 m grid
        u, v = self.fan.pix % D.W, self.fan.pix // D.W
        X, Y = (u - D.APEX[0]) / D.PPM, (D.APEX[1] - v) / D.PPM
        self.cix, self.ciz = np.floor((X + 19.2) / 0.1).astype(int), np.floor(Y / 0.1).astype(int)
        self.cok = (self.cix >= 0) & (self.cix < 384) & (self.ciz >= 0) & (self.ciz < 224)
        g3 = D.DATA / "cache/grt3d_depth" / self.trace
        self.depth = (np.load(g3 / "ts.npy"), np.load(g3 / "depth.npy")) if (g3 / "ts.npy").exists() else None
        lts = np.fromfile(D.DATA / "iq1m" / self.trace / "lidar/ts", "f8")
        self.lidar_raw_ts = lts
        self.cache = {}
        final_a = s["batch"] == "A" and s["id"].startswith("F")            # batch A final cuts: det-gt-rw-A-v1, strict like batch B
        self.gt = D.Boxes(self.trace, s["t0"], s["t1"], strict=True) if s["batch"] == "B" or final_a else None   # label frames only
        from detect import gt_views as V
        from detect.camera_labels import LabelCamera
        self.V, self.cam = V, LabelCamera()

    def _gamma(self) -> float:
        if self.s["batch"] == "A":
            return float(json.load(open(D.DATA / "labels/det_gt/work/rows.json"))["gamma"].get(self.trace, 1.0))
        return D.clip_gamma({"root": D.DATA, "trace": self.trace, "t0": self.s["t0"], "t1": self.s["t1"]})

    def _lidar_h(self) -> float:
        """Batch A: the label stage's LiDAR height. Batch B (no stage): the 5th percentile of -z of the middle scan's points 3-10 m ahead (the ground)."""
        f = D.DATA / "cache/det3d/openbox_pilot_in" / self.trace / "rows.json"
        if not f.exists():
            f = D.RW_B / "cache/det3d/openbox_pilot_in" / self.trace / "rows.json"   # batch B's label stage
        if f.exists():
            return float(json.load(open(f))["lidar_height_m"])
        import detect.iq1m_lidar as IL
        IL.DATA = D.DATA
        lf = IL.LidarFrames(self.trace, with_rfl=False)
        p = lf.points(int(np.clip(np.searchsorted(lf.ts, self.T[len(self.T) // 2]), 0, len(lf) - 1)))
        m = (p[:, 0] > 3) & (p[:, 0] < 10) & (np.abs(p[:, 1]) < 3)
        return float(-np.percentile(p[m, 2], 5))

    def camera(self, k: int) -> np.ndarray:
        """RGB camera frame at output frame k (sequential reads)."""
        import cv2
        ci = int(self.cam_idx[k])
        while self.pos < ci:
            ok, fr = self.cap.read()
            if not ok:
                raise RuntimeError(f"{self.trace}: camera frame {self.pos + 1} unreadable")
            self.pos += 1
            self.frame = fr
        return cv2.cvtColor(self.frame, cv2.COLOR_BGR2RGB)

    def lifted(self, img: np.ndarray) -> np.ndarray:
        if self.gamma == 1.0:
            return img
        lut = np.clip(255.0 * (np.arange(256) / 255.0) ** self.gamma, 0, 255).astype(np.uint8)
        return lut[img]

    def cam_dets(self, img: np.ndarray, col: str, t: float, k: int) -> np.ndarray:
        """Detections of the same 5 Hz row the model's BEV tile holds at output frame k, moved to the camera time t."""
        img = img.copy()
        ts = self.occ5[col]["ts"]
        row_t = float(ts[int(D.hold(ts, np.array([self.T[k]]))[0])])
        for b in self.dets[col].at(t, row_t):
            c = D.DET_PED if b["group"] == "vru" else D.DET_VEH
            if b["group"] == "vehicle" and VEH_STYLE == "marker":
                uv, ok = self.cam.pixels(np.array([[b["x"], b["y"], -self.lidar_h + h] for h in (0.0, 0.75, 1.5)]))
                if ok.all():
                    import cv2
                    u, v = uv[1]
                    rad = max(8, int(abs(uv[2, 1] - uv[0, 1]) / 2))
                    cv2.circle(img, (int(u), int(v)), rad, c, 4, cv2.LINE_AA)
                    cv2.circle(img, (int(u), int(v)), 5, c, -1, cv2.LINE_AA)
                continue
            for ln in self.V.box_polylines(self.cam, b):
                D.dashed(img, ln, c, 4, False, 18.0, 10.0)
        return img

    def bev(self, kind: str, k: int, col: str = "") -> np.ndarray:
        """Full 1920 x 1080 BEV frame of a source at output frame k (cached per source frame)."""
        import cv2
        t = self.T[k]
        fan = self.fan
        if kind == "lidar":
            i = int(D.hold(self.gt_ts, np.array([t]))[0])
        elif kind == "grt":
            i = int(D.hold(self.grt_ts, np.array([t]))[0])
        elif kind in ("cfar", "ra"):
            i = int(D.hold(self.r_ts, np.array([t]))[0])
        elif kind == "bev_feat":
            i = int(D.hold(self.feat["ts"], np.array([t]))[0])
        elif kind == "rbev_det":                                 # the head's 5 Hz row: its input map at that row, and its detections
            i = int(D.hold(self.dets[col].rts, np.array([t]))[0])
        else:
            i = int(D.hold(self.occ5[col]["ts"], np.array([t]))[0])
        key = (kind, col, i)
        if key in self.cache:
            return self.cache[key]
        if kind == "bev_feat":                                   # PCA of the 128 feature channels as RGB, inside the model's Cartesian grid
            img = self.base.copy()
            pca = self.feat["pca"][i]
            rgb = np.zeros((len(self.fan.pix), 3), np.uint8)
            rgb[self.cok] = pca[self.ciz[self.cok], self.cix[self.cok]]
            out_fov = (self.fan.az < D.FOV[0]) | (self.fan.az > D.FOV[1])          # LiDAR-only cells outside the camera view: dimmed (display only)
            rgb[out_fov] = (rgb[out_fov] * 0.35).astype(np.uint8)
            fan.paint(img, rgb, self.cok)
            for b in self.dets[col].at(float(self.feat["ts"][i])):
                c = D.DET_PED if b["group"] == "vru" else D.DET_VEH
                D.dashed(img, D.box_corners_bev(b), (255, 255, 255), 6, True, 12.0, 7.0)
                D.dashed(img, D.box_corners_bev(b), c, 4, True, 12.0, 7.0)
            self.cache = {kk: vv for kk, vv in self.cache.items() if kk[0] != kind or kk[1] != col}
            self.cache[key] = img
            return img
        if kind == "rbev_det":
            img = self.base.copy()
            rt = float(self.dets[col].rts[i])
            if col == "r_grt":
                j = int(np.argmin(np.abs(self.grt_ts - rt)))
                p = np.clip(np.asarray(self.prob[j], np.float64) / 255.0, 1e-6, 1 - 1e-6)
                v = D.logit_heat(np.log(p / (1 - p)), D.opoint("rgrt_CR"))[fan.j, fan.ir]
                fan.paint(img, RED[(60 + 195 * v).astype(np.uint8)], v > 0)
            else:
                j = int(np.argmin(np.abs(self.r_ts - rt)))
                g = np.unpackbits(self.cfar[j], axis=-1, count=D.N_RNG).astype(bool)
                g = cv2.dilate(g.astype(np.uint8), np.ones((4, 4), np.uint8)) > 0
                m = g[fan.j, fan.ir]
                fan.paint(img, np.broadcast_to(np.array(RED_RGB, np.uint8), (len(m), 3)), m)
            for b in self.dets[col].at(rt):
                c = D.DET_PED if b["group"] == "vru" else D.DET_VEH
                D.dashed(img, D.box_corners_bev(b), c, 4, True, 12.0, 7.0)
            self.cache = {kk: vv for kk, vv in self.cache.items() if kk[0] != kind or kk[1] != col}
            self.cache[key] = img
            return img
        if kind == "bev_det":
            img = self.base_fov.copy()
        else:
            img = self.base.copy()
        if kind == "lidar":
            g = np.unpackbits(np.asarray(self.occ[i]), axis=-1, count=D.N_RNG).astype(bool)
            g = cv2.dilate(g.astype(np.uint8), np.ones((2, 2), np.uint8)) > 0
            m = g[fan.j, fan.ir]
            fan.paint(img, np.broadcast_to(np.array((235, 235, 235), np.uint8), (len(m), 3)), m)
        elif kind == "grt":
            p = np.clip(np.asarray(self.prob[i], np.float64) / 255.0, 1e-6, 1 - 1e-6)
            v = D.logit_heat(np.log(p / (1 - p)), D.opoint("rgrt_CR"))[fan.j, fan.ir]
            fan.paint(img, RED[(60 + 195 * v).astype(np.uint8)], v > 0)
        elif kind == "cfar":
            g = np.unpackbits(self.cfar[i], axis=-1, count=D.N_RNG).astype(bool)
            g = cv2.dilate(g.astype(np.uint8), np.ones((4, 4), np.uint8)) > 0
            m = g[fan.j, fan.ir]
            fan.paint(img, np.broadcast_to(np.array(RED_RGB, np.uint8), (len(m), 3)), m)
        elif kind == "ra":
            from bev.ra_to_bev import to_polar
            x = self.ra[i]
            d = x.astype(np.float64) - np.median(x, axis=0, keepdims=True)
            v = to_polar(np.rint(255 * np.clip((d - RA_FLOOR) / (D.RA_CONTRAST_LEVELS - RA_FLOOR), 0, 1)).astype(np.uint8))[fan.j, fan.ir]
            fan.paint(img, RED[(255 * v).astype(np.uint8)], np.ones(len(v), bool))
        else:
            from scoreboard.defs import FOV_COLS
            lg = np.full((D.N_AZ, D.N_RNG), -99.0)
            lg[FOV_COLS] = self.occ5[col]["levels"][i].astype(np.float64) * 0.1 - 10.0 + 0.05
            v = D.logit_heat(lg, D.V5_OCC_THR)[fan.j, fan.ir]
            fan.paint(img, ramp(MODEL_COL[col])[(60 + 195 * v).astype(np.uint8)], v > 0)
            for b in self.dets[col].at(float(self.occ5[col]["ts"][i])):
                c = D.DET_PED if b["group"] == "vru" else D.DET_VEH
                if b["group"] == "vehicle" and VEH_STYLE == "marker":
                    u, v = D.APEX[0] - b["y"] * D.PPM, D.APEX[1] - b["x"] * D.PPM
                    cv2.circle(img, (int(u), int(v)), 26, c, 4, cv2.LINE_AA)
                    cv2.circle(img, (int(u), int(v)), 6, c, -1, cv2.LINE_AA)
                    continue
                D.dashed(img, D.box_corners_bev(b), c, 4, True, 12.0, 7.0)
        self.cache = {kk: vv for kk, vv in self.cache.items() if kk[0] != kind or kk[1] != col}
        self.cache[key] = img
        return img


def front_view(seg: "Seg", k: int, tw: int, th: int) -> np.ndarray:
    """GRT base's first-return depth (elevation x azimuth, nrdk's image convention), the camera FOV columns, resized to the tile; radar red, near = bright."""
    import cv2
    ts, dep = seg.depth
    d = dep[int(D.hold(ts, np.array([seg.T[k]]))[0])].astype(np.float64)
    naz = d.shape[1]
    az = -90 + 180 * np.arange(naz) / (naz - 1)
    d = d[:, (az >= D.FOV[0]) & (az <= D.FOV[1])]
    v = np.where(d > 0, np.clip(1.0 - d / 64.0, 0, 1), 0.0)           # 3D range bin (64, 4 native bins each) -> intensity, near = bright; 0 = no return
    img = RED[(40 + 215 * v).astype(np.uint8)]
    img[d == 0] = BG
    return cv2.resize(img, (tw, th), interpolation=cv2.INTER_NEAREST)


def gt_pending(tw: int, th: int) -> np.ndarray:
    from PIL import Image, ImageDraw, ImageFont
    im = Image.new("RGB", (tw, th), (20, 21, 26))
    d = ImageDraw.Draw(im)
    f = ImageFont.truetype(D.FONT, 22)
    for i, line in enumerate(("Batch B labels", "(det-gt-rw-B-v1)", "not frozen yet")):
        w = d.textlength(line, font=f)
        d.text(((tw - w) / 2, th / 2 - 45 + 32 * i), line, font=f, fill=(150, 156, 166))
    return np.asarray(im)


def fit(img: np.ndarray, tw: int, th: int, bev: bool, crop_w: int) -> np.ndarray:
    """Crop to the tile's aspect (BEV: a window around the ego at the bottom centre; camera: centred), then resize; never stretched."""
    import cv2
    if bev:
        h = crop_w * 9 // 16
        w = int(round(h * tw / th))
        x0, y0 = D.APEX[0] - w // 2, D.APEX[1] + 10 - h
        img = img[y0:y0 + h, x0:x0 + w]
    else:
        H, W = img.shape[:2]
        w = min(W, int(round(H * tw / th)))
        h = int(round(w * th / tw))
        img = img[(H - h) // 2:(H - h) // 2 + h, (W - w) // 2:(W - w) // 2 + w]
    return cv2.resize(img, (tw, th), interpolation=cv2.INTER_AREA)


def render(task) -> str:
    s, grid = task
    import cv2
    from PIL import Image, ImageDraw, ImageFont
    os.nice(19)
    cv2.setNumThreads(1)
    rows, cols, tiles = GRIDS[grid]
    final = s["id"].startswith("F")
    odir = OUT / "final" if final else OUT
    odir.mkdir(parents=True, exist_ok=True)
    out = odir / f"{s['name']}_{'3x4' if grid == 'final' else grid}{'' if VEH_STYLE == 'box' else '_' + VEH_STYLE}.mp4"
    if out.exists():
        return f"{out}: exists"
    seg = Seg(s)
    if seg.gt is not None:
        s["gt_cov"] = (seg.gt.n_labelled, seg.gt.n_display)
        s["gt_version"] = seg.gt.version
    tw, th = (D.W - GAP * (cols - 1)) // cols, (D.H - GAP * (rows - 1)) // rows
    f_cap = ImageFont.truetype(D.FONT_B, 22)
    f_title, f_txt, f_mono = ImageFont.truetype(D.FONT_B, 30 if cols == 3 else 25), ImageFont.truetype(D.FONT, 18 if cols == 3 else 16), \
        ImageFont.truetype(D.FONT_M, 21 if cols == 3 else 18)
    lts = seg.lidar_raw_ts
    tmp = odir / f".{out.stem}.part.mp4"
    n_frames = len(seg.T)
    nc = int(round(CARD_S * D.FPS)) if final else 0
    enc = subprocess.Popen([D.ffmpeg(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{D.W}x{D.H}", "-r", str(D.FPS), "-i", "-",
                            "-frames:v", str(n_frames + 2 * nc), "-c:v", "libx264", "-profile:v", "high", "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "medium",
                            "-threads", "2", "-movflags", "+faststart", str(tmp)], stdin=subprocess.PIPE)
    start = time.perf_counter()
    for j in range(nc):
        enc.stdin.write(card(s, "title", j, nc).tobytes())
    for k in range(n_frames):
        t = seg.T[k]
        cam = seg.camera(k)
        canvas = np.full((D.H, D.W, 3), BG, np.uint8)
        caps, notes = [], []
        for n, tile in enumerate(tiles):
            r, c = divmod(n, cols)
            x0, y0 = c * (tw + GAP), r * (th + GAP)
            kind, _, col = tile.partition(":")
            if kind == "info":
                caps.append(None)
                continue
            if kind == "cam_raw":
                im = fit(cam, tw, th, False, 0)
            elif kind == "cam_lift":
                im = fit(seg.lifted(cam), tw, th, False, 0)
            elif kind == "grt_front":
                im = front_view(seg, k, tw, th)
            elif kind == "gt" or (kind == "lidar" and seg.gt is not None and grid != "final"):
                if seg.gt is None:
                    im = fit(seg.bev("lidar", k), tw, th, True, CROP_W[s["id"]])
                else:                                            # LiDAR BEV + the frozen labels, only while the shown 5 Hz row is a label frame
                    base_img = seg.bev("lidar", k).copy()
                    gt_now = seg.gt.at(float(t))
                    D.draw_boxes_bev(base_img, gt_now or [])
                    im = fit(base_img, tw, th, True, CROP_W[s["id"]])
                    if gt_now is None:
                        notes.append((x0, y0, "no label on this frame"))
            elif kind == "cam_det":
                im = fit(seg.cam_dets(seg.lifted(cam), col, float(seg.cts[seg.cam_idx[k]]), k), tw, th, False, 0)
            else:
                im = fit(seg.bev(kind, k, col), tw, th, True, CROP_W[s["id"]])
            canvas[y0:y0 + th, x0:x0 + tw] = im
            caps.append((x0, y0, caption(tile, seg.gamma != 1.0, grid, seg.gt is not None)))
        pil = Image.fromarray(canvas)
        d = ImageDraw.Draw(pil, "RGBA")
        for cp in caps:
            if cp is None:
                continue
            x0, y0, txt = cp
            w = d.textlength(txt, font=f_cap)
            d.rectangle([x0, y0, x0 + w + 20, y0 + 34], fill=(0, 0, 0, 150))
            d.text((x0 + 10, y0 + 5), txt, font=f_cap, fill=(255, 255, 255))
        for x0, y0, txt in notes:
            w = d.textlength(txt, font=f_txt)
            d.rectangle([x0 + tw - w - 24, y0 + th - 34, x0 + tw - 4, y0 + th - 6], fill=(0, 0, 0, 170))
            d.text((x0 + tw - w - 14, y0 + th - 31), txt, font=f_txt, fill=(220, 222, 228))
        # info tile (top left)
        x0, y0 = 0, 0
        cond = s["condition"].capitalize()
        lines = [("Camera + radar fusion", f_title, (255, 255, 255)),
                 (f"{cond}, batch {s['batch']}, {datetime.fromtimestamp(t, D.TZ):%Y-%m-%d %H:%M:%S %Z}", f_txt, (200, 205, 212))]
        if seg.gt is not None:
            lines.append((f"GT: {seg.gt.version}, {seg.gt.n_labelled} of {seg.gt.n_display} frames labelled", f_txt, (200, 205, 212)))
        y = y0 + 16
        for txt, f, col in lines:
            d.text((x0 + 22, y), txt, font=f, fill=col)
            y += 42 if f is f_title else 26
        y += 6
        ri = int(seg.r_frames[int(D.hold(seg.r_ts, np.array([t]))[0])])
        li = int(D.hold(lts, np.array([t]))[0])
        for lab, v in (("radar", ri), ("lidar", li), ("camera", int(seg.cam_idx[k]))):
            d.text((x0 + 22, y), f"{lab:<7}{v:06d}", font=f_mono, fill=(235, 235, 235))
            y += 26
        y += 10
        for sw, txt in ((D.DET_PED, "pedestrian"), (D.DET_VEH, "vehicle  (dashed: model detections)")):
            d.rectangle([x0 + 22, y + 5, x0 + 38, y + 21], outline=sw, width=3)
            d.text((x0 + 48, y), txt, font=f_txt, fill=(200, 205, 212))
            y += 26
        note = FINAL_KEY if grid == "final" else (MODEL_KEY + ". Demo only; box sizes nominal" if s["batch"] == "A" else
                                                  "C+R-GRT = camera + GRT radar tokens. Demo only; GT on label frames only; box sizes nominal")
        wrapped, line = [], ""
        for wd in note.split():
            if d.textlength(line + " " + wd, font=f_txt) > tw - 40:
                wrapped.append(line)
                line = wd
            else:
                line = (line + " " + wd).strip()
        wrapped.append(line)
        y = y0 + th - 14 - 22 * len(wrapped)
        for line in wrapped:
            d.text((x0 + 22, y), line, font=f_txt, fill=(160, 166, 175))
            y += 22
        frame = np.asarray(pil)
        enc.stdin.write(frame.tobytes())
        if k == int(round(s.get("still_s", (s["t1"] - s["t0"]) / 2) * D.FPS)):
            cv2.imwrite(str(odir / f"{out.stem}.png"), cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    for j in range(nc):
        enc.stdin.write(card(s, "end", j, nc).tobytes())
    enc.stdin.close()
    if enc.wait():
        raise RuntimeError(f"ffmpeg failed on {out}")
    os.replace(tmp, out)
    return f"{out}: {n_frames} + {2 * nc} card frames in {time.perf_counter() - start:.0f}s"


def card(s: dict, which: str, j: int, nc: int) -> np.ndarray:
    """A 2 s title or end card on the dark background; the text fades in over the first 0.4 s and out over the last 0.4 s."""
    from PIL import Image, ImageDraw, ImageFont
    f = int(0.4 * D.FPS)
    a = min(1.0, (j + 1) / f, (nc - j) / f)
    im = Image.new("RGB", (D.W, D.H), BG)
    d = ImageDraw.Draw(im)
    big, mid, small = ImageFont.truetype(D.FONT_B, 66), ImageFont.truetype(D.FONT, 32), ImageFont.truetype(D.FONT, 24)
    when = datetime.fromtimestamp(s["t0"], D.TZ)
    if which == "title":
        lines = [("Camera + radar at night", big, (255, 255, 255)), ("", small, None),
                 (f"{s['condition'].capitalize()}, {when:%Y-%m-%d %H:%M %Z}, red-rover rig (batch {s['batch']})", mid, (205, 210, 218)),
                 ("", small, None), (PROJECT, small, (150, 156, 166))]
    else:
        lines = [(PROJECT, ImageFont.truetype(D.FONT_B, 44), (255, 255, 255)), ("", small, None),
                 (("demo only  \u00b7  " + (f"GT: {s['gt_version']}, {s['gt_cov'][0]} of {s['gt_cov'][1]} frames labelled" if s.get("gt_cov") else "GT: batch A labels")
                   + "  \u00b7  box sizes nominal"), mid, (205, 210, 218)), ("", small, None),
                 ("C camera, L LiDAR, R radar; R-GRT = GRT radar foundation model; R-CFAR = classical CFAR points", small, (170, 176, 186)),
                 ("Fold fifth seed 0 checkpoints; thresholds and NMS from validation, not tuned on this footage.", small, (150, 156, 166)),
                 ("Simple-BEV starts from a nuScenes camera encoder (non-commercial terms): not for the Oshkosh deliverable.", small, (150, 156, 166))]
    hs = [(fn.getbbox("Ag")[3] + 14) for _, fn, _ in lines]
    y = (D.H - sum(hs)) // 2
    for (txt, fn, col), h in zip(lines, hs):
        if txt:
            w = d.textlength(txt, font=fn)
            d.text(((D.W - w) / 2, y), txt, font=fn, fill=tuple(int(BG[i] + (col[i] - BG[i]) * a) for i in range(3)))
        y += h
    return np.asarray(im)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--only", nargs="*")
    p.add_argument("--grids", nargs="*", default=list(GRIDS))
    p.add_argument("--jobs", type=int, default=3)
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    tasks = [(s, g) for s in PP.promo_segments() for g in a.grids if not a.only or s["id"] in a.only]
    for s, _ in tasks:
        s["name"] = f"{s['id']}_{s['slug']}"
    with get_context("spawn").Pool(a.jobs) as pool:
        for msg in pool.imap_unordered(render, tasks):
            print(msg, flush=True)
    print("PROMO DONE", flush=True)


if __name__ == "__main__":
    main()
