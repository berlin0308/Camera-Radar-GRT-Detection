"""Demo video material from Po-Lin's real captures (batch A): one H.264 mp4 per view, per 10 s segment, plus a PNG still.

Segments: eval/demo_clips/segments.yaml (curated 10 s windows). Output: $CAPSTONE_ROOT/demo_clips/<NN_condition_slug>/<view>[_bare].mp4
and .png (middle frame); labelled = title, clock, legend; _bare = the same pixels without text. Every mp4 of a segment covers the same
10 s of radar time at 30 fps; a source slower than 30 Hz shows its latest frame at or before each output time (held), and the
labelled version says the source rate.

Stages (run by eval/run_demo_clips.sh):
  radar   (envs/cfar, CPU jax)  single-frame CFAR-CASO BEV (bev/cfar_to_bev.py, xwr defaults, az sign -1) and the frozen RA spectrum
          (bev/ra_to_bev.py, configs/ra_freeze.yaml) for every 20 Hz radar frame of each segment -> demo_clips/_work/<seg>/radar.npz.
          Classical signal processing on raw I/Q, no learned model.
  render  (envs/grt) every view from stored data only:
            camera        raw fisheye video (30 Hz); night captures also get a display-gamma version (det-gt-rw-A display gamma)
            bev_lidar     clean single-frame LiDAR GT cache (5 Hz)
            bev_grt       GRT occ2d probability cache (5 Hz)
            bev_cfar      the radar stage's CFAR BEV (20 Hz)
            bev_camera    Simple-BEV camera-only logits (C, fold fifth seed 0; stored test rows, 1.25 Hz)
            bev_fusion_grt, bev_fusion_cfar   C+R-GRT and C+R-CFAR logits (same store, 1.25 Hz)
            ra_spectrum   the radar stage's RA map on the polar grid (20 Hz)
          Model maps are drawn above each column's frozen fold-fifth seed-0 cd_min threshold (scoreboard_v4/opoints.json).
          Boxes: det-gt-rw-A-v1 counted boxes after deduplication (detect.gt_build), from the label row nearest in time, moved
          into the shown frame with the KISS-ICP ego pose (objects' own motion over <= 0.4 s is not compensated).
  readme  writes demo_clips/README.md from the segments and the rendered files.

  IQ1M_DATA=$CAPSTONE_ROOT/data_s4/realworld_v4 envs/cfar/bin/python eval/demo_clips/demo_clips.py radar
  IQ1M_DATA=$CAPSTONE_ROOT/data_s4/realworld_v4 envs/grt/bin/python eval/demo_clips/demo_clips.py render --jobs 4
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OPENCV_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import csv  # noqa: E402
import glob  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from datetime import datetime  # noqa: E402
from multiprocessing import get_context  # noqa: E402
from pathlib import Path  # noqa: E402
from zoneinfo import ZoneInfo  # noqa: E402

import numpy as np  # noqa: E402
import yaml  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from iq1m_paths import DATA, ENVS, FULL_DATA, ROOT  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = ROOT / "demo_clips"
WORK = OUT / "_work"
CURATED = FULL_DATA / "iq1m/realworld_curated/index.csv"
CLIPS_B = FULL_DATA / "iq1m/realworld_incoming/2026-11-15_clipsA/clips.csv"   # batch B clip index (raw clips under iq1m/realworld/)
B_NOTE = "batch B, raw sensors, no detections yet"
LABELS = DATA / "labels/det_gt/det-gt-rw-A-v1"
LOGITS = DATA / "scoreboard_v4/logits/realworld/fifth/s0"
OPOINTS = ROOT / "data_s4/scoreboard_v4/opoints.json"     # formal store, read only
RW_B = ROOT / "data_s4/realworld_B"                             # batch B data root (realworld/rw_protocol.py), read only
LABELS_B = RW_B / "labels/det_gt/det-gt-rw-B-v1"               # frozen batch B labels (PR #79), read only
DET_STORE = ROOT / "data_s4/realworld_v4/explore/demo_v5det"   # eval/demo_clips/v5_demo_det.py: demo-only v5 forwards (not a formal result)
DET_COLS = {"c": "C", "cr_grt": "C+R-GRT", "cr_cfar": "C+R-CFAR", "cr_tok": "C+R-GRT (tokens)"}   # cr_grt: the map fusion these clips were made with;
                                                                                                    # cr_tok: "C+R-GRT" in the 11/17 naming
DET_PED, DET_VEH = (255, 70, 210), (255, 225, 0)           # RGB: model detections, magenta pedestrian, yellow vehicle (dashed)
NOMINAL = {"vru": (0.6, 0.6, 1.7), "vehicle": (4.5, 1.9, 1.5)}   # l, w, h (m): the v5 heads predict a centre and a class, not a size
V5_OCC_THR = -3.5                                          # display threshold of the v5 occupancy channel (Track A's cd_min; v5 has no occupancy point)
TZ = ZoneInfo("America/New_York")
FPS, W, H = 30, 1920, 1080
N_AZ, N_RNG, RES = 1024, 256, 0.08737720774357578
RMAX = N_RNG * RES
FOV = (-55.9, 56.3)                                      # configs/fov.yaml
APEX, R_PX = (W // 2, 1000), 900                         # BEV fan: ego at APEX, 22.4 m = R_PX pixels
PPM = R_PX / RMAX
PED, VEH = (0, 230, 255), (120, 255, 60)                 # RGB: pedestrian cyan, vehicle green
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_B = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_M = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"


def segments() -> list:
    segs = yaml.safe_load(open(HERE / "segments.yaml"))
    win = {(r["capture"], int(r["window"])): r for r in csv.DictReader(open(CURATED))}
    clips = {r["clip"]: r for r in csv.DictReader(open(CLIPS_B))} if CLIPS_B.exists() else {}
    for s in segs:
        s.setdefault("batch", "A")
        s["trace"] = f"realworld/{s['capture']}"
        if s["batch"] == "A":
            r = win[(s["capture"], int(s["window"]))]
            if r["batch"] != "A" or r["keep"] != "True":
                raise ValueError(f"{s['id']}: window is not a kept batch-A window")
            s["t0"], s["t1"] = float(r["t0"]), float(r["t1"])
            s["root"] = DATA
        else:                                                # batch B: raw clip only (FULL_DATA), offsets from its first radar frame
            if s["capture"] not in clips:
                raise ValueError(f"{s['id']}: {s['capture']} is not in {CLIPS_B}")
            s["root"] = FULL_DATA
            r0 = float(np.fromfile(FULL_DATA / "iq1m" / s["trace"] / "radar/ts", "f8")[0])
            s["t0"], s["t1"] = r0 + float(s["start_s"]), r0 + float(s["start_s"]) + float(s["dur_s"])
        s["name"] = f"{s['id']}_{s['slug']}"
    return segs


# ---------------------------------------------------------------- radar stage (envs/cfar)

def cmd_radar(a) -> None:
    from jax import numpy as jnp
    from roverd.sensors import XWRRadar

    from bev.cfar_to_bev import make_detector, read_iq, to_bev
    from bev.ra_to_bev import freeze, make_ra, quantise
    cfg, sha = freeze()
    if os.environ.get("DEMO_SET") == "promo":                 # the promo grid's segments (eval/demo_clips/promo.yaml), on the promo data root
        sys.path.insert(0, str(HERE))
        import promo_prep
        segs = [dict(s, root=DATA) for s in promo_prep.promo_segments()]
    else:
        segs = segments()
    for s in segs:
        if a.only and s["id"] not in a.only:
            continue
        out = WORK / s["name"] / "radar.npz"
        if out.exists() and not a.force:
            print(f"{out}: done, skipping", flush=True)
            continue
        rdir = s["root"] / "iq1m" / s["trace"] / "radar"
        radar = XWRRadar(str(rdir))
        info = json.load(open(rdir / "radar.json"))
        rts = radar.metadata.timestamps
        sel = np.flatnonzero((rts >= s["t0"] - 0.2) & (rts <= s["t1"] + 0.1))
        detect = make_detector(info["range_resolution"], info["doppler_resolution"])
        ra = make_ra()
        cf, rr = [], []
        start = time.perf_counter()
        for k in range(0, len(sel), a.batch):
            fr = sel[k:k + a.batch]
            iq = read_iq(radar, fr)
            n = len(fr)
            if n < a.batch:                                      # one compiled shape
                iq = np.concatenate([iq, np.zeros((a.batch - n,) + iq.shape[1:], iq.dtype)])
            m, x = map(np.asarray, detect(jnp.asarray(iq)))
            cf += [np.packbits(to_bev(m[i], x[i], info["range_resolution"], -1.0), axis=-1) for i in range(n)]
            rr.append(quantise(np.asarray(ra(jnp.asarray(iq)))[:n], cfg))
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, ts=rts[sel], frames=sel, cfar=np.stack(cf), ra=np.concatenate(rr), ra_freeze_sha256=sha)
        os.replace(tmp, out)
        print(f"{s['name']}: {len(sel)} radar frames in {time.perf_counter() - start:.0f}s -> {out}", flush=True)


# ---------------------------------------------------------------- render helpers

def hold(ts: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Index of the latest source frame at or before each output time (the first frame before the source starts)."""
    return np.clip(np.searchsorted(ts, t, side="right") - 1, 0, len(ts) - 1)


class Fan:
    """Top-down half-disc of the polar grid (azimuth index 0 = left, negative azimuth = left), ego at APEX, 22.4 m radius."""

    def __init__(self) -> None:
        v, u = np.mgrid[0:H, 0:W]
        X, Y = (u - APEX[0]) / PPM, (APEX[1] - v) / PPM
        r, az = np.hypot(X, Y), np.degrees(np.arctan2(X, Y))
        valid = (r < RMAX) & (Y >= 0)
        self.pix = np.flatnonzero(valid)
        self.j = np.clip(np.rint((az.ravel()[self.pix] + 90) / 180 * (N_AZ - 1)).astype(int), 0, N_AZ - 1)
        self.ir = np.clip((r.ravel()[self.pix] / RES).astype(int), 0, N_RNG - 1)
        self.az = az.ravel()[self.pix]

    def base(self, fov_only: bool, labels: bool) -> np.ndarray:
        import cv2
        img = np.zeros((H, W, 3), np.uint8)
        inside = np.ones(len(self.pix), bool) if not fov_only else (self.az >= FOV[0]) & (self.az <= FOV[1])
        img.reshape(-1, 3)[self.pix[inside]] = (16, 17, 20)
        for rr in (5, 10, 15, 20):
            rad = int(round(rr * PPM))
            cv2.ellipse(img, APEX, (rad, rad), 0, 180, 360, (52, 55, 62), 1, cv2.LINE_AA)
            if labels:
                cv2.putText(img, f"{rr} m", (APEX[0] + 6, APEX[1] - rad + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (110, 114, 122), 1, cv2.LINE_AA)
        for ang in FOV:
            t = np.radians(ang)
            end = (int(APEX[0] + R_PX * np.sin(t)), int(APEX[1] - R_PX * np.cos(t)))
            cv2.line(img, APEX, end, (150, 95, 20), 1, cv2.LINE_AA)
        cv2.fillPoly(img, [np.array([[APEX[0], APEX[1] - 14], [APEX[0] - 9, APEX[1] + 6], [APEX[0] + 9, APEX[1] + 6]])], (230, 230, 230))
        return img

    def paint(self, img: np.ndarray, rgb: np.ndarray, mask: np.ndarray) -> None:
        """rgb [n_pix, 3] for the fan's pixels, painted where mask."""
        img.reshape(-1, 3)[self.pix[mask]] = rgb[mask]


def lut(name: str) -> np.ndarray:
    import cv2
    code = {"inferno": cv2.COLORMAP_INFERNO, "viridis": cv2.COLORMAP_VIRIDIS}[name]
    return cv2.applyColorMap(np.arange(256, dtype=np.uint8)[:, None], code)[:, 0, ::-1].copy()   # RGB


INFERNO, VIRIDIS = lut("inferno"), lut("viridis")


def logit_heat(logit: np.ndarray, thr: float) -> np.ndarray:
    """Logit grid -> intensity in [0, 1] above the threshold (0 below, painted nothing), 1 at logit +4."""
    s = np.clip((logit - thr) / (4.0 - thr), 0.0, 1.0)
    return np.where(logit > thr, np.maximum(s, 1e-3), 0.0)


def box_corners_bev(b) -> np.ndarray:
    c, s = np.cos(b["yaw"]), np.sin(b["yaw"])
    pts = []
    for dl, dw in ((0.5, 0.5), (0.5, -0.5), (-0.5, -0.5), (-0.5, 0.5)):
        lx, ly = dl * b["l"], dw * b["w"]
        x, y = b["x"] + lx * c - ly * s, b["y"] + lx * s + ly * c
        pts.append((APEX[0] - y * PPM, APEX[1] - x * PPM))
    return np.array(pts)


def draw_boxes_bev(img: np.ndarray, boxes: list) -> None:
    import cv2
    for b in boxes:
        col = PED if b["group"] == "vru" else VEH
        cv2.polylines(img, [np.rint(box_corners_bev(b)).astype(np.int32)], True, col, 3, cv2.LINE_AA)


def b_coverage(trace: str, t0: float, t1: float) -> tuple:
    """(label frames, 5 Hz GT rows) of a batch B window, read from batch B's own root (whatever IQ1M_DATA is)."""
    ts = np.load(RW_B / "cache/lidar_bev/clean" / trace / "ts.npy")
    rows = json.load(open(LABELS_B / "rows.json"))["traces"].get(trace, [])
    return int(sum(1 for r in rows if t0 <= ts[r] <= t1)), int(((ts >= t0) & (ts <= t1)).sum())


def pose_file(trace: str) -> Path:
    """The KISS-ICP pose of a capture: the data root's _radar/pose.npz, else the batch-B pose run (data/results/realworld/pose/<capture>)."""
    f = DATA / "iq1m" / trace / "_radar/pose.npz"
    return f if f.exists() else FULL_DATA / "results/realworld/pose" / trace.split("/")[1] / "pose.npz"


class Boxes:
    """Counted label boxes per label row (deduplicated as the scorer does: detect.gt_build state S0 + dedup), moved into the frame of any time with the
    ego pose. Batch A: det-gt-rw-A-v1, from the nearest label row (as the batch-A clips always did). Batch B: det-gt-rw-B-v1, strict: only while the
    display's latest 5 Hz GT row is itself a label row (never carried to an unlabelled row); at() returns None there. strict=True makes batch A strict
    too (the final promo cuts)."""

    def __init__(self, trace: str, t0: float, t1: float, strict: bool | None = None) -> None:
        from detect.gt_build import dedup, state
        b_rows = json.load(open(LABELS_B / "rows.json"))["traces"] if LABELS_B.exists() else {}
        a_rows = json.load(open(LABELS / "rows.json"))["traces"] if LABELS.exists() else {}
        batch_b = trace not in a_rows
        self.strict = batch_b if strict is None else strict
        self.version = "det-gt-rw-B-v1" if batch_b else "det-gt-rw-A-v1"
        labels = LABELS if not batch_b else LABELS_B
        recs = [b for b in json.load(open(labels / "boxes.json")) if b["trace"] == trace] if (a_rows or b_rows) else []
        rows = [int(r) for r in (a_rows if not batch_b else b_rows).get(trace, [])]
        gt = DATA / "cache/lidar_bev/clean" / trace
        ts, lts = np.load(gt / "ts.npy"), np.load(gt / "lidar_ts.npy")
        if batch_b and rows:                                    # label rows index batch B's GT cache: the same export, checked row for row
            tsb = np.load(RW_B / "cache/lidar_bev/clean" / trace / "ts.npy")
            if not np.array_equal(tsb, ts):
                raise ValueError(f"{trace}: GT rows differ from batch B's root")
        self.gt_ts = ts
        self.label_set = set(rows)
        self.n_display = int(((ts >= t0) & (ts <= t1)).sum())
        self.n_labelled = int(sum(1 for r in rows if t0 <= ts[r] <= t1))
        rows = [r for r in rows if t0 - 1.0 <= ts[r] <= t1 + 1.0]
        self.rows = np.array(rows, int)
        self.rts, self.lts = ts[self.rows], lts[self.rows]
        stage_root = DATA if not batch_b else RW_B
        sf = stage_root / "cache/det3d/openbox_pilot_in" / trace / "rows.json"
        stage = json.load(open(sf)) if sf.exists() else {"lidar_height_m": 1.2}
        self.lidar_h = float(stage["lidar_height_m"])
        self.by_row = {}
        for r in rows:
            tr, rs = [], []
            for b in recs:
                if b["row"] == r:
                    for t in state(b, b["final"], "S0"):
                        tr.append(t)
                        rs.append(b)
            kept = {id(t) for t in dedup(tr, rs)}
            self.by_row[r] = [{**b, "group": t.group} for t, b in zip(tr, rs) if id(t) in kept and t.kind == "counted"]
        pose = np.load(pose_file(trace))
        self.pt, self.pos, self.rot = pose["t"], pose["pos"], pose["rot"]

    def _pose(self, t: float):
        i = int(np.clip(np.searchsorted(self.pt, t), 1, len(self.pt) - 1))
        w = float(np.clip((t - self.pt[i - 1]) / (self.pt[i] - self.pt[i - 1]), 0, 1))
        return self.rot[i if w > 0.5 else i - 1], (1 - w) * self.pos[i - 1] + w * self.pos[i]

    def at(self, t: float, row_t: float | None = None):
        """Boxes of the label row nearest t (or nearest row_t when given: the row another panel shows), in the LiDAR frame at time t.
        Strict (batch B labels, or strict=True): None unless the latest 5 Hz GT row at or before t (or row_t) is a label row."""
        if type(self) is Boxes and self.strict:
            q = t if row_t is None else row_t
            g = int(np.searchsorted(self.gt_ts, q + 1e-6, side="right") - 1)
            if g < 0 or g not in self.label_set:                 # before the first GT row, or an unlabelled row: no GT
                return None
            row_t = float(self.gt_ts[g])
        if not len(self.rows):
            return []
        k = int(np.argmin(np.abs(self.rts - (t if row_t is None else row_t))))
        Ra, pa = self._pose(float(self.lts[k]))
        Rb, pb = self._pose(t)
        M = Rb.T @ Ra
        dyaw = float(np.arctan2(M[1, 0], M[0, 0]))
        out = []
        for b in self.by_row[int(self.rows[k])]:
            p = Rb.T @ (Ra @ np.array([b["x"], b["y"], b["z"]]) + pa - pb)
            out.append({**b, "x": float(p[0]), "y": float(p[1]), "z": float(p[2]), "yaw": b["yaw"] + dyaw})
        return out


class Dets(Boxes):
    """Demo v5 detections of one column (eval/demo_clips/v5_demo_det.py): NMS and the 0.1 FP/frame threshold of fifth validation, nominal sizes,
    moved into the shown frame with the ego pose from the nearest 5 Hz forward row (Boxes.at)."""

    def __init__(self, trace: str, col: str, lidar_h: float | None = None) -> None:
        from eval.det_score import nms
        op = json.load(open(DET_STORE / "opoints.json"))["columns"][col]
        self.thr, self.radius = op["score_threshold"], op["nms_radius_m"]
        d = np.load(DET_STORE / "det" / col / f"{trace.replace('/', '__')}.npz")
        gt = DATA / "cache/lidar_bev/clean" / trace
        lts = np.load(gt / "lidar_ts.npy")
        self.rows = d["rows"].astype(int)
        self.rts, self.lts = d["ts"], lts[self.rows]
        if lidar_h is None:
            lidar_h = float(json.load(open(DATA / "cache/det3d/openbox_pilot_in" / trace / "rows.json"))["lidar_height_m"])
        self.lidar_h = lidar_h
        self.by_row = {}
        for j, r in enumerate(self.rows):
            m = d["det_row"] == j
            yaw = dict(((float(x), float(y)), float(w)) for x, y, w in zip(d["x"][m], d["y"][m], d["yaw"][m]))
            raw = [(("vru", "vehicle")[g], float(sc), float(x), float(y), 0.5, 0.5, 0.0) for g, sc, x, y in zip(d["group"][m], d["score"][m], d["x"][m], d["y"][m])]
            kept = [p for p in nms(raw, self.radius) if self.thr[p[0]] is not None and p[1] >= self.thr[p[0]]
                    and FOV[0] <= -np.degrees(np.arctan2(p[3], p[2])) <= FOV[1] and np.hypot(p[2], p[3]) < RMAX]   # the scored region only
            out = []
            size = (dict(((float(x), float(y)), (float(l), float(w))) for x, y, l, w in zip(d["x"][m], d["y"][m], d["l"][m], d["w"][m]))
                    if "l" in d.files else {})                  # radar-only heads regress a footprint; the Simple-BEV models do not (nominal)
            for g, sc, x, y, *_ in kept:
                l, w, h = NOMINAL[g]
                l, w = size.get((x, y), (l, w))
                out.append({"group": g, "score": sc, "x": x, "y": y, "z": -self.lidar_h + h / 2, "l": l, "w": w, "h": h, "yaw": yaw[(x, y)], "source": "v5"})
            self.by_row[int(r)] = out
        pose = np.load(pose_file(trace))
        self.pt, self.pos, self.rot = pose["t"], pose["pos"], pose["rot"]


def dashed(img: np.ndarray, pts: np.ndarray, col, thick: int, closed: bool, dash: float = 14.0, gap: float = 9.0) -> None:
    """A dashed polyline (cv2 has none): on / off by arc length."""
    import cv2
    p = np.asarray(pts, np.float64)
    if closed:
        p = np.vstack([p, p[:1]])
    pos = 0.0
    for a, b in zip(p[:-1], p[1:]):
        L = float(np.hypot(*(b - a)))
        s = 0.0
        while s < L:
            ph = pos % (dash + gap)
            step = min((dash - ph) if ph < dash else (dash + gap - ph), L - s)
            if ph < dash:
                q0, q1 = a + (b - a) * (s / L), a + (b - a) * ((s + step) / L)
                cv2.line(img, tuple(np.rint(q0).astype(int)), tuple(np.rint(q1).astype(int)), col, thick, cv2.LINE_AA)
            s += step
            pos += step


def draw_dets_bev(img: np.ndarray, dets: list, scores: bool) -> None:
    import cv2
    for b in dets:
        col = DET_PED if b["group"] == "vru" else DET_VEH
        c = box_corners_bev(b)
        dashed(img, c, col, 3, True, 10.0, 6.0)
        if scores:
            cv2.putText(img, f"{b['score']:.2f}", (int(c[:, 0].max()) + 4, int(c[:, 1].min()) + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)


def b_gt_legend(boxes: "Boxes", gt_now) -> list:
    """Batch B label legend: coverage, and whether this frame has a label frame (labels are never carried to unlabelled rows)."""
    head = f"GT: det-gt-rw-B-v1, {boxes.n_labelled} of {boxes.n_display} frames labelled (5 Hz rows of this window)"
    now = "label frame: solid boxes are the frozen labels" if gt_now is not None else "no label on this frame"
    return [(None, head), (PED if gt_now is not None else None, now + ("  (cyan pedestrian, green vehicle)" if gt_now is not None else ""))]


def det_legend(col: str, d: Dets) -> list:
    t = d.thr
    return [(DET_PED, f"pedestrian,  dashed"), (DET_VEH, f"vehicle,  dashed: {DET_COLS[col]} detections (v5 model, fold fifth seed 0; 5 Hz, moved with the ego pose)"),
            (None, f"threshold 0.1 FP/frame on I/Q-1M fifth validation (pedestrian >= {t['vru']:.3f}, vehicle >= {t['vehicle']:.4f}); "
                   f"NMS {d.radius['vru']:g} / {d.radius['vehicle']:g} m; box sizes are nominal: the model predicts centre and class"),
            (PED, "solid cyan / green: det-gt-rw-A-v1 labels")]


class Text:
    """PIL text on RGB frames."""

    def __init__(self) -> None:
        from PIL import ImageFont
        self.f = {k: ImageFont.truetype(p, s) for k, (p, s) in {"title": (FONT_B, 46), "sub": (FONT, 24), "clock": (FONT_M, 26),
                                                                "legend": (FONT, 22), "small": (FONT, 19)}.items()}

    def draw(self, img: np.ndarray, title: str, sub: str, clock: str, legend: list, bar: tuple | None = None, panel: bool = False,
             legend_panel: bool = False) -> np.ndarray:
        """legend: [(swatch rgb or None, text)]; bar: (lut, left text, right text) colour bar at the bottom right."""
        from PIL import Image, ImageDraw
        im = Image.fromarray(img)
        d = ImageDraw.Draw(im, "RGBA")
        if panel:                                            # camera frames: dark bands behind the text
            d.rectangle([0, 0, W, 118], fill=(0, 0, 0, 150))
        if (panel or legend_panel) and legend:
            d.rectangle([0, H - 20 - 32 * len(legend), W, H], fill=(0, 0, 0, 150))
        d.text((36, 22), title, font=self.f["title"], fill=(255, 255, 255))
        d.text((38, 80), sub, font=self.f["sub"], fill=(185, 190, 200))
        tw = d.textlength(clock, font=self.f["clock"])
        d.text((W - 36 - tw, 30), clock, font=self.f["clock"], fill=(235, 235, 235))
        y = H - 16 - 32 * len(legend)
        for sw, s in legend:
            x = 38
            if sw is not None:
                d.rectangle([x, y + 6, x + 18, y + 24], fill=tuple(sw))
                x += 30
            d.text((x, y + 2), s, font=self.f["legend"], fill=(215, 218, 225))
            y += 32
        if bar is not None:
            lt, lo, hi = bar
            x0, x1, yb = W - 420, W - 40, H - 46
            strip = np.repeat(lt[np.linspace(60, 255, x1 - x0).astype(int)][None], 16, 0)
            im.paste(Image.fromarray(strip), (x0, yb))
            d.text((x0, yb - 28), lo, font=self.f["small"], fill=(200, 200, 205))
            d.text((x1 - d.textlength(hi, font=self.f["small"]), yb - 28), hi, font=self.f["small"], fill=(200, 200, 205))
        return np.asarray(im)


class Encoder:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.tmp = path.with_name(f".{path.stem}.part.mp4")
        self.p = subprocess.Popen([ffmpeg(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
                                   "-i", "-", "-c:v", "libx264", "-profile:v", "high", "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "medium",
                                   "-threads", "1", "-movflags", "+faststart", str(self.tmp)], stdin=subprocess.PIPE)

    def write(self, img: np.ndarray) -> None:
        self.p.stdin.write(np.ascontiguousarray(img).tobytes())

    def close(self) -> None:
        self.p.stdin.close()
        if self.p.wait():
            raise RuntimeError(f"ffmpeg failed on {self.path}")
        os.replace(self.tmp, self.path)


def ffmpeg() -> str:
    if os.environ.get("FFMPEG"):
        return os.environ["FFMPEG"]
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        found = sorted(glob.glob(str(ENVS / "cfar/lib/python3*/site-packages/imageio_ffmpeg/binaries/ffmpeg-*")))
        if not found:
            raise FileNotFoundError("no ffmpeg: set FFMPEG")
        return found[-1]


# ---------------------------------------------------------------- views

SRC = {   # BEV sources: title, description line, rate line, colour bar
    "lidar": ("LiDAR BEV (ground truth)", "Clean single-frame LiDAR in GRT's height band: the occupancy target every model is scored against",
              "5 Hz (stride-4 GT cache), held"),
    "grt": ("Radar BEV occupancy (GRT)", "GRT occ2d (pretrained radar foundation model), cells above its operating threshold (logit -4.0)",
            "5 Hz (stored stride-4 maps), held"),
    "cfar": ("Radar BEV (CFAR)", "Classical CFAR-CASO detections on one radar frame (xwr defaults, no learning)", "20 Hz, every radar frame"),
    "camera": ("Camera-only BEV (C)", "Simple-BEV from the fisheye camera alone, fold fifth seed 0, above its operating threshold (logit -3.5)",
               "1.25 Hz (stored scored rows), held"),
    "fusion_grt": ("Camera + radar fusion (C+R-GRT)", "Simple-BEV fusing the camera with GRT's radar map, fold fifth seed 0, above logit -3.5",
                   "1.25 Hz (stored scored rows), held"),
    "fusion_cfar": ("Camera + radar fusion (C+R-CFAR)", "Simple-BEV fusing the camera with 5 CFAR sweeps, fold fifth seed 0, above logit -3.5",
                    "1.25 Hz (stored scored rows), held"),
    "lidar_raw": ("LiDAR BEV (raw points)", "Every LiDAR return in GRT's height band (z -0.3 to 0.6 m in the LiDAR frame), the recipe of the GT export",
                  "10 Hz, every LiDAR scan"),
    **{f"v5_{c}": (f"{n} (v5): occupancy + detections", f"Occupancy channel of the same v5 forward, above logit {V5_OCC_THR} (display only; v5 has no occupancy operating point)",
                    "5 Hz demo forward, held") for c, n in DET_COLS.items()},
    "ra": ("Radar range-azimuth spectrum", "Raw I/Q -> range and angle FFTs, power summed over Doppler and elevation (dB), on the BEV grid",
           "20 Hz, every radar frame"),
    "ra_contrast": ("Radar range-azimuth spectrum (contrast)", "The same RA map with each range's median over azimuth removed (display only): 0 to 11 dB above it",
                    "20 Hz, every radar frame"),
}
RA_CONTRAST_LEVELS = 60                                  # u8 levels of the frozen RA chain: 255 = 48 dB, so 60 = 11.3 dB
LOGIT_COL = {"camera": ("sbev_c_CR", "c-clean"), "fusion_grt": ("sbev_grt_CR", "c-clean__r-clean"), "fusion_cfar": ("sbev_cfar_CR", "c-clean__r-clean")}
BOX_LEGEND = [(PED, "pedestrian"), (VEH, "vehicle: det-gt-rw-A-v1 labels (1.25 Hz label rows, moved with the ego pose)")]


def views_of(seg: dict, gamma: float) -> list:
    """(view name, family, kwargs) for every mp4 of a segment, labelled and bare."""
    out = []
    if seg["batch"] == "B":
        for name, g in [("camera", 1.0)] + ([("camera_lifted", gamma)] if gamma != 1.0 else []):
            for boxes in (False, True):                          # boxes: det-gt-rw-B-v1, on label frames only (Boxes strict)
                out.append((name + ("_boxes" if boxes else ""), "camera", {"gamma": g, "boxes": boxes}))
        for boxes in (False, True):
            out.append(("bev_lidar" + ("_boxes" if boxes else ""), "bev", {"src": "lidar_raw", "boxes": boxes}))
        for name, src in (("ra_spectrum", "ra"), ("ra_spectrum_contrast", "ra_contrast")):
            out.append((name, "bev", {"src": src, "boxes": False}))
        return [(n + ("" if lab else "_bare"), fam, {**kw, "labels": lab}) for n, fam, kw in out for lab in (True, False)]
    cams = [("camera", 1.0)] + ([("camera_lifted", gamma)] if gamma != 1.0 else [])
    for name, g in cams:
        for boxes in (False, True):
            out.append((name + ("_boxes" if boxes else ""), "camera", {"gamma": g, "boxes": boxes}))
    for src in ("lidar", "grt", "cfar", "camera", "fusion_grt", "fusion_cfar"):
        for boxes in (False, True):
            out.append((f"bev_{src}" + ("_boxes" if boxes else ""), "bev", {"src": src, "boxes": boxes}))
    if (DET_STORE / "opoints.json").exists():
        for col in DET_COLS:
            out.append((f"camera_det_{col}", "camera", {"gamma": 1.0, "boxes": True, "det": col}))
            if gamma != 1.0:
                out.append((f"camera_lifted_det_{col}", "camera", {"gamma": gamma, "boxes": True, "det": col}))
            out.append((f"bev_v5_{col}_det", "bev", {"src": f"v5_{col}", "boxes": True, "det": col}))
    out.append(("ra_spectrum", "bev", {"src": "ra", "boxes": False}))
    out.append(("ra_spectrum_contrast", "bev", {"src": "ra_contrast", "boxes": False}))
    return [(n + ("" if lab else "_bare"), fam, {**kw, "labels": lab}) for n, fam, kw in out for lab in (True, False)]


def clock(seg: dict, t: float) -> str:
    return f"{datetime.fromtimestamp(t, TZ):%Y-%m-%d %H:%M:%S %Z}   t = {t - seg['t0']:5.2f} s"


def subtitle(seg: dict) -> str:
    if seg["batch"] == "B":
        return f"{seg['condition'].capitalize()}  |  {B_NOTE}  |  clip {seg['capture']}  |  segment {seg['id']}: {seg['slug'].split('_', 1)[1].replace('-', ' ')}"
    return f"{seg['condition'].capitalize()}  |  real capture {seg['capture']}  |  segment {seg['id']}: {seg['slug'].split('_', 1)[1].replace('-', ' ')}"


def render_view(task) -> str:
    seg, view, fam, kw = task
    import cv2
    os.nice(19)
    cv2.setNumThreads(1)
    d = OUT / seg["name"]
    mp4 = d / f"{view}.mp4"
    if mp4.exists():
        return f"{mp4}: exists"
    T = seg["t0"] + np.arange(int(round((seg["t1"] - seg["t0"]) * FPS))) / FPS
    text = Text() if kw["labels"] else None
    boxes = Boxes(seg["trace"], seg["t0"], seg["t1"]) if kw["boxes"] else None
    dets = Dets(seg["trace"], kw["det"]) if kw.get("det") else None
    enc = Encoder(mp4)
    mid = len(T) // 2
    start = time.perf_counter()
    if fam == "camera":
        cdir = seg["root"] / "iq1m" / seg["trace"] / "camera"
        cts = np.fromfile(cdir / "ts", "f8")
        idx = hold(cts, T)
        cap = cv2.VideoCapture(str(cdir / "video.avi"))
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx[0]))
        pos, frame = int(idx[0]) - 1, None
        cam = None
        if kw["boxes"]:
            from detect import gt_views as V
            from detect.camera_labels import LabelCamera
            cam = LabelCamera()
        g = kw["gamma"]
        table = np.clip(255.0 * (np.arange(256) / 255.0) ** g, 0, 255).astype(np.uint8) if g != 1.0 else None
        last, img = -1, None
        for k, ci in enumerate(idx):
            if ci != last:
                while pos < ci:
                    ok, fr = cap.read()
                    if not ok:
                        raise RuntimeError(f"{cdir}: camera frame {pos + 1} unreadable")
                    pos += 1
                    frame = fr
                img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                if table is not None:
                    img = table[img]
                gt_now = None
                if cam is not None:
                    gt_now = boxes.at(float(cts[ci]))
                    for b in gt_now or []:
                        col = PED if b["group"] == "vru" else VEH
                        for ln in V.box_polylines(cam, V.drawn(b, boxes.lidar_h)):
                            cv2.polylines(img, [np.rint(ln).astype(np.int32)], False, col, 3, cv2.LINE_AA)
                if dets is not None:
                    for b in dets.at(float(cts[ci])):
                        col = DET_PED if b["group"] == "vru" else DET_VEH
                        lines = V.box_polylines(cam, b)
                        for ln in lines:
                            dashed(img, ln, col, 3, False)
                        if kw["labels"] and lines:
                            top = min(lines, key=lambda ln: ln[:, 1].min())
                            u, v = top[np.argmin(top[:, 1])]
                            cv2.putText(img, f"{b['score']:.2f}", (int(u) + 4, int(v) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2, cv2.LINE_AA)
                last = ci
            out = img
            if text is not None:
                title = "Camera (fisheye, as recorded)" if g == 1.0 else f"Camera, brightened for display (gamma {g:.2f})"
                legend = ([(None, "boxes: det-gt-rw-A-v1 labels (1.25 Hz label rows, moved with the ego pose)"), (PED, "pedestrian"), (VEH, "vehicle")]
                          if kw["boxes"] else [(None, "30 Hz camera, the radar and LiDAR views share this clock")])
                if seg["batch"] == "B":
                    legend = [(None, B_NOTE + ": no model has been run on this clip")] + (b_gt_legend(boxes, gt_now) if kw["boxes"] else legend)
                if dets is not None:
                    title = f"Camera with {DET_COLS[kw['det']]} detections" + ("" if g == 1.0 else f" (brightened, gamma {g:.2f})")
                    legend = det_legend(kw["det"], dets)
                out = text.draw(img, title, subtitle(seg), clock(seg, T[k]), legend, panel=True)
            enc.write(out)
            if k == mid:
                cv2.imwrite(str(d / f"{view}.png"), cv2.cvtColor(out, cv2.COLOR_RGB2BGR))
    else:
        src = kw["src"]
        fan = Fan()
        fov_only = src in LOGIT_COL or src.startswith("v5_")
        base = fan.base(fov_only, kw["labels"])
        ts, get = bev_source(seg, src)
        idx = hold(ts, T)
        last, img = -1, None
        for k, i in enumerate(idx):
            if i != last:
                img = base.copy()
                rgb, mask = get(int(i), fan)
                fan.paint(img, rgb, mask)
                gt_now = None
                if boxes is not None:
                    gt_now = boxes.at(float(ts[i]))
                    draw_boxes_bev(img, gt_now or [])
                if dets is not None:
                    draw_dets_bev(img, dets.at(float(ts[i])), kw["labels"])
                last = i
            out = img
            if text is not None:
                title, desc, rate = SRC[src]
                legend = [(None, desc), (None, f"{rate}   |   orange lines: camera field of view   |   rings every 5 m")]
                if seg["batch"] == "B":
                    legend = [(None, B_NOTE + ": no model has been run on this clip")] + legend
                    if kw["boxes"]:
                        legend = b_gt_legend(boxes, gt_now) + legend
                if dets is not None:
                    legend = det_legend(kw["det"], dets) + legend
                elif kw["boxes"] and seg["batch"] == "A":
                    legend = [(PED, "pedestrian"), (VEH, "vehicle  (det-gt-rw-A-v1 labels, 1.25 Hz label rows, moved with the ego pose)")] + legend
                bar = {"lidar": None, "lidar_raw": None, "cfar": None, **{f"v5_{c}": (INFERNO, "logit -3.5", "logit +4") for c in DET_COLS}, "ra": (VIRIDIS, "103 dB", "151 dB"),
                       "ra_contrast": (VIRIDIS, "range median", "+11 dB")}.get(src, (INFERNO, "threshold", "logit +4"))
                out = text.draw(img, title, subtitle(seg), clock(seg, T[k]), legend, bar=bar, legend_panel=dets is not None)
            enc.write(out)
            if k == mid:
                cv2.imwrite(str(d / f"{view}.png"), cv2.cvtColor(out, cv2.COLOR_RGB2BGR))
    enc.close()
    return f"{mp4}: {len(T)} frames in {time.perf_counter() - start:.0f}s"


def bev_source(seg: dict, src: str):
    """(source timestamps, get(i, fan) -> (rgb [n_pix, 3], mask [n_pix]))."""
    import cv2
    trace = seg["trace"]
    k = np.ones((3, 3), np.uint8)

    def points(grid: np.ndarray, col, dil: int):
        g = cv2.dilate(grid.astype(np.uint8), np.ones((dil, dil), np.uint8)) > 0 if dil > 1 else grid

        def f(fan):
            m = g[fan.j, fan.ir]
            return np.broadcast_to(np.array(col, np.uint8), (len(m), 3)), m
        return f

    def heat(s: np.ndarray, fan):
        v = s[fan.j, fan.ir]
        return INFERNO[(60 + 195 * v).astype(np.uint8)], v > 0

    if src == "lidar":
        c = DATA / "cache/lidar_bev/clean" / trace
        occ = np.load(c / "occ.npy", mmap_mode="r")
        return np.load(c / "ts.npy"), lambda i, fan: points(np.unpackbits(np.asarray(occ[i]), axis=-1, count=N_RNG).astype(bool), (235, 235, 235), 2)(fan)
    if src == "lidar_raw":
        import detect.iq1m_lidar as IL
        IL.DATA = seg["root"]                                # LidarFrames reads <DATA>/iq1m/<trace>/lidar
        lf = IL.LidarFrames(trace, with_rfl=False)

        def g(i, fan):
            p = lf.points(i)
            m = (p[:, 2] >= -0.3) & (p[:, 2] <= 0.6) & (p[:, 0] > 0)
            r = np.hypot(p[m, 0], p[m, 1])
            az = -np.degrees(np.arctan2(p[m, 1], p[m, 0]))   # negative azimuth = left (checked against the batch-A GT cache)
            ok = r < RMAX
            grid = np.zeros((N_AZ, N_RNG), bool)
            grid[np.rint((az[ok] + 90) / 180 * (N_AZ - 1)).astype(int), (r[ok] / RES).astype(int)] = True
            return points(grid, (235, 235, 235), 2)(fan)
        return np.asarray(lf.ts[:len(lf)], np.float64), g
    if src == "grt":
        c = DATA / "cache/radar_bev/clean" / trace
        prob = np.load(c / "prob.npy", mmap_mode="r")
        thr = opoint("rgrt_CR")

        def g(i, fan):
            p = np.clip(np.asarray(prob[i], np.float64) / 255.0, 1e-6, 1 - 1e-6)
            return heat(logit_heat(np.log(p / (1 - p)), thr), fan)
        return np.load(c / "ts.npy"), g
    if src in ("cfar", "ra", "ra_contrast"):
        r = np.load(WORK / seg["name"] / "radar.npz")
        if src == "cfar":
            cf = r["cfar"]
            return r["ts"], lambda i, fan: points(np.unpackbits(cf[i], axis=-1, count=N_RNG).astype(bool), (255, 196, 40), 4)(fan)
        from bev.ra_to_bev import to_polar
        ra = r["ra"]

        def g(i, fan):
            x = ra[i]
            if src == "ra_contrast":
                d = x.astype(np.float64) - np.median(x, axis=0, keepdims=True)
                x = np.rint(255 * np.clip(d / RA_CONTRAST_LEVELS, 0, 1)).astype(np.uint8)
            v = to_polar(x)[fan.j, fan.ir]
            return VIRIDIS[(255 * v).astype(np.uint8)], np.ones(len(v), bool)
        return r["ts"], g
    from scoreboard.defs import FOV_COLS
    if src.startswith("v5_"):
        o = np.load(DET_STORE / "occ" / src[3:] / f"{trace.replace('/', '__')}.npz")
        lvl = o["levels"]

        def g(i, fan):
            lg = np.full((N_AZ, N_RNG), -99.0)
            lg[FOV_COLS] = lvl[i].astype(np.float64) * 0.1 - 10.0 + 0.05
            return heat(logit_heat(lg, V5_OCC_THR), fan)
        return o["ts"], g
    from scoreboard.store import LogitReader
    col, key = LOGIT_COL[src]
    rd = LogitReader(LOGITS / col / key / f"realworld_{seg['capture']}")
    thr = opoint(col)

    def g(i, fan):
        lg = np.full((N_AZ, N_RNG), -99.0)
        lg[FOV_COLS] = rd.frame(i).astype(np.float64) * 0.1 - 10.0 + 0.05      # level = floor((logit + 10) / 0.1): bin centre
        return heat(logit_heat(lg, thr), fan)
    return rd.ts, g


_OP = None


def opoint(col: str) -> float:
    global _OP
    if _OP is None:
        _OP = json.load(open(OPOINTS))["fifth"]["s0"]
    return float(_OP[col]["cdmin"])


def clip_gamma(seg: dict) -> float:
    """Display gamma of a batch-B clip by the batch-A rule (realworld/det_stage.gamma_for) on 5 frames' central-crop grey level."""
    import cv2
    from realworld.det_stage import gamma_for
    cdir = seg["root"] / "iq1m" / seg["trace"] / "camera"
    cts = np.fromfile(cdir / "ts", "f8")
    cap = cv2.VideoCapture(str(cdir / "video.avi"))
    lum = []
    for t in np.linspace(seg["t0"], seg["t1"], 5):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(np.argmin(np.abs(cts - t))))
        ok, f = cap.read()
        if ok:
            h, w = f.shape[:2]
            lum.append(float(cv2.cvtColor(f[h // 4:3 * h // 4, w // 4:3 * w // 4], cv2.COLOR_BGR2GRAY).mean()))
    return round(gamma_for(float(np.median(lum))), 4)


def cmd_render(a) -> None:
    segs = segments()
    gam = json.load(open(DATA / "labels/det_gt/work/rows.json"))["gamma"]
    tasks = []
    for s in segs:
        if a.only and s["id"] not in a.only:
            continue
        (OUT / s["name"]).mkdir(parents=True, exist_ok=True)
        g = float(gam[s["trace"]]) if s["batch"] == "A" else clip_gamma(s)
        for view, fam, kw in views_of(s, g):
            if a.views and not any(view.startswith(v) for v in a.views):
                continue
            tasks.append((s, view, fam, kw))
    print(f"{len(tasks)} videos, {a.jobs} workers", flush=True)
    start = time.perf_counter()
    with get_context("spawn").Pool(a.jobs) as p:             # spawn: the parent has opened cv2 videos (clip_gamma); fork would deadlock
        for k, msg in enumerate(p.imap_unordered(render_view, tasks), 1):
            print(f"[{k}/{len(tasks)}] {msg}", flush=True)
    print(f"render done: {len(tasks)} videos in {time.perf_counter() - start:.0f}s", flush=True)


def cmd_readme(a) -> None:
    segs = segments()
    gam = json.load(open(DATA / "labels/det_gt/work/rows.json"))["gamma"]
    L = ["# Demo clips: real capture batch A", "",
         f"Generated by `eval/demo_clips/demo_clips.py readme` ({datetime.now(TZ):%Y-%m-%d}). Scripts and method: `eval/demo_clips/README.md` in the repo.",
         "", "Every view of a segment is its own mp4: the same 10 s of radar time, 30 fps, 1920 x 1080, H.264 High / yuv420p (plays in Keynote, "
         "PowerPoint and browsers). `<view>.mp4` is labelled (title, clock, legend); `<view>_bare.mp4` is the same picture without text. "
         "A `.png` beside each mp4 is its middle frame. A source slower than 30 Hz holds its latest frame; the labelled version states the rate.",
         "", "All data are stored outputs or classical signal processing on CPU (no model was run for these clips). Model maps: fold fifth, seed 0 "
         "(Track A checkpoints, the Protocol v4 real-capture shards), drawn above each model's frozen operating threshold. "
         "Boxes: det-gt-rw-A-v1 counted labels (deduplicated), from the nearest 1.25 Hz label row, moved into the shown frame with the "
         "KISS-ICP ego pose; a walking person can be up to ~0.5 m off between label rows.", "",
         "## Segments", "", "| folder | condition | capture, local time | duration | why |", "|---|---|---|---|---|"]
    for s in segs:
        where = f"window {s['window']}" if s["batch"] == "A" else f"batch B clip, {s['start_s']}-{s['start_s'] + s['dur_s']} s"
        L.append(f"| `{s['name']}` | {s['condition']} | {s['capture']} {where}, {datetime.fromtimestamp(s['t0'], TZ):%H:%M:%S}"
                 f"-{datetime.fromtimestamp(s['t1'], TZ):%H:%M:%S %Z} | {s['t1'] - s['t0']:.1f} s | {s['reason']} |")
    L += ["", "## Views (each also as `_bare`)", "", "| view | what | rate |", "|---|---|---|",
          "| `camera` | fisheye camera as recorded | 30 Hz |", "| `camera_boxes` | camera with the label boxes projected (fisheye model, self-calibrated extrinsics) | 30 Hz, boxes 1.25 Hz |",
          "| `camera_lifted`, `camera_lifted_boxes` | night only: display gamma of the label pages (det-gt-rw-A-v1), to show what is there | 30 Hz |"]
    for src in ("lidar", "grt", "cfar", "camera", "fusion_grt", "fusion_cfar"):
        L.append(f"| `bev_{src}`, `bev_{src}_boxes` | {SRC[src][0]}: {SRC[src][1]} | {SRC[src][2]} |")
    L += [f"| `ra_spectrum` | {SRC['ra'][0]}: {SRC['ra'][1]} | {SRC['ra'][2]} |",
          f"| `ra_spectrum_contrast` | {SRC['ra_contrast'][1]} | {SRC['ra_contrast'][2]} |",
          "| `camera_det_<c, cr_grt, cr_cfar>` | segments 01-05: camera with that v5 model's detections (dashed) and the labels (solid) | 30 Hz, detections 5 Hz |",
          "| `bev_v5_<c, cr_grt, cr_cfar>_det` | segments 01-05: that v5 model's own occupancy with its detections and the labels | 5 Hz |", "",
          "Colours: model maps use inferno (dark purple = just above the threshold, yellow = logit +4 or more); LiDAR cells white; CFAR points amber; "
          "RA spectrum viridis; boxes cyan = pedestrian, green = vehicle. Orange lines = camera FOV (-55.9 / +56.3 deg); "
          "camera-based maps are blank outside it. Every BEV view has the same geometry (ego at the bottom centre, 22.4 m radius, 40 px/m), "
          "so bare views can be stacked or cross-faded in a slide.", "",
          "## Batch B extras (06, 07): " + B_NOTE, "",
          "**Ground truth coverage (det-gt-rw-B-v1, frozen, PR #79)**, 5 Hz rows of each window with a label frame: "
          + "; ".join(f"`{s['name']}` " + "{} of {}".format(*b_coverage(s["trace"], s["t0"], s["t1"])) for s in segs if s["batch"] == "B") + ".", "",
          "Night-rain clips recorded 2026-11-15 (batch B, `data/iq1m/realworld/2026-11-15.*`). No model was run on them. Views: `camera` (and "
          "`camera_lifted`), `bev_lidar` (every LiDAR return in GRT's height band, 10 Hz: the recipe of the GT export), the two RA spectrum views, "
          "and `camera_boxes`, `camera_lifted_boxes`, `bev_lidar_boxes`. These draw the frozen counted labels (solid cyan / green as batch A, ignore "
          "regions not drawn) only while the shown 5 Hz row is a label frame, never carried to an unlabelled row. The labelled versions say "
          "'no label on this frame' otherwise; the bare versions show no boxes there.", "",
          "## Model detections (v5, segments 01-05)", "",
          "Demo-only forwards of the v5 detection models C, C+R-GRT and C+R-CFAR (fold fifth, seed 0 checkpoints, never retrained or re-thresholded here) on every "
          "stride-4 row (5 Hz) of the five windows, by `eval/demo_clips/v5_demo_det.py` into `data_s4/realworld_v4/explore/demo_v5det` (not a formal result). "
          "GPU: one NVIDIA TITAN RTX on server5 (sm_75, bf16 emulated), batch 4, 0.042 GPU-h including the smoke run; the models were trained on Blackwell, "
          "so the outputs are not bit-identical to a Blackwell forward.", "",
          "- Drawn: dashed magenta = pedestrian, dashed yellow = vehicle, with the score; solid cyan / green = det-gt-rw-A-v1 labels.",
          "- Operating point per model and class: NMS radius chosen on fifth validation (1.0 m pedestrian, 2.0 m vehicle for all three) and the score at "
          "0.1 FP per frame on the same validation (det-v1 section 4.3, near bucket, det-gt-v1-dev labels): see `opoints.json` in the store.",
          "- **Box sizes are nominal** (pedestrian 0.6 x 0.6 x 1.7 m, vehicle 4.5 x 1.9 x 1.5 m): the v5 heads predict a centre and a class only. "
          "Vehicle heading = principal axis of the vehicle-mask blob at the peak.",
          "- Only detections inside the scored region (camera FOV, < 22.4 m) are drawn.",
          "- The BEV map under the boxes is the same network's occupancy channel, shown above logit -3.5 (display only; v5 has no occupancy operating point).",
          "- Thresholds come from I/Q-1M validation and are not re-chosen on the captures, so expect misses and false positives (the day radar is weak on "
          "these captures, and the camera is dark at night).", "",
          "## Not rendered", "", "- **Gate map**: no gated-head (GRLF) forward exists on the real captures; gate maps are stored only for the development "
          "folds (`data_s4/scoreboard/gates/`). Rendering one needs a model forward (GPU).", "",
          "## Files", ""]
    for s in segs:
        files = sorted((OUT / s["name"]).glob("*.mp4"))
        size = sum(f.stat().st_size for f in files) / 1e6
        L.append(f"- `{s['name']}/`: {len(files)} mp4 ({size:.0f} MB): " + ", ".join(f"`{f.stem}`" for f in files if not f.stem.endswith("_bare")))
    L.append("")
    (OUT / "README.md").write_text("\n".join(L))
    print(f"wrote {OUT / 'README.md'}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("radar")
    r.add_argument("--batch", type=int, default=4)
    r.add_argument("--force", action="store_true")
    r.add_argument("--only", nargs="*", help="segment ids")
    q = sub.add_parser("render")
    q.add_argument("--jobs", type=int, default=4)
    q.add_argument("--only", nargs="*", help="segment ids")
    q.add_argument("--views", nargs="*", help="view name prefixes")
    sub.add_parser("readme")
    a = p.parse_args()
    {"radar": cmd_radar, "render": cmd_render, "readme": cmd_readme}[a.cmd](a)


if __name__ == "__main__":
    main()
