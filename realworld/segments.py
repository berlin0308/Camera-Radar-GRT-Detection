"""Score-free covariates of a capture per 10 s window, and the window labels of docs/designs/v4-realworld.md (constants in configs/realworld_v4.yaml).

Nothing here reads a model output, a cache built for scoring or a score: only the raw LiDAR, camera, IMU, the timestamps and (for the ego speed)
realworld/kiss_pose.py's pose. Windows are 10 s of radar time from the capture's first radar frame, the bootstrap block length of protocol v4.

Per window:
  overhead   median over 1 Hz LiDAR scans of the share of the 2048 columns with a return 0.5-6 m away from a beam > 25 deg above the horizon
             (a ceiling; open sky or a tree canopy higher than ~3 m above the rig gives none or a patchy share)
  ground_h   median over the same scans of the LiDAR height above the ground (bev/lidar_ground_height.py's rule: mode of z of the forward points
             1.5-6 m away and > 12 deg below the horizon); NaN with < 200 such points
  speed      median planar speed of the pose (m/s), central difference over +-0.5 s; NaN without a pose
  pitch, roll  mean of the IMU's gravity direction (deg), atan2(-a_x, a_z) and atan2(a_y, a_z) of the window's mean acceleration
  luma       mean grey level (0-255) of the central crop [200:880, 300:1620] of 1 camera frame every 2 s
  sun_el     solar elevation at Pittsburgh (deg) at the window's middle (low-precision almanac, about 0.5 deg)
Labels (configs/realworld_v4.yaml): indoor (visual audit of the contact sheet, `indoor_windows`), static (pose speed), tilted (IMU); a window is
`primary` when it is none of them.

  python realworld/segments.py --traces realworld/<capture> ... [--pose-root <dir with <capture>/pose.npz>] --out <dir>      # <dir>/<capture>.json (+ .jpg contact sheet)
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):     # CPU rule: <= 8 threads, also when run directly
    os.environ[_v] = str(min(int(os.environ.get(_v, "8")), 8))

import argparse  # noqa: E402
import datetime as dt  # noqa: E402
import json
import math
import sys
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from iq1m_paths import FULL_DATA  # noqa: E402

WINDOW_S = 10.0
LAT, LON = 40.4406, -79.9959          # Pittsburgh
CROP = (slice(200, 880), slice(300, 1620))


def cfg() -> dict:
    return yaml.safe_load(open(REPO / "configs/realworld_v4.yaml"))


def sun_elevation(t: float, lat: float = LAT, lon: float = LON) -> float:
    """Solar elevation (deg) at unix time t; the low-precision almanac formula (good to ~0.5 deg, enough for day / civil twilight / night)."""
    n = t / 86400.0 + 2440587.5 - 2451545.0
    L = math.radians((280.460 + 0.9856474 * n) % 360)
    g = math.radians((357.528 + 0.9856003 * n) % 360)
    lam = L + math.radians(1.915 * math.sin(g) + 0.020 * math.sin(2 * g))
    eps = math.radians(23.439 - 4e-7 * n)
    ra = math.atan2(math.cos(eps) * math.sin(lam), math.cos(lam))
    dec = math.asin(math.sin(eps) * math.sin(lam))
    ha = math.radians(((18.697374558 + 24.06570982441908 * n) % 24) * 15 + lon) - ra
    la = math.radians(lat)
    return math.degrees(math.asin(math.sin(la) * math.sin(dec) + math.cos(la) * math.cos(dec) * math.cos(ha)))


def condition_of(sun_el_deg: float, c: dict) -> str:
    """Capture condition from the solar elevation alone: day above `day_min_deg`, night below `night_max_deg`, dusk in between."""
    if sun_el_deg > c["day_min_deg"]:
        return "day"
    return "night" if sun_el_deg < c["night_max_deg"] else "dusk"


def label_windows(w: dict, c: dict, indoor_ranges: list | None = None) -> dict:
    """Window arrays -> boolean labels. `indoor` comes from the visual audit (configs/realworld_v4.yaml `indoor_windows`: inclusive [first, last] window
    ranges), because no LiDAR cue tried separated hallways from tree canopy (docs/designs/v4-realworld.md); `overhead` is reported beside it.
    NaN covariates never exclude a window (a missing pose is not `static`)."""
    speed = np.asarray(w["speed"], float)
    pitch, roll = np.asarray(w["pitch"], float), np.asarray(w["roll"], float)
    indoor = np.zeros(len(speed), bool)
    for a, b in indoor_ranges or []:
        indoor[a:b + 1] = True
    static = np.nan_to_num(speed, nan=np.inf) < c["static_speed_max"]
    (p0, p1), (r0, r1) = c["pitch_range_deg"], c["roll_range_deg"]
    pitch, roll = np.nan_to_num(pitch, nan=(p0 + p1) / 2), np.nan_to_num(roll, nan=(r0 + r1) / 2)
    tilted = (pitch < p0) | (pitch > p1) | (roll < r0) | (roll > r1)
    return {"indoor": indoor.tolist(), "static": static.tolist(), "tilted": tilted.tolist(), "primary": (~indoor & ~static & ~tilted).tolist()}


def window_of(ts: np.ndarray, t0: float) -> np.ndarray:
    return np.floor((np.asarray(ts) - t0) / WINDOW_S).astype(int)


def lidar_stats(trace: str, t0: float, nwin: int) -> tuple:
    from roverd.sensors import OSLidarDepth
    from roverd.transforms.ouster import Destagger
    d = FULL_DATA / "iq1m" / trace / "lidar"
    lid = OSLidarDepth(str(d))
    alt = np.radians(json.load(open(d / "lidar.json"))["beam_intrinsics"]["beam_altitude_angles"])
    ts = np.asarray(lid.metadata.timestamps)
    over, gh = [[] for _ in range(nwin)], [[] for _ in range(nwin)]
    bins = np.arange(-3.0, 0.0, 0.02)
    up, down = alt > np.radians(25), alt < np.radians(-12)
    last = -1.0
    for i in range(len(ts) - 1):                   # roverd cannot read the last frame of some traces
        if ts[i] - last < 1.0:
            continue
        last = ts[i]
        k = int((ts[i] - t0) // WINDOW_S)
        if not 0 <= k < nwin:
            continue
        r = np.asarray(Destagger()(lid[int(i)]).rng)[0, 0].astype(np.float32) / 1000.0
        over[k].append(float((((r[up] > 0.5) & (r[up] < 6.0)).any(0)).mean()))
        w = r.shape[1]
        rf = r[:, w // 4: 3 * w // 4]
        z, rh = rf * np.sin(alt)[:, None], rf * np.cos(alt)[:, None]
        m = (rf > 0) & (rh > 1.5) & (rh < 6) & down[:, None]
        if m.sum() >= 200:
            h, e = np.histogram(z[m], bins)
            gh[k].append(-(e[h.argmax()] + 0.01))
    med = lambda v: float(np.median(v)) if v else float("nan")
    return [med(v) for v in over], [med(v) for v in gh]


def imu_stats(trace: str, t0: float, nwin: int) -> tuple:
    d = FULL_DATA / "iq1m" / trace / "imu"
    ts, acc = np.fromfile(d / "ts", "f8"), np.fromfile(d / "acc", "<f4").reshape(-1, 3).astype(np.float64)
    k = window_of(ts, t0)
    ok = (k >= 0) & (k < nwin)
    s = np.stack([np.bincount(k[ok], acc[ok, j], nwin) for j in range(3)], 1)
    n = np.bincount(k[ok], None, nwin)
    a = s / np.where(n > 0, n, np.nan)[:, None]
    return np.degrees(np.arctan2(-a[:, 0], a[:, 2])).tolist(), np.degrees(np.arctan2(a[:, 1], a[:, 2])).tolist()


def speed_stats(pose_file: Path | None, t0: float, nwin: int) -> list:
    if pose_file is None or not pose_file.exists():
        return [float("nan")] * nwin
    z = np.load(pose_file)
    t, p = z["t"], z["pos"][:, :2]
    tq = np.arange(t[0] + 0.5, t[-1] - 0.5, 0.5)
    v = np.hypot(*(np.stack([np.interp(tq + 0.5, t, p[:, j]) - np.interp(tq - 0.5, t, p[:, j]) for j in range(2)])))
    k = window_of(tq, t0)
    return [float(np.median(v[k == i])) if (k == i).any() else float("nan") for i in range(nwin)]


def camera_stats(trace: str, t0: float, nwin: int, sheet: Path | None) -> list:
    import cv2
    cv2.setNumThreads(4)
    d = FULL_DATA / "iq1m" / trace / "camera"
    ts = np.fromfile(d / "ts", "f8")
    cap = cv2.VideoCapture(str(d / "video.avi"))
    vals, thumbs = [[] for _ in range(nwin)], {}
    for i in range(0, len(ts), 60):                # every 2 s at 30 Hz
        k = int((ts[i] - t0) // WINDOW_S)
        if not 0 <= k < nwin:
            continue
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, im = cap.read()
        if not ok:
            continue
        vals[k].append(float(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)[CROP].mean()))
        if sheet is not None and k not in thumbs and (ts[i] - t0) % WINDOW_S >= 4.0:
            thumbs[k] = cv2.resize(im, (192, 108))
    return [float(np.mean(v)) if v else float("nan") for v in vals], thumbs


def contact_sheet(path: Path, thumbs: dict, rep: dict, cols: int = 10) -> None:
    import cv2
    tiles = []
    for k in range(len(rep["window_start_s"])):
        im = thumbs.get(k, np.zeros((108, 192, 3), np.uint8)).copy()
        lab = [n for n in ("indoor", "static", "tilted") if rep["labels"][n][k]]
        color = (0, 255, 0) if rep["labels"]["primary"][k] else (0, 0, 255)
        cv2.rectangle(im, (0, 0), (191, 107), color, 3)
        cv2.putText(im, f"{k} {'/'.join(lab) or 'primary'}", (4, 14), 0, 0.4, (0, 255, 255), 1)
        cv2.putText(im, f"ov {rep['overhead'][k]:.2f} v {rep['speed'][k]:.1f} p {rep['pitch'][k]:.0f}", (4, 100), 0, 0.35, (255, 255, 0), 1)
        tiles.append(im)
    while len(tiles) % cols:
        tiles.append(np.zeros((108, 192, 3), np.uint8))
    cv2.imwrite(str(path), np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]), [cv2.IMWRITE_JPEG_QUALITY, 80])


def run(trace: str, pose_root: Path | None, out: Path, c: dict) -> dict:
    """Covariates and labels of one capture. The LiDAR, IMU and camera covariates of an earlier run (<out>/<name>.json + _thumbs.npz) are reused;
    the pose speed and the labels are always recomputed (so a rerun after the pose exists, or after a threshold change, is cheap)."""
    rts = np.fromfile(FULL_DATA / "iq1m" / trace / "radar/ts", "f8")
    t0 = float(rts[0])
    nwin = int((rts[-1] - t0) // WINDOW_S) + 1
    name = trace.split("/")[-1]
    out.mkdir(parents=True, exist_ok=True)
    old = out / f"{name}.json"
    if old.exists() and (out / f"{name}_thumbs.npz").exists():
        prev = json.load(open(old))
        over, gh, pitch, roll, luma = (prev[k] for k in ("overhead", "ground_h", "pitch", "roll", "luma"))
        z = np.load(out / f"{name}_thumbs.npz")
        thumbs = {int(k): z["img"][i] for i, k in enumerate(z["win"])}
    else:
        over, gh = lidar_stats(trace, t0, nwin)
        pitch, roll = imu_stats(trace, t0, nwin)
        luma, thumbs = camera_stats(trace, t0, nwin, out)
        ks = sorted(thumbs)
        np.savez(out / f"{name}_thumbs.npz", win=np.array(ks, int), img=np.stack([thumbs[k] for k in ks]) if ks else np.zeros((0, 108, 192, 3), np.uint8))
    speed = speed_stats(pose_root / name / "pose.npz" if pose_root else None, t0, nwin)
    mid = t0 + (np.arange(nwin) + 0.5) * WINDOW_S
    rep = {"trace": trace, "t0_unix": t0, "start_local": dt.datetime.fromtimestamp(t0, ZoneInfo("America/New_York")).isoformat(),
           "window_s": WINDOW_S, "window_start_s": (np.arange(nwin) * WINDOW_S).tolist(), "overhead": over, "ground_h": gh, "speed": speed,
           "pitch": pitch, "roll": roll, "luma": luma, "sun_el": [round(sun_elevation(float(m)), 2) for m in mid],
           "pose": str(pose_root / name / "pose.npz") if pose_root else None}
    rep["condition"] = condition_of(float(np.median(rep["sun_el"])), c["condition"])
    rep["labels"] = label_windows(rep, c["windows"], c.get("indoor_windows", {}).get(name))
    json.dump(rep, open(old, "w"), indent=1)
    contact_sheet(out / f"{name}.jpg", thumbs, rep)
    return rep


def summary(rep: dict) -> dict:
    lab = rep["labels"]
    prim = np.array(lab["primary"])
    def f(key):
        v = np.array(rep[key], float)[prim]
        return round(float(np.nanmedian(v)), 2) if np.isfinite(v).any() else None
    return {"trace": rep["trace"], "condition": rep["condition"], "windows": len(prim), **{n: int(np.sum(lab[n])) for n in ("indoor", "static", "tilted", "primary")},
            "primary_s": float(prim.sum() * rep["window_s"]), "luma_primary": f("luma"), "ground_h_primary": f("ground_h"), "speed_primary": f("speed"),
            "sun_el": [rep["sun_el"][0], rep["sun_el"][-1]]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--traces", nargs="+", required=True)
    ap.add_argument("--pose-root", type=Path, help="folder with <capture>/pose.npz (realworld/kiss_pose.py)")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    from fusion.dev_split import refuse_final
    refuse_final(a.traces)
    c = cfg()
    for t in a.traces:
        print(json.dumps(summary(run(t, a.pose_root, a.out, c))), flush=True)


if __name__ == "__main__":
    main()
