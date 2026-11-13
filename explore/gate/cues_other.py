"""Cues that read finished caches only: GRT map mass and entropy, CFAR detection count, camera brightness / contrast / sharpness, ego speed.

All are per scored row (every 4th GT row of a test trace), for the input variant a row used. No LiDAR, GT or score is read. Writes
<OUT>/other/<kind>/<variant>/<trace>.npz (kind: grt, cfar, cam) with `rows` and the cue columns; the functions below are importable (and unit-tested on arrays).

  python -m explore.gate.cues_other --traces outdoor/fifth ...        # every variant and trace
"""
import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402

from explore.gate.paths import OUT, V4, refuse_final  # noqa: E402
from iq1m_paths import DATA  # noqa: E402

FOV = yaml.safe_load(open(REPO / "configs/fov.yaml"))
AZ = np.linspace(-90.0, 90.0, 1024)
FOV_COLS = np.flatnonzero((AZ >= FOV["az_min"]) & (AZ <= FOV["az_max"]))
_H = np.zeros(256, np.float64)
_p = np.clip(np.arange(256) / 255.0, 1e-6, 1 - 1e-6)
_H[:] = -(_p * np.log2(_p) + (1 - _p) * np.log2(1 - _p))
_H[0] = _H[255] = 0.0            # p = 0 or 1 exactly: no entropy


def grt_cues(prob_u8: np.ndarray) -> np.ndarray:
    """prob_u8 [n, 1024, 256] uint8 (sigmoid x 255) -> [n, 2]: log(1 + sum p) and the mean binary entropy in bits, both over the FOV columns."""
    x = prob_u8[:, FOV_COLS, :]
    mass = x.sum(axis=(1, 2), dtype=np.float64) / 255.0
    ent = _H[x].mean(axis=(1, 2))
    return np.stack([np.log1p(mass), ent], axis=1)


def cam_cues(rgb: np.ndarray) -> np.ndarray:
    """rgb [n, H, W, 3] uint8 -> [n, 3]: mean grey level, grey standard deviation, log(1e-3 + variance of the Laplacian)."""
    out = np.zeros((len(rgb), 3))
    for i, im in enumerate(rgb):
        g = cv2.cvtColor(np.ascontiguousarray(im), cv2.COLOR_RGB2GRAY).astype(np.float32)
        out[i] = [g.mean(), g.std(), np.log(1e-3 + cv2.Laplacian(g, cv2.CV_32F).var())]
    return out


def cam_cues_absent() -> np.ndarray:
    """The camera-absent row feeds an all-zero image."""
    return cam_cues(np.zeros((1, 240, 448, 3), np.uint8))[0]


def cfar_counts(frames: np.ndarray, offs: np.ndarray, have: np.ndarray, rows: np.ndarray, sweeps: int = 5, stride: int = 4) -> np.ndarray:
    """Detections in the `sweeps`-sweep window of each of `rows`. The cache lists, for every row in `have` (ascending), its window of radar frames ending at the row's reference
    frame; the reference frame of row r is `stride` * r + c, c read off the first row's (full) window. `offs` [len(frames)+1] are the cumulative detection offsets.
    A window is looked up by frame value, so rows of other phases in the same cache (train rows) cannot shift it."""
    c = int(frames[sweeps - 1]) - stride * int(have[0])
    ref = stride * np.asarray(rows, np.int64) + c
    if not np.all(np.diff(frames) > 0):
        raise ValueError("frames are not strictly increasing")
    lo = np.searchsorted(frames, ref - sweeps + 1, side="left")
    hi = np.searchsorted(frames, ref, side="right")
    if np.any(hi == lo) or np.any(hi - lo > sweeps) or np.any(frames[hi - 1] != ref) or np.any(frames[hi - 1] - frames[lo] != hi - lo - 1):
        raise ValueError("a row's window is not in the cache")
    return (offs[hi] - offs[lo]).astype(np.float64)


def pose_speed(pose_file: Path, ts: np.ndarray, win: float = 0.3) -> np.ndarray:
    """Ego speed (m/s) at `ts`: central difference of the trace's `_radar/pose.npz` position over +-`win` s (the formula of eval/ego_speed_curve.slam_speed). Agrees with the
    clean cache's speed.npy on outdoor/fifth (r = 0.999, mean absolute difference 0.007 m/s)."""
    z = np.load(pose_file)
    t, pos = z["t"], z["pos"][:, :3]
    v = np.zeros(len(t))
    lo, hi = np.searchsorted(t, t - win), np.minimum(np.searchsorted(t, t + win) - 1, len(t) - 1)
    ok = hi > lo
    v[ok] = np.linalg.norm(pos[hi[ok]] - pos[lo[ok]], axis=1) / (t[hi[ok]] - t[lo[ok]])
    return np.interp(ts, t, v)


def _pick(rows_have: np.ndarray, rows: np.ndarray) -> np.ndarray:
    pos = {int(r): i for i, r in enumerate(rows_have)}
    return np.array([pos[int(r)] for r in rows])


def run_grt(variant: str, trace: str, rows: np.ndarray) -> np.ndarray:
    root = (DATA / "cache/radar_bev" / "clean") if variant == "clean" else (V4 / "cache/radar_bev" / variant)   # clean from the formal cache, as the v4 runs
    p = np.load(root / trace / "prob.npy", mmap_mode="r")
    res = [grt_cues(np.asarray(p[rows[i:i + 64]])) for i in range(0, len(rows), 64)]
    return np.concatenate(res)


def run_cfar(variant: str, trace: str, rows: np.ndarray) -> np.ndarray:
    from iq1m_paths import STRIDE
    d = V4 / "cache/cfar_meta" / variant / trace
    have = np.load(d / "rows.npy")
    frames, offs = np.load(d / "frames.npy"), np.load(d / "offs.npy")
    return np.log1p(cfar_counts(frames, offs, have, rows, stride=STRIDE))[:, None]


def run_cam(variant: str, trace: str, rows: np.ndarray) -> np.ndarray:
    d = V4 / "cache/frames" / variant / trace
    have = np.load(d / "rows.npy")
    rgb = np.load(d / "rgb.npy", mmap_mode="r")
    idx = _pick(have, rows)
    return np.concatenate([cam_cues(np.asarray(rgb[idx[i:i + 64]])) for i in range(0, len(idx), 64)])


def build(kind: str, variant: str, trace: str) -> Path:
    refuse_final(trace)
    out = OUT / "other" / kind / variant / (trace.replace("/", "_") + ".npz")
    if out.exists():
        return out
    rows = np.load(V4 / "cache/rows/test" / (trace + ".npy"))
    vals = {"grt": run_grt, "cfar": run_cfar, "cam": run_cam}[kind](variant, trace, rows)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out.with_suffix(".tmp.npz"), rows=rows, v=vals)
    out.with_suffix(".tmp.npz").replace(out)
    return out


RADAR_VARIANTS = ["clean"] + [f"{c}_s{l}" for c in ("rain", "snow", "smoke", "mud") for l in (1, 2, 3, 4)]
CAMERA_VARIANTS = ["clean"] + [f"{c}_s{l}" for c in ("night", "rain", "snow", "smoke", "mud") for l in (1, 2, 3, 4)]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--traces", nargs="+", required=True)
    p.add_argument("--kinds", nargs="+", default=["grt", "cfar", "cam"])
    a = p.parse_args()
    for t in a.traces:
        for kind in a.kinds:
            for v in (CAMERA_VARIANTS if kind == "cam" else RADAR_VARIANTS):
                f = build(kind, v, t)
                print(kind, v, t, f.name, flush=True)


if __name__ == "__main__":
    main()
