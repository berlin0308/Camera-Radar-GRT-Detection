"""Measured availability per sensor (Phase 1b S0.2, 10/09): per coarse azimuth column and per frame, 0 = unusable, 1 = clean.

  u_C = min(brightness / B0, contrast_far / CF0)        camera: dark (night) or flat horizon (smoke, snow, rain)
  u_L = min(obs / OBS0, far_reach / FAR0)                LiDAR: nothing observed (our dropout) or no column reaching
                                                         beyond 10 m (scattering clutter: bev/lidar_clutter.py)
  u_R = GRT's own confidence (unchanged)
Constants = clean validation statistics of the six training traces (`--stats`; medians for the per-column terms, the
10th percentile for the frame-level far-reach fraction so that 90 % of clean frames count as fully available). The
GRADE side track (docs/grade-benchmark.md) found contrast_far the only camera score that tracks real smoke (rho
-0.85) and brightness the only one that sees night; the dark-channel transmittance is circular on our simulator and is
not used. Everything is clipped to [0, 1]: a term above its clean median counts as 1 (night S2's gain-amplified
contrast is not "more available"). TAU_C / TAU_L (frame-level 10th percentiles on clean) are the selector's drop
thresholds (eval/selector.py). Both Stage-1 heads read the two per-column channels (fusion/dataset.py layout `physics`).

  python eval/availability.py --stats     # recompute the constants (prints them; paste them above)
  python eval/availability.py --check     # medians per level and Spearman(u, severity) on the validation tail
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bev.lidar_clutter import far_frac  # noqa: E402
from iq1m_paths import CACHE, DATA  # noqa: E402

B0, CF0, OBS0 = 80.7, 146.0, 0.129          # clean validation medians (training traces, FOV columns), 10/09
# scale "p10" (10/09 night, after pp_att_phys): per-column clean validation 10th percentiles, so that a clean sensor
# reads u ~ 1 (frame-mean median 0.98-1.00 on clean) instead of 0.60-0.75 with the medians; a post-hoc calibration of
# the scale, decided after seeing that a = u under-used clean sensors (docs/experiments.md 10/09)
B10, CF10, OBS10 = 40.0, 45.0, 0.010
SCALES = {"median": (B0, CF0, OBS0), "p10": (B10, CF10, OBS10)}
FAR0 = 0.063                                 # clean validation p10 of the far-reach fraction (--stats, 10/09)
FAR0_ADJ = 0.067                             # same, far-reach fraction over the *observed* columns (D*-v2, 10/12)
TAU_C, TAU_L = 0.62, 0.36                   # clean validation p10 of the frame-level u (--stats, 10/09)
FOV = slice(48, 208)                        # +-56 deg of the 256 coarse columns
TRAIN = ["outdoor/shadyside.central", "outdoor/shadyside.west", "bike/edgewood.back", "bike/edgewood.out",
         "bike/ptbreeze.back", "bike/ptbreeze.out"]


def u_camera(quality: np.ndarray, scale: str = "median") -> np.ndarray:
    """quality.npy rows [n, 3, 256] (brightness, contrast near, contrast far) -> [n, 256]."""
    b0, cf0, _ = SCALES[scale]
    q = quality.astype(np.float32)
    return np.minimum(np.clip(q[:, 0] / b0, 0, 1), np.clip(q[:, 2] / cf0, 0, 1))


def u_lidar(obs: np.ndarray, clutter: np.ndarray, scale: str = "median") -> np.ndarray:
    """obs.npy rows [n, 256, 64] (traversability, uint8) + clutter.npy rows [n, 3, 256] -> [n, 256]; the far-reach
    term is a frame-level quantity (a wall in front of one column is not clutter) broadcast to every column."""
    o = np.clip(obs.astype(np.float32).mean(-1) / 255 / SCALES[scale][2], 0, 1)
    far = np.clip(far_frac(np.asarray(clutter)) / FAR0, 0, 1).astype(np.float32)
    return np.minimum(o, far[:, None])


def _dir(sensor: str, variant: str, trace: str) -> Path:
    return CACHE / ("camera_bev" if sensor == "C" else "lidar_bev") / variant / trace


# Radar availability (D*-v3, 10/13; bev/radar_cube_stats.py, bev/ego_speed_cache.py). Frame term = speed ramp x entropy
# term; both constants are not fitted on test data: SPEED_RAMP = 0.2 x v_max is where GRT Fig. 20 (bike chirp) and our
# fifth curve both flatten; H_OK = clean p90 of the frame-mean Doppler entropy on the training traces' clean cubes
# (set from --stats; 0.90 until measured), H = 1 is a pure-noise cube (mud S3 reads 0.98).
SPEED_RAMP, SPEED_FLOOR, H_OK = 0.2, 0.0, 0.892


def u_radar_frame(speed: float, v_max: float, entropy: float) -> float:
    """Per-frame radar credibility in [0, 1] from ego-speed / max Doppler and the cube's mean Doppler entropy."""
    f = max(SPEED_FLOOR, min(1.0, speed / (SPEED_RAMP * v_max)))
    g = max(0.0, min(1.0, (1.0 - entropy) / (1.0 - H_OK)))
    return float(f * g)


def u_radar_cell(entropy_cell: np.ndarray) -> np.ndarray:
    """[8, 256] per-cell Doppler entropy -> [8, 256] credibility (1 = coherent return, 0 = noise-like)."""
    return np.clip((1.0 - entropy_cell.astype(np.float32)) / (1.0 - H_OK), 0, 1)


def far_reach_adj(obs: np.ndarray, clutter: np.ndarray, scale: str = "p10") -> np.ndarray:
    """[n]: D*-v2 (10/12) frame-level reach term = far-reach fraction over the columns the LiDAR still observes
    (obs term >= 0.5), / FAR0_ADJ, clipped. A LiDAR with 80 % of its columns blocked (mud sector) keeps full trust in
    the healthy ones (plain far_frac halved it); scattering clutter and our dropout still drive it to 0 (clean p10
    0.067, smoke S3 median 0.009, mud S3 0.078 vs 0.013 raw; training traces)."""
    o = np.clip(obs.astype(np.float32).mean(-1) / 255 / SCALES[scale][2], 0, 1)[:, FOV]
    obs_cols = (o >= 0.5).mean(-1)
    far = (np.asarray(clutter)[:, 2, FOV] / 255 * 22.3744 > 10.0).mean(-1)
    return np.clip(far / np.maximum(obs_cols, 0.1) / FAR0_ADJ, 0, 1).astype(np.float32)


def load_u(sensor: str, variant: str, trace: str, rows=slice(None)) -> np.ndarray | None:
    d = _dir(sensor, variant, trace)
    if sensor == "C":
        return u_camera(np.load(d / "quality.npy", mmap_mode="r")[rows]) if (d / "quality.npy").exists() else None
    if not (d / "clutter.npy").exists():
        return None
    return u_lidar(np.load(d / "obs.npy", mmap_mode="r")[rows], np.load(d / "clutter.npy", mmap_mode="r")[rows])


def frame_u(sensor: str, variant: str, trace: str, rows=slice(None)) -> np.ndarray:
    """[n]: frame-level availability = the per-column u averaged over the FOV (an absent sensor = 0)."""
    if variant == "full_dropout":
        return np.zeros(len(np.load(CACHE / "lidar_bev/clean" / trace / "ts.npy")[rows]))
    u = load_u(sensor, variant, trace, rows)
    assert u is not None, f"{sensor} {variant} {trace}: availability cache missing"
    return u[:, FOV].mean(-1)


def spearman(x, y):
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1])


def _val_rows(sensor: str, variant: str, trace: str):
    d = _dir(sensor, variant, trace)
    if not (d / ("quality.npy" if sensor == "C" else "obs.npy")).exists():
        return None
    n = len(np.load(d / "ts.npy"))
    return slice(int(0.85 * n), n)


def stats() -> None:
    q, o, far, uc, ul = [], [], [], [], []
    for t in TRAIN:
        r = _val_rows("C", "tc_clean", t)
        qq = np.asarray(np.load(_dir("C", "tc_clean", t) / "quality.npy", mmap_mode="r")[r])[:, :, FOV].astype(float)
        q.append(qq.mean(-1))
        r = _val_rows("L", "g_clean", t)
        d = _dir("L", "g_clean", t)
        o.append(np.asarray(np.load(d / "obs.npy", mmap_mode="r")[r])[:, FOV].astype(float).mean((1, 2)) / 255)
        far.append(far_frac(np.load(d / "clutter.npy", mmap_mode="r")[r]))
        uc.append(frame_u("C", "tc_clean", t, r)); ul.append(frame_u("L", "g_clean", t, r))
    q, o, far, uc, ul = map(np.concatenate, (q, o, far, uc, ul))
    print(f"B0 = {np.median(q[:, 0]):.1f}, CF0 = {np.median(q[:, 2]):.1f}, OBS0 = {np.median(o):.3f} (clean medians)")
    print(f"FAR0 = {np.percentile(far, 10):.3f} (clean p10 of the far-reach fraction; median {np.median(far):.3f})")
    print(f"TAU_C = {np.percentile(uc, 10):.2f}, TAU_L = {np.percentile(ul, 10):.2f} (clean p10 of frame u; "
          f"medians {np.median(uc):.2f} / {np.median(ul):.2f}; frames dropped on clean: "
          f"{(uc < TAU_C).mean():.2f} / {(ul < TAU_L).mean():.2f} with the constants above)")


def check() -> None:
    assert np.allclose(u_camera(np.array([[[80.7] * 256, [0] * 256, [146.0] * 256]], np.float32)), 1.0)
    c = np.zeros((1, 3, 256), np.uint8); c[0, 1] = 255; c[0, 2] = 255                 # every column reaches far
    assert np.allclose(u_lidar(np.full((1, 256, 64), 40), c), 1.0)                 # 40 / 255 > OBS0: clipped to 1
    c[0, 2] = 0                                                                        # nothing beyond 10 m anywhere
    assert np.all(u_lidar(np.full((1, 256, 64), 255), c) == 0)
    for sensor, prefix in (("C", "tc_"), ("L", "g_")):
        for cond in ("night", "smoke", "rain", "snow", "mud"):
            xs, ys = [], []
            for lvl, var in [(0, "clean")] + [(l, f"{cond}_s{l}") for l in (1, 2, 3, 4)]:
                for t in TRAIN:
                    r = _val_rows(sensor, prefix + var, t)
                    if r is None or load_u(sensor, prefix + var, t, slice(0, 1)) is None:
                        continue
                    xs.append(frame_u(sensor, prefix + var, t, r)); ys.append(np.full(len(xs[-1]), lvl))
            if len(xs) < 2:
                continue
            x, y = np.concatenate(xs), np.concatenate(ys)
            med = [round(float(np.median(x[y == l])), 2) for l in sorted(np.unique(y))]
            tau = TAU_C if sensor == "C" else TAU_L
            drop = [round(float((x[y == l] < tau).mean()), 2) for l in sorted(np.unique(y))]
            mono = all(a >= b for a, b in zip(med, med[1:]))
            print(f"u_{sensor} {cond:6s} levels {sorted(np.unique(y).tolist())} medians {med} dropped {drop} "
                  f"Spearman {spearman(x, y):+.2f} {'monotone' if mono else 'NOT monotone'}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--stats", action="store_true")
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    if a.stats:
        stats()
    if a.check:
        check()
