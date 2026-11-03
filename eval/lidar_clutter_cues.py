"""Per-cell LiDAR clutter cues: radar agreement and temporal persistence (10/15, Gate 1 report §9 item 2).

Question: when a degraded LiDAR map has a return in a cell, can we tell a real surface from simulator clutter without
labels? Two label-free cues, both per cell:
  radar    GRT radar probability at that cell (max over a small polar window; radar sees through smoke).
  persist  the same world point was also a LiDAR return GAP frames (1 s) earlier, after warping the previous
           map into the current frame with the SLAM poses (tolerance TOL_M). Walls persist, airborne clutter is
           re-drawn every frame.
Labels (analysis only): a LiDAR cell is "real" if within (±DIL_AZ, ±DIL_RNG) bins of a clean GT cell, else "clutter".
Part A: per-frame counts by range band, and AUROC of each cue (real vs clutter) per variant and band.
Part B: LiDAR-alone Chamfer (m) before / after dropping cells that BOTH cues call clutter; the radar threshold is the
clean 5th percentile of the radar cue on real cells of a *training* trace (no tuning on Hahner).
Writes results/sweep/lidar_clutter_cues_<trace>.md and .npz.

  python eval/lidar_clutter_cues.py --trace outdoor/fifth --every 5
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from scipy import ndimage

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from eval.polar_chamfer import PolarChamfer2D  # noqa: E402
from iq1m_paths import DATA  # noqa: E402

N_AZ, N_RNG = 1024, 256
DIL_AZ, DIL_RNG = 3, 2          # "real" tolerance around GT (≈ 0.5° and ≈ 0.17 m)
WIN_AZ, WIN_RNG = 4, 2          # radar cue window (max-pool)
TOL_M, GRID_M, HALF_M = 0.3, 0.1, 23.0
GAP = 5                         # persistence look-back in cached frames (5 x 0.2 s = 1 s; a sensor-locked fog ring moves ~1.4 m)
BANDS = [(0, 3), (3, 6), (6, 10), (10, 23)]
RADAR_FOR = lambda v: "clean" if v.split("_", 1)[-1] == "clean" else v.split("_", 1)[-1].replace("hsmoke", "smoke")
FOV = yaml.safe_load(open(REPO / "configs/fov.yaml"))
AZ = np.linspace(-90.0, 90.0, N_AZ)
FOVM = (AZ >= FOV["az_min"]) & (AZ <= FOV["az_max"])


def unpack(a) -> np.ndarray:
    return np.unpackbits(np.asarray(a), axis=-1, count=N_RNG).astype(bool)


def poses(trace: str, ts: np.ndarray) -> np.ndarray:
    """[n, 3] (x, y, yaw) of the SLAM trajectory at ts (s), z-up assumed."""
    r = np.genfromtxt(DATA / "iq1m" / trace / "_slam/trajectory.csv", delimiter=",", skip_header=1)
    t, x, y = r[:, 2] * 1e-9, r[:, 5], r[:, 6]
    qx, qy, qz, qw = r[:, 8], r[:, 9], r[:, 10], r[:, 11]
    yaw = np.unwrap(np.arctan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy ** 2 + qz ** 2)))
    return np.stack([np.interp(ts, t, x), np.interp(ts, t, y), np.interp(ts, t, yaw)], -1)


def xy(occ: np.ndarray, res: float, sign: float) -> np.ndarray:
    i, j = np.nonzero(occ)
    a, r = np.deg2rad(AZ[i]) * sign, (j + 0.5) * res
    return np.stack([r * np.cos(a), r * np.sin(a)], -1)


def persist(prev: np.ndarray, cur: np.ndarray, p0, p1, res: float, sign: float) -> np.ndarray:
    """bool per True cell of `cur` (np.nonzero order): a previous-frame return lies within TOL_M after warping."""
    q = xy(prev, res, sign)
    c, s = np.cos(p0[2]), np.sin(p0[2])
    w = np.stack([p0[0] + c * q[:, 0] - s * q[:, 1], p0[1] + s * q[:, 0] + c * q[:, 1]], -1)      # prev -> world
    c, s = np.cos(p1[2]), np.sin(p1[2])
    d = w - p1[:2]
    q1 = np.stack([c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]], -1)                    # world -> current
    n = int(2 * HALF_M / GRID_M)
    g = np.zeros((n, n), bool)
    k = np.floor((q1 + HALF_M) / GRID_M).astype(int)
    ok = (k >= 0).all(1) & (k < n).all(1)
    g[k[ok, 0], k[ok, 1]] = True
    g = ndimage.binary_dilation(g, iterations=int(round(TOL_M / GRID_M)))
    p = xy(cur, res, sign)
    k = np.floor((p + HALF_M) / GRID_M).astype(int)
    ok = (k >= 0).all(1) & (k < n).all(1)
    out = np.zeros(len(p), bool)
    out[ok] = g[k[ok, 0], k[ok, 1]]
    return out


def auroc(pos: np.ndarray, neg: np.ndarray) -> float:
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    x = np.concatenate([pos, neg]).astype(np.float64)
    rk = np.argsort(np.argsort(x, kind="mergesort"), kind="mergesort").astype(np.float64)
    # average ranks for ties
    _, inv, cnt = np.unique(x, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, weights=rk)
    rk = (sums / cnt)[inv] + 1
    return float((rk[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


class Trace:
    def __init__(self, trace: str) -> None:
        self.trace = trace
        c = DATA / "cache"
        self.gt = np.load(c / "lidar_bev/clean" / trace / "occ.npy", mmap_mode="r")
        self.ts = np.load(c / "lidar_bev/clean" / trace / "lidar_ts.npy")
        rj = json.load(open(DATA / "iq1m" / trace / "radar/radar.json"))
        self.res = float(rj["range_resolution"])
        self.pose = poses(trace, self.ts)
        self.c = c

    def lidar(self, v):
        return np.load(self.c / "lidar_bev" / v / self.trace / "occ.npy", mmap_mode="r")

    def radar(self, v):
        return np.load(self.c / "radar_bev" / RADAR_FOR(v) / self.trace / "prob.npy", mmap_mode="r")


def sign_check(T: Trace, frames) -> float:
    """Pick the azimuth sign that makes clean GT persist (a geometry check on clean data only)."""
    best = None
    for s in (1.0, -1.0):
        f = np.mean([persist(unpack(T.gt[t - GAP]), unpack(T.gt[t]) & FOVM[:, None], T.pose[t - GAP], T.pose[t], T.res, s).mean()
                     for t in frames[:60]])
        print(f"  azimuth sign {s:+.0f}: clean GT persistence {f:.3f}", flush=True)
        best = (f, s) if best is None or f > best[0] else best
    return best[1]


def cues(T: Trace, v: str, frames, sign: float, rng, keep=400):
    L, R = T.lidar(v), T.radar(v)
    rows, counts = [], []
    for t in frames:
        g = unpack(T.gt[t]) & FOVM[:, None]
        l = unpack(L[t]) & FOVM[:, None]
        gd = ndimage.binary_dilation(g, structure=np.ones((2 * DIL_AZ + 1, 2 * DIL_RNG + 1), bool))
        ld = ndimage.binary_dilation(l, structure=np.ones((2 * DIL_AZ + 1, 2 * DIL_RNG + 1), bool))
        i, j = np.nonzero(l)
        real = gd[i, j]
        rmax = ndimage.maximum_filter(np.asarray(R[t]), size=(2 * WIN_AZ + 1, 2 * WIN_RNG + 1))[i, j] / 255.0
        per = persist(unpack(L[t - GAP]), l, T.pose[t - GAP], T.pose[t], T.res, sign)
        r_m = (j + 0.5) * T.res
        lost = g & ~ld
        counts.append([real.sum(), (~real).sum(), lost.sum()]
                      + [((~real) & (r_m >= a) & (r_m < b)).sum() for a, b in BANDS]
                      + [(real & (r_m >= a) & (r_m < b)).sum() for a, b in BANDS])
        sel = rng.permutation(len(i))[:keep]
        rows.append(np.stack([r_m[sel], rmax[sel], per[sel], real[sel]], -1))
    return np.concatenate(rows).astype(np.float32), np.asarray(counts)


def filtered_chamfer(T: Trace, v: str, frames, sign: float, tau: float):
    """LiDAR-alone Chamfer (m) raw / radar-only filter / persistence-only / both-agree filter."""
    L, R = T.lidar(v), T.radar(v)
    metric = PolarChamfer2D(mode="chamfer")
    out = []
    for t in frames:
        g = unpack(T.gt[t]) & FOVM[:, None]
        l = unpack(L[t]) & FOVM[:, None]
        i, j = np.nonzero(l)
        rlow = ndimage.maximum_filter(np.asarray(R[t]), size=(2 * WIN_AZ + 1, 2 * WIN_RNG + 1))[i, j] / 255.0 < tau
        nper = ~persist(unpack(L[t - GAP]), l, T.pose[t - GAP], T.pose[t], T.res, sign)
        res = []
        for drop in (np.zeros(len(i), bool), rlow, nper, rlow & nper):
            m = l.copy()
            m[i[drop], j[drop]] = False
            res.append(float(metric(torch.from_numpy(m[None]), torch.from_numpy(g[None]))) * T.res)
        out.append(res)
    return np.asarray(out)


def main() -> None:
    global GAP
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--trace", default="outdoor/fifth")
    p.add_argument("--calib-trace", default="outdoor/shadyside.west", help="clean training trace for the radar threshold")
    p.add_argument("--variants", nargs="+", default=["g_clean", "g_smoke_s3", "g_hsmoke_s2", "g_hsmoke_s3", "g_hsmoke_s4"])
    p.add_argument("--every", type=int, default=5)
    p.add_argument("--gap", type=int, default=GAP)
    args = p.parse_args()
    GAP = args.gap
    rng = np.random.default_rng(0)
    T = Trace(args.trace)
    frames = np.arange(GAP, len(T.ts), args.every)
    print(f"{args.trace}: {len(frames)} frames, range res {T.res:.4f} m", flush=True)
    sign = sign_check(T, frames)

    # clean calibration of the radar threshold on a training trace
    C = Trace(args.calib_trace)
    cf = np.arange(GAP, len(C.ts), args.every * 4)
    csign = sign_check(C, cf)
    pre = args.variants[0].split("_", 1)[0]  # g_ (filter v2) or u_ (formal)
    crow, _ = cues(C, f"{pre}_clean", cf, csign, rng)
    tau = float(np.percentile(crow[crow[:, 3] == 1, 1], 5))
    cper = float(crow[crow[:, 3] == 1, 2].mean())
    print(f"radar threshold (clean p5 on real cells, {args.calib_trace}) = {tau:.3f}; clean real-cell persistence {cper:.3f}", flush=True)

    lines = [f"# LiDAR clutter cues on `{args.trace}` ({len(frames)} frames, every {args.every}th; ±56° FOV)\n",
             f"Labels: a LiDAR return cell is *real* if a clean-GT cell lies within ±{DIL_AZ} az / ±{DIL_RNG} range bins, else *clutter*. "
             f"Radar cue = GRT probability, max over ±{WIN_AZ} az × ±{WIN_RNG} range bins. Persistence = a return within {TOL_M} m "
             f"{GAP} cached frames ({GAP * 0.2:.1f} s) earlier after SLAM warping (azimuth sign {sign:+.0f}, chosen by clean-GT persistence). "
             f"Radar threshold τ = {tau:.3f} = clean p5 on real cells of `{args.calib_trace}` (not tuned on the test variants); "
             f"clean real-cell persistence there {cper:.3f}.\n",
             "## A. What each simulator does to the LiDAR map (mean cells per frame)\n",
             "| variant | real | clutter | lost GT | clutter by range " + " / ".join(f"{a}–{b} m" for a, b in BANDS) + " |",
             "|---|---|---|---|---|"]
    store, aur = {}, []
    for v in args.variants:
        rows, cnt = cues(T, v, frames, sign, rng)
        store[v] = rows
        m = cnt.mean(0)
        lines.append(f"| {v} | {m[0]:.0f} | {m[1]:.0f} | {m[2]:.0f} | " + " / ".join(f"{x:.0f}" for x in m[3:3 + len(BANDS)]) + " |")
        for a, b in [(0, 23)] + BANDS:
            s = rows[(rows[:, 0] >= a) & (rows[:, 0] < b)]
            pos, neg = s[s[:, 3] == 1], s[s[:, 3] == 0]
            aur.append((v, f"{a}–{b} m", len(pos), len(neg), auroc(pos[:, 1], neg[:, 1]), auroc(pos[:, 2], neg[:, 2]),
                        auroc(pos[:, 1] + pos[:, 2], neg[:, 1] + neg[:, 2]),
                        float(pos[:, 1].mean()) if len(pos) else np.nan, float(neg[:, 1].mean()) if len(neg) else np.nan,
                        float(pos[:, 2].mean()) if len(pos) else np.nan, float(neg[:, 2].mean()) if len(neg) else np.nan))
        print(f"  {v}: real {m[0]:.0f} clutter {m[1]:.0f} lost {m[2]:.0f}", flush=True)
    lines += ["\n## B. Can the cues tell real from clutter? (AUROC, 0.5 = no; sampled cells)\n",
              "| variant | range | real / clutter cells | AUROC radar | AUROC persist | AUROC radar + persist | radar mean real / clutter | persist rate real / clutter |",
              "|---|---|---|---|---|---|---|---|"]
    for v, band, npos, nneg, a1, a2, a3, rp, rn, pp, pn in aur:
        lines.append(f"| {v} | {band} | {npos} / {nneg} | {a1:.3f} | {a2:.3f} | {a3:.3f} | {rp:.2f} / {rn:.2f} | {pp:.2f} / {pn:.2f} |")

    lines += ["\n## C. LiDAR-alone Chamfer (m) after dropping cells the cues call clutter\n",
              "| variant | raw | drop if radar < τ | drop if not persistent | drop if both (radar < τ and not persistent) |",
              "|---|---|---|---|---|"]
    ch = {}
    for v in args.variants:
        c = filtered_chamfer(T, v, frames[::2], sign, tau)
        ch[v] = c
        mn = c.mean(0)
        lines.append(f"| {v} | {mn[0]:.3f} | {mn[1]:.3f} | {mn[2]:.3f} | {mn[3]:.3f} |")
        print(f"  chamfer {v}: " + " ".join(f"{x:.3f}" for x in mn), flush=True)
    out = DATA / "results/sweep" / f"lidar_clutter_cues_{'' if pre == 'g' else pre + '_'}{args.trace.replace('/', '_')}.md"
    out.write_text("\n".join(lines) + "\n")
    np.savez(out.with_suffix(".npz"), tau=tau, sign=sign, **{f"cells_{k}": v for k, v in store.items()},
             **{f"chamfer_{k}": v for k, v in ch.items()})
    print("\n".join(lines)); print("->", out)


if __name__ == "__main__":
    assert abs(auroc(np.array([1., 2, 3]), np.array([0., 0.5])) - 1.0) < 1e-9
    assert abs(auroc(np.array([1., 1]), np.array([1., 1])) - 0.5) < 1e-9
    main()
