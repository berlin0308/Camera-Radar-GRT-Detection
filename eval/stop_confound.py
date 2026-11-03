"""Is the stopped-radar penalty a speed effect or a scene effect? (10/14, follows eval/ego_speed_curve.py)

Stop episodes = runs of consecutive frames with SLAM speed < 5 % of v_max lasting >= MIN_STOP s. Each episode is paired
with the walking frames (speed >= 50 % of v_max) 1-3 s before it starts and 1-3 s after it ends: the same place
within a few metres. Per episode: mean Chamfer stopped vs nearby-walking for radar alone, C+R and the camera alone.
The camera is the scene control: it does not need ego-motion, so if the camera is no worse when stopped, the scene is
not harder and the radar penalty is the speed. Ratio CI = bootstrap over episodes (2000 resamples).
Writes results/sweep/stop_confound_<trace>.md.

  python eval/stop_confound.py --trace outdoor/fifth
"""
import argparse
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from iq1m_paths import DATA  # noqa: E402

MIN_STOP, NEAR = 1.0, (1.0, 3.0)
SERIES = {"radar": "R_t_clean_fov56", "C+R (g1)": "fusion_avail_resid_g1_clean_CR", "camera": "C_tc_clean_fov56"}


def episodes(ts: np.ndarray, stopped: np.ndarray) -> list[tuple[int, int]]:
    """[start, end) index runs of True lasting >= MIN_STOP s."""
    edges = np.flatnonzero(np.diff(np.r_[0, stopped.astype(int), 0]))
    return [(a, b) for a, b in zip(edges[::2], edges[1::2]) if ts[b - 1] - ts[a] >= MIN_STOP]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--trace", default="outdoor/fifth")
    args = p.parse_args()
    d = np.load(DATA / "cache/radar_bev/clean" / args.trace / "speed.npy")
    ts = np.load(DATA / "cache/radar_bev/clean" / args.trace / "ts.npy")
    import json
    v_max = json.load(open(DATA / "cache/radar_bev/clean" / args.trace / "speed_meta.json"))["v_max"]
    stopped, walking = d < 0.05 * v_max, d >= 0.5 * v_max
    ch = {}
    for k, name in SERIES.items():
        m = np.load(DATA / "results/chamfer" / name / args.trace / "metrics.npz")
        ch[k] = np.full(len(ts), np.nan)
        j = np.searchsorted(m["ts"], ts).clip(0, len(m["ts"]) - 1)
        ok = np.abs(m["ts"][j] - ts) < 1e-3
        ch[k][ok] = m["chamfer_m"][j[ok]]
    rows = []
    for a, b in episodes(ts, stopped):
        near = walking & (((ts >= ts[a] - NEAR[1]) & (ts <= ts[a] - NEAR[0])) | ((ts >= ts[b - 1] + NEAR[0]) & (ts <= ts[b - 1] + NEAR[1])))
        if near.sum() < 3:
            continue
        rows.append({k: (np.nanmean(c[a:b]), np.nanmean(c[near])) for k, c in ch.items()} | {"n": (b - a, int(near.sum())), "t": ts[a] - ts[0]})
    rng = np.random.default_rng(0)
    out = [f"# Stopped vs nearby-walking frames, `{args.trace}` (v_max {v_max:.2f} m/s)\n",
           f"Stop = speed < 5 % of v_max for >= {MIN_STOP:.0f} s; nearby = speed >= 50 % of v_max, {NEAR[0]:.0f}-{NEAR[1]:.0f} s before / after the stop. "
           f"{len(rows)} episodes, {sum(r['n'][0] for r in rows)} stopped and {sum(r['n'][1] for r in rows)} nearby frames.\n",
           "| series | stopped (mean over episodes) | nearby walking | ratio [95 % CI over episodes] |", "|---|---|---|---|"]
    for k in SERIES:
        s = np.array([r[k][0] for r in rows]); w = np.array([r[k][1] for r in rows])
        boots = [s[i].mean() / w[i].mean() for i in (rng.integers(0, len(rows), len(rows)) for _ in range(2000))]
        lo, hi = np.percentile(boots, [2.5, 97.5])
        out.append(f"| {k} | {s.mean():.3f} | {w.mean():.3f} | {s.mean() / w.mean():.2f}x [{lo:.2f}, {hi:.2f}] |")
    out += ["\n## Episodes\n", "| t (s) | stopped / nearby frames | radar stopped / nearby | camera stopped / nearby |", "|---|---|---|---|"]
    out += [f"| {r['t']:.0f} | {r['n'][0]} / {r['n'][1]} | {r['radar'][0]:.2f} / {r['radar'][1]:.2f} | {r['camera'][0]:.2f} / {r['camera'][1]:.2f} |" for r in rows]
    path = DATA / "results/sweep" / f"stop_confound_{args.trace.replace('/', '_')}.md"
    path.write_text("\n".join(out) + "\n")
    print("\n".join(out)); print("->", path)


if __name__ == "__main__":
    assert episodes(np.arange(10.0), np.array([0, 1, 1, 0, 1, 1, 1, 0, 0, 1], bool)) == [(1, 3), (4, 7)]
    main()
