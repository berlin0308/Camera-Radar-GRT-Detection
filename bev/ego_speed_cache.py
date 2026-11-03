"""Per-frame ego-speed from the SLAM trajectory for every stride-4 radar frame of a trace -> cache/radar_bev/clean/<trace>/speed.npy
(float32 [N], m/s; same frame order as ts.npy). Lever A1 (10/13): the per-frame radar credibility u_R = f(v / v_max) reads it;
v_max = doppler_resolution x n_chirps / 2 is stored next to it in speed_meta.json. The released `vel/small` head gives the same
speed to 0.06 m/s (eval/ego_speed_curve.py) and is the deployable estimator; the cache uses SLAM so no GPU is needed.

  python bev/ego_speed_cache.py --traces outdoor/fifth outdoor/shadyside.central ...
"""
import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402

from eval.ego_speed_curve import slam_speed  # noqa: E402
from iq1m_paths import DATA  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--traces", nargs="+", required=True)
    args = p.parse_args()
    for trace in args.traces:
        d = DATA / "cache/radar_bev/clean" / trace
        ts = np.load(d / "ts.npy")
        v = slam_speed(trace, ts).astype(np.float32)
        rj = json.load(open(DATA / "iq1m" / trace / "radar/radar.json"))
        v_max = rj["doppler_resolution"] * rj["shape"][0] / 2
        np.save(d / "speed.npy", v)
        json.dump({"v_max": v_max, "source": "_slam/trajectory.csv, central difference +-0.3 s", "frames": int(len(v)),
                   "median_m_s": float(np.median(v)), "frac_below_5pct": float((v < 0.05 * v_max).mean())}, open(d / "speed_meta.json", "w"), indent=2)
        print(f"{trace}: {len(v)} frames, v_max {v_max:.2f} m/s, median {np.median(v):.2f}, stopped (<5 %) {(v < 0.05 * v_max).mean():.3f}")


if __name__ == "__main__":
    main()
