"""LiDAR height above ground per trace (feeds configs/calibration/camera_height.yaml).

Per trace, 60 frames spread over the trace; per frame, ground height = mode of z over forward
points (the middle half of the destaggered columns) 1.5-6 m away and more than 12 deg below the
horizon. Prints the median and p10 / p90 over frames. Runs in the GRT env:
  python bev/lidar_ground_height.py outdoor baum centre ...
roverd cannot read the last frame of some traces (e.g. bike/edgewood.back), so it is skipped.
"""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from roverd.sensors import OSLidarDepth
from roverd.transforms.ouster import Destagger
from iq1m_paths import FULL_DATA
D = FULL_DATA / "iq1m"
split = sys.argv[1]; traces = sys.argv[2:]
bins = np.arange(-3.0, 0.0, 0.02)
for t in traces:
    lid = OSLidarDepth(f"{D}/{split}/{t}/lidar")
    alt = np.radians(json.load(open(f"{D}/{split}/{t}/lidar/lidar.json"))["beam_intrinsics"]["beam_altitude_angles"])
    n = len(lid); hs = []
    for i in np.linspace(0, n - 2, 60).astype(int):
        r = np.asarray(Destagger()(lid[int(i)]).rng)[0, 0].astype(np.float32) / 1000.0
        w = r.shape[1]; r = r[:, w // 4: 3 * w // 4]
        z = r * np.sin(alt)[:, None]; rh = r * np.cos(alt)[:, None]
        m = (r > 0) & (rh > 1.5) & (rh < 6) & (alt[:, None] < np.radians(-12))
        if m.sum() < 200: continue
        h, e = np.histogram(z[m], bins); hs.append(-(e[h.argmax()] + 0.01))
    hs = np.array(hs)
    print(f"{split}/{t:18s} height {np.median(hs):.2f} m  (p10 {np.percentile(hs,10):.2f}, p90 {np.percentile(hs,90):.2f}, n {len(hs)})", flush=True)
