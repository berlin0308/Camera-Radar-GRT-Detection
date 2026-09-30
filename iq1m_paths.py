"""Where the data lives. One place, so a whole pipeline can be pointed at a different root.

IQ1M_DATA    data root (default /home/nas/Personal/Berlin/data): iq1m/ (traces), iq1m-checkpoints/,
             cache/ (BEV caches, all frame-aligned with cache/lidar_bev/clean/<trace>/ts.npy),
             results/, figures/, logs/.
IQ1M_STRIDE  exporters that walk GRT's test dataloader (bev/export_lidar_bev.py, bev/grt_to_bev.py)
             keep every IQ1M_STRIDE-th frame (default 1 = every frame).

The degradation sweep (2026-09-30) runs on every 4th GT frame (5 Hz):
  IQ1M_DATA=/home/nas/Personal/Berlin/data_s4 IQ1M_STRIDE=4
`data_s4/` has its own cache/ and results/ and symlinks to the raw data; its clean caches are
slices of the full ones (scripts/make_subset_root.py), so every tool works on it unchanged.
"""
import os
from pathlib import Path

DATA = Path(os.environ.get("IQ1M_DATA", "/home/nas/Personal/Berlin/data"))
STRIDE = int(os.environ.get("IQ1M_STRIDE", "1"))
