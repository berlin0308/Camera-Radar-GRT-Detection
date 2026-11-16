"""v5 extra 2, C+L and C+L+R inputs (docs/designs/v5-extra-lidar.md section 3).

LiDAR input: the unfiltered u_* caches of protocol v3 onwards (DATA/cache/lidar_bev/u_<variant>/<trace>/occ.npy, packed bool [rows, 1024, 32], row = the radar
cache row; returns within 0.6 m removed, band -0.3 ... 0.6 m), the LiDAR preprocessing every L column has used since v3.
Row specs: sbev.data_v5.row_spec_v5 plus a `lidar` key:
  clean, night S1-S4, camera_absent, radar_absent        u_clean
  <family>_s<k> and <family>_s<k>_rc                       u_<family>_s<k> (the camera and the LiDAR are degraded on both; _rc keeps the radar clean, 5.2)
  full_dropout                                             no returns (an empty map); camera and radar clean
  sector30, sector60                                       u_clean with augment.lidar_corrupt.sector_mask(radar ts, 30 / 60 deg) columns emptied (reproduces
                                                           the sector30 / sector60 caches' mask exactly); camera and radar clean
Training and validation frames: clean, LiDAR u_clean. New file only.
"""
import numpy as np
import torch

from sbev.data import CLEAN
from sbev.data_v5 import Targets, row_spec_v5
from sbev.data_v5x import SourcesV5x

LIDAR_ONLY_ROWS = ("full_dropout", "sector30", "sector60")
SECTOR_DEG = {"sector30": 30.0, "sector60": 60.0}
TRAIN_SPEC = {**CLEAN, "lidar": "u_clean"}


def row_spec_v5xl(row: str) -> dict:
    if row in LIDAR_ONLY_ROWS:
        return {**CLEAN, "lidar": row}
    s = dict(row_spec_v5(row))
    base = row[:-3] if row.endswith("_rc") else row
    s["lidar"] = "u_" + base if base.rsplit("_s", 1)[0] in ("rain", "snow", "smoke", "mud") else "u_clean"
    return s


def shard_key_v5xl(spec: dict, kind: str) -> str:
    """What a row's input depends on for a column of kind l / lgrt / ltok: rows with the same input share a forward pass."""
    c = "none" if spec["keep_cam"] == 0 else spec["camera"]
    key = f"c-{c}__l-{spec['lidar']}"
    if kind != "l":
        key += "__r-" + ("none" if spec["keep_rad"] == 0 else spec["radar"])
    return key


class SourcesV5xl(SourcesV5x):
    """sbev.data_v5x.SourcesV5x (GRT maps, tokens) plus the u_* LiDAR maps."""

    def __init__(self, kind: str) -> None:
        super().__init__({"l": "none", "lgrt": "grt", "ltok": "tok"}[kind])
        self.kind, self._lidar = kind, {}

    def lidar(self, t: str, row: int, v: str) -> np.ndarray:
        """uint8 0/1 [1024, 256]."""
        from fusion.dev_split import refuse_final
        from iq1m_paths import DATA
        if v == "full_dropout":
            return np.zeros((1024, 256), np.uint8)
        src = "u_clean" if v in SECTOR_DEG else v
        if (src, t) not in self._lidar:
            self._lidar[(src, t)] = np.load(DATA / "cache/lidar_bev" / src / refuse_final([t])[0] / "occ.npy", mmap_mode="r")
        occ = np.unpackbits(np.asarray(self._lidar[(src, t)][row]), axis=1)
        if v in SECTOR_DEG:
            from augment.lidar_corrupt import sector_mask
            occ[sector_mask(float(self.radar_ts(t)[row]), SECTOR_DEG[v])] = 0
        return occ

    def radar_ts(self, t: str) -> np.ndarray:
        if ("ts", t) not in self._lidar:
            from iq1m_paths import DATA
            self._lidar[("ts", t)] = np.load(DATA / "cache/lidar_bev/u_clean" / t / "ts.npy")
        return self._lidar[("ts", t)]

    def packed(self, t: str, row: int, spec: dict) -> torch.Tensor:
        lid = self.lidar(t, row, spec["lidar"])
        if self.kind == "l":
            return torch.from_numpy(lid)
        if spec["keep_rad"] == 0:
            r = np.zeros((1024, 512), np.float16) if self.kind == "ltok" else np.zeros((1024, 256), np.uint8)
        else:
            r = self.tokens(spec["radar"], t, row) if self.kind == "ltok" else self.prob(t, row, spec["radar"])
        if self.kind == "lgrt":
            return torch.from_numpy(np.stack([lid, r]))
        return torch.from_numpy(np.concatenate([r.astype(np.float16), lid.astype(np.float16)], axis=1))


class RowSetV5xl(torch.utils.data.Dataset):
    """sbev.data_v5.RowSetV5's items and outputs, with the packed LiDAR (+ radar) input. Items (trace, row, spec) carry a `lidar` key."""

    def __init__(self, items: list, kind: str, order=None, images: bool = True, targets: bool = True, grt5_set: str | None = None) -> None:
        assert grt5_set is None
        self.items, self.kind, self.images, self.targets = items, kind, images, targets
        self.order = np.arange(len(items)) if order is None else np.asarray(order)
        self.src = self.tg = None

    def __len__(self) -> int:
        return len(self.order)

    def __getitem__(self, j: int):
        if self.src is None:
            self.src, self.tg = SourcesV5xl(self.kind), Targets()
        t, row, spec = self.items[int(self.order[j])]
        spec = spec if "lidar" in spec else {**spec, "lidar": "u_clean"}      # train_v5.main's clean training items carry no lidar key: clean = u_clean
        img = torch.from_numpy(self.src.image(t, row, spec["camera"])).permute(2, 0, 1) if self.images else torch.zeros(1)
        out = (img, self.src.packed(t, row, spec), torch.from_numpy(self.src.gt(t, row)), spec["keep_cam"], spec["keep_rad"])
        if not self.targets:
            return out
        m, c, o, h = self.tg.of(t, row)
        return out + (torch.from_numpy(m), torch.from_numpy(c), torch.from_numpy(o), h)
