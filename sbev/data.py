"""Inputs of protocol v4's runs (docs/experiments.md "Protocol v4"): clean-only training items, and test rows with their zero-shot variants.

A row's input is (camera image, radar input, GT). The camera image is camnet's 240 x 448 cylinder: GRT's own 35 traces' clean frames come from camnet's cylinder
cache, everything else from $V4/cache/frames (sbev/frames_v4.py). The radar input is GRT's probability map (uint8 [1024, 256]; clean from the formal cache, degraded
from $V4/cache/radar_bev, rebuilt under radar protocol v3.2) or the CFAR meta voxels (float [4, Z, X], from $V4/cache/cfar_meta with 5 swept frames), or nothing.
"""
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from fusion.dev_split import refuse_final
from iq1m_paths import DATA
from sbev.common import COLUMNS, FOLD_LONG, ROWS21, sb_root_v4

N_AZ, N_RNG = 1024, 256
TEST_STRIDE = 4


def items_of(fold: str) -> tuple[list, list, list]:
    """The clean-split training and validation items of a fold ((trace, row, scenario); v4 reads every one as clean) and its test traces."""
    from fusion.token_adapter_scale import fold_items
    train, val, test = fold_items(FOLD_LONG[fold])
    return train, val, refuse_final(test)


def test_rows(trace: str) -> np.ndarray:
    return np.arange(0, len(np.load(DATA / "cache/lidar_bev/clean" / refuse_final([trace])[0] / "ts.npy")), TEST_STRIDE)


def row_spec(row: str) -> dict:
    """A test row's input variants: camera, radar, and which modality is absent. Night: the radar is the clean one (by construction)."""
    from scoreboard.defs import SCEN
    if row == "camera_absent":
        return {"camera": "clean", "radar": "clean", "keep_cam": 0.0, "keep_rad": 1.0}
    if row == "radar_absent":
        return {"camera": "clean", "radar": "clean", "keep_cam": 1.0, "keep_rad": 0.0}
    s = SCEN[row]
    return {"camera": s["camera"][len("tc_"):], "radar": s["radar"], "keep_cam": 1.0, "keep_rad": 1.0}


def shard_key(spec: dict, kind: str) -> str:
    """What a row's input depends on for a column of radar kind `kind` ("none" camera only, "grt" / "cfar" camera + radar, "radar" radar only), as a path-safe string:
    rows with the same input share a shard."""
    c = "none" if spec["keep_cam"] == 0 else spec["camera"]
    r = "none" if spec["keep_rad"] == 0 else spec["radar"]
    if kind == "none":
        return f"c-{c}"
    if kind == "radar":
        return f"r-{r}"
    return f"c-{c}__r-{r}"


class RowStore:
    """A finished {rows.npy, <name>.npy} pair: GT row -> array."""

    def __init__(self, folder: Path, name: str) -> None:
        rows = np.load(folder / "rows.npy")          # written last: a finished pair
        self.arr = np.load(folder / f"{name}.npy", mmap_mode="r")
        assert len(self.arr) == len(rows), folder
        self.pos = {int(r): i for i, r in enumerate(rows)}
        self.folder = folder

    def __getitem__(self, row: int) -> np.ndarray:
        if row not in self.pos:
            raise KeyError(f"{self.folder}: row {row} is not in the cache")
        return np.array(self.arr[self.pos[row]])


class Sources:
    """Per-process readers for one column's inputs."""

    def __init__(self, radar: str) -> None:
        self.radar, self.v4 = radar, sb_root_v4()
        self._gt, self._cyl, self._frames, self._prob, self._meta, self._ra = {}, {}, {}, {}, None, {}

    def gt(self, t: str, row: int) -> np.ndarray:
        if t not in self._gt:
            self._gt[t] = np.load(DATA / "cache/lidar_bev/clean" / refuse_final([t])[0] / "occ.npy", mmap_mode="r")
        return np.unpackbits(np.asarray(self._gt[t][row]), axis=-1, count=N_RNG).astype(bool)

    def image(self, t: str, row: int, cam: str) -> np.ndarray:
        """uint8 [240, 448, 3]. A clean frame of one of GRT's traces is camnet's cylinder cache; any other frame is in $V4/cache/frames."""
        refuse_final([t])
        if cam == "clean":
            if t not in self._cyl:
                from camnet.data import TraceFrames
                self._cyl[t] = TraceFrames(t, need_gt=False)
            img = self._cyl[t].cached("cyl", row)
            if img is not None:
                return np.array(img)
        if (cam, t) not in self._frames:
            self._frames[(cam, t)] = RowStore(self.v4 / "cache/frames" / cam / t, "rgb")
        return self._frames[(cam, t)][row]

    def prob(self, t: str, row: int, v: str) -> np.ndarray:
        """GRT's probability map, uint8 [1024, 256]: clean from the formal cache (radar_bev/clean is not degraded), a degraded variant from the v3.2 rebuild."""
        if (v, t) not in self._prob:
            d = (DATA / "cache/radar_bev/clean" if v == "clean" else self.v4 / "cache/radar_bev" / v) / refuse_final([t])[0]
            valid = np.load(d / "valid.npy") if (d / "valid.npy").exists() else None
            self._prob[(v, t)] = (np.load(d / "prob.npy", mmap_mode="r"), valid)
        arr, valid = self._prob[(v, t)]
        if valid is not None and not valid[row]:
            raise KeyError(f"radar_bev/{v}/{t}: row {row} is not valid")
        return np.array(arr[row])

    def ra(self, t: str, row: int, v: str) -> np.ndarray:
        """C+R-RA (docs/designs/v4-ra-freeze.md): the cached native [128, 256] u8 range-azimuth map -> GRT's 1024 x 256 polar grid, uint8."""
        from bev.ra_to_bev import to_polar
        if (v, t) not in self._ra:
            self._ra[(v, t)] = RowStore(self.v4 / "cache/ra" / v / refuse_final([t])[0], "ra")
        return np.rint(255.0 * to_polar(self._ra[(v, t)][row])).astype(np.uint8)

    def meta(self, t: str, row: int, v: str) -> np.ndarray:
        if self._meta is None:
            from sbev.radar_meta import MetaSource
            self._meta = MetaSource(self.v4 / "cache/cfar_meta", DATA, sweeps=1 if self.radar == "cfar1" else 5)
        return self._meta.meta(v, refuse_final([t])[0], row)

    def radar_input(self, t: str, row: int, v: str):
        if self.radar == "grt":
            return torch.from_numpy(self.prob(t, row, v))
        if self.radar in ("cfar", "cfar1"):
            return torch.from_numpy(self.meta(t, row, v))
        if self.radar == "ra":
            return torch.from_numpy(self.ra(t, row, v))
        return torch.zeros(1)


class RowSet(Dataset):
    """(trace, row, spec) items -> (image uint8 [3, 240, 448], radar input, GT bool [1024, 256], keep_cam, keep_rad). Training and validation items are all clean."""

    def __init__(self, items: list, radar: str, order=None, images: bool = True) -> None:
        self.items, self.radar, self.images = items, radar, images
        self.order = np.arange(len(items)) if order is None else np.asarray(order)
        self.src = None

    def __len__(self) -> int:
        return len(self.order)

    def __getitem__(self, j: int):
        if self.src is None:
            self.src = Sources(self.radar)
        t, row, spec = self.items[int(self.order[j])]
        img = torch.from_numpy(self.src.image(t, row, spec["camera"])).permute(2, 0, 1) if self.images else torch.zeros(1)
        return img, self.src.radar_input(t, row, spec["radar"]), torch.from_numpy(self.src.gt(t, row)), spec["keep_cam"], spec["keep_rad"]


CLEAN = {"camera": "clean", "radar": "clean", "keep_cam": 1.0, "keep_rad": 1.0}


def clean_items(items: list) -> list:
    """v4 reads every training and validation frame as clean: (trace, row, scenario) -> (trace, row, clean spec)."""
    return [(t, r, CLEAN) for t, r, _ in items]
