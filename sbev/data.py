"""Frames of the Simple-BEV baseline (docs/designs/simple-bev-baseline.md): protocol v3.1's items, each under its own scenario.

An item (trace, GT row, scenario) needs camnet's cylindrical image of the scenario's camera variant, the radar map of its radar variant
(A: GRT's prob.npy; B: CFAR), and the clean-LiDAR GT. Camera images come from camnet's own code path (camnet.data.CamBevSet: pinhole,
augment/camera_physics on it, then the cylinder), so they are the images camnet saw. Training and validation images and CFAR maps are
precomputed once (sbev/frames.py, sbev/cfar_rows.py) under $SB/cache; test frames are made on the fly.
"""
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from fusion.dev_split import refuse_final
from iq1m_paths import DATA

from sbev.common import FOLD_LONG, degrade_arg, sb_root, variants  # noqa: F401

N_AZ, N_RNG = 1024, 256


def items_of(fold: str) -> tuple[list, list, list]:
    """Protocol v3.1's training and validation items of a fold, and its test traces (fusion.token_adapter_scale.fold_items)."""
    from fusion.token_adapter_scale import fold_items
    train, val, test = fold_items(FOLD_LONG[fold])
    return train, val, refuse_final(test)


def val_views(val: list) -> dict:
    """Validation views as the scoreboard: 'assigned' (each frame's own scenario) and 'clean'."""
    return {"assigned": list(val), "clean": [(t, r, "clean") for t, r, _ in val]}


def needs(items: list) -> tuple[dict, dict]:
    """{(camera variant, trace): rows} and {(radar variant, trace): rows} that an item list reads."""
    cam, rad = {}, {}
    for t, r, s in items:
        c, v = variants(s)
        cam.setdefault((c, t), set()).add(int(r))
        rad.setdefault((v, t), set()).add(int(r))
    return ({k: np.array(sorted(v)) for k, v in cam.items()}, {k: np.array(sorted(v)) for k, v in rad.items()})


class RowStore:
    """A finished {rows.npy, <name>.npy} pair under $SB/cache: row -> array, raising on a row that was not written."""

    def __init__(self, folder: Path, name: str) -> None:
        rows = np.load(folder / "rows.npy")          # written last: a finished pair
        self.arr = np.load(folder / f"{name}.npy", mmap_mode="r")
        assert len(self.arr) == len(rows), folder
        self.pos = {int(r): i for i, r in enumerate(rows)}
        self.folder = folder

    def __getitem__(self, row: int) -> np.ndarray:
        if row not in self.pos:
            raise KeyError(f"{self.folder}: row {row} was not precomputed")
        return np.array(self.arr[self.pos[row]])


class Sources:
    """Per-process readers. radar: 'grt' (uint8 prob, /255 on the GPU) or 'cfar' (0/1)."""

    def __init__(self, radar: str, root: Path) -> None:
        self.radar, self.root = radar, root
        self._gt, self._cyl, self._frames, self._rad = {}, {}, {}, {}

    def gt(self, t: str, row: int) -> np.ndarray:
        if t not in self._gt:
            refuse_final([t])
            self._gt[t] = np.load(DATA / "cache/lidar_bev/clean" / t / "occ.npy", mmap_mode="r")
        return np.unpackbits(np.asarray(self._gt[t][row]), axis=-1, count=N_RNG).astype(bool)

    def image(self, t: str, row: int, cam: str) -> np.ndarray:
        """uint8 [240, 448, 3]: camnet's cylinder cache for a clean frame that has one, else the precomputed image."""
        if cam == "clean":
            if t not in self._cyl:
                from camnet.data import TraceFrames
                self._cyl[t] = TraceFrames(refuse_final([t])[0], need_gt=False)
            img = self._cyl[t].cached("cyl", row)
            if img is not None:
                return img
        k = (cam, t)
        if k not in self._frames:
            self._frames[k] = RowStore(self.root / "cache/frames" / cam / t, "rgb")
        return self._frames[k][row]

    def radar_map(self, t: str, row: int, v: str) -> np.ndarray:
        """uint8 [1024, 256]."""
        k = (v, t)
        if self.radar == "grt":
            if k not in self._rad:
                refuse_final([t])
                d = DATA / "cache/radar_bev" / v / t
                valid = np.load(d / "valid.npy") if (d / "valid.npy").exists() else None
                self._rad[k] = (np.load(d / "prob.npy", mmap_mode="r"), valid)
            arr, valid = self._rad[k]
            if valid is not None and not valid[row]:
                raise KeyError(f"radar_bev/{v}/{t}: row {row} is not valid")
            return np.array(arr[row])            # a copy: torch.from_numpy warns on a read-only memmap view
        if k not in self._rad:
            self._rad[k] = RowStore(self.root / "cache/cfar" / v / t, "occ")
        return np.unpackbits(self._rad[k][row], axis=-1, count=N_RNG)


class ItemSet(Dataset):
    """items[order[j]] -> (image uint8 [3, 240, 448], radar uint8 [1024, 256], GT bool [1024, 256])."""

    def __init__(self, items: list, radar: str, root: Path, order=None) -> None:
        self.items, self.radar, self.root = items, radar, root
        self.order = np.arange(len(items)) if order is None else np.asarray(order)
        self.src = None

    def __len__(self) -> int:
        return len(self.order)

    def __getitem__(self, j: int):
        if self.src is None:
            self.src = Sources(self.radar, self.root)
        t, row, scen = self.items[int(self.order[j])]
        cam, rv = variants(scen)
        img = self.src.image(t, row, cam)
        return (torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1), torch.from_numpy(self.src.radar_map(t, row, rv)),
                torch.from_numpy(self.src.gt(t, row)))


def image_mix_columns(t: str, row: int, sector_deg: float) -> np.ndarray:
    """bool [448]: the cylinder's image columns whose azimuth falls in the BEV sector of a mix (augment.lidar_corrupt.sector_mask at the frame's
    LiDAR time, as fusion.dataset._one_input), so the camera mix is applied in image space."""
    from augment.lidar_corrupt import sector_mask
    from sbev.model import FOV_DEG, IMG
    lts = np.load(DATA / "cache/lidar_bev/clean" / t / "lidar_ts.npy", mmap_mode="r")
    cols = sector_mask(float(lts[row]), float(sector_deg))
    az = np.linspace(FOV_DEG[0], FOV_DEG[1], IMG[1])
    return cols[np.rint((az + 90.0) / 180.0 * (N_AZ - 1)).astype(int)]


class TestSet(Dataset):
    """One test row's input on one trace, every `stride`-th GT row: (image, radar, GT). The image is made on the fly through camnet's CamBevSet."""

    def __init__(self, t: str, rows: np.ndarray, spec: dict, radar: str, rcfar_root: Path | None) -> None:
        refuse_final([t])
        self.t, self.rows, self.spec, self.radar, self.rcfar_root = t, np.asarray(rows), spec, radar, rcfar_root
        self.cam = spec["camera"][len("tc_"):]
        mix = spec.get("mix") or {}
        self.mix_cam = mix["camera"][len("tc_"):] if "camera" in mix else None
        self.sector = float(mix["sector_deg"]) if self.mix_cam else None
        self.sets = None
        self.src = Sources("grt", None)     # GT always; GRT's radar map in variant A
        self._cfar = None

    def __len__(self) -> int:
        return len(self.rows)

    def _image(self, cam: str, row: int) -> np.ndarray:
        from camnet.data import CamBevSet, TraceFrames
        if self.sets is None:
            tf = TraceFrames(self.t, need_gt=False)
            self.sets = {c: CamBevSet({self.t: tf}, [], degrade=degrade_arg(c)) for c in {self.cam, self.mix_cam} - {None}}
        return _cambev_row(self.sets[cam], self.t, row)[0]

    def _cfar_map(self, row: int) -> np.ndarray:
        if self._cfar is None:
            d = self.rcfar_root / self.spec["radar"] / self.t
            gt_ts = np.load(DATA / "cache/lidar_bev/clean" / self.t / "ts.npy")
            ts = np.load(d / "ts.npy")
            pos = np.searchsorted(gt_ts, ts)
            assert np.array_equal(gt_ts[pos], ts), d
            self._cfar = (np.load(d / "occ.npy", mmap_mode="r"), {int(p): i for i, p in enumerate(pos)})
        arr, pos = self._cfar
        return np.unpackbits(np.asarray(arr[pos[row]]), axis=-1, count=N_RNG)

    def __getitem__(self, k: int):
        row = int(self.rows[k])
        img = self._image(self.cam, row)
        if self.mix_cam:
            other = self._image(self.mix_cam, row)
            cols = torch.from_numpy(image_mix_columns(self.t, row, self.sector))
            img = img.clone()
            img[:, :, cols] = other[:, :, cols]
        rad = self.src.radar_map(self.t, row, self.spec["radar"]) if self.radar == "grt" else self._cfar_map(row)
        return img, torch.from_numpy(np.ascontiguousarray(rad)), torch.from_numpy(self.src.gt(self.t, row))


def _cambev_row(ds, t: str, row: int):
    """CamBevSet.__getitem__ for (t, row) without building an item list: same code, the item set to this one row."""
    ds.items = [(t, row)]
    return ds[0]
