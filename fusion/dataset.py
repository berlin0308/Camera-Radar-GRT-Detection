"""Fusion-head data: per-frame stacks of R / L / C polar BEV + present flags + FOV mask.

Input tensor per frame, [7, 1024 az, 256 rng] (float32 in `build_input`, shipped as uint8):
  0 radar prob   (uint8 sigmoid*255 from bev/grt_to_bev.py, scaled to [0, 1])
  1 lidar occ    (0/1)
  2 camera occ   (0/1, or prob if the camera cache has prob.npy)
  3-5 present flags for radar / lidar / camera (constant planes; 0 = modality absent, input zeroed;
      a LiDAR frame with no returns is reported absent — sensor health check; a frame that a
      cache did not compute (its valid.npy is False, e.g. strided degraded camera) is absent too)
  6 FOV mask     (1 inside the common camera∩radar FOV, configs/fov.yaml)
Target: clean LiDAR GT occupancy (bool [1024, 256]).

All caches are frame-aligned with GRT's test dataloader (same radar timestamps); this is checked.
"""

import atexit
import os
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

N_AZ, N_RNG = 1024, 256
MODALITIES = ("radar", "lidar", "camera")
CACHE_DIR = {"radar": "radar_bev", "lidar": "lidar_bev", "camera": "camera_bev"}


def fov_columns(az_min: float, az_max: float) -> np.ndarray:
    az = np.linspace(-90.0, 90.0, N_AZ)
    return (az >= az_min) & (az <= az_max)


def to_uint8(x: np.ndarray) -> torch.Tensor:
    """Inputs travel to the GPU as uint8 (x * 255; exact for prob maps and 0/1 planes), 4x less
    host→device traffic than float32. Undo with `x.float() / 255` on the GPU (`fusion.train`)."""
    return torch.from_numpy(np.rint(x * 255.0).astype(np.uint8))


class TraceCache:
    """Lazy, memory-mapped access to every cached variant of one trace."""

    def __init__(self, cache: Path, trace: str) -> None:
        self.cache, self.trace = cache, trace
        gt_dir = cache / "lidar_bev/clean" / trace
        self.gt = np.load(gt_dir / "occ.npy", mmap_mode="r")
        self.ts = np.load(gt_dir / "ts.npy")
        self._arrays: dict[tuple[str, str], tuple[str, np.ndarray]] = {}
        self._valid: dict[tuple[str, str], np.ndarray | None] = {}

    def valid(self, modality: str, variant: str, i: int) -> bool:
        key = (modality, variant)
        if key not in self._valid:
            f = self.cache / CACHE_DIR[modality] / variant / self.trace / "valid.npy"
            self._valid[key] = np.load(f) if f.exists() else None
        return True if self._valid[key] is None else bool(self._valid[key][i])

    def has(self, modality: str, variant: str) -> bool:
        d = self.cache / CACHE_DIR[modality] / variant / self.trace
        return (d / "prob.npy").exists() or (d / "occ.npy").exists()

    def _array(self, modality: str, variant: str) -> tuple[str, np.ndarray]:
        key = (modality, variant)
        if key not in self._arrays:
            d = self.cache / CACHE_DIR[modality] / variant / self.trace
            ts = np.load(d / "ts.npy")
            if not np.array_equal(ts, self.ts):
                raise ValueError(f"{d}: frames not aligned with GT")
            # radar: always prob; camera: prob if present; lidar: binary occupancy
            use_prob = modality != "lidar" and (d / "prob.npy").exists()
            kind = "prob" if use_prob else "occ"
            self._arrays[key] = (kind, np.load(d / f"{kind}.npy", mmap_mode="r"))
        return self._arrays[key]

    def read(self, modality: str, variant: str, i: int) -> np.ndarray:
        kind, arr = self._array(modality, variant)
        if kind == "prob":
            return np.asarray(arr[i], dtype=np.float32) / 255.0
        return np.unpackbits(np.asarray(arr[i]), axis=-1, count=N_RNG).astype(np.float32)

    def target(self, i: int) -> np.ndarray:
        return np.unpackbits(np.asarray(self.gt[i]), axis=-1, count=N_RNG).astype(bool)


@dataclass(frozen=True)
class Item:
    trace: str
    index: int


def available_scenarios(caches: dict[str, TraceCache], scenarios: dict) -> dict[str, dict]:
    """Scenario -> {modality: variant or None (absent)} for scenarios usable on *all* traces."""
    usable = {}
    for name, spec in scenarios.items():
        resolved, ok = {}, True
        for m in MODALITIES:
            variant = spec[m]
            present = all(c.has(m, variant) for c in caches.values())
            if present:
                resolved[m] = variant
            elif m == "camera" and variant == "clean":
                resolved[m] = None  # camera not built yet: train / eval without it
            else:
                ok = False
        if ok:
            usable[name] = resolved
    return usable


def build_input(cache: TraceCache, i: int, spec: dict, fov: np.ndarray,
                drop: frozenset = frozenset()) -> np.ndarray:
    x = np.zeros((7, N_AZ, N_RNG), dtype=np.float32)
    for c, m in enumerate(MODALITIES):
        if spec[m] is None or m in drop or not cache.valid(m, spec[m], i):
            continue
        x[c] = cache.read(m, spec[m], i)
        # Sensor health check (decided 2026-09-25): a LiDAR frame with no returns at all is
        # reported as absent, as a real system would detect a dead / blocked sensor. Without
        # this, "present but empty" LiDAR dragged fusion 24% below radar-only (pilot, fifth).
        x[3 + c] = 0.0 if (m == "lidar" and not x[c].any()) else 1.0
    x[6, fov] = 1.0
    return x


class MemoryCache:
    """The training frames of one fold, copied from the NAS caches once into memmaps on the local
    disk (FUSION_CACHE_DIR, default a temporary directory under /tmp; deleted at exit).

    Random reads of ~260 KB radar maps from the NAS were the training bottleneck. Local-disk memmaps
    are almost as fast as RAM through the page cache but, unlike anonymous memory, the pages are
    reclaimable, so a 50 GB training set does not hit the 60 GiB memory limit of the session
    (2026-09-30: two fusion runs in RAM at once were OOM-killed). Same `read` / `target` interface
    as `TraceCache`, indexed by item position.
    """

    def __init__(self, caches: dict[str, TraceCache], items: list[Item],
                 scenarios: dict[str, dict]) -> None:
        variants = sorted({(m, spec[m]) for spec in scenarios.values() for m in MODALITIES
                           if spec[m] is not None})
        n = len(items)
        by_trace: dict[str, list[int]] = {}
        for k, it in enumerate(items):
            by_trace.setdefault(it.trace, []).append(k)
        self.dir = Path(tempfile.mkdtemp(prefix="fusion_cache_", dir=os.environ.get("FUSION_CACHE_DIR")))
        atexit.register(shutil.rmtree, self.dir, ignore_errors=True)

        def alloc(name: str, shape: tuple) -> np.ndarray:
            return np.lib.format.open_memmap(self.dir / f"{name}.npy", "w+", np.uint8, shape)

        self.gt = alloc("gt", (n, N_AZ, N_RNG // 8))
        self.arrays: dict[tuple[str, str], tuple[str, np.ndarray]] = {}
        self.valids = {key: np.ones(n, dtype=bool) for key in variants}
        for t, ks in by_trace.items():
            ks = np.asarray(ks)
            rows = np.asarray([items[k].index for k in ks])
            order = np.argsort(rows)  # read the memmap front to back
            ks, rows = ks[order], rows[order]
            self.gt[ks] = caches[t].gt[rows]
            for key in variants:
                kind, arr = caches[t]._array(*key)
                if key not in self.arrays:
                    self.arrays[key] = (kind, alloc(f"{key[0]}_{key[1]}", (n,) + arr.shape[1:]))
                self.arrays[key][1][ks] = arr[rows]
                self.valids[key][ks] = [caches[t].valid(*key, int(r)) for r in rows]
        self.nbytes = self.gt.nbytes + sum(a.nbytes for _, a in self.arrays.values())
        for a in [self.gt] + [a for _, a in self.arrays.values()]:
            a.flush()

    def valid(self, modality: str, variant: str, k: int) -> bool:
        return bool(self.valids[(modality, variant)][k])

    def read(self, modality: str, variant: str, k: int) -> np.ndarray:
        kind, arr = self.arrays[(modality, variant)]
        if kind == "prob":
            return arr[k].astype(np.float32) / 255.0
        return np.unpackbits(arr[k], axis=-1, count=N_RNG).astype(np.float32)

    def target(self, k: int) -> np.ndarray:
        return np.unpackbits(self.gt[k], axis=-1, count=N_RNG).astype(bool)


class FusionTrainSet(Dataset):
    """Training samples: random scenario + modality dropout per draw (seeded, reproducible).

    With `memory` (a `MemoryCache` over the same items) frames come from RAM, else from the NAS.
    """

    def __init__(self, caches, items: list[Item], scenarios: dict[str, dict], fov: np.ndarray,
                 dropout: dict[str, float], seed: int = 0,
                 memory: "MemoryCache | None" = None) -> None:
        self.caches, self.items, self.fov = caches, items, fov
        self.scenarios = list(scenarios.items())
        self.dropout, self.seed, self.memory = dropout, seed, memory

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, k: int):
        item = self.items[k]
        rng = np.random.default_rng((self.seed, k, torch.initial_seed() % (2**31)))
        _, spec = self.scenarios[rng.integers(len(self.scenarios))]
        drop = {m for m, p in self.dropout.items() if rng.random() < p}
        if all(spec[m] is None or m in drop for m in MODALITIES):
            drop.discard("radar")  # never remove every sensor
        drop = frozenset(drop)
        if self.memory is not None:
            cache, i = self.memory, k
        else:
            cache, i = self.caches[item.trace], item.index
        x = build_input(cache, i, spec, self.fov, drop)
        return to_uint8(x), torch.from_numpy(cache.target(i))


class FusionEvalSet(Dataset):
    """Fixed frames under one scenario with a fixed set of modalities removed."""

    def __init__(self, caches, items: list[Item], spec: dict, fov: np.ndarray,
                 drop: frozenset = frozenset()) -> None:
        self.caches, self.items, self.spec, self.fov, self.drop = caches, items, spec, fov, drop

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, k: int):
        item = self.items[k]
        cache = self.caches[item.trace]
        x = build_input(cache, item.index, self.spec, self.fov, self.drop)
        return to_uint8(x), torch.from_numpy(cache.target(item.index))


def split_train_val(cache: TraceCache, stride: int, val_fraction: float,
                    gap_s: float) -> tuple[list[int], list[int]]:
    """Time-based split of one training trace: early part (strided) = train, tail = val."""
    ts = cache.ts
    t_val = ts[0] + (1 - val_fraction) * (ts[-1] - ts[0])
    train = np.nonzero(ts < t_val - gap_s)[0][::stride]
    val = np.nonzero(ts >= t_val)[0][::stride]
    return train.tolist(), val.tolist()
