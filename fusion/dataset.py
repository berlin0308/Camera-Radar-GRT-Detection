"""Fusion-head data: per-frame stacks of R / L / C polar BEV + present flags + FOV mask.

Input tensor per frame, [7 or 17, 1024 az, 256 rng] (float32 in `build_input`, shipped as uint8):
  0 radar prob   (uint8 sigmoid*255 from bev/grt_to_bev.py, scaled to [0, 1])
  1 lidar occ    (0/1)
  2 camera occ   (0/1, or prob if the camera cache has prob.npy)
  3-5 present flags for radar / lidar / camera (constant planes; 0 = modality absent, input zeroed;
      a LiDAR frame with no returns is reported absent — sensor health check; a frame that a
      cache did not compute (its valid.npy is False, e.g. strided degraded camera) is absent too)
  6 FOV mask     (1 inside the common camera∩radar FOV, configs/fov.yaml)
`inputs: availability` (2026-10-03) adds evidence of *where each sensor can see*, computed from the
measurement, not learned (an empty LiDAR cell and an unobserved one look the same in channel 1):
  7  lidar traversed      fraction of the band's beams that passed through the cell (bev/lidar_observability.py)
  8  lidar ground_ok      per azimuth: the downward beams still reach the ground
  9  lidar ground_drop    per azimuth: ground_ok fell within the last 2 s
  10 lidar reach          per azimuth: how far the LiDAR still gets returns from (/ 22.4 m)
  11-13 camera brightness, contrast near, contrast far   per azimuth (bev/camera_quality.py)
  14-15 radar proxy       per frame: share of FOV cells with prob > 0.5, mean prob (x RADAR_GAIN)
  16 range coordinate     0 at the sensor .. 1 at 22.4 m
A sensor that is absent or dropped has its availability channels at 0.
`inputs: entropy` (2026-10-08, baseline B1 = Seeing Through Fog) adds each sensor's measurement entropy instead:
  7  lidar entropy        per azimuth: local entropy of the range image (bev/lidar_observability.py --entropy)
  8  camera entropy       per azimuth: local entropy of the camera image (bev/camera_quality.py --entropy)
  (radar: computed in the model from channel 0, fusion/model.py::EntropyFusion), 0 when the sensor is absent / dropped.
Target: clean LiDAR GT occupancy (bool [1024, 256]).

All caches are frame-aligned with GRT's test dataloader (same radar timestamps); this is checked.
"""

from dataclasses import dataclass
from pathlib import Path

import json
import os
import numpy as np
import torch
import yaml
from torch.utils.data import Dataset

from augment.lidar_corrupt import sector_mask
from fusion.dev_split import refuse_final
from eval.availability import FOV as AVAIL_FOV, far_reach_adj, u_camera, u_lidar, u_radar_cell, u_radar_frame

N_AZ, N_RNG = 1024, 256
MODALITIES = ("radar", "lidar", "camera")
CACHE_DIR = {"radar": "radar_bev", "lidar": "lidar_bev", "camera": "camera_bev"}
N_INPUTS = {"base": 7, "availability": 17, "entropy": 9, "physics": 19, "physics_p10": 19, "physics_v2": 19, "physics_v3": 19}
# `physics` (Phase 1b, 10/09) = availability + the measured per-sensor availability of eval/availability.py as two
# per-column channels: [17] u_L = min(obs / clean, far-reach / clean), [18] u_C = min(brightness, contrast_far) / clean
# channels of each sensor: 0 = its map, the rest = its availability evidence (mixed / dropped together)
SENSOR_CHANNELS = {"radar": [0, 14, 15], "lidar": [1, 7, 8, 9, 10, 17], "camera": [2, 11, 12, 13, 18]}
ENTROPY_CHANNELS = {"radar": [0], "lidar": [1, 7], "camera": [2, 8]}
RADAR_GAIN = 20.0
_MUD_DEG = yaml.safe_load(open(Path(__file__).resolve().parents[1] / "configs/degradation.yaml"))["lidar"]["mud"]["sector_deg"]


def fov_columns(az_min: float, az_max: float) -> np.ndarray:
    az = np.linspace(-90.0, 90.0, N_AZ)
    return (az >= az_min) & (az <= az_max)


def to_uint8(x: np.ndarray) -> torch.Tensor:
    """Inputs travel to the GPU as uint8 (x * 255; exact for prob maps and 0/1 planes), 4x less
    host→device traffic than float32. Undo with `x.float() / 255` on the GPU (`fusion.train`).
    Scales x in place (callers pass a fresh buffer): half the time of the copying form, same bytes (lever F, 10/14)."""
    np.multiply(x, 255.0, out=x)
    np.rint(x, out=x)
    return torch.from_numpy(x.astype(np.uint8))


AUX_FILES = {"lidar": ("obs", "ground"), "camera": ("quality",)}
AUX_BY_INPUTS = {"availability": AUX_FILES, "entropy": {"lidar": ("entropy",), "camera": ("entropy",)},
                 "physics": {"lidar": ("obs", "ground", "clutter"), "camera": ("quality",)}}
AUX_BY_INPUTS["physics_p10"] = AUX_BY_INPUTS["physics"]  # same files, u scaled by clean p10 (eval/availability.py)
AUX_BY_INPUTS["physics_v2"] = AUX_BY_INPUTS["physics"]   # D*-v2: x[17] = reach term only (far_reach_adj), obs in-model
# D*-v3: + radar availability from the model's own input cube and the ego-speed: x[14] = frame term, x[15] = per-cell term
AUX_BY_INPUTS["physics_v3"] = {**AUX_BY_INPUTS["physics"], "radar": ("cube_stats", "cube_frame")}


class DoneRows:
    """An overlay array with a bool per row: reading a row that was not computed raises, so it cannot pass for "sensor absent" (zero entropy)."""

    def __init__(self, arr: np.ndarray, done: np.ndarray, where: Path) -> None:
        self.arr, self.done, self.where = arr, done, where
        self.shape = arr.shape

    def __getitem__(self, idx):
        if not np.all(self.done[idx]):
            raise ValueError(f"{self.where}: row not computed: {idx}")
        return self.arr[idx]


def entropy_overlay() -> Path | None:
    """IQ1M_ENTROPY_OVERLAY: where LiDAR entropy of u_* lives (bev/lidar_observability.py --entropy-out); the formal caches are not touched."""
    return Path(os.environ["IQ1M_ENTROPY_OVERLAY"]) if os.environ.get("IQ1M_ENTROPY_OVERLAY") else None


class TraceCache:
    """Lazy, memory-mapped access to every cached variant of one trace."""

    def __init__(self, cache: Path, trace: str) -> None:
        refuse_final(trace)     # protocol v3.1
        self.cache, self.trace = cache, trace
        gt_dir = cache / "lidar_bev/clean" / trace
        self.gt = np.load(gt_dir / "occ.npy", mmap_mode="r")
        self.ts = np.load(gt_dir / "ts.npy")
        self.lidar_ts = np.load(gt_dir / "lidar_ts.npy") if (gt_dir / "lidar_ts.npy").exists() else self.ts
        self._arrays: dict[tuple[str, str], tuple[str, np.ndarray]] = {}
        self._valid: dict[tuple[str, str], np.ndarray | None] = {}
        self._aux: dict[tuple[str, str], tuple[np.ndarray, ...]] = {}
        sp = cache / "radar_bev/clean" / trace / "speed.npy"           # D*-v3: SLAM ego-speed per frame + the chirp's v_max
        self.speed = np.load(sp) if sp.exists() else None
        self.v_max = json.load(open(sp.with_name("speed_meta.json")))["v_max"] if sp.exists() else None

    def valid(self, modality: str, variant: str, i: int) -> bool:
        key = (modality, variant)
        if key not in self._valid:
            f = self.cache / CACHE_DIR[modality] / variant / self.trace / "valid.npy"
            self._valid[key] = np.load(f) if f.exists() else None
        return True if self._valid[key] is None else bool(self._valid[key][i])

    def has(self, modality: str, variant: str) -> bool:
        d = self.cache / CACHE_DIR[modality] / variant / self.trace
        return (d / "prob.npy").exists() or (d / "occ.npy").exists()

    def has_aux(self, modality: str, variant: str, inputs: str = "availability") -> bool:
        d = self.cache / CACHE_DIR[modality] / variant / self.trace
        return all((d / f"{f}.npy").exists() for f in AUX_BY_INPUTS[inputs].get(modality, ()))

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

    def _aux_arrays(self, modality: str, variant: str, inputs: str = "availability") -> tuple[np.ndarray, ...]:
        key = (modality, variant, inputs)
        if key not in self._aux:
            d = self.cache / CACHE_DIR[modality] / variant / self.trace
            self._aux[key] = tuple(self._aux_file(d, modality, variant, f) for f in AUX_BY_INPUTS[inputs][modality])
        return self._aux[key]

    def _aux_file(self, d: Path, modality: str, variant: str, name: str):
        o = entropy_overlay()
        if o is not None and modality == "lidar" and name == "entropy":
            o = o / variant / self.trace
            return DoneRows(np.load(o / "entropy.npy", mmap_mode="r"), np.load(o / "done.npy"), o)
        return np.load(d / f"{name}.npy", mmap_mode="r")

    def read(self, modality: str, variant: str, i: int) -> np.ndarray:
        kind, arr = self._array(modality, variant)
        if kind == "prob":
            return np.asarray(arr[i], dtype=np.float32) / 255.0
        return np.unpackbits(np.asarray(arr[i]), axis=-1, count=N_RNG).astype(np.float32)

    def aux(self, modality: str, variant: str, i: int, inputs: str = "availability") -> tuple[np.ndarray, ...]:
        """Raw uint8 availability arrays of frame i (lidar: obs [256, 64], ground [3, 256];
        camera: quality [3, 256]; with inputs "entropy": entropy [256])."""
        return tuple(np.asarray(a[i]) for a in self._aux_arrays(modality, variant, inputs))

    def target(self, i: int) -> np.ndarray:
        return np.unpackbits(np.asarray(self.gt[i]), axis=-1, count=N_RNG).astype(bool)

    def time(self, i: int) -> float:
        return float(self.lidar_ts[i])


@dataclass(frozen=True)
class Item:
    trace: str
    index: int


def available_scenarios(caches: dict[str, TraceCache], scenarios: dict, inputs: str = "base") -> dict[str, dict]:
    """Scenario -> {modality: variant or None (absent)} for scenarios usable on *all* traces.
    A scenario may carry `mix: {lidar: variant, camera: variant, sector_deg: w}` (see `build_input`)."""
    usable = {}
    for name, spec in scenarios.items():
        resolved, ok = {}, True
        for m in MODALITIES:
            variant = spec[m]
            present = all(c.has(m, variant) for c in caches.values())
            if present and inputs in AUX_BY_INPUTS and variant != "full_dropout":
                present = all(c.has_aux(m, variant, inputs) for c in caches.values())
            if present:
                resolved[m] = variant
            elif m == "camera" and variant == "clean":
                resolved[m] = None  # camera not built yet: train / eval without it
            else:
                ok = False
        mix = spec.get("mix")
        if mix:
            ok = ok and all(c.has(m, v) and (inputs not in AUX_BY_INPUTS or c.has_aux(m, v, inputs))
                            for m, v in mix.items() if m in MODALITIES for c in caches.values())
            resolved["mix"] = dict(mix)
        if ok:
            usable[name] = resolved
    return usable


def region_of(spec: dict, t: float) -> np.ndarray:
    """Azimuth columns [1024] where the scenario degrades the LiDAR locally: the mud sector of an
    `*mud_s<level>` LiDAR variant or the sector of a `mix`; all False otherwise. Used for weight statistics."""
    mix = spec.get("mix")
    if mix:
        return sector_mask(t, float(mix["sector_deg"]))
    v = spec.get("lidar") or ""
    if "mud_s" in v:
        return sector_mask(t, float(_MUD_DEG[int(v.rsplit("_s", 1)[1]) - 1]))
    return np.zeros(N_AZ, dtype=bool)


def _one_input(cache, i: int, spec: dict, fov: np.ndarray, drop: frozenset, inputs: str) -> np.ndarray:
    x = np.zeros((N_INPUTS[inputs], N_AZ, N_RNG), dtype=np.float32)
    avail = inputs in ("availability", "physics", "physics_p10", "physics_v2", "physics_v3")
    scale = "p10" if inputs in ("physics_p10", "physics_v2", "physics_v3") else "median"
    for c, m in enumerate(MODALITIES):
        if spec[m] is None or m in drop or not cache.valid(m, spec[m], i):
            continue
        x[c] = cache.read(m, spec[m], i)
        # Sensor health check (decided 2026-09-25): a LiDAR frame with no returns at all is
        # reported as absent, as a real system would detect a dead / blocked sensor. Without
        # this, "present but empty" LiDAR dragged fusion 24% below radar-only (pilot, fifth).
        x[3 + c] = 0.0 if (m == "lidar" and not x[c].any()) else 1.0
        if inputs == "entropy" and m != "radar" and x[3 + c, 0, 0] == 1.0:
            x[6 + c] = (np.repeat(cache.aux(m, spec[m], i, inputs)[0], 4) / 255.0)[:, None]
        if not avail or x[3 + c, 0, 0] == 0.0:
            continue
        if m == "lidar":
            obs, ground, *clutter = cache.aux(m, spec[m], i, inputs)
            x[7] = np.repeat(np.repeat(obs, 4, axis=0), 4, axis=1) / 255.0
            x[8:11] = (np.repeat(ground, 4, axis=1) / 255.0)[:, :, None]
            if clutter and inputs in ("physics_v2", "physics_v3"):
                x[17] = far_reach_adj(obs[None], clutter[0][None], scale)[0]
            elif clutter:
                x[17] = np.repeat(u_lidar(obs[None], clutter[0][None], scale)[0], 4)[:, None]
        elif m == "camera":
            quality = cache.aux(m, spec[m], i, inputs)[0]
            x[11:14] = (np.repeat(quality, 4, axis=1) / 255.0)[:, :, None]
            if inputs.startswith("physics"):
                x[18] = np.repeat(u_camera(quality[None], scale)[0], 4)[:, None]
        elif inputs == "physics_v3":
            cube_stats, cube_frame = cache.aux(m, spec[m], i, inputs)
            x[14] = u_radar_frame(float(cache.speed[i]), cache.v_max, float(cube_frame[2]))
            x[15] = np.repeat(u_radar_cell(np.asarray(cube_stats[1])), N_AZ // 8, axis=0)
        else:
            inside = x[0][fov]
            x[14] = min(1.0, RADAR_GAIN * float((inside > 0.5).mean()))
            x[15] = min(1.0, RADAR_GAIN * float(inside.mean()))
    x[6, fov] = 1.0
    if avail:
        x[16] = np.linspace(0.0, 1.0, N_RNG, dtype=np.float32)[None, :]
    return x


def mix_azimuth(x: np.ndarray, other: np.ndarray, columns: np.ndarray, sensors=("lidar", "camera")) -> np.ndarray:
    """Inside `columns` take the sensors' maps, present flags and availability channels from `other`."""
    channels = ENTROPY_CHANNELS if len(x) == N_INPUTS["entropy"] else SENSOR_CHANNELS
    for m in sensors:
        ch = [c for c in channels[m] if c < len(x)] + [3 + MODALITIES.index(m)]
        x[np.ix_(ch, np.flatnonzero(columns))] = other[np.ix_(ch, np.flatnonzero(columns))]
    return x


def build_input(cache, i: int, spec: dict, fov: np.ndarray, drop: frozenset = frozenset(),
                inputs: str = "base", t: float | None = None) -> np.ndarray:
    """`spec` may hold `mix`: inside a persistent azimuth sector (augment/lidar_corrupt.py::sector_mask at
    time `t`) LiDAR and camera come from the `mix` variants: a local failure, e.g. a smoke plume."""
    x = _one_input(cache, i, spec, fov, drop, inputs)
    mix = spec.get("mix")
    if mix:
        other = _one_input(cache, i, {**spec, **{m: v for m, v in mix.items() if m in MODALITIES}}, fov, drop, inputs)
        x = mix_azimuth(x, other, sector_mask(t, float(mix["sector_deg"])), [m for m in mix if m in MODALITIES])
    return x


class MemoryCache:
    """The training frames of one fold, copied from the NAS caches into RAM once.

    Random reads of ~260 KB radar maps from the NAS were the training bottleneck. Everything
    lives only in this process's memory (shared copy-on-write with DataLoader workers) and is
    freed when the process exits. Same `read` / `aux` / `target` interface as `TraceCache`.

    The machine is a pod with a 60 GiB memory limit and a small local-disk quota (2026-09-30: two
    runs in RAM at once were OOM-killed; a 50 GB cache on /tmp got the whole pod restarted, which
    also killed tmux). So: refuse anything above MAX_GIB and run one fusion job at a time.
    """
    MAX_GIB = 34.0

    def __init__(self, caches: dict[str, TraceCache], items: list[Item],
                 scenarios: dict[str, dict], inputs: str = "base") -> None:
        variants = sorted({(m, spec[m]) for spec in scenarios.values() for m in MODALITIES
                           if spec[m] is not None})
        n = len(items)
        by_trace: dict[str, list[int]] = {}
        for k, it in enumerate(items):
            by_trace.setdefault(it.trace, []).append(k)
        need = sum(n * (N_AZ * N_RNG if m == "radar" else N_AZ * N_RNG // 8) for m, _ in variants) / 2**30
        with_aux = [key for key in variants if inputs in AUX_BY_INPUTS and key[0] in AUX_BY_INPUTS[inputs]
                    and key[1] != "full_dropout"]
        need += len(with_aux) * n * 20e3 / 2**30
        if need > self.MAX_GIB:
            raise MemoryError(f"training cache would need {need:.0f} GiB (> {self.MAX_GIB}); raise "
                              f"train_stride or use fewer radar variants")
        self.gt = np.empty((n, N_AZ, N_RNG // 8), dtype=np.uint8)
        self.times = np.empty(n, dtype=np.float64)
        self.arrays: dict[tuple[str, str], tuple[str, np.ndarray]] = {}
        self.auxs: dict[tuple[str, str], list[np.ndarray]] = {}
        self.valids = {key: np.ones(n, dtype=bool) for key in variants}
        for t, ks in by_trace.items():
            ks = np.asarray(ks)
            rows = np.asarray([items[k].index for k in ks])
            order = np.argsort(rows)  # read the memmap front to back
            ks, rows = ks[order], rows[order]
            self.gt[ks] = caches[t].gt[rows]
            self.times[ks] = caches[t].lidar_ts[rows]
            for key in variants:
                kind, arr = caches[t]._array(*key)
                if key not in self.arrays:
                    self.arrays[key] = (kind, np.empty((n,) + arr.shape[1:], dtype=np.uint8))
                self.arrays[key][1][ks] = arr[rows]
                self.valids[key][ks] = [caches[t].valid(*key, int(r)) for r in rows]
                if key in with_aux:
                    src = caches[t]._aux_arrays(*key, inputs)
                    if key not in self.auxs:
                        self.auxs[key] = [np.empty((n,) + a.shape[1:], dtype=np.uint8) for a in src]
                    for dst, a in zip(self.auxs[key], src):
                        dst[ks] = a[rows]
        self.nbytes = self.gt.nbytes + sum(a.nbytes for _, a in self.arrays.values()) + sum(
            a.nbytes for v in self.auxs.values() for a in v)

    def valid(self, modality: str, variant: str, k: int) -> bool:
        return bool(self.valids[(modality, variant)][k])

    def read(self, modality: str, variant: str, k: int) -> np.ndarray:
        kind, arr = self.arrays[(modality, variant)]
        if kind == "prob":
            return arr[k].astype(np.float32) / 255.0
        return np.unpackbits(arr[k], axis=-1, count=N_RNG).astype(np.float32)

    def aux(self, modality: str, variant: str, k: int, inputs: str | None = None) -> tuple[np.ndarray, ...]:
        return tuple(a[k] for a in self.auxs[(modality, variant)])  # one input layout per MemoryCache

    def target(self, k: int) -> np.ndarray:
        return np.unpackbits(self.gt[k], axis=-1, count=N_RNG).astype(bool)

    def time(self, k: int) -> float:
        return float(self.times[k])


class FusionTrainSet(Dataset):
    """Training samples: random scenario + modality dropout per draw (seeded, reproducible).

    With `memory` (a `MemoryCache` over the same items) frames come from RAM, else from the NAS.
    `augment = {mix_p, sector_deg: [lo, hi]}`: with probability mix_p the LiDAR and the camera of a
    second random training scenario replace the first inside a random azimuth sector, so the head
    sees *local* failures (one region blocked or in smoke) built from real degraded model outputs.
    `augment.blind_dropout_camera = tau` (10/14, council handoff): a training frame whose camera
    availability u_C (eval/availability.py, FOV mean) is below tau is fed with the camera *absent*
    (present flag 0), so the loss itself teaches the fallback that BCE never rewarded.
    """

    def __init__(self, caches, items: list[Item], scenarios: dict[str, dict], fov: np.ndarray,
                 dropout: dict[str, float], seed: int = 0,
                 memory: "MemoryCache | None" = None, inputs: str = "base", augment: dict | None = None) -> None:
        self.caches, self.items, self.fov = caches, items, fov
        self.scenarios = list(scenarios.items())
        self.dropout, self.seed, self.memory = dropout, seed, memory
        self.inputs, self.augment = inputs, augment or {}

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, k: int):
        item = self.items[k]
        rng = np.random.default_rng((self.seed, k, torch.initial_seed() % (2**31)))
        _, spec = self.scenarios[rng.integers(len(self.scenarios))]
        drop = {m for m, p in self.dropout.items() if rng.random() < p}
        if self.memory is not None:
            cache, i = self.memory, k
        else:
            cache, i = self.caches[item.trace], item.index
        tau = self.augment.get("blind_dropout_camera")   # 10/14: a camera below the availability threshold is dropped
        if tau is not None and spec["camera"] is not None and "camera" not in drop and self.inputs in AUX_BY_INPUTS:
            q = cache.aux("camera", spec["camera"], i, self.inputs)[0]            # quality [3, 256]
            if u_camera(np.asarray(q)[None])[0][AVAIL_FOV].mean() < tau:
                drop.add("camera")
        if all(spec[m] is None or m in drop for m in MODALITIES):
            drop.discard("radar")  # never remove every sensor
        drop = frozenset(drop)
        x = build_input(cache, i, spec, self.fov, drop, self.inputs)
        if self.augment and rng.random() < self.augment.get("mix_p", 0.0):
            _, other = self.scenarios[rng.integers(len(self.scenarios))]
            lo, hi = self.augment["sector_deg"]
            az = np.linspace(-90.0, 90.0, N_AZ)
            columns = np.abs(az - rng.uniform(-56.0, 56.0)) <= rng.uniform(lo, hi) / 2
            x = mix_azimuth(x, build_input(cache, i, other, self.fov, drop, self.inputs), columns)
        return to_uint8(x), torch.from_numpy(cache.target(i))


class FusionEvalSet(Dataset):
    """Fixed frames under one scenario with a fixed set of modalities removed. Third output: the
    azimuth columns of the scenario's local LiDAR failure (`region_of`), for weight statistics."""

    def __init__(self, caches, items: list[Item], spec: dict, fov: np.ndarray,
                 drop: frozenset = frozenset(), inputs: str = "base") -> None:
        self.caches, self.items, self.spec, self.fov, self.drop = caches, items, spec, fov, drop
        self.inputs = inputs

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, k: int):
        item = self.items[k]
        cache = self.caches[item.trace]
        t = cache.time(item.index)
        x = build_input(cache, item.index, self.spec, self.fov, self.drop, self.inputs, t)
        return to_uint8(x), torch.from_numpy(cache.target(item.index)), torch.from_numpy(region_of(self.spec, t))


def split_train_val(cache: TraceCache, stride: int, val_fraction: float,
                    gap_s: float) -> tuple[list[int], list[int]]:
    """Time-based split of one training trace: early part (strided) = train, tail = val."""
    ts = cache.ts
    t_val = ts[0] + (1 - val_fraction) * (ts[-1] - ts[0])
    train = np.nonzero(ts < t_val - gap_s)[0][::stride]
    val = np.nonzero(ts >= t_val)[0][::stride]
    return train.tolist(), val.tolist()
