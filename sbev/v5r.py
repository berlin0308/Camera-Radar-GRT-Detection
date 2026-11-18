"""v5 robust training, option C (docs/designs/v5-robust-train.md, approved 2026-11-19): modality dropout + degradation augmentation with held-out conditions,
for C+L and C+L+R-GRT (occupancy map), fold fifth, seed 0. New file only: no v5 / v5x / v5xl file is edited.

What a training draw sees (section 2, frozen):
  assignment   every training frame (sbev.data.items_of, 43,680 on fifth) gets one SEEN condition, balanced: frame i's condition is
               SEEN[perm[i] % 4] with perm = default_rng((seed, 101)).permutation(n). Rain and snow S1 and S2 only.
  mixture      per draw, with probability P_CLEAN = 0.25 (default_rng((seed, 102))) the frame is used clean; otherwise its assigned condition, with the
               camera, the LiDAR (u_<condition>) and the radar degraded together, as the claim rows are.
  dropout      then, per draw, with probability P_MD = 0.5 (default_rng((seed, 103))) one of the column's modalities is removed, chosen uniformly
               (default_rng((seed, 104))): camera keep_cam = 0, radar keep_rad = 0, LiDAR the empty map of the full_dropout row.
The draws themselves (which frame) are train_v5's: default_rng(seed).integers(0, n, steps x 8 x 5), the clean-trained runs' order. Validation (logged,
selects nothing) stays clean, as train_v5.
Inputs of a degraded draw come from the v5r store ($V5_ROOT/v5r/cache, sbev/v5r_build.py), each a {rows.npy, <name>.npy} pair per (variant, trace):
  frames/<cond>/<trace>/rgb.npy           camera, 240 x 448 cylinder (augment/camera_physics.py under configs/degradation.yaml, as v4's test frames)
  lidar_bev/u_<cond>/<trace>/occ.npy      LiDAR, packed [1024, 32] (bev/lidar_observability.py's u_* pipeline under configs/degradation.yaml)
  radar_bev/<cond>/<trace>/prob.npy       GRT map uint8 [1024, 256] (bev/grt_to_bev.py's model under configs/degradation_v5.yaml, stamped)
Clean draws read the clean-trained runs' inputs. This module imports no torch at the top (the builders import it in CPU-only processes).
"""
import hashlib
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
SEEN = ("rain_s1", "rain_s2", "snow_s1", "snow_s2")
P_CLEAN = 0.25
P_MD = 0.5
MODALITIES = {"l": ("camera", "lidar"), "lgrt": ("camera", "lidar", "radar")}
# v5r column -> (label, data kind of sbev.data_v5xl, the clean-trained column it mirrors)
COLUMNS_V5R = {"c_l_v5r": ("C+L, robust (v5r option C)", "l", "c_l"), "cl_r_grt_v5r": ("C+L+R-GRT, robust (v5r option C)", "lgrt", "cl_r_grt")}
V5R_FILES = ["sbev/v5r.py", "sbev/train_v5r.py"]


def v5r_root() -> Path:
    from sbev.common_v5 import sb_root_v5
    return sb_root_v5() / "v5r"


def weight_hashes_v5r() -> dict:
    """sbev.train_v5xl.weight_hashes_v5xl()'s set (computed here, not called: forward_v5r swaps that name for this one) plus V5R_FILES."""
    from sbev.common_v5 import weight_hashes_v5
    from sbev.train_v5xl import V5XL_FILES
    return {**weight_hashes_v5(), **{f: hashlib.sha256((REPO / f).read_bytes()).hexdigest() for f in V5XL_FILES + V5R_FILES}}


def assign(n: int, seed: int) -> np.ndarray:
    """int8 [n]: index into SEEN of each training frame's assigned condition (balanced: counts differ by at most 1)."""
    perm = np.random.default_rng((seed, 101)).permutation(n)
    return (perm % len(SEEN)).astype(np.int8)


def schedule(n_draws: int, n_mod: int, seed: int) -> tuple:
    """(clean bool [n_draws], drop int8 [n_draws]): whether draw k is clean, and the modality index it drops (-1: none)."""
    clean = np.random.default_rng((seed, 102)).random(n_draws) < P_CLEAN
    md = np.random.default_rng((seed, 103)).random(n_draws) < P_MD
    which = np.random.default_rng((seed, 104)).integers(0, n_mod, n_draws)
    return clean, np.where(md, which, -1).astype(np.int8)


def draw_spec(cond: str | None, drop: str | None) -> dict:
    """The input spec of one draw: cond None = clean; drop None or one of camera / lidar / radar."""
    if cond is None:
        s = {"camera": "clean", "radar": "clean", "lidar": "u_clean", "keep_cam": 1.0, "keep_rad": 1.0}
    else:
        assert cond in SEEN, cond
        s = {"camera": cond, "radar": cond, "lidar": "u_" + cond, "keep_cam": 1.0, "keep_rad": 1.0}
    if drop == "camera":
        s["keep_cam"] = 0.0
    elif drop == "radar":
        s["keep_rad"] = 0.0
    elif drop == "lidar":
        s["lidar"] = "full_dropout"
    else:
        assert drop is None, drop
    return s


def train_items(fold: str = "fifth") -> list:
    """train_v5's training items, clean: [(trace, row, spec)]."""
    from sbev.data import clean_items, items_of
    return clean_items(items_of(fold)[0])


def build_rows(seed: int = 0, fold: str = "fifth") -> dict:
    """{condition: {trace: sorted rows}}: what the v5r store must hold (every training frame's assigned condition)."""
    items = train_items(fold)
    a = assign(len(items), seed)
    out = {c: {} for c in SEEN}
    for (t, r, _), k in zip(items, a):
        out[SEEN[k]].setdefault(t, []).append(int(r))
    return {c: {t: np.array(sorted(v), np.int64) for t, v in sorted(d.items())} for c, d in out.items()}


def summary(seed: int, n_items: int, n_draws: int, kind: str) -> dict:
    """What a run records about its v5r draws (run_config.json "v5r")."""
    a = assign(n_items, seed)
    clean, drop = schedule(n_draws, len(MODALITIES[kind]), seed)
    return {"option": "C", "design": "docs/designs/v5-robust-train.md", "seen": list(SEEN), "p_clean": P_CLEAN, "p_md": P_MD, "modalities": list(MODALITIES[kind]),
            "assigned": {c: int((a == i).sum()) for i, c in enumerate(SEEN)}, "assign_sha256": hashlib.sha256(a.tobytes()).hexdigest(),
            "draws_clean": float(clean.mean()), "draws_drop": {m: float((drop == i).mean()) for i, m in enumerate(MODALITIES[kind])},
            "schedule_sha256": hashlib.sha256(clean.tobytes() + drop.tobytes()).hexdigest()}


def rowset_class(seed: int, n_items: int, n_draws: int):
    """sbev.data_v5xl.RowSetV5xl with the v5r draws, for train_v5.main's two calls: RowSetV5(items, kind, order=draws[offset:], grt5_set=None) (training;
    offset = n_draws - len(order), a resume) and RowSetV5(vsel, kind, grt5_set=None) (validation: no order, clean as before)."""
    import torch
    from sbev.data_v5 import Targets
    from sbev.data_v5xl import RowSetV5xl, SourcesV5xl

    a = assign(n_items, seed)

    class SourcesV5r(SourcesV5xl):
        """The clean-trained inputs, plus the v5r store for the SEEN conditions."""

        def __init__(self, kind: str) -> None:
            super().__init__(kind)
            self._v5r = {}

        def _store(self, sub: str, v: str, t: str, name: str):
            from fusion.dev_split import refuse_final
            from sbev.data import RowStore
            if (sub, v, t) not in self._v5r:
                d = v5r_root() / "cache" / sub / v / refuse_final([t])[0]
                if sub == "radar_bev":
                    from sbev.common_v5 import DEGRADATION_V5, config_sha256
                    import json
                    s = d / "v5_degradation.json"
                    if not s.exists() or json.loads(s.read_text())["sha256"] != config_sha256(DEGRADATION_V5):
                        raise SystemExit(f"{d}: not stamped with configs/degradation_v5.yaml's sha256")
                self._v5r[(sub, v, t)] = RowStore(d, name)
            return self._v5r[(sub, v, t)]

        def image(self, t: str, row: int, cam: str) -> np.ndarray:
            if cam in SEEN:
                return self._store("frames", cam, t, "rgb")[row]
            return super().image(t, row, cam)

        def lidar(self, t: str, row: int, v: str) -> np.ndarray:
            if v.startswith("u_") and v[2:] in SEEN:
                return np.unpackbits(self._store("lidar_bev", v, t, "occ")[row], axis=1)
            return super().lidar(t, row, v)

        def prob(self, t: str, row: int, v: str) -> np.ndarray:
            if v in SEEN:
                return self._store("radar_bev", v, t, "prob")[row]
            return super().prob(t, row, v)

    class RowSetV5r(RowSetV5xl):
        Sources = SourcesV5r

        def __init__(self, items: list, kind: str, order=None, images: bool = True, targets: bool = True, grt5_set: str | None = None) -> None:
            super().__init__(items, kind, order, images, targets, grt5_set)
            self.training = order is not None
            if self.training:
                assert len(items) == n_items, (len(items), n_items)
                self.offset = n_draws - len(self.order)
                assert 0 <= self.offset <= n_draws, self.offset
                self.clean, self.drop = schedule(n_draws, len(MODALITIES[kind]), seed)

        def spec_of(self, j: int) -> tuple:
            """(item index, spec) of position j."""
            i = int(self.order[j])
            if not self.training:
                t, row, spec = self.items[i]
                return i, (spec if "lidar" in spec else {**spec, "lidar": "u_clean"})
            g = self.offset + j
            d = int(self.drop[g])
            return i, draw_spec(None if self.clean[g] else SEEN[a[i]], None if d < 0 else MODALITIES[self.kind][d])

        def __getitem__(self, j: int):
            if self.src is None:
                self.src, self.tg = self.Sources(self.kind), Targets()
            i, spec = self.spec_of(j)
            t, row, _ = self.items[i]
            img = torch.from_numpy(self.src.image(t, row, spec["camera"])).permute(2, 0, 1) if self.images else torch.zeros(1)
            out = (img, self.src.packed(t, row, spec), torch.from_numpy(self.src.gt(t, row)), spec["keep_cam"], spec["keep_rad"])
            if not self.targets:
                return out
            m, c, o, h = self.tg.of(t, row)
            return out + (torch.from_numpy(m), torch.from_numpy(c), torch.from_numpy(o), h)

    return RowSetV5r
