"""v5 robust training, option C, for camera + radar (docs/designs/v5-robust-train.md section 0a, amendment 1, Po-Lin 2026-11-23 "批准 42"):
C+R-GRT (`cr_grt_v5r`) and C+R-CFAR, 5 sweeps (`cr_cfar_v5r`), fold fifth, seed 0. New file only: sbev/v5r.py (hash-pinned for the C+L columns) is imported,
never edited, so the C+L columns' hashes do not change.

What a training draw sees (section 0, unchanged in every number):
  assignment   sbev.v5r.assign: every training frame's seen condition (rain / snow S1-S2), default_rng((seed, 101)), the C+L columns' assignment
  mixture      sbev.v5r.schedule: clean with p 0.25 (default_rng((seed, 102))), else the assigned condition, camera and radar degraded together
  dropout      sbev.v5r.schedule with two modalities: p_md 0.5 (default_rng((seed, 103))), camera or radar uniformly (default_rng((seed, 104))):
               camera keep_cam = 0, radar keep_rad = 0 (50 % both, 25 % camera only, 25 % radar only)
The draws (which frame) are train_v5's: default_rng(seed).integers(0, n, steps x 8 x 5). Validation (logged, selects nothing) stays clean.
Inputs of a degraded draw ($V5_ROOT/v5r/cache, each a finished {rows.npy, <name>.npy} pair or MetaStore folder per (variant, trace)):
  frames/<cond>/<trace>/rgb.npy        camera, built for section 0
  radar_bev/<cond>/<trace>/prob.npy    GRT map uint8 [1024, 256], built for section 0, stamped with configs/degradation_v5.yaml
  cfar_meta/<cond>/<trace>/            CFAR detections with meta, every assigned row's radar frame and the 4 before (sbev/v5r_cr_build.py), stamped
Clean draws read the clean-trained columns' inputs (sbev.data_v5.SourcesV5). This module imports no torch at the top.
"""
import hashlib
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
MODS = ("camera", "radar")
# column -> (label, radar kind of sbev.data_v5, the clean-trained column it mirrors)
COLUMNS_V5R_CR = {"cr_grt_v5r": ("C+R-GRT, robust (v5r option C)", "grt", "cr_grt"),
                  "cr_cfar_v5r": ("C+R-CFAR (5 sweeps), robust (v5r option C)", "cfar", "cr_cfar")}
V5R_CR_FILES = ["sbev/v5r_cr.py", "sbev/train_v5r_cr.py", "sbev/v5r.py"]


def weight_hashes_v5r_cr() -> dict:
    """sbev.common_v5.weight_hashes_v5() (what the clean-trained cr_grt / cr_cfar record) plus V5R_CR_FILES."""
    from sbev.common_v5 import weight_hashes_v5
    return {**weight_hashes_v5(), **{f: hashlib.sha256((REPO / f).read_bytes()).hexdigest() for f in V5R_CR_FILES}}


def draw_spec(cond: str | None, drop: str | None) -> dict:
    """The input spec of one draw: cond None = clean, else one of sbev.v5r.SEEN (camera and radar both); drop None, camera or radar."""
    from sbev.v5r import SEEN
    assert cond is None or cond in SEEN, cond
    v = "clean" if cond is None else cond
    s = {"camera": v, "radar": v, "keep_cam": 1.0, "keep_rad": 1.0}
    if drop == "camera":
        s["keep_cam"] = 0.0
    elif drop == "radar":
        s["keep_rad"] = 0.0
    else:
        assert drop is None, drop
    return s


def summary(seed: int, n_items: int, n_draws: int) -> dict:
    """What a run records about its draws (run_config.json "v5r")."""
    from sbev.v5r import P_CLEAN, P_MD, SEEN, assign, schedule
    a = assign(n_items, seed)
    clean, drop = schedule(n_draws, len(MODS), seed)
    return {"option": "C", "design": "docs/designs/v5-robust-train.md section 0a", "seen": list(SEEN), "p_clean": P_CLEAN, "p_md": P_MD, "modalities": list(MODS),
            "assigned": {c: int((a == i).sum()) for i, c in enumerate(SEEN)}, "assign_sha256": hashlib.sha256(a.tobytes()).hexdigest(),
            "draws_clean": float(clean.mean()), "draws_drop": {m: float((drop == i).mean()) for i, m in enumerate(MODS)},
            "schedule_sha256": hashlib.sha256(clean.tobytes() + drop.tobytes()).hexdigest()}


def check_stamp(d: Path) -> None:
    from sbev.common_v5 import DEGRADATION_V5, config_sha256
    s = d / "v5_degradation.json"
    if not s.exists() or json.loads(s.read_text())["sha256"] != config_sha256(DEGRADATION_V5):
        raise SystemExit(f"{d}: not stamped with configs/degradation_v5.yaml's sha256")


def sources_class():
    """sbev.data_v5.SourcesV5 plus the v5r store for the seen conditions (camera frames, GRT maps, CFAR meta)."""
    from sbev.data_v5 import SourcesV5
    from sbev.v5r import SEEN, v5r_root

    class SourcesV5rCr(SourcesV5):
        def __init__(self, radar: str) -> None:
            super().__init__(radar)
            self._v5r, self._v5r_meta = {}, None

        def _store(self, sub: str, v: str, t: str, name: str):
            from fusion.dev_split import refuse_final
            from sbev.data import RowStore
            if (sub, v, t) not in self._v5r:
                d = v5r_root() / "cache" / sub / v / refuse_final([t])[0]
                if sub == "radar_bev":
                    check_stamp(d)
                self._v5r[(sub, v, t)] = RowStore(d, name)
            return self._v5r[(sub, v, t)]

        def image(self, t: str, row: int, cam: str) -> np.ndarray:
            return self._store("frames", cam, t, "rgb")[row] if cam in SEEN else super().image(t, row, cam)

        def prob(self, t: str, row: int, v: str) -> np.ndarray:
            return np.array(self._store("radar_bev", v, t, "prob")[row]) if v in SEEN else super().prob(t, row, v)

        def meta(self, t: str, row: int, v: str) -> np.ndarray:
            if v not in SEEN:
                return super().meta(t, row, v)
            from fusion.dev_split import refuse_final
            from iq1m_paths import DATA
            from sbev.radar_meta import MetaSource
            assert self.radar == "cfar", self.radar
            if self._v5r_meta is None:
                self._v5r_meta, self._stamped = MetaSource(v5r_root() / "cache" / "cfar_meta", DATA, sweeps=5), set()
            t = refuse_final([t])[0]
            if (v, t) not in self._stamped:
                check_stamp(v5r_root() / "cache" / "cfar_meta" / v / t)
                self._stamped.add((v, t))
            return self._v5r_meta.meta(v, t, row)

    return SourcesV5rCr


def rowset_class(seed: int, n_items: int, n_draws: int):
    """sbev.data_v5.RowSetV5 with the v5r draws, for train_v5.main's two calls: RowSetV5(items, kind, order=draws[offset:], grt5_set=None) (training;
    offset = n_draws - len(order), a resume) and RowSetV5(vsel, kind, grt5_set=None) (validation: no order, clean as before)."""
    import torch
    from sbev.data_v5 import RowSetV5, Targets
    from sbev.v5r import SEEN, assign, schedule

    a = assign(n_items, seed)
    Sources = sources_class()

    class RowSetV5rCr(RowSetV5):
        def __init__(self, items: list, radar: str, order=None, images: bool = True, targets: bool = True, grt5_set: str | None = None) -> None:
            assert grt5_set is None
            assert radar in ("grt", "cfar"), radar
            super().__init__(items, radar, order, images, targets, grt5_set)
            self.training = order is not None
            if self.training:
                assert len(items) == n_items, (len(items), n_items)
                self.offset = n_draws - len(self.order)
                assert 0 <= self.offset <= n_draws, self.offset
                self.clean, self.drop = schedule(n_draws, len(MODS), seed)

        def spec_of(self, j: int) -> tuple:
            """(item index, spec) of position j."""
            i = int(self.order[j])
            if not self.training:
                return i, self.items[i][2]
            g = self.offset + j
            d = int(self.drop[g])
            return i, draw_spec(None if self.clean[g] else SEEN[a[i]], None if d < 0 else MODS[d])

        def __getitem__(self, j: int):
            if self.src is None:
                self.src, self.tg = Sources(self.radar), Targets()
            i, spec = self.spec_of(j)
            t, row, _ = self.items[i]
            img = torch.from_numpy(self.src.image(t, row, spec["camera"])).permute(2, 0, 1) if self.images else torch.zeros(1)
            out = (img, self.src.radar_input(t, row, spec["radar"]), torch.from_numpy(self.src.gt(t, row)), spec["keep_cam"], spec["keep_rad"])
            if not self.targets:
                return out
            m, c, o, h = self.tg.of(t, row)
            return out + (torch.from_numpy(m), torch.from_numpy(c), torch.from_numpy(o), h)

    return RowSetV5rCr
