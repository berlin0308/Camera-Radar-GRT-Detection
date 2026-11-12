"""Protocol v5 inputs (docs/designs/v5-detection-first.md sections 3.1, 3.3, 5.1, 5.2): Track A's readers on the v5 store, the GRT-5 input, and the object targets.

`SourcesV5` is sbev.data.Sources (unchanged) reading $V5_ROOT instead of scoreboard_v4. It does that by setting its own root attribute, never V4_ROOT, which
v5 never sets (the v4 tmux sessions inherit shell variables). The v5 store holds read-only links to v4's camera frames, smoke radar and clean CFAR / RA caches,
and real folders for the rain / snow / mud radar rows rebuilt under configs/degradation_v5.yaml (sbev/common_v5.py). Clean GRT stays the formal
$IQ1M_DATA/cache/radar_bev/clean, as in Track A. Radar kinds: none, grt, cfar (5 sweeps), cfar1 (1 sweep), ra, and grt5: GRT-5's `prob_mean` (uint8, the GRT
convention) from $V5_ROOT/cache/grt5/<set>/<variant>/<trace> (sbev/grt5.py), whose set (fifth_train, fifth_val, fifth_test) the caller names.

`RowSetV5` items are (trace, row, spec) as Track A's. A sample is (image, radar, GT polar, keep_cam, keep_rad, mask, centre, offset, has_obj). The targets
come from sbev.targets_v5 (VoxelNeXt boxes, rasterised as the official Simple-BEV code). A row no VoxelNeXt run covers has has_obj = 0 and zero targets: its
object loss is skipped (sbev/loss_v5.py).
Row specs (`row_spec_v5`): Track A's 21 rows and two failure rows (sbev.data.row_spec), plus the radar-clean variants `<family>_s<k>_rc` of section 5.2: the
row's camera with the clean radar (the night pairing).
"""
import numpy as np
import torch
from torch.utils.data import Dataset

from sbev.common_v5 import sb_root_v5
from sbev.data import Sources, row_spec

GRT5_SETS = ("fifth_train", "fifth_val", "fifth_test")
NZ, NX = 224, 384


def model_kind_v5(kind: str) -> str:
    """The network's radar path for a column's data kind (sbev.common.model_kind, plus GRT-5: one uint8 map into the GRT path)."""
    return {"ra": "grt", "cfar1": "cfar", "grt5": "grt"}.get(kind, kind)


def row_spec_v5(row: str) -> dict:
    if row.endswith("_rc"):
        s = dict(row_spec(row[:-len("_rc")]))
        s["radar"] = "clean"
        return s
    return row_spec(row)


class SourcesV5(Sources):
    """sbev.data.Sources on the v5 store, plus GRT-5."""

    def __init__(self, radar: str, grt5_set: str | None = None) -> None:
        super().__init__(radar)
        self.v4 = sb_root_v5()                    # every non-formal cache Sources reads (frames, radar_bev, cfar_meta, ra) comes from the v5 store
        if radar == "grt5":
            assert grt5_set in GRT5_SETS, f"GRT-5 needs a set, one of {GRT5_SETS}"
        self.grt5_set, self._grt5 = grt5_set, {}

    def grt5(self, t: str, row: int, v: str) -> np.ndarray:
        from fusion.dev_split import refuse_final
        from sbev.data import RowStore
        if (v, t) not in self._grt5:
            self._grt5[(v, t)] = RowStore(self.v4 / "cache/grt5" / self.grt5_set / v / refuse_final([t])[0], "prob_mean")
        return self._grt5[(v, t)][row]

    def radar_input(self, t: str, row: int, v: str):
        if self.radar == "grt5":
            return torch.from_numpy(self.grt5(t, row, v))
        return super().radar_input(t, row, v)


class Targets:
    """Per-process VoxelNeXt targets: (trace, row) -> (mask uint8 [2, Z, X], centre float32 [Z, X], offset float32 [2, Z, X], has_obj)."""

    def __init__(self) -> None:
        self._vt = {}

    def of(self, t: str, row: int) -> tuple:
        from sbev.targets_v5 import VxnTrace, rasterise
        if t not in self._vt:
            self._vt[t] = VxnTrace(t)
        boxes = self._vt[t].of(row)
        if boxes is None:
            return np.zeros((2, NZ, NX), np.uint8), np.zeros((NZ, NX), np.float32), np.zeros((2, NZ, NX), np.float32), 0.0
        r = rasterise(boxes)
        return r["mask"], r["centre"], r["offset"], 1.0


class RowSetV5(Dataset):
    def __init__(self, items: list, radar: str, order=None, images: bool = True, targets: bool = True, grt5_set: str | None = None) -> None:
        self.items, self.radar, self.images, self.targets, self.grt5_set = items, radar, images, targets, grt5_set
        self.order = np.arange(len(items)) if order is None else np.asarray(order)
        self.src = self.tg = None

    def __len__(self) -> int:
        return len(self.order)

    def __getitem__(self, j: int):
        if self.src is None:
            self.src, self.tg = SourcesV5(self.radar, self.grt5_set), Targets()
        t, row, spec = self.items[int(self.order[j])]
        img = torch.from_numpy(self.src.image(t, row, spec["camera"])).permute(2, 0, 1) if self.images else torch.zeros(1)
        out = (img, self.src.radar_input(t, row, spec["radar"]), torch.from_numpy(self.src.gt(t, row)), spec["keep_cam"], spec["keep_rad"])
        if not self.targets:
            return out
        m, c, o, h = self.tg.of(t, row)
        return out + (torch.from_numpy(m), torch.from_numpy(c), torch.from_numpy(o), h)
