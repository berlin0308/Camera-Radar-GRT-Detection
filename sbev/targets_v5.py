"""Protocol v5 object targets for the Simple-BEV heads (docs/designs/v5-detection-first.md section 3.1; constants in configs/v5_detection.yaml).

Source: VoxelNeXt boxes of the training and validation frames (det-v1 section 3.7: never OpenBox or Claude output), with the class groups and score thresholds of
configs/det_protocol.yaml `candidates` (VRU = pedestrian + bicycle, vehicle = car + truck), boxes whose centre lies inside the Cartesian grid. A frame is matched
to a VoxelNeXt frame within `frame_tolerance_s` (1 ms) of its LiDAR timestamp, as detect/gt_candidates.py does. A frame no VoxelNeXt run covers has no object
targets (occupancy loss only, `of()` returns None); a frame a run covered with no box has empty targets.

Grid (sbev/model.py, Simple-BEV axes): rows = Z forward 0 ... 22.4 m (224 cells), columns = X right -19.2 ... 19.2 m (384 cells), 0.1 m. The LiDAR (scorer) frame
is x forward, y left, so Z = x and X = -y.

Targets per frame, as the official Simple-BEV code builds them (nuscenesdataset.get_center_and_offset_bev, utils/vox.xyz2circles_bev):
  mask    uint8 [2, 224, 384]  rotated l x w x yaw footprint per class (VRU, vehicle): cells whose centre is inside the rectangle, plus the centre cell
  centre  float32 [224, 384]   exp(-d^2 / (2 sigma^2)), d in cells from the box centre rounded to a cell (official), sigma VRU 0.4 m, vehicle 1.2 m (ASSUMED),
                               zero below 0.001, maximum over boxes (class agnostic)
  offset  float32 [2, 224, 384] (X, Z) in cells, official sign: cell minus rounded box centre (utils/vox.py `off = grid - xz`), on the union of the masks
                               (a cell in two footprints takes the box whose centre is nearer); trained, not decoded. The design note words it "from the
                               cell to the centre"; the official sign is kept, which only flips what the head learns, never the decode.
Gap (Phase 0): `python -m sbev.targets_v5 gap --write <rows.json>` prints the fusion training + validation frames per fold that no VoxelNeXt run covers and writes
them as {trace: [GT rows]} for detect/run_lidar_detector.py --rows-file (scripts/run_v5_phase0.sh vxn, cache `voxelnext_v5_gap`).
"""
import argparse
import json
import sys
from functools import lru_cache
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import yaml  # noqa: E402

from iq1m_paths import DATA  # noqa: E402

V5 = yaml.safe_load(open(REPO / "configs/v5_detection.yaml"))
CAND = yaml.safe_load(open(REPO / "configs/det_protocol.yaml"))["candidates"]
GROUPS = ("vru", "vehicle")
SIGMA_M = V5["network"]["targets"]["centre_sigma_m"]
CELL = 0.1
XB, ZB = (-19.2, 19.2), (0.0, 22.4)          # = sbev.model.XB, ZB (tests check)
NX, NZ = 384, 224
GAP_CACHE = "voxelnext_v5_gap"
# VoxelNeXt caches, in the order a frame's boxes are taken from (all: the nuScenes cbgs_voxel0075 VoxelNeXt, one sweep, sm_86 GPUs).
# voxelnext_nusc_full: fifth, every LiDAR frame; voxelnext_detv1*: det-v1 label, validation and head-training rows; the v5 gap run last.
CACHES = ("voxelnext_nusc_full", "voxelnext_detv1", "voxelnext_detv1_val", "voxelnext_detv1_train", GAP_CACHE)
MAX_TWIN_SHARE = 0.02                         # detect/gt_candidates.MAX_TWIN_SHARE: more same-class twins < 0.3 m = a failed NMS


def _guard(trace: str) -> str:
    from fusion.dev_split import refuse_final
    return refuse_final([trace])[0]


@lru_cache(maxsize=None)
def lidar_ts(trace: str) -> np.ndarray:
    return np.load(DATA / "cache/lidar_bev/clean" / _guard(trace) / "lidar_ts.npy")


def rows_of_frames(frame_ts: np.ndarray, lts: np.ndarray, tol: float = CAND["frame_tolerance_s"]) -> np.ndarray:
    """Detector frame -> GT row, -1 unless within tol seconds (= detect.gt_candidates.rows_of_frames)."""
    i = np.searchsorted(lts, frame_ts).clip(1, len(lts) - 1)
    i = np.where(np.abs(lts[i] - frame_ts) < np.abs(lts[i - 1] - frame_ts), i, i - 1)
    return np.where(np.abs(lts[i] - frame_ts) < tol, i, -1)


def twin_share(rows: np.ndarray, groups: np.ndarray, xy: np.ndarray) -> float:
    """Share of boxes with a same-group twin < 0.3 m in the same row (about 0 after a working NMS, about 0.5 when it failed)."""
    n = tw = 0
    for r in np.unique(rows):
        k = np.flatnonzero(rows == r)
        for g in np.unique(groups[k]):
            j = k[groups[k] == g]
            if len(j) < 2:
                n += len(j)
                continue
            d = np.hypot(*(xy[j, None, :] - xy[None, j, :]).transpose(2, 0, 1))
            np.fill_diagonal(d, np.inf)
            n += len(j)
            tw += int((d.min(1) < 0.3).sum())
    return tw / max(n, 1)


class VxnTrace:
    """Every VoxelNeXt run of one trace: row -> (cache, boxes [n, 6] = group index, x, y, l, w, yaw). Rows no run covers are absent, and so are rows whose
    LiDAR frame was too sparse for VoxelNeXt's top-K decode (run_lidar_detector.py --empty-on-sparse lists them in meta.json): "no boxes" there is not
    "no objects", so those rows get no targets rather than empty ones."""

    def __init__(self, trace: str, caches=CACHES, root: Path | None = None) -> None:
        from detect.run_lidar_detector import CLASSES
        self.trace = _guard(trace)
        root = root or DATA / "cache/det"
        group = {k: GROUPS.index(g) for g, ks in CAND["vxn_groups"].items() for k in ks}
        thr = CAND["vxn_thresh"]
        self.rows, self.source, self.twin, self.sparse = {}, {}, {}, {}
        lts = lidar_ts(trace)
        for c in caches:
            p = root / c / self.trace / "det.npz"
            if not p.exists():
                continue
            d = dict(np.load(p))
            frow = dict(zip(d["frames"].tolist(), rows_of_frames(d["frame_ts"], lts).tolist()))
            cls = np.array(CLASSES)[d["labels"] - 1]
            keep = np.array([c_ in group and s >= thr[c_] for c_, s in zip(cls, d["scores"])], bool)
            r = np.array([frow.get(int(f), -1) for f in d["frame"]], np.int64)
            keep &= r >= 0
            g = np.array([group.get(c_, -1) for c_ in cls], np.int64)
            b = d["boxes"]
            self.twin[c] = twin_share(r[keep], g[keep], b[keep, :2]) if keep.any() else 0.0
            if self.twin[c] > MAX_TWIN_SHARE:
                raise SystemExit(f"{p}: same-class twin share {self.twin[c]:.3f} > {MAX_TWIN_SHARE}: its NMS failed (rule 14)")
            meta = p.with_name("meta.json")
            sparse = set(json.load(open(meta)).get("sparse_frames_no_boxes", [])) if meta.exists() else set()
            self.sparse[c] = len(sparse)
            ran = [x for f, x in frow.items() if x >= 0 and f not in sparse]
            per = {x: [] for x in ran if x not in self.rows}
            for k in np.flatnonzero(keep):
                if int(r[k]) in per:
                    per[int(r[k])].append((g[k], b[k, 0], b[k, 1], b[k, 3], b[k, 4], b[k, 6]))
            for x, bs in per.items():
                self.rows[x] = np.array(bs, np.float64).reshape(-1, 6)
                self.source[x] = c
        # GT rows that repeat the previous row's LiDAR scan (same timestamp, a LiDAR dropout in the GT cache) get that scan's boxes: rows_of_frames maps a
        # detector frame to the first of them only
        first = np.searchsorted(lts, lts, side="left")
        for x in np.flatnonzero(first != np.arange(len(lts))).tolist():
            f = int(first[x])
            if x not in self.rows and f in self.rows:
                self.rows[x], self.source[x] = self.rows[f], self.source[f]

    def of(self, row: int):
        """Boxes [n, 6] of a GT row inside the Cartesian grid, or None if no VoxelNeXt run covers the row."""
        b = self.rows.get(int(row))
        if b is None:
            return None
        X, Z = -b[:, 2], b[:, 1]
        return b[(X >= XB[0]) & (X < XB[1]) & (Z >= ZB[0]) & (Z < ZB[1])]


_IZ, _IX = np.meshgrid(np.arange(NZ), np.arange(NX), indexing="ij")
_CX = XB[0] + (_IX + 0.5) * CELL                  # cell centre X (right), metres
_CZ = ZB[0] + (_IZ + 0.5) * CELL                  # cell centre Z (forward)


def cell_of(x: float, y: float) -> tuple:
    """LiDAR (x forward, y left) -> continuous (X column, Z row) cell index, cell centres at integers (Simple-BEV's Ref2Mem convention)."""
    return (-y - XB[0]) / CELL - 0.5, (x - ZB[0]) / CELL - 0.5


def rasterise(boxes: np.ndarray) -> dict:
    """boxes [n, 6] (group index, x, y, l, w, yaw; LiDAR frame) -> {mask uint8 [2, Z, X], centre float32 [Z, X], offset float32 [2, Z, X]}."""
    mask = np.zeros((2, NZ, NX), np.uint8)
    centre = np.zeros((NZ, NX), np.float32)
    offset = np.zeros((2, NZ, NX), np.float32)
    owner_d = np.full((NZ, NX), np.inf)
    for g, x, y, l, w, yaw in np.asarray(boxes, np.float64).reshape(-1, 6):
        g = int(g)
        cx, cz = cell_of(x, y)
        rx, rz = np.round(cx), np.round(cz)                   # official: the centre is rounded to a cell, so the peak is exactly 1
        sig = SIGMA_M[GROUPS[g]] / CELL
        d2 = (_IX - rx) ** 2 + (_IZ - rz) ** 2
        gauss = np.exp(-d2 / (2 * sig * sig))
        gauss[gauss < 0.001] = 0.0
        np.maximum(centre, gauss.astype(np.float32), out=centre)
        # footprint: cell centres inside the rotated rectangle, in the LiDAR frame (px = Z, py = -X), as eval/det_score.footprint_dist
        dx, dy = _CZ - x, -_CX - y
        c, s = np.cos(yaw), np.sin(yaw)
        u, v = dx * c + dy * s, -dx * s + dy * c
        inside = (np.abs(u) <= l / 2) & (np.abs(v) <= w / 2)
        if 0 <= rz < NZ and 0 <= rx < NX:
            inside[int(rz), int(rx)] = True
        mask[g][inside] = 1
        dist = np.hypot(_IX - rx, _IZ - rz)
        take = inside & (dist < owner_d)
        offset[0][take] = (_IX - rx)[take]
        offset[1][take] = (_IZ - rz)[take]
        owner_d[take] = dist[take]
    return {"mask": mask, "centre": centre, "offset": offset}


# ----- the Phase 0 gap -----

def fusion_frames(fold: str) -> dict:
    """{trace: sorted GT rows} of a fold's clean-split training and validation frames (sbev.data.items_of)."""
    from sbev.data import items_of
    train, val, _ = items_of(fold)
    out = {}
    for t, r, _s in train + val:
        out.setdefault(t, set()).add(int(r))
    return {t: sorted(rs) for t, rs in out.items()}


def gap(folds=("fifth", "central", "ptbreeze"), caches=CACHES) -> tuple:
    """-> ({trace: rows no VoxelNeXt run covers, over the folds}, per-fold report)."""
    need, report = {}, {}
    vt = {}
    for f in folds:
        fr = fusion_frames(f)
        n = miss = 0
        for t, rows in fr.items():
            if t not in vt:
                vt[t] = VxnTrace(t, caches)
            m = [r for r in rows if r not in vt[t].rows]
            n += len(rows)
            miss += len(m)
            if m:
                need.setdefault(t, set()).update(m)
        report[f] = {"frames": n, "covered": n - miss, "gap": miss}
    need = {t: sorted(rs) for t, rs in sorted(need.items())}
    report["union_gap_rows"] = sum(len(v) for v in need.values())
    report["union_gap_traces"] = len(need)
    report["twin_share"] = {t: v.twin for t, v in vt.items() if v.twin}
    return need, report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("what", choices=["gap"])
    ap.add_argument("--write", help="rows file for detect/run_lidar_detector.py --rows-file")
    ap.add_argument("--report", help="JSON report path")
    a = ap.parse_args()
    need, rep = gap()
    print(json.dumps({k: v for k, v in rep.items() if k != "twin_share"}, indent=1))
    print(f"max same-class twin share over the caches: {max([x for d in rep['twin_share'].values() for x in d.values()] or [0]):.4f}")
    if a.write:
        Path(a.write).write_text(json.dumps(need))
    if a.report:
        Path(a.report).write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
