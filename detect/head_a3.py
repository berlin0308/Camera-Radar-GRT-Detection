"""det-v1 Amendment 3 box heads (docs/designs/detection-protocol.md Amendment 3; configs/det_protocol.yaml `head_training`): the one trainer for every
method's detection head. It serves det-v1's Table 5 heads and Protocol v5's radar-only heads (docs/designs/v5-detection-first.md section 7; Amendment A P1).

Rule. A head trains on the frozen det-v1 labels of the two development locations other than the fold, never on a label of the scored trace, and never on
OpenBox / VoxelNeXt boxes or raw Claude answers. Only the head trains, on frozen maps; the occupancy models under test are never trained on detection labels.
  training rows   the label rows (detect.gt_candidates.label_rows_with_teacher) of the other locations' traces, minus each trace's validation window (first to last
                  v3.1 validation shard row of that trace, over every fold that validates on it) and minus the label rows less than 10 s before that window. Drawn
                  uniformly. Amendment 3's counts before the gap: fold fifth 6,287, central 5,984, ptbreeze 4,937 (`python -m detect.head_a3 rows` prints them).
  selection rows  the fold's v3.1 validation shard rows (detect.prior_detector.val_shard_rows) that have labels (decision (a)). NMS radius per class by validation
                  near AP (configs/det_protocol.yaml nms_grid, ties: the smaller radius), then the score threshold at 0.1 false positives per frame (§4.3).
  targets         from each box's final state (detect.gt_build.truth_from_records, S0): counted boxes inside the scoring region are positives (the source's box
                  geometry). Ignore regions get no heatmap loss inside their footprint and no regression target: the det-v1 ignore states, counted boxes in the
                  edge band, and every cell outside the scoring region (the teacher has no boxes there; IMPLEMENTATION CHOICE). Everything else is background.
  recipe          item 11, unchanged: detect/bev_box_head.py's Head (input channels = the method's), focal heatmap loss + 0.5 x L1 regression, 8,000 steps,
                  batch 32, AdamW 1e-3, weight decay 1e-4, OneCycle 10 %, clip 5, bf16 autocast, seed = run seed. The input is the method's clean map, max-pooled
                  x4 over azimuth (256 x 256 polar). Zero-shot on degraded rows.
Methods (MAPS): a map source per method -> float16 [N, C, 256, 256].
  r          det-v1 R: GRT's clean probability map / 255; degraded rows from scoreboard_v4's radar_bev (radar protocol v3.2).
  r_grt      v5 R-GRT: the same clean map; degraded rows from $V5_ROOT (rain / snow / mud rebuilt under configs/degradation_v5.yaml).
  r_cfar_5   v5 R-CFAR (Amendment A P1): CFAR points of 5 ego-compensated sweeps on the head's polar grid, 3 channels: occupancy (1 where a point falls),
             power ((10 log10 spectrum - 90) / 10) and Doppler (m/s), the newest point owning a shared cell. These are sbev/radar_meta.py's channels and
             convention, on the polar grid instead of the Cartesian one.
  r_cfar_1   the same, 1 sweep.   r_cfar_occ: the occupancy channel only, 5 sweeps.
  r_ra       v5 R-RA: the frozen range-azimuth magnitude map (configs/ra_freeze.yaml, sbev.data Sources.ra) / 255.
  r_grt_5_mean / r_grt_5_max   v5 R-GRT-5 (fold fifth only in Phase 1): sbev/grt5.py's prob_mean / prob_max / 255. Training rows: the set `a3_fifth_train`
             (GRT 20 Hz maps on central and ptbreeze label rows, built at Phase 1a run time); selection rows: `fifth_val`; test rows: `fifth_test`.
  Table 5's fusion methods plug in the same way: add a map function (the fold model's outputs on the training, selection and test rows) to MAPS.
Outputs (a run = method x fold x seed):
  run dir   head.pt, head_log.jsonl, selection.json, run_config.json: under $V5_ROOT/heads/ for v5 methods, $IQ1M_DATA/results/det_v1/heads_a3/ otherwise.
  det.npz   pre-NMS detections (sbev/det_decode.py layout: group, score, x, y) per (row, trace): v5 methods at sbev.forward_v5.det_path (det/<method>/<row>/<trace>,
            val_clean for the selection rows, which sbev/gate_v5.py and eval/v5_score.py read); det-v1 methods under <run dir>/det/<row>/<trace>/det.npz.
The label set must be frozen and verify. Provisional labels are refused, except by --smoke (a few steps into a scratch root, numbers not read).

  python -m detect.head_a3 rows
  python -m detect.head_a3 check                      # every input each head needs exists (CPU)
  python -m detect.head_a3 train --method r_cfar_5 --fold fifth --seed 0 --device cuda:0
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import yaml  # noqa: E402

from eval import det_score as S  # noqa: E402
from iq1m_paths import DATA  # noqa: E402

HT = yaml.safe_load(open(REPO / "configs/det_protocol.yaml"))["head_training"]
LOCATIONS = {"fifth": ["outdoor/fifth"], "central": ["outdoor/shadyside.central"], "ptbreeze": ["bike/ptbreeze.back", "bike/ptbreeze.out"]}
FINAL = {"edgewood": ["bike/edgewood.back", "bike/edgewood.out"], "west": ["outdoor/shadyside.west"]}   # never scored here; their heads train on all three
STEPS, BATCH, LR, WD = 8000, 32, 1e-3, 1e-4                     # = detect/head_v3.py STEPS, BATCH, LR and its weight decay (item 11)
V5_METHODS = ("r_grt", "r_cfar_5", "r_cfar_1", "r_cfar_occ", "r_ra", "r_grt_5_mean", "r_grt_5_max")
DET_V1_METHODS = ("r",)
GRT5_FOLDS = ("fifth",)                                          # Phase 1; the other folds' GRT-5 maps are Phase 2
# v5 radar rows of a radar-only head: clean and the 16 radar weather rows (night radar = clean by construction, so night rows reuse the clean maps)
V5_RADAR_ROWS = ["clean"] + [f"{c}_s{l}" for c in ("rain", "snow", "smoke", "mud") for l in (1, 2, 3, 4)]


# ----- rows -----

def _refuse_final(traces):
    from fusion.dev_split import refuse_final
    return refuse_final(list(traces))


def val_window(trace: str) -> tuple:
    """(first, last) v3.1 validation shard row of a trace over every fold that validates on it (the trace's last 15 %)."""
    d = DATA / "scoreboard_v31/logits/val_clean"
    rows = set()
    for fold_dir in sorted(d.iterdir()):
        f = fold_dir / "s0/raa_rc_CR/clean" / trace.replace("/", "_") / "rows.npy"
        if f.exists():
            rows |= set(int(r) for r in np.load(f))
    if not rows:
        raise SystemExit(f"{trace}: no v3.1 validation shard rows")
    return min(rows), max(rows)


def trace_train_rows(trace: str, gap_s: float = HT["gap_before_validation_s"]) -> tuple:
    """-> (training rows, label rows before the window, before the gap): label rows outside the validation window and >= gap_s before its first row."""
    from detect.gt_candidates import label_rows_with_teacher
    rows = [int(r) for r in label_rows_with_teacher(_refuse_final([trace])[0])[0]]
    lo, hi = val_window(trace)
    lts = np.load(DATA / "cache/lidar_bev/clean" / trace / "lidar_ts.npy")
    outside = [r for r in rows if not lo <= r <= hi]
    keep = [r for r in outside if not (lts[lo] - gap_s <= lts[r] < lts[lo])]
    return keep, outside


def train_rows(fold: str) -> dict:
    """{trace: rows} a fold's head trains on: the label rows of the other development locations (all three for a final fold)."""
    locs = [l for l in LOCATIONS if l != fold] if fold in LOCATIONS else list(LOCATIONS)
    return {t: trace_train_rows(t)[0] for l in locs for t in LOCATIONS[l]}


def selection_rows(fold: str) -> dict:
    """{trace: rows}: the fold's v3.1 validation shard rows that carry det-v1 labels (test label rows or decision-(a) validation label rows)."""
    from detect.gt_candidates import label_rows_with_teacher, val_label_rows
    from detect.prior_detector import val_shard_rows
    out = {}
    for t, rs in sorted(val_shard_rows(fold).items()):
        lab = set(int(r) for r in label_rows_with_teacher(t)[0]) | set(int(r) for r in val_label_rows(t)[0])
        keep = sorted(int(r) for r in rs if int(r) in lab)
        if keep:
            out[t] = keep
    return out


def test_rows(fold: str) -> dict:
    from detect.gt_candidates import label_rows_with_teacher
    return {t: [int(r) for r in label_rows_with_teacher(t)[0]] for t in LOCATIONS[fold]}


# ----- targets -----

_REGION = None


def region_mask() -> np.ndarray:
    """bool [NA, NR]: pooled polar cells whose centre is inside the scoring region (eval/det_score.in_region)."""
    global _REGION
    if _REGION is None:
        from detect.bev_box_head import cell_xy
        xy = cell_xy()
        _REGION = np.array([[S.in_region(float(x), float(y)) for x, y in row] for row in xy], bool)
    return _REGION


def footprint_cells(t, xy: np.ndarray) -> np.ndarray:
    """bool [NA, NR]: pooled cells whose centre is inside the box footprint (rotated l x w), plus the cell nearest the centre."""
    dx, dy = xy[..., 0] - t.x, xy[..., 1] - t.y
    c, s = np.cos(t.yaw), np.sin(t.yaw)
    u, v = dx * c + dy * s, -dx * s + dy * c
    m = (np.abs(u) <= max(t.l, 0.2) / 2) & (np.abs(v) <= max(t.w, 0.2) / 2)
    k = np.unravel_index(np.argmin(dx * dx + dy * dy), m.shape)
    m[k] = True
    return m


def targets_a3(truths: list) -> tuple:
    """[Truth] of one frame -> (positives [(group, x, y, l, w, yaw)], ignore float32 [2, NA, NR]: 1 = no heatmap loss in that class's channel)."""
    from detect.bev_box_head import GROUPS, cell_xy
    xy = cell_xy()
    ign = np.zeros((2, *xy.shape[:2]), np.float32)
    ign[:, ~region_mask()] = 1.0
    pos = []
    for t in truths:
        if t.kind == "counted" and S.in_region(t.x, t.y):
            pos.append((t.group, t.x, t.y, t.l, t.w, t.yaw))
        else:
            ign[GROUPS.index(t.group)][footprint_cells(t, xy)] = 1.0
    return pos, ign


def focal_masked(pred_logit, gt, ignore):
    """detect/bev_box_head.focal with the ignore cells removed from both terms (positives are never ignored)."""
    import torch
    p = torch.sigmoid(pred_logit).clamp(1e-4, 1 - 1e-4)
    pos = gt.eq(1).float()
    keep = torch.maximum(1 - ignore, pos)
    neg = (1 - pos) * keep
    lp = torch.log(p) * (1 - p) ** 2 * pos
    ln = torch.log(1 - p) * p ** 2 * (1 - gt) ** 4 * neg
    return -(lp.sum() + ln.sum()) / pos.sum().clamp(min=1)


# ----- map sources -----

def _pool_u8(a: np.ndarray) -> np.ndarray:
    """uint8 [1024, 256] -> float16 [256, 256] / 255, max over 4 azimuth columns (detect/head_v3.pool)."""
    from detect.bev_box_head import NA, NR, POOL
    return (np.asarray(a).reshape(NA, POOL, NR).max(1).astype(np.float32) / 255).astype(np.float16)


def cfar_polar(pts: np.ndarray, channels: tuple = (0, 1, 2)) -> np.ndarray:
    """Accumulated CFAR points [n, 7] (bev.cfar_sweeps.COLS, x forward, y left) -> float16 [len(channels), 256, 256] on the pooled polar grid:
    0 occupancy, 1 power ((dB - 90) / 10), 2 Doppler (m/s); oldest sweep written first, so the newest point owns a shared cell (sbev/radar_meta.voxelise)."""
    from detect.bev_box_head import NA, NR, POOL
    from eval.figures import N_AZ, RES
    from sbev.radar_meta import I, POWER_OFF, POWER_SCALE
    out = np.zeros((3, NA, NR), np.float32)
    if len(pts):
        pts = pts[np.argsort(-pts[:, I["dt"]], kind="stable")]
        r = np.hypot(pts[:, I["x"]], pts[:, I["y"]])
        az = -np.degrees(np.arctan2(pts[:, I["y"]], pts[:, I["x"]]))
        ia = np.rint((az + 90.0) / 180.0 * (N_AZ - 1)).astype(np.int64) // POOL
        ir = np.floor(r / RES).astype(np.int64)
        ok = (ia >= 0) & (ia < NA) & (ir >= 0) & (ir < NR)
        pts, ia, ir = pts[ok], ia[ok], ir[ok]
        out[0, ia, ir] = 1.0
        out[1, ia, ir] = (pts[:, I["power_db"]] - POWER_OFF) / POWER_SCALE
        out[2, ia, ir] = pts[:, I["doppler"]]
    return out[list(channels)].astype(np.float16)


class Maps:
    """Per-process map reader for one method: (trace, row, radar variant, grt5 set) -> float16 [C, 256, 256]."""

    CHANNELS = {"r": 1, "r_grt": 1, "r_cfar_5": 3, "r_cfar_1": 3, "r_cfar_occ": 1, "r_ra": 1, "r_grt_5_mean": 1, "r_grt_5_max": 1}

    def __init__(self, method: str) -> None:
        assert method in self.CHANNELS, method
        self.method, self._src, self._meta, self._grt5 = method, None, None, {}

    def _sources(self):
        if self._src is None:
            if self.method == "r":
                from sbev.data import Sources
                self._src = Sources("grt")                     # scoreboard_v4 (v3.2 radar rows)
            else:
                from sbev.data_v5 import SourcesV5
                self._src = SourcesV5("grt")                   # $V5_ROOT
        return self._src

    def get(self, t: str, row: int, variant: str = "clean", grt5_set: str | None = None) -> np.ndarray:
        m = self.method
        if m in ("r", "r_grt"):
            return _pool_u8(self._sources().prob(t, row, variant))[None]
        if m == "r_ra":
            return _pool_u8(self._sources().ra(t, row, variant))[None]
        if m.startswith("r_cfar"):
            if self._meta is None:
                from sbev.common_v5 import sb_root_v5
                from sbev.radar_meta import MetaSource
                self._meta = MetaSource(sb_root_v5() / "cache/cfar_meta", DATA, sweeps=1 if m == "r_cfar_1" else 5)
            from fusion.dev_split import refuse_final
            return cfar_polar(self._meta.points(variant, refuse_final([t])[0], row), (0,) if m == "r_cfar_occ" else (0, 1, 2))
        # GRT-5
        from sbev.data import RowStore
        from sbev.common_v5 import sb_root_v5
        key = (grt5_set, variant, t)
        if key not in self._grt5:
            self._grt5[key] = RowStore(sb_root_v5() / "cache/grt5" / grt5_set / variant / t, "prob_mean" if m == "r_grt_5_mean" else "prob_max")
        return _pool_u8(self._grt5[key][row])[None]


class Coverage:
    """Whether a method's input exists for (trace, row, variant, grt5 set), without building the map (CPU; `python -m detect.head_a3 check`)."""

    def __init__(self, method: str) -> None:
        self.m, self.cache = method, {}

    def _load(self, key, fn):
        if key not in self.cache:
            try:
                self.cache[key] = fn()
            except FileNotFoundError:
                self.cache[key] = None
        return self.cache[key]

    def has(self, t: str, row: int, variant: str = "clean", grt5_set: str | None = None) -> bool:
        from sbev.common_v5 import sb_root_v5
        m, v5 = self.m, sb_root_v5()
        if m in ("r", "r_grt"):
            root = DATA / "cache/radar_bev/clean" if variant == "clean" else (DATA / "scoreboard_v4" if m == "r" else v5) / "cache/radar_bev" / variant
            st = self._load(("prob", root, t), lambda: (len(np.load(root / t / "prob.npy", mmap_mode="r")),
                                                         np.load(root / t / "valid.npy") if (root / t / "valid.npy").exists() else None))
            return st is not None and row < st[0] and (st[1] is None or bool(st[1][row]))
        if m == "r_ra" or m.startswith("r_grt_5"):
            folder = v5 / "cache/ra" / variant / t if m == "r_ra" else v5 / "cache/grt5" / grt5_set / variant / t
            pos = self._load(("rows", folder), lambda: set(int(r) for r in np.load(folder / "rows.npy")))
            return pos is not None and int(row) in pos
        from bev.cfar_sweeps import MetaStore
        folder = v5 / "cache/cfar_meta" / variant / t
        st = self._load(("cfar", folder), lambda: set(MetaStore(folder).pos))
        idx = self._load(("idx", t), lambda: np.searchsorted(np.fromfile(DATA / "iq1m" / t / "radar/ts", dtype="f8"),
                                                             np.load(DATA / "cache/lidar_bev/clean" / t / "ts.npy")))
        return st is not None and int(idx[row]) in st          # the reference frame; older sweeps may be missing at a trace start (accumulate skips them)


def grt5_set_of(method: str, fold: str, split: str) -> str | None:
    if not method.startswith("r_grt_5"):
        return None
    if fold not in GRT5_FOLDS:
        raise SystemExit(f"{method}: GRT-5 maps exist for fold {GRT5_FOLDS} only in Phase 1 (other folds: Phase 2)")
    return {"train": "a3_fifth_train", "selection": "fifth_val", "test": "fifth_test"}[split]


def load_maps(method: str, items: list, variant: str = "clean", grt5_set: str | None = None, jobs: int = 8) -> np.ndarray:
    """[(trace, row)] -> float16 [N, C, 256, 256] (threads: the readers are I/O-bound)."""
    from concurrent.futures import ThreadPoolExecutor
    reader = Maps(method)
    first = reader.get(*items[0], variant, grt5_set) if items else np.zeros((Maps.CHANNELS[method], 256, 256), np.float16)
    out = np.empty((len(items), *first.shape), np.float16)
    if items:
        out[0] = first
        readers = [Maps(method) for _ in range(jobs)]
        chunks = np.array_split(np.arange(1, len(items)), jobs)

        def work(k):
            for i in chunks[k]:
                out[i] = readers[k].get(*items[i], variant, grt5_set)
        with ThreadPoolExecutor(jobs) as ex:
            list(ex.map(work, range(jobs)))
    return out


# ----- training, selection, forwards -----

def run_dir(method: str, fold: str, seed: int, smoke_root: Path | None = None) -> Path:
    name = f"{method}_{fold}_s{seed}"
    if smoke_root is not None:
        return Path(smoke_root) / "heads" / name
    if method in V5_METHODS:
        from sbev.common_v5 import sb_root_v5, writable
        return writable(sb_root_v5() / "heads" / name)
    return DATA / "results/det_v1/heads_a3" / name


def det_file(method: str, fold: str, seed: int, row: str, trace: str, smoke_root: Path | None = None) -> Path:
    if method in V5_METHODS and smoke_root is None:
        from sbev.forward_v5 import det_path
        return det_path(method, seed, row, trace)
    return run_dir(method, fold, seed, smoke_root) / "det" / row / trace / "det.npz"


class A3Set:
    """Draw j -> (map, heatmap, regression, mask, ignore) of frame draws[j]; batches are built in DataLoader workers, as detect/head_v3.HeadSet."""

    def __init__(self, maps, pos, ign, draws):
        self.maps, self.pos, self.ign, self.draws = maps, pos, ign, draws

    def __len__(self):
        return len(self.draws)

    def __getitem__(self, j):
        import torch
        from detect.bev_box_head import targets
        k = int(self.draws[j])
        hm, reg, mask = targets(self.pos[k], "cpu")
        return torch.from_numpy(self.maps[k].astype(np.float32)), hm, reg, mask, torch.from_numpy(self.ign[k])


def train(maps: np.ndarray, pos: list, ign: list, seed: int, steps: int, dev: str, log, workers: int = 6) -> "object":
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader
    from detect.bev_box_head import Head
    torch.manual_seed(seed)
    draws = np.random.default_rng(seed).integers(0, len(maps), steps * BATCH)          # uniform (Amendment 3); batch k = draws[k * 32:(k + 1) * 32]
    model = Head(maps.shape[1]).to(dev)
    opt = torch.optim.AdamW(model.parameters(), LR, weight_decay=WD)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, LR, total_steps=steps, pct_start=0.1)
    loader = DataLoader(A3Set(maps, pos, ign, draws), batch_size=BATCH, shuffle=False, drop_last=True, num_workers=workers, persistent_workers=workers > 0)
    t0 = time.perf_counter()
    for step, (x, hm, reg, mask, ig) in enumerate(loader, 1):
        x, hm, reg, mask, ig = (v.to(dev, non_blocking=True) for v in (x, hm, reg, mask, ig))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            ph, pr = model(x)
        ph, pr = ph.float(), pr.float()
        loss = focal_masked(ph, hm, ig) + 0.5 * (F.l1_loss(pr, reg, reduction="none") * mask[:, None]).sum() / mask.sum().clamp(min=1)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        sched.step()
        if step % 500 == 0 or step == 1 or step == steps:
            row = {"step": step, "loss": float(loss), "s": round(time.perf_counter() - t0)}
            log.write(json.dumps(row) + "\n")
            log.flush()
            print(f"head step {step}/{steps} loss {row['loss']:.3f} {row['s']} s", flush=True)
        if step >= steps:
            break
    return model.eval()


def predict(model, maps: np.ndarray, dev: str, bs: int = 64) -> list:
    """-> per frame [(group, score, x, y)] before NMS (bev_box_head.decode: 3 x 3 peaks, score >= 0.01, top 60)."""
    import torch
    from detect.bev_box_head import decode
    out = []
    with torch.no_grad():
        for k0 in range(0, len(maps), bs):
            x = torch.from_numpy(maps[k0:k0 + bs].astype(np.float32)).to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                hm, reg = model(x)
            out += [[p[:4] for p in d] for d in decode(hm.float(), reg.float())]
    return out


def select(dets: dict, truth: dict, keys: list, traces: list) -> dict:
    """NMS radius per class by validation near AP (ties: smaller), then the score threshold at fp_per_frame (§4.3) on the NMS'd validation series."""
    from eval.det_rescore import frame_blocks, series_of
    blocks = frame_blocks(keys, traces)
    nb = max(blocks.values()) + 1

    def ser(radius):
        frames = [(t, r, S.nms([(g, s, x, y, 0.5, 0.5, 0.0) for g, s, x, y in dets[(t, r)]], radius)) for t, r in keys]
        return series_of(frames, truth, blocks, nb, "near")
    sel = {}
    for g in S.GROUPS:
        best = max(((ser({h: (rad if h == g else 0.0) for h in S.GROUPS})[g].value(), -rad, rad) for rad in S.CFG["nms_grid"][g]))
        sel[g] = {"nms": best[2], "val_ap": best[0]}
    s = ser({g: sel[g]["nms"] for g in S.GROUPS})
    for g in S.GROUPS:
        sel[g]["thr"] = S.threshold_at_fppf(s[g], S.CFG["fp_per_frame"])
    return sel


def labels(version: str, smoke: bool) -> tuple:
    """(records, {version, manifest_sha256}); a frozen set must verify; provisional labels only for a smoke run (Amendment 3: no head on an unfrozen set)."""
    from detect.gt_build import ROOT, provisional_records, sha, verify
    if version.startswith("provisional:"):
        if not smoke:
            raise SystemExit("Amendment 3: no head trains on an unfrozen label set (provisional labels are for --smoke only)")
        return provisional_records(version.split(":", 1)[1]), {"version": version, "manifest_sha256": None}
    if version != HT["label_set"]:
        raise SystemExit(f"{version}: Amendment 3 heads train on {HT['label_set']}")
    bad = verify(version)
    if bad:
        raise SystemExit(f"label set {version} does not verify: {bad}")
    return json.load(open(ROOT / version / "boxes.json")), {"version": version, "manifest_sha256": sha(ROOT / version / "MANIFEST.json")}


def cmd_train(a) -> None:
    from detect.gt_build import truth_from_records
    if a.fold not in LOCATIONS:
        raise SystemExit(f"{a.fold}: only development folds are trained here (final folds need Po-Lin's approval)")
    smoke_root = Path(a.smoke_root) if a.smoke else None
    if a.smoke and smoke_root is None:
        raise SystemExit("--smoke needs --smoke-root (never the formal stores)")
    out = run_dir(a.method, a.fold, a.seed, smoke_root)
    if (out / "trained.ok").exists():
        print(f"{out.name}: trained before", flush=True)
        return
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    recs, lab = labels(a.version, a.smoke)
    tr_rows = train_rows(a.fold)
    if a.smoke:
        tr_rows = {t: rs[::max(1, len(rs) // a.smoke_rows)][:a.smoke_rows] for t, rs in tr_rows.items()}
    items = [(t, r) for t, rs in tr_rows.items() for r in rs]
    truth = truth_from_records(recs, "S0", tr_rows)
    pos, ign = zip(*(targets_a3(truth[k]) for k in items))
    maps = load_maps(a.method, items, "clean", grt5_set_of(a.method, a.fold, "train"))
    cfg = {"method": a.method, "fold": a.fold, "seed": a.seed, "labels": lab, "train_rows": {t: len(r) for t, r in tr_rows.items()}, "train_frames": len(items),
           "channels": int(maps.shape[1]), "steps": a.steps, "batch": BATCH, "lr": LR, "weight_decay": WD, "recipe": HT["recipe"], "smoke": a.smoke,
           "positives": int(sum(len(p) for p in pos)), "amendment": "det-v1 Amendment 3", "gpu": __import__("torch").cuda.get_device_name(a.device),
           "gpu_compute_capability": ".".join(map(str, __import__("torch").cuda.get_device_capability(a.device)))}   # v5 heads: A6000 (8.6), Po-Lin 2026-11-13
    from sbev.common_v5 import code_hashes_v5, fingerprint
    cfg["fingerprint_v5"] = fingerprint(code_hashes_v5())
    (out / "run_config.json").write_text(json.dumps(cfg, indent=1))
    print(f"{out.name}: {len(items)} training frames, {cfg['positives']} positives, {maps.shape[1]} channels", flush=True)
    import torch
    if (out / "head.pt").exists() and (out / "head_done.json").exists() and json.loads((out / "head_done.json").read_text()) == {"steps": a.steps, "seed": a.seed}:
        from detect.bev_box_head import Head
        model = Head(maps.shape[1]).to(a.device)                      # a rerun after a failed selection / forward: the trained head is kept
        model.load_state_dict(torch.load(out / "head.pt", map_location=a.device))
        model.eval()
        print(f"{out.name}: head trained before, resuming at selection", flush=True)
    else:
        model = train(maps, list(pos), list(ign), a.seed, a.steps, a.device, open(out / "head_log.jsonl", "w"))
        torch.save(model.state_dict(), out / "head.pt")
        (out / "head_done.json").write_text(json.dumps({"steps": a.steps, "seed": a.seed}))
    del maps
    # selection on the fold's labelled validation shard rows
    sel_rows = selection_rows(a.fold)
    if a.smoke:
        sel_rows = {t: rs[:a.smoke_rows] for t, rs in sel_rows.items()}
    keys = [(t, r) for t, rs in sel_rows.items() for r in rs]
    vmaps = load_maps(a.method, keys, "clean", grt5_set_of(a.method, a.fold, "selection"))
    vd = dict(zip(keys, predict(model, vmaps, a.device)))
    sel = select(vd, truth_from_records(recs, "S0", sel_rows), keys, sorted(sel_rows))
    from sbev.det_decode import save_det
    for t, rs in sel_rows.items():
        save_det(det_file(a.method, a.fold, a.seed, "val_clean", t, smoke_root), rs, np.load(DATA / "cache/lidar_bev/clean" / t / "lidar_ts.npy")[rs],
                 [vd[(t, r)] for r in rs])
    # zero-shot forwards on the fold's test label rows: clean and the radar weather rows (v5 heads), clean only otherwise
    rows = V5_RADAR_ROWS if a.method in V5_METHODS else ["clean"]          # det-v1 methods: clean; Table 5's degraded rows are det-v1's to add
    if a.smoke:
        rows = rows[:2]
    for t, rs in test_rows(a.fold).items():
        rs = rs[:a.smoke_rows] if a.smoke else rs
        lts = np.load(DATA / "cache/lidar_bev/clean" / t / "lidar_ts.npy")[rs]
        for row in rows:
            d = predict(model, load_maps(a.method, [(t, r) for r in rs], row, grt5_set_of(a.method, a.fold, "test")), a.device)
            names = [row] + ([f"night_s{k}" for k in (1, 2, 3, 4)] if row == "clean" and a.method in V5_METHODS else [])   # night radar = clean
            for nm in names:
                save_det(det_file(a.method, a.fold, a.seed, nm, t, smoke_root), rs, lts, d)
            print(f"test {t} {row}: {len(rs)} frames", flush=True)
    (out / "selection.json").write_text(json.dumps({"selection": sel, "selection_rows": {t: len(r) for t, r in sel_rows.items()}, "labels": lab}, indent=1))
    (out / "trained.ok").write_text(json.dumps({"seconds": time.time() - t0, "smoke": a.smoke}))
    print(f"DONE {out.name}: {json.dumps(sel)} ({time.time() - t0:.0f} s)", flush=True)


def cmd_check(a) -> None:
    """Missing inputs per method, fold and split (training and selection rows clean; test rows on every radar row of the method)."""
    rep = {}
    for m in (a.method,) if a.method else V5_METHODS + DET_V1_METHODS:
        cov = Coverage(m)
        for f in (a.fold,) if a.fold else tuple(LOCATIONS):
            if m.startswith("r_grt_5") and f not in GRT5_FOLDS:
                rep[f"{m}/{f}"] = "Phase 2"
                continue
            out = {}
            for split, rows, variants in (("train", train_rows(f), ["clean"]), ("selection", selection_rows(f), ["clean"]),
                                          ("test", test_rows(f), V5_RADAR_ROWS if m in V5_METHODS else ["clean"])):
                gs = grt5_set_of(m, f, split)
                for v in variants:
                    miss = [(t, r) for t, rs in rows.items() for r in rs if not cov.has(t, r, v, gs)]
                    n = sum(len(rs) for rs in rows.values())
                    out[f"{split}/{v}"] = f"{n - len(miss)}/{n}" + (f" missing e.g. {miss[:2]}" if miss else "")
            rep[f"{m}/{f}"] = out
    print(json.dumps(rep, indent=1))


def cmd_rows(a) -> None:
    rep = {}
    for f in LOCATIONS:
        tr = train_rows(f)
        before = {t: len(trace_train_rows(t)[1]) for t in tr}
        rep[f] = {"train_rows": {t: len(r) for t, r in tr.items()}, "train_total": sum(len(r) for r in tr.values()),
                  "before_gap": before, "before_gap_total": sum(before.values()), "selection_rows": {t: len(r) for t, r in selection_rows(f).items()}}
    print(json.dumps(rep, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("what", choices=["rows", "check", "train"])
    ap.add_argument("--method", choices=sorted(Maps.CHANNELS))
    ap.add_argument("--fold", choices=sorted(LOCATIONS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--version", default=HT["label_set"])
    ap.add_argument("--steps", type=int, default=STEPS)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--smoke", action="store_true", help="few rows and steps, provisional labels allowed, into --smoke-root; numbers not read")
    ap.add_argument("--smoke-root")
    ap.add_argument("--smoke-rows", type=int, default=64)
    a = ap.parse_args()
    os.environ.setdefault("JAXTYPING_DISABLE", "1")
    if a.what == "rows":
        cmd_rows(a)
    elif a.what == "check":
        cmd_check(a)
    else:
        if not (a.method and a.fold):
            raise SystemExit("train needs --method and --fold")
        if not a.smoke and a.steps != STEPS:
            raise SystemExit(f"the recipe is {STEPS} steps (item 11); --steps is for --smoke")
        cmd_train(a)


if __name__ == "__main__":
    main()
