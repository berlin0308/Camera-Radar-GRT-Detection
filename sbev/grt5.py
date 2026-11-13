"""Protocol v5 GRT-5 (docs/designs/v5-detection-first.md section 3.3; configs/v5_detection.yaml columns.cr_grt_5): GRT at 20 Hz, five frames combined.

Two steps, so every later multi-frame variant is CPU only:
  run      (GPU) GRT occ2d, unchanged, one frame per forward, on every radar frame that the windows of a set's GT rows need (frames r, r-1, ..., r-4 at 20 Hz),
           under the row's radar degradation (bev/radar_degraded.DegradedSpectrum; IQ1M_DEGRADATION_CONFIG = configs/degradation_v5.yaml from the driver).
           Writes the raw fp32 logits of every frame: $V5_ROOT/cache/grt20/<set>/<variant>/<trace>/{frames.npy, ts.npy, logit.npy, meta.json}.
  combine  (CPU) per GT row, frames r-k (k = 1..4) are warped into frame r by inverse sampling on the polar grid: every cell centre of the current 1024 x 256
           grid is mapped into the past frame with the relative planar pose (bev/cfar_sweeps.Pose / to_reference: pose.npz at the radar timestamps, as CFAR's
           sweeps and Explore) and the past fp32 logit map is sampled bilinearly in (azimuth column, range bin). A sample outside the past grid
           (azimuth beyond -90 / +90 deg, range beyond the 256 bins) or a past frame (or current frame) without a valid pose is invalid and excluded; the mean is
           over the valid frames of each cell. The current frame is always valid. Rules: mean of logits -> sigmoid -> uint8 floor(p x 255) (Track A's prob, the
           C+R-GRT-5 input, one channel through RadarToCart), and max of logits (the radar-only sensitivity head).
           Writes $V5_ROOT/cache/grt5/<set>/<variant>/<trace>/{rows.npy (last), ts.npy, prob_mean.npy, prob_max.npy, nframes.npy, meta.json}; for the acceptance
           sets also curve_mean.npy / curve_max.npy / curve_cur.npy (scoreboard.metrics.threshold_curve on the FOV, as Explore scored).
  accept   the acceptance test (section 3.3): own clean-validation cd_min, then the clean test Chamfer of the mean rule on fifth, against Explore's 0.508 m
           (branch explore/grt-multiframe 3938cf1) within 0.002 m. `port` re-runs Explore's own method (stored uint8 maps -> pseudo-logit, nearest-cell warp) on
           the formal full-rate clean cache so the scorer port is checked separately from the v5 method (fp32 logits, bilinear).
Sets: fifth_test (outdoor/fifth, Track A's test rows, clean + the 16 radar weather rows; rain / snow / mud under degradation_v5.yaml, smoke unchanged),
      fifth_val (fold fifth's clean validation frames), fifth_train (fold fifth's clean training frames), a3_fifth_train (the det-v1 label rows of central
      and ptbreeze that the fold-fifth R-GRT-5 heads train on, detect/head_a3.py; built at Phase 1a run time). Night radar is clean by construction.
  python -m sbev.grt5 todo --set fifth_val
  python -m sbev.grt5 run --set fifth_val --item clean:outdoor/shadyside.central --device cuda:0
  python -m sbev.grt5 combine --set fifth_val --jobs 8
  python -m sbev.grt5 port --jobs 8 && python -m sbev.grt5 accept
"""
import argparse
import json
import multiprocessing as mp
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402

from iq1m_paths import DATA  # noqa: E402

N_AZ, N_RNG = 1024, 256
RES = 0.08737720774357578
WINDOW = 5
DEGRADED = [f"{c}_s{l}" for c in ("rain", "snow", "smoke", "mud") for l in (1, 2, 3, 4)]
SETS = ("fifth_test", "fifth_val", "fifth_train", "a3_fifth_train")
SCORED = ("fifth_test", "fifth_val")
EXPLORE_MEAN5 = 0.508            # docs/explore-grt-multiframe.md: 5 frames at 20 Hz, mean, own cd_min, clean test rows of fifth (m)
TOLERANCE = 0.002
CHUNK = 128


def root():
    from sbev.common_v5 import sb_root_v5
    return sb_root_v5()


# ----- rows of each set -----

def set_rows(name: str) -> dict:
    """{variant: {trace: GT rows}} of a set."""
    from fusion.dev_split import refuse_final
    if name == "fifth_test":
        from sbev.data import test_rows
        rows = test_rows("outdoor/fifth")
        return {v: {"outdoor/fifth": rows} for v in ["clean"] + DEGRADED}
    if name == "a3_fifth_train":                  # the fold-fifth R-GRT-5 heads' training rows (central + ptbreeze label rows; detect/head_a3.py), Phase 1a
        from detect.head_a3 import train_rows
        return {"clean": {refuse_final([t])[0]: np.array(sorted(rs), np.int64) for t, rs in sorted(train_rows("fifth").items())}}
    from sbev.data import items_of
    train, val, _ = items_of("fifth")
    items = {"fifth_val": val, "fifth_train": train}[name]
    out = {}
    for t, r, _s in items:
        out.setdefault(refuse_final([t])[0], set()).add(int(r))
    return {"clean": {t: np.array(sorted(rs), np.int64) for t, rs in sorted(out.items())}}


class TraceTime:
    """Radar timestamps, GT row -> radar frame (searchsorted, as sbev.radar_meta.MetaSource) and the pose of one trace (stride-4 data root)."""

    def __init__(self, trace: str) -> None:
        from bev.cfar_sweeps import Pose
        from fusion.dev_split import refuse_final
        self.trace = refuse_final([trace])[0]
        self.radar_ts = np.fromfile(DATA / "iq1m" / trace / "radar/ts", dtype="f8")
        self.gt_ts = np.load(DATA / "cache/lidar_bev/clean" / trace / "ts.npy")
        self.ridx = np.searchsorted(self.radar_ts, self.gt_ts)
        assert np.array_equal(self.radar_ts[self.ridx], self.gt_ts), trace
        self.offset = int(self.ridx[0])                      # dataset sample j at stride 1 = radar frame j + offset (checked: 21 on the dev and training traces)
        assert np.array_equal(self.ridx - self.offset, 4 * np.arange(len(self.ridx))), f"{trace}: GT rows are not every 4th dataset sample"
        self.pose = Pose(DATA / "iq1m" / trace / "_radar/pose.npz", self.radar_ts)

    def window_frames(self, rows: np.ndarray, n_ds: int | None = None) -> np.ndarray:
        """Radar frames r, r-1, ..., r-4 of the rows that have a GRT input (dataset sample >= 0 and < n_ds)."""
        f = (self.ridx[np.asarray(rows)][:, None] - np.arange(WINDOW)[None]).ravel()
        f = np.unique(f[f >= self.offset])
        if n_ds is not None:
            f = f[f - self.offset < n_ds]
        return f


def pose_at(pose, i: int) -> tuple:
    """(x, y, yaw) of radar frame i (bev/cfar_sweeps.Pose arrays; Explore's Pose.at)."""
    return (float(pose.x[i]), float(pose.y[i]), float(pose.yaw[i]))


def item_dir(kind: str, s: str, variant: str, trace: str) -> Path:
    return root() / "cache" / kind / s / variant / trace


def todo(s: str) -> list:
    return [f"{v}:{t}" for v, tr in set_rows(s).items() for t in tr if not (item_dir("grt20", s, v, t) / "meta.json").exists()]


# ----- GPU: the logit library -----

def run(s: str, item: str, device: str, batch: int = 32, workers: int = 8, limit: int | None = None) -> None:
    from sbev.common_v5 import writable
    sys.path.insert(0, str(REPO / "GRT/nrdk/grt"))
    variant, trace = item.split(":", 1)
    rows = set_rows(s)[variant][trace]
    out = writable(item_dir("grt20", s, variant, trace))
    if (out / "meta.json").exists():
        print(f"{out} is finished")
        return
    out.mkdir(parents=True, exist_ok=True)
    lock = out / "run.lock"                                  # one GPU chain per item: holds the writer's pid; a lock whose pid is gone is stale and taken over
    while True:
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, str(os.getpid()).encode())
            os.close(fd)
            break
        except FileExistsError:
            try:
                pid = int(lock.read_text() or 0)
                os.kill(pid, 0)
            except (ValueError, ProcessLookupError, FileNotFoundError):
                print(f"{lock}: stale (writer gone), taking over", flush=True)
                lock.unlink(missing_ok=True)
                continue
            except PermissionError:
                pass
            print(f"{out} is being written by pid {pid} ({lock}), skipped", flush=True)
            return
    try:
        _run(s, item, variant, trace, rows, out, device, batch, workers, limit)
    finally:
        lock.unlink(missing_ok=True)


def _run(s, item, variant, trace, rows, out, device, batch, workers, limit) -> None:
    import hydra
    import optree
    import torch
    from abstract_dataloader.generic import DatasetMeta
    from nrdk.framework import Result
    from torch.utils.data import Subset
    from sbev.common_v5 import DEGRADATION_V5, config_sha256
    cfg_path = os.environ.get("IQ1M_DEGRADATION_CONFIG")
    if variant != "clean" and (not cfg_path or config_sha256(Path(cfg_path)) != config_sha256(DEGRADATION_V5)):
        raise SystemExit(f"{item}: a degraded v5 row needs IQ1M_DEGRADATION_CONFIG = configs/degradation_v5.yaml (got {cfg_path!r})")
    T = TraceTime(trace)
    ckpt = DATA / "iq1m-checkpoints/occ2d/small"
    result = Result(str(ckpt))
    cfg = result.config()
    cfg["meta"]["dataset"] = str(DATA / "iq1m")
    cfg["datamodule"]["batch_size"] = batch
    cfg["datamodule"]["num_workers"] = workers
    degradation = None
    if variant != "clean":
        cond, lvl = variant.rsplit("_s", 1)
        rsp = cfg["transforms"]["sample"]["rsp"]["transform"]
        assert rsp["_target_"] == "nrdk.roverd.Spectrum", rsp["_target_"]
        rsp["_target_"] = "bev.radar_degraded.DegradedSpectrum"
        rsp["condition"], rsp["level"] = cond, int(lvl)
        from augment.radar_degrade import RadarDegradation
        degradation = RadarDegradation(cond, int(lvl)).summary(RES)
    transforms = hydra.utils.instantiate(cfg["transforms"])
    model = hydra.utils.instantiate(cfg["lightningmodule"], transforms=transforms)
    model.load_weights(result.best)
    model = model.to(device).eval()
    dm = hydra.utils.instantiate(cfg["datamodule"], transforms=hydra.utils.instantiate(cfg["transforms"]))
    ds = hydra.utils.instantiate(cfg["datamodule"]["dataset"])(paths=[str(DATA / "iq1m" / trace)])
    frames = T.window_frames(rows, len(ds))
    if limit:
        frames = frames[:limit]
    idx = (frames - T.offset).tolist()
    loader = dm.dataloader(DatasetMeta(Subset(ds, idx), meta={"train": False, "split": "test"}), mode="test")
    logit = np.lib.format.open_memmap(out / "logit.npy", "w+", np.float32, (len(frames), N_AZ, N_RNG))
    ts, i, t0 = [], 0, time.time()
    with torch.no_grad():
        for b in loader:
            b = optree.tree_map(lambda x: x.to(device), b)
            lg = model(model.transform(b))["occ2d"][:, 0]
            n = lg.shape[0]
            logit[i:i + n] = lg.float().cpu().numpy()
            ts.append(b["spectrum"].timestamps[:, 0].cpu().numpy())
            i += n
            if (i // batch) % 50 == 0:
                print(f"{item}: {i}/{len(frames)} frames, {time.time() - t0:.0f} s", flush=True)
    assert i == len(frames), (i, len(frames))
    ts = np.concatenate(ts)
    if not np.array_equal(ts, T.radar_ts[frames]):
        raise SystemExit(f"{item}: loader frames are not the requested radar frames")
    logit.flush()
    dt = time.time() - t0
    if limit:                                                # dry run: timing only, nothing is kept
        del logit
        (out / "logit.npy").unlink()
        print(f"{item}: DRY RUN {len(frames)} frames in {dt:.0f} s ({len(frames) / dt:.1f} frames/s); nothing written", flush=True)
        return
    np.save(out / "frames.npy", frames)
    np.save(out / "ts.npy", ts)
    commit = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    (out / "meta.json").write_text(json.dumps({"set": s, "variant": variant, "trace": trace, "frames": int(len(frames)), "rows": int(len(rows)), "limit": limit,
                                               "degrade": variant if variant != "clean" else None, "degradation": degradation,
                                               "degradation_config": cfg_path if variant != "clean" else None, "checkpoint_file": result.best,
                                               "device": device, "seconds": dt, "commit": commit, "dtype": "float32 raw logits"}, indent=1))
    print(f"{item}: {len(frames)} frames in {dt:.0f} s ({len(frames) / dt:.1f} frames/s)", flush=True)


# ----- CPU: warp and combine -----

_AZ = np.radians(np.linspace(-90.0, 90.0, N_AZ))
_R = (np.arange(N_RNG) + 0.5) * RES
CELL_XY = np.stack([(_R[None] * np.cos(_AZ[:, None])).ravel(), (-_R[None] * np.sin(_AZ[:, None])).ravel()], 1)   # x forward, y left (az = -atan2(y, x))


def sample_coords(xy: np.ndarray) -> tuple:
    """Points [n, 2] in a frame's sensor frame -> continuous (azimuth column, range bin) indices (cell centres at integers) and validity."""
    az = -np.degrees(np.arctan2(xy[:, 1], xy[:, 0]))
    ja = (az + 90.0) / 180.0 * (N_AZ - 1)
    ir = np.hypot(xy[:, 0], xy[:, 1]) / RES - 0.5
    ok = (ja >= 0) & (ja <= N_AZ - 1) & (ir >= -0.5) & (ir <= N_RNG - 0.5)
    return ja, np.clip(ir, 0, N_RNG - 1), ok


def warp_bilinear(src: np.ndarray, src_pose: tuple, ref_pose: tuple) -> tuple:
    """Past frame's logit [1024, 256] -> its values at the current frame's cells [1024, 256] (bilinear) and their validity."""
    from bev.cfar_sweeps import to_reference
    from scipy.ndimage import map_coordinates
    ja, ir, ok = sample_coords(to_reference(CELL_XY, ref_pose, src_pose))
    v = map_coordinates(np.asarray(src, np.float32), [ja, ir], order=1, mode="nearest")
    return v.reshape(N_AZ, N_RNG).astype(np.float32), ok.reshape(N_AZ, N_RNG)


def combine_row(lib, pos: dict, T: TraceTime, row: int) -> tuple:
    """-> (mean logit [1024, 256] fp32, max logit, frames used)."""
    r0 = int(T.ridx[row])
    if r0 not in pos:
        raise KeyError(f"{T.trace}: current frame {r0} of row {row} is not in the library")
    cur = np.asarray(lib[pos[r0]], np.float32)
    s, n, mx, used = cur.astype(np.float64), np.ones(cur.shape, np.int32), cur.copy(), 1
    for k in range(1, WINDOW):
        f = r0 - k
        if f not in pos or not T.pose.valid[f] or not T.pose.valid[r0]:
            continue
        v, ok = warp_bilinear(lib[pos[f]], pose_at(T.pose, f), pose_at(T.pose, r0))
        s[ok] += v[ok]
        n[ok] += 1
        mx[ok] = np.maximum(mx[ok], v[ok])
        used += 1
    return (s / n).astype(np.float32), mx, used


def to_prob(logit: np.ndarray) -> np.ndarray:
    """Track A's prob convention, in float32 as bev/grt_to_bev.py computes it: (sigmoid(logit) * 255) truncated to uint8."""
    x = np.asarray(logit, np.float32)
    with np.errstate(over="ignore"):
        p = np.float32(1.0) / (np.float32(1.0) + np.exp(-x))
    return np.clip(p * np.float32(255.0), 0, 255).astype(np.uint8)


def _combine_chunk(args) -> tuple:
    s, variant, trace, lo, hi, scored = args
    from scoreboard.defs import FOV_COLS, gt_frame, quantise
    from scoreboard.metrics import cell_distance, threshold_curve
    lib_dir, out = item_dir("grt20", s, variant, trace), item_dir("grt5", s, variant, trace)
    lib = np.load(lib_dir / "logit.npy", mmap_mode="r")
    pos = {int(f): i for i, f in enumerate(np.load(lib_dir / "frames.npy"))}
    rows = np.load(out / "rows_pending.npy")
    T = TraceTime(trace)
    pm, px = np.load(out / "prob_mean.npy", mmap_mode="r+"), np.load(out / "prob_max.npy", mmap_mode="r+")
    nf = np.load(out / "nframes.npy", mmap_mode="r+")
    curves = {k: np.load(out / f"curve_{k}.npy", mmap_mode="r+") for k in ("mean", "max", "cur")} if scored else {}
    for j in range(lo, hi):
        row = int(rows[j])
        mean, mx, used = combine_row(lib, pos, T, row)
        pm[j], px[j], nf[j] = to_prob(mean), to_prob(mx), used
        if scored:
            gt = gt_frame(trace, row)
            dc = cell_distance(gt)
            cur = np.asarray(lib[pos[int(T.ridx[row])]], np.float32)
            for k, lg in (("mean", mean), ("max", mx), ("cur", cur)):
                curves[k][j] = threshold_curve(quantise(lg[FOV_COLS]), gt, dc)
    for a in [pm, px, nf, *curves.values()]:
        a.flush()
    return lo, hi


def stored_check(s: str, variant: str, trace: str, rows: np.ndarray, n: int = 24) -> dict:
    """The library's current frames, as uint8 prob, against the stored single-frame cache of the same rows (clean: the formal cache; rebuilt rows: v5; smoke: v4)."""
    from sbev.common_v5 import radar_kind_dir
    lib_dir = item_dir("grt20", s, variant, trace)
    lib = np.load(lib_dir / "logit.npy", mmap_mode="r")
    pos = {int(f): i for i, f in enumerate(np.load(lib_dir / "frames.npy"))}
    d = radar_kind_dir("radar_bev", variant) / trace
    if not (d / "prob.npy").exists():
        return {"stored": str(d), "checked": 0}
    stored = np.load(d / "prob.npy", mmap_mode="r")
    T = TraceTime(trace)
    pick = rows[np.linspace(0, len(rows) - 1, min(n, len(rows))).astype(int)]
    diffs = [np.abs(to_prob(lib[pos[int(T.ridx[r])]]).astype(int) - np.asarray(stored[int(r)], int)) for r in pick]
    return {"stored": str(d), "checked": int(len(pick)), "max_abs_level_diff": int(max(x.max() for x in diffs)),
            "share_cells_differing": float(sum((x > 0).sum() for x in diffs) / sum(x.size for x in diffs))}


def combine(s: str, jobs: int) -> None:
    from sbev.common_v5 import writable
    from scoreboard.defs import GRID
    from scoreboard.metrics import CURVE_VARS
    scored = s in SCORED
    for variant, tr in set_rows(s).items():
        for trace, rows in tr.items():
            out = writable(item_dir("grt5", s, variant, trace))
            if (out / "rows.npy").exists():
                continue
            if not (item_dir("grt20", s, variant, trace) / "meta.json").exists():
                print(f"{s} {variant} {trace}: no logit library yet, skipped", flush=True)
                continue
            t0 = time.time()
            out.mkdir(parents=True, exist_ok=True)
            T = TraceTime(trace)
            np.save(out / "rows_pending.npy", rows)
            np.save(out / "ts.npy", T.gt_ts[rows])
            for k in ("prob_mean", "prob_max"):
                np.lib.format.open_memmap(out / f"{k}.npy", "w+", np.uint8, (len(rows), N_AZ, N_RNG)).flush()
            np.lib.format.open_memmap(out / "nframes.npy", "w+", np.int8, (len(rows),)).flush()
            if scored:
                for k in ("mean", "max", "cur"):
                    np.lib.format.open_memmap(out / f"curve_{k}.npy", "w+", np.float32, (len(rows), len(GRID), len(CURVE_VARS))).flush()
            tasks = [(s, variant, trace, lo, min(lo + CHUNK, len(rows)), scored) for lo in range(0, len(rows), CHUNK)]
            os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "1"   # before the spawned workers import numpy
            with mp.get_context("spawn").Pool(jobs) as pool:
                for _ in pool.imap_unordered(_combine_chunk, tasks):
                    pass
            nf = np.load(out / "nframes.npy")
            meta = {"set": s, "variant": variant, "trace": trace, "rows": int(len(rows)), "window": WINDOW, "rule": "mean / max of fp32 logits, bilinear inverse warp",
                    "nframes_hist": {int(k): int(v) for k, v in zip(*np.unique(nf, return_counts=True))}, "stored_check": stored_check(s, variant, trace, rows),
                    "seconds": time.time() - t0}
            (out / "meta.json").write_text(json.dumps(meta, indent=1))
            os.replace(out / "rows_pending.npy", out / "rows.npy")   # rows.npy last = finished (sbev.data.RowStore)
            print(f"{s} {variant} {trace}: {len(rows)} rows in {time.time() - t0:.0f} s, frames used {meta['nframes_hist']}, check {meta['stored_check']}", flush=True)


# ----- acceptance: Explore's method on the formal full-rate cache, and the scoring -----

def _port_chunk(args) -> tuple:
    """Explore's method verbatim (explore/grt_multiframe.py 3938cf1): stored uint8 -> pseudo-logit ln(p / (1 - p)), p = (k + 0.5) / 256; nearest-cell backward warp of
    the FOV cells; nanmean over the window; frames from the full-rate clean cache (full data root, every radar frame)."""
    s, trace, lo, hi = args
    from bev.cfar_sweeps import to_reference
    from iq1m_paths import FULL_DATA
    from scoreboard.defs import FOV_COLS, gt_frame, quantise
    from scoreboard.metrics import cell_distance, threshold_curve
    T = TraceTime(trace)
    d = FULL_DATA / "cache/radar_bev/clean" / T.trace
    fts = np.load(d / "ts.npy")
    arr = np.load(d / "prob.npy", mmap_mode="r")
    j = np.searchsorted(T.radar_ts, fts)
    assert np.array_equal(T.radar_ts[j], fts)
    frow = np.full(len(T.radar_ts), -1, np.int64)
    frow[j] = np.arange(len(fts))
    az = np.radians(np.linspace(-90.0, 90.0, N_AZ)[FOV_COLS])
    cell = np.stack([(_R[None] * np.cos(az[:, None])).ravel(), (-_R[None] * np.sin(az[:, None])).ravel()], 1)

    def pl(u8):
        p = (np.asarray(u8, np.float64) + 0.5) / 256.0
        return np.log(p / (1 - p)).astype(np.float32)

    out = item_dir("port", s, "clean", trace)
    rows = np.load(out / "rows_pending.npy")
    cur = np.load(out / "curve_port_mean.npy", mmap_mode="r+")
    for k in range(lo, hi):
        row = int(rows[k])
        r0 = int(T.ridx[row])
        maps = [pl(arr[frow[r0]])[FOV_COLS]]
        for q in range(1, WINDOW):
            ri = r0 - q
            if ri < 0 or frow[ri] < 0 or not T.pose.valid[ri] or not T.pose.valid[r0]:
                continue
            xy = to_reference(cell, pose_at(T.pose, r0), pose_at(T.pose, ri))
            a = -np.degrees(np.arctan2(xy[:, 1], xy[:, 0]))
            ia = np.rint((a + 90.0) / 180.0 * (N_AZ - 1)).astype(np.int64)
            ir = np.floor(np.hypot(xy[:, 0], xy[:, 1]) / RES).astype(np.int64)
            ok = (ia >= 0) & (ia < N_AZ) & (ir >= 0) & (ir < N_RNG)
            m = np.full(len(cell), np.nan, np.float32)
            m[ok] = pl(arr[frow[ri]])[ia[ok], ir[ok]]
            maps.append(m.reshape(len(FOV_COLS), N_RNG))
        lg = np.nanmean(np.stack(maps), 0)
        gt = gt_frame(trace, row)
        cur[k] = threshold_curve(quantise(lg), gt, cell_distance(gt))
    cur.flush()
    return lo, hi


def port(jobs: int) -> None:
    os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "1"
    from scoreboard.defs import GRID
    from scoreboard.metrics import CURVE_VARS
    for s in SCORED:
        for trace, rows in set_rows(s)["clean"].items():
            out = item_dir("port", s, "clean", trace)
            if (out / "rows.npy").exists():
                continue
            out.mkdir(parents=True, exist_ok=True)
            np.save(out / "rows_pending.npy", rows)
            np.lib.format.open_memmap(out / "curve_port_mean.npy", "w+", np.float32, (len(rows), len(GRID), len(CURVE_VARS))).flush()
            with mp.get_context("spawn").Pool(jobs) as pool:
                list(pool.imap_unordered(_port_chunk, [(s, trace, lo, min(lo + CHUNK, len(rows))) for lo in range(0, len(rows), CHUNK)]))
            os.replace(out / "rows_pending.npy", out / "rows.npy")
            print(f"port {s} {trace}: {len(rows)} rows", flush=True)


def explore_rows() -> dict:
    """The rows Explore scored: Track A's R-GRT test records of fifth and the rgrt val_clean shards of fold fifth."""
    v4 = DATA / "scoreboard_v4"
    test = np.load(v4 / "records/test/fifth/s0/rgrt_CR__cdmin/r-clean__outdoor_fifth.npz")["row"]
    val = {t: np.load(v4 / "logits/val_clean/fifth/s0/rgrt_CR/clean" / t.replace("/", "_") / "rows.npy")
           for t in ("outdoor/shadyside.central", "bike/ptbreeze.back", "bike/ptbreeze.out")}
    return {"fifth_test": {"outdoor/fifth": test}, "fifth_val": val}


def accept() -> dict:
    from scoreboard.defs import GRID
    from scoreboard.metrics import CURVE_VARS
    CD = CURVE_VARS.index("chamfer_m")
    ex = explore_rows()
    rep = {"explore_mean5_m": EXPLORE_MEAN5, "tolerance_m": TOLERANCE, "rows_match_explore": {}}

    def load(kind, s, name):
        cs = []
        for trace, rows in set_rows(s)["clean"].items():
            d = item_dir(kind, s, "clean", trace)
            got = np.load(d / "rows.npy")
            rep["rows_match_explore"][f"{s} {trace}"] = bool(np.array_equal(got, ex[s][trace]))
            cs.append(np.load(d / f"curve_{name}.npy"))
        return np.concatenate(cs)

    for label, kind, name in (("v5_mean", "grt5", "mean"), ("v5_max", "grt5", "max"), ("v5_current_frame", "grt5", "cur"), ("explore_port_mean", "port", "port_mean")):
        try:
            val, test = load(kind, "fifth_val", name), load(kind, "fifth_test", name)
        except FileNotFoundError as e:
            rep[label] = {"missing": str(e)}
            continue
        vcd = np.nanmean(val[:, :, CD], 0)
        i = int(np.argmin(vcd))
        rep[label] = {"own_cd_min": float(GRID[i]), "val_cd_m": float(vcd[i]), "test_cd_m": float(np.nanmean(test[:, i, CD])),
                      "test_cd_at_minus4_m": float(np.nanmean(test[:, int(np.flatnonzero(np.isclose(GRID, -4.0))[0]), CD])), "val_rows": int(len(val)), "test_rows": int(len(test))}
    for label in ("v5_mean", "explore_port_mean"):
        if "test_cd_m" in rep[label]:
            rep[label]["delta_vs_explore_m"] = rep[label]["test_cd_m"] - EXPLORE_MEAN5
            rep[label]["pass"] = bool(abs(rep[label]["delta_vs_explore_m"]) <= TOLERANCE)
    rep["acceptance"] = rep["v5_mean"].get("pass")
    return rep


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("what", choices=["todo", "run", "combine", "port", "accept"])
    ap.add_argument("--set", choices=SETS)
    ap.add_argument("--item")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--limit", type=int, help="run: dry run on the first N frames (timing only; nothing is kept)")
    a = ap.parse_args()
    if a.what == "todo":
        print("\n".join(todo(a.set)))
    elif a.what == "run":
        run(a.set, a.item, a.device, limit=a.limit)
    elif a.what == "combine":
        combine(a.set, a.jobs)
    elif a.what == "port":
        port(a.jobs)
    else:
        rep = accept()
        f = root() / "phase0/grt5_acceptance.json"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(rep, indent=1))
        print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
