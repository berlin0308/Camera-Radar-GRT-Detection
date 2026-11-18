# NOT FOR THE OSHKOSH DELIVERABLE: uses CC BY-NC 4.0 code (third_party/LiDAR_fog_sim)
"""v5r data build (docs/designs/v5-robust-train.md section 4): every fold-fifth training frame's assigned seen condition (sbev.v5r.build_rows), rows only,
into $V5_ROOT/v5r/cache. Each output is a {rows.npy, <name>.npy} pair per (variant, trace); rows.npy is written last (= finished), so a rerun skips it.
The pipelines are the test rows' own, called on the assigned rows only; every degradation is seeded by the row or the timestamp (camera RANSAC aside, see
camera), so a rows-only output equals the full-trace one. `check` compares each builder with the existing caches of the traces that have them.

  plan                 CPU: plan.json (counts, hashes) and plan_rows.npz (condition/trace -> rows; pinhole/trace -> rows)
  pinhole --jobs 8     CPU: the 640 x 360 pinhole frames (camnet.data.CamBevSet.pinhole_rgb: seek the MJPEG frame, undistort, RGB) of every training row
                       plus the 60 rows augment.camera_physics.Degrader samples for its scale -> cache/pinhole/<trace>/rgb.npy
  depth --gpu 0        depth env: Depth Pro on those frames (bev.camera_depth.Depth, batch 4, fp16) -> cache/camera_depth/clean/<trace>/depth.npy, full
                       trace length (sparse file) with valid.npy, as bev/camera_depth.py writes it
  camera --jobs 8      CPU: Degrader(condition, level) on the pinhole frame with that clean depth, then the cylinder warp (sbev.frames_v4's path), one
                       process per (condition, trace) in ascending row order (the RANSAC ground fit draws from one generator per instance) -> frames/
  lidar --jobs 8       CPU: bev.lidar_observability's u_* pipeline (no filter, returns within 0.6 m removed) -> lidar_bev/u_<condition>/
  radar --gpu 0        GRT env, IQ1M_DEGRADATION_CONFIG = configs/degradation_v5.yaml: GRT occ2d on the degraded I/Q of the rows (bev/grt_to_bev.py's
                       model and transform) -> radar_bev/<condition>/, stamped
  check <what>         compare a builder with an existing cache on the first rows of one trace (writes under --scratch)
CPU work runs nice 19 with one thread per process; raw reads are throttled (--mbps, the whole stage's share; ESTIMATE of bytes per frame from the file
sizes). Camera and LiDAR read configs/degradation.yaml (IQ1M_DEGRADATION_CONFIG must be unset, as for v4's frames and the u_* caches).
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

from iq1m_paths import DATA, STRIDE  # noqa: E402

N_SCALE_ROWS = 60          # augment.camera_physics.Degrader: np.linspace(0, len(depth) - 1, 60) rows set its median scale
PIN_W, PIN_H, HFOV = 640, 360, 113.0


def root() -> Path:
    from sbev.common_v5 import writable
    from sbev.v5r import v5r_root
    return writable(v5r_root())


class Throttle:
    """Keeps this process's raw reads under mbps on average (sleeps after each read of an estimated nbytes)."""

    def __init__(self, mbps: float) -> None:
        self.rate, self.t0, self.n = mbps * 1e6, time.time(), 0.0

    def __call__(self, nbytes: float) -> None:
        self.n += nbytes
        ahead = self.n / self.rate - (time.time() - self.t0)
        if ahead > 0:
            time.sleep(ahead)


class Rows:
    """A finished {rows.npy, <name>.npy} pair: GT row -> array (sbev.data.RowStore, without its torch import: the depth env runs this too)."""

    def __init__(self, folder: Path, name: str) -> None:
        rows = np.load(folder / "rows.npy")
        self.arr = np.load(folder / f"{name}.npy", mmap_mode="r")
        assert len(self.arr) == len(rows), folder
        self.pos = {int(r): i for i, r in enumerate(rows)}

    def __getitem__(self, row: int) -> np.ndarray:
        return np.array(self.arr[self.pos[int(row)]])


def finished(d: Path, rows: np.ndarray) -> bool:
    if (d / "rows.npy").exists():
        assert np.array_equal(np.load(d / "rows.npy"), rows), f"{d}: finished with other rows"
        return True
    return False


def finish(d: Path, rows: np.ndarray) -> None:
    tmp = d / f".rows.{os.getpid()}.npy"
    np.save(tmp, rows)
    os.replace(tmp, d / "rows.npy")


def n_rows(t: str) -> int:
    return len(np.load(DATA / "cache/lidar_bev/clean" / t / "ts.npy"))


def scale_rows(n: int) -> np.ndarray:
    return np.linspace(0, n - 1, N_SCALE_ROWS).astype(int)


def load_plan() -> tuple:
    z = np.load(root() / "plan_rows.npz")
    cond, pin = {}, {}
    for k in z.files:
        kind, rest = k.split("|", 1)
        if kind == "pinhole":
            pin[rest] = z[k]
        else:
            c, t = rest.split("|")
            cond.setdefault(c, {})[t] = z[k]
    return cond, pin


# ----------------------------------------------------------------------------------------------------------------------------- plan
def cmd_plan(a) -> None:
    import hashlib
    from fusion.dev_split import refuse_final
    from sbev.v5r import SEEN, build_rows
    rows = build_rows(a.seed)
    traces = sorted({t for d in rows.values() for t in d})
    refuse_final(traces)
    pin = {}
    for t in traces:
        tr = np.concatenate([rows[c][t] for c in SEEN if t in rows[c]])
        pin[t] = np.union1d(tr, scale_rows(n_rows(t)))
    z = {f"cond|{c}|{t}": r for c, d in rows.items() for t, r in d.items()}
    z.update({f"pinhole|{t}": r for t, r in pin.items()})
    out = root()
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "plan_rows.npz", **z)
    h = hashlib.sha256(b"".join(k.encode() + v.tobytes() for k, v in sorted(z.items()))).hexdigest()
    plan = {"seed": a.seed, "traces": traces, "per_condition": {c: int(sum(len(r) for r in d.values())) for c, d in rows.items()},
            "pinhole_frames": int(sum(len(r) for r in pin.values())), "rows_sha256": h}
    (out / "plan.json").write_text(json.dumps(plan, indent=1))
    print(json.dumps(plan))


# ----------------------------------------------------------------------------------------------------------------------------- camera
def pinhole_maps():
    from bev.camera_geometry import pinhole, undistort_maps
    k = pinhole(PIN_W, PIN_H, HFOV)
    calib = json.load(open(REPO / "configs/calibration/iq1m_camera.json"))
    return k, undistort_maps(calib, k, (PIN_W, PIN_H))


def do_pinhole(job) -> str:
    t, rows, out, mbps = job
    import cv2
    cv2.setNumThreads(1)
    from camnet.data import TraceFrames
    d = Path(out) / t
    if finished(d, rows):
        return f"pinhole {t}: finished"
    d.mkdir(parents=True, exist_ok=True)
    tf = TraceFrames(t, need_gt=False)
    _, und = pinhole_maps()
    cap = cv2.VideoCapture(tf.video)
    per = os.path.getsize(tf.video) / max(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), 1)
    thr = Throttle(mbps)
    arr = np.lib.format.open_memmap(d / "rgb.npy", "w+", np.uint8, (len(rows), PIN_H, PIN_W, 3))
    t0 = time.time()
    for k, r in enumerate(rows):          # camnet.data.CamBevSet.pinhole_rgb without a cache: seek (every MJPEG frame is a key frame), read, undistort
        i = int(tf.cam_idx[r])
        if int(cap.get(cv2.CAP_PROP_POS_FRAMES)) != i:
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, frame = cap.read()
        if not ok:
            raise IOError(f"{t}: could not read camera frame {i}")
        arr[k] = cv2.cvtColor(cv2.remap(frame, *und, cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)
        thr(per)
    arr.flush()
    del arr
    finish(d, rows)
    return f"pinhole {t}: {len(rows)} in {time.time() - t0:.0f}s"


def cmd_pinhole(a) -> None:
    _, pin = load_plan()
    out = root() / "cache/pinhole"
    jobs = [(t, r, str(out), a.mbps / a.jobs) for t, r in sorted(pin.items())]
    pool_run(do_pinhole, jobs, a.jobs)


def cmd_depth(a) -> None:
    """Depth env. One GPU; traces in order; a trace resumes from its last flushed batch."""
    import subprocess
    import torch
    from bev.camera_depth import MODELS, Depth
    from bev.camera_geometry import nearest_camera
    _, pin = load_plan()
    k, _ = pinhole_maps()
    model = Depth("depth_pro", torch.device("cuda:0"), k[0, 0], (PIN_W, PIN_H))
    commit = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    traces = sorted(pin) if not a.traces else a.traces
    for t in traces:
        out = root() / "cache/camera_depth/clean" / t
        if (out / "ts.npy").exists():
            print(f"depth {t}: finished", flush=True)
            continue
        if a.claim:            # two GPUs share the trace list: mkdir is atomic
            try:
                (root() / "cache/camera_depth/claims" / t).mkdir(parents=True)
            except FileExistsError:
                continue
        out.mkdir(parents=True, exist_ok=True)
        ts = np.load(DATA / "cache/lidar_bev/clean" / t / "ts.npy")
        rows = pin[t]
        src = Rows(root() / "cache/pinhole" / t, "rgb")
        if not (out / "depth.npy").exists() or np.load(out / "depth.npy", mmap_mode="r").shape != (len(ts), PIN_H, PIN_W):
            np.lib.format.open_memmap(out / "depth.npy", "w+", np.float16, (len(ts), PIN_H, PIN_W)).flush()
            (out / "progress.txt").unlink(missing_ok=True)
        depth = np.load(out / "depth.npy", mmap_mode="r+")
        b0 = int((out / "progress.txt").read_text()) if (out / "progress.txt").exists() else 0
        t0 = time.time()
        for b in range(b0, len(rows), 4):
            r = rows[b:b + 4]
            depth[r] = model([src[int(x)] for x in r]).astype(np.float16)
            if (b // 4) % 100 == 0:
                depth.flush()
                (out / "progress.txt").write_text(str(b))
        depth.flush()
        del depth
        valid = np.zeros(len(ts), bool)
        valid[rows] = True
        np.save(out / "valid.npy", valid)
        cam_ts = np.fromfile(DATA / "iq1m" / t / "camera/ts", dtype="f8")
        cam_idx = nearest_camera(cam_ts, ts)
        np.save(out / "cam_idx.npy", cam_idx)
        np.save(out / "cam_dt.npy", cam_ts[cam_idx] - ts)
        json.dump({"trace": t, "model": MODELS["depth_pro"], "frames": int(len(ts)), "start": 0, "K": k.tolist(), "size": [PIN_W, PIN_H], "degrade": None,
                   "valid_stride": None, "rows": "v5r plan (training rows + the 60 scale rows)", "valid_frames": int(valid.sum()), "hfov_deg": HFOV,
                   "depth": "z-depth along the pinhole optical axis (m), raw model scale", "intrinsics": "configs/calibration/iq1m_camera.json (OpenCV fisheye)",
                   "pinhole": "v5r cache/pinhole", "gpu": torch.cuda.get_device_name(0), "commit": commit}, open(out / "meta.json", "w"), indent=2)
        (out / "progress.txt").unlink(missing_ok=True)
        np.save(out / "ts.npy", ts)
        print(f"depth {t}: {len(rows)} frames in {time.time() - t0:.0f}s", flush=True)


def do_camera(job) -> str:
    """One (condition, trace) group, ascending rows, one Degrader instance (sbev.frames_v4.write_group's rule)."""
    cond, t, rows, out, pin_root, clean = job
    import cv2
    cv2.setNumThreads(1)
    assert not os.environ.get("IQ1M_DEGRADATION_CONFIG"), "camera frames use configs/degradation.yaml"
    from augment.camera_physics import Degrader
    from bev.camera_geometry import cylinder_maps
    from camnet.data import CYL, EL, FOV
    d = Path(out) / cond / t
    if finished(d, rows):
        return f"camera {cond} {t}: finished"
    d.mkdir(parents=True, exist_ok=True)
    k, _ = pinhole_maps()
    cyl = cylinder_maps(k, FOV, EL, CYL)
    c, lvl = cond.rsplit("_s", 1)
    deg = Degrader(c, int(lvl), t, clean, k)
    src = Rows(Path(pin_root) / t, "rgb") if pin_root else None
    if src is None:
        from camnet.data import TraceFrames
        tf = TraceFrames(t, need_gt=False)
    arr = np.lib.format.open_memmap(d / "rgb.npy", "w+", np.uint8, (len(rows), CYL[1], CYL[0], 3))
    t0 = time.time()
    for i, r in enumerate(rows):
        pin = src[int(r)] if src is not None else tf.cached("pinhole", int(r))
        arr[i] = cv2.remap(deg(pin, int(r)), *cyl, cv2.INTER_LINEAR)
    arr.flush()
    del arr
    finish(d, rows)
    return f"camera {cond} {t}: {len(rows)} in {time.time() - t0:.0f}s"


def depth_clean_name() -> str:
    """Degrader reads DATA/cache/camera_depth/<clean>/<trace>: the v5r depth as a path relative to that folder."""
    return os.path.relpath(root() / "cache/camera_depth/clean", DATA / "cache/camera_depth")


def cmd_camera(a) -> None:
    cond, _ = load_plan()
    jobs = [(c, t, r, str(root() / "cache/frames"), str(root() / "cache/pinhole"), depth_clean_name()) for c, d in sorted(cond.items()) for t, r in d.items()]
    for c, t, *_ in jobs:
        assert (root() / "cache/camera_depth/clean" / t / "ts.npy").exists(), f"depth {t} is not finished"
    jobs.sort(key=lambda j: -len(j[2]))
    pool_run(do_camera, jobs, a.jobs)


# ----------------------------------------------------------------------------------------------------------------------------- LiDAR
def lidar_frames(t: str):
    """bev.lidar_observability.main's GT row -> LiDAR scan index."""
    from detect.iq1m_lidar import LidarFrames
    src = DATA / "cache/lidar_bev/clean" / t
    lidar_ts = np.load(src / "lidar_ts.npy")
    lf = LidarFrames(t, with_rfl=False)
    frames = np.searchsorted(lf.ts, lidar_ts)
    frames = np.where(np.abs(lf.ts[np.clip(frames, 0, len(lf.ts) - 1)] - lidar_ts) < 1e-4, frames, frames - 1)
    assert np.abs(lf.ts[frames] - lidar_ts).max() < 1e-3, "GT rows do not match LiDAR scans"
    return frames, lidar_ts


def do_lidar(job) -> str:
    cond, t, rows, out, mbps = job
    assert not os.environ.get("IQ1M_DEGRADATION_CONFIG"), "the u_* LiDAR caches use configs/degradation.yaml"
    from bev.lidar_observability import Projector, degrade, make_weather
    d = Path(out) / f"u_{cond}" / t
    if finished(d, rows):
        return f"lidar {cond} {t}: finished"
    d.mkdir(parents=True, exist_ok=True)
    frames, lidar_ts = lidar_frames(t)
    v = cond.replace("_s", ":")
    proj = Projector(t)
    weather = make_weather([v])
    lid = DATA / "iq1m" / t / "lidar"
    per = sum(f.stat().st_size for f in lid.iterdir() if f.is_file() and f.name in ("rng", "rng_i")) / max(len(proj.lf.ts), 1)
    thr = Throttle(mbps)
    arr = np.lib.format.open_memmap(d / "occ.npy", "w+", np.uint8, (len(rows), 1024, 32))
    t0 = time.time()
    for i, r in enumerate(rows):            # run_chunk with one variant: no filter, min range 0.6 m (scripts/run_lidar_u.sh)
        img = proj.lf.range_image(int(frames[r]))
        occ, _, _ = proj(degrade(img, float(lidar_ts[r]), v, weather, proj.lf.meta, False, None, 0.6))
        arr[i] = np.packbits(occ, axis=-1)
        thr(per)
    arr.flush()
    del arr
    finish(d, rows)
    return f"lidar {cond} {t}: {len(rows)} in {time.time() - t0:.0f}s"


def cmd_lidar(a) -> None:
    cond, _ = load_plan()
    jobs = [(c, t, r, str(root() / "cache/lidar_bev"), a.mbps / a.jobs) for c, d in sorted(cond.items()) for t, r in d.items()]
    jobs.sort(key=lambda j: -len(j[2]))
    pool_run(do_lidar, jobs, a.jobs)


# ----------------------------------------------------------------------------------------------------------------------------- radar
def grt_model(cond: str, device: str):
    """bev/grt_to_bev.py's config, transform and model for one degraded condition."""
    sys.path.insert(0, str(REPO / "GRT/nrdk/grt"))
    import hydra
    from nrdk.framework import Result
    from augment.radar_degrade import RadarDegradation
    result = Result(str(DATA / "iq1m-checkpoints/occ2d/small"))
    cfg = result.config()
    cfg["meta"]["dataset"] = str(DATA / "iq1m")
    cfg["datamodule"]["batch_size"] = 32
    cfg["datamodule"]["num_workers"] = 6
    rsp = cfg["transforms"]["sample"]["rsp"]["transform"]
    assert rsp["_target_"] == "nrdk.roverd.Spectrum", rsp["_target_"]
    c, lvl = cond.rsplit("_s", 1)
    rsp["_target_"] = "bev.radar_degraded.DegradedSpectrum"
    rsp["condition"], rsp["level"] = c, int(lvl)
    summary = RadarDegradation(c, int(lvl)).summary(0.0873772)
    transforms = hydra.utils.instantiate(cfg["transforms"])
    model = hydra.utils.instantiate(cfg["lightningmodule"], transforms=transforms)
    model.load_weights(result.best)
    return cfg, model.to(device).eval(), result, summary


def rows_loader(cfg, t: str, rows: np.ndarray):
    """bev.export_lidar_bev.build_loader on the GT rows only: row r is dataset frame STRIDE * r of the full trace."""
    import hydra
    from abstract_dataloader.generic import DatasetMeta
    from torch.utils.data import Subset
    transforms = hydra.utils.instantiate(cfg["transforms"])
    datamodule = hydra.utils.instantiate(cfg["datamodule"], transforms=transforms)
    dataset = hydra.utils.instantiate(cfg["datamodule"]["dataset"])(paths=[os.path.join(cfg["meta"]["dataset"], t)])
    dataset = DatasetMeta(Subset(dataset, [int(STRIDE * r) for r in rows]), meta={"train": False, "split": "test"})
    return datamodule.dataloader(dataset, mode="test")


def radar_group(cfg, model, result, summary, cond: str, t: str, rows: np.ndarray, d: Path, device: str, mbps: float, stamp: bool = True) -> str:
    import optree
    import torch
    from sbev.common_v5 import stamp as stamp_v5
    d.mkdir(parents=True, exist_ok=True)
    clean_ts = np.load(DATA / "cache/lidar_bev/clean" / t / "ts.npy")
    radar = DATA / "iq1m" / t / "radar"
    n_raw = n_rows(t) * STRIDE
    per = sum(f.stat().st_size for f in radar.iterdir() if f.is_file()) / max(n_raw, 1)
    thr = Throttle(mbps)
    prob = np.lib.format.open_memmap(d / "prob.npy", "w+", np.uint8, (len(rows), 1024, 256))
    ts, i, t0 = [], 0, time.time()
    with torch.no_grad():
        for batch in rows_loader(cfg, t, rows):
            batch = optree.tree_map(lambda x: x.to(device), batch)
            logit = model(model.transform(batch))["occ2d"][:, 0]
            b = logit.shape[0]
            prob[i:i + b] = (torch.sigmoid(logit) * 255).to(torch.uint8).cpu().numpy()
            ts.append(batch["spectrum"].timestamps[:, 0].cpu().numpy())
            i += b
            thr(b * per)
    assert i == len(rows), (i, len(rows))
    prob.flush()
    del prob
    ts = np.concatenate(ts)
    assert np.allclose(ts, clean_ts[rows], rtol=0, atol=1e-6), f"{t}: radar timestamps do not match the GT rows"
    np.save(d / "ts.npy", ts)
    json.dump({"variant": cond, "trace": t, "frames": len(rows), "degrade": cond.replace("_s", ":"), "degradation": summary, "rows": "v5r plan",
               "ckpt": str(DATA / "iq1m-checkpoints/occ2d/small"), "checkpoint_file": str(result.best), "gpu": torch.cuda.get_device_name(device)},
              open(d / "meta.json", "w"), indent=2, default=str)
    if stamp:
        stamp_v5(d)
    finish(d, rows)
    return f"radar {cond} {t}: {len(rows)} in {time.time() - t0:.0f}s"


def cmd_radar(a) -> None:
    from sbev.common_v5 import DEGRADATION_V5, config_sha256
    cfg_env = os.environ.get("IQ1M_DEGRADATION_CONFIG")
    if not cfg_env or config_sha256(Path(cfg_env)) != config_sha256(DEGRADATION_V5):
        raise SystemExit("radar: set IQ1M_DEGRADATION_CONFIG to configs/degradation_v5.yaml (the v5 radar rows' config)")
    cond, _ = load_plan()
    for c in sorted(cond):
        todo = [(t, r) for t, r in sorted(cond[c].items()) if not finished(root() / "cache/radar_bev" / c / t, r)]
        if not todo:
            continue
        cfg, model, result, summary = grt_model(c, "cuda:0")
        for t, r in todo:
            if a.claim:
                try:
                    (root() / "cache/radar_bev/claims" / c / t).mkdir(parents=True)
                except FileExistsError:
                    continue
            print(radar_group(cfg, model, result, summary, c, t, r, root() / "cache/radar_bev" / c / t, "cuda:0", a.mbps), flush=True)


def cmd_verify(a) -> None:
    """Every planned (condition, trace) group is finished in frames/, lidar_bev/ and radar_bev/ with the planned rows; radar stamped; depth finished."""
    from sbev.common_v5 import DEGRADATION_V5, config_sha256
    cond, pin = load_plan()
    bad, n = [], 0
    for t, r in pin.items():
        for sub in ("cache/pinhole", "cache/camera_depth/clean"):
            done = (root() / sub / t / ("rows.npy" if sub == "cache/pinhole" else "ts.npy")).exists()
            bad += [] if done else [f"{sub}/{t}: not finished"]
    for c, d in cond.items():
        for t, r in d.items():
            for sub in (f"frames/{c}", f"lidar_bev/u_{c}", f"radar_bev/{c}"):
                f = root() / "cache" / sub / t
                if not (f / "rows.npy").exists():
                    bad.append(f"{sub}/{t}: not finished")
                    continue
                if not np.array_equal(np.load(f / "rows.npy"), r):
                    bad.append(f"{sub}/{t}: rows differ from the plan")
                if sub.startswith("radar_bev"):
                    s = f / "v5_degradation.json"
                    if not s.exists() or json.loads(s.read_text())["sha256"] != config_sha256(DEGRADATION_V5):
                        bad.append(f"{sub}/{t}: no v5 stamp")
                n += 1
    print("\n".join(bad[:50]) or f"VERIFY OK: {n} groups")
    if bad:
        raise SystemExit(f"{len(bad)} problems")


# ----------------------------------------------------------------------------------------------------------------------------- checks
def cmd_check(a) -> None:
    """Rebuild the first --limit rows of one trace with a v5r builder and compare with an existing cache. Writes only under --scratch."""
    import shutil
    scratch = Path(a.scratch)
    if scratch.exists():
        shutil.rmtree(scratch)
    scratch.mkdir(parents=True)
    t, c = a.trace, a.cond
    if a.what == "pinhole":       # against camnet's extracted pinhole cache (camera_frames/pinhole)
        from camnet.data import TraceFrames
        tf = TraceFrames(t, need_gt=False)
        rows = np.flatnonzero(tf.frames["pinhole"][0] >= 0)[: a.limit * 37: 37]
        print(do_pinhole((t, rows, str(scratch), 1e6)))
        got = np.load(scratch / t / "rgb.npy")
        diff = np.array([np.abs(got[i].astype(int) - tf.cached("pinhole", int(r)).astype(int)).max() for i, r in enumerate(rows)])
        print(f"CHECK pinhole {t}: {len(rows)} rows, max |diff| {diff.max()}, rows differing {(diff > 0).sum()}")
    elif a.what == "camera":      # against v4's test frames: the first rows of the same group (the RANSAC generator then draws the same sequence)
        from sbev.common import sb_root_v4
        ref = sb_root_v4() / "cache/frames" / c / t
        rows = np.load(ref / "rows.npy")[: a.limit]
        print(do_camera((c, t, rows, str(scratch), None, "clean")))
        got, want = np.load(scratch / c / t / "rgb.npy"), np.load(ref / "rgb.npy", mmap_mode="r")[: a.limit]
        diff = np.abs(got.astype(int) - np.asarray(want).astype(int)).reshape(len(rows), -1).max(1)
        print(f"CHECK camera {c} {t}: {len(rows)} rows, max |diff| {diff.max()}, rows differing {(diff > 0).sum()}")
    elif a.what == "lidar":       # against the full-trace u_* cache, on spread rows
        n = n_rows(t)
        rows = np.linspace(0, n - 1, a.limit).astype(int)
        print(do_lidar((c, t, rows, str(scratch), 1e6)))
        got = np.load(scratch / f"u_{c}" / t / "occ.npy")
        want = np.load(DATA / "cache/lidar_bev" / f"u_{c}" / t / "occ.npy", mmap_mode="r")[rows]
        print(f"CHECK lidar u_{c} {t}: {len(rows)} rows, {int((np.unpackbits(got, axis=-1) != np.unpackbits(np.asarray(want), axis=-1)).sum())} cells differ")
    elif a.what == "radar":       # against v5's rebuilt test rows (same config, A6000): uint8 probabilities
        from sbev.common_v5 import sb_root_v5
        n = n_rows(t)
        rows = np.linspace(0, n - 1, a.limit).astype(int)
        cfg, model, result, summary = grt_model(c, "cuda:0")
        print(radar_group(cfg, model, result, summary, c, t, rows, scratch / c / t, "cuda:0", 1e6, stamp=False))
        got = np.load(scratch / c / t / "prob.npy").astype(int)
        want = np.asarray(np.load(sb_root_v5() / "cache/radar_bev" / c / t / "prob.npy", mmap_mode="r")[rows]).astype(int)
        dd = np.abs(got - want)
        print(f"CHECK radar {c} {t}: {len(rows)} rows, max |diff| {dd.max()}, cells differing {(dd > 0).mean():.2e}, mean |diff| {dd.mean():.2e}")


def pool_run(fn, jobs: list, n: int) -> None:
    import multiprocessing as mp
    print(f"{fn.__name__}: {len(jobs)} groups, {sum(len(j[2] if fn is not do_pinhole else j[1]) for j in jobs)} frames, {n} processes", flush=True)
    with mp.get_context("spawn").Pool(n, initializer=os.nice, initargs=(19 - os.nice(0),)) as pool:
        for msg in pool.imap_unordered(fn, jobs):
            print(time.strftime("%m-%d %H:%M "), msg, flush=True)
    print(f"{fn.__name__} DONE", flush=True)


def main() -> None:
    os.environ.setdefault("JAXTYPING_DISABLE", "1")
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(k, "1")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("what", choices=["plan", "pinhole", "depth", "camera", "lidar", "radar", "verify", "check"])
    ap.add_argument("check_what", nargs="?", choices=["pinhole", "camera", "lidar", "radar"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--mbps", type=float, default=50.0, help="raw-read budget of the stage, MB/s")
    ap.add_argument("--traces", nargs="*")
    ap.add_argument("--claim", action="store_true", help="depth / radar: claim each trace (several GPUs on one list)")
    ap.add_argument("--trace", default="outdoor/shadyside.central")
    ap.add_argument("--cond", default="rain_s1")
    ap.add_argument("--limit", type=int, default=40)
    ap.add_argument("--scratch")
    a = ap.parse_args()
    if a.what == "check":
        a.what = a.check_what
        return cmd_check(a)
    {"plan": cmd_plan, "pinhole": cmd_pinhole, "depth": cmd_depth, "camera": cmd_camera, "lidar": cmd_lidar, "radar": cmd_radar, "verify": cmd_verify}[a.what](a)


if __name__ == "__main__":
    main()
