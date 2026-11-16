"""Real capture batch A, step 2: label rows, staging and the OpenBox teacher (docs/designs/realworld-det-labels.md §2, §4.1, §5).
Constants: configs/det_protocol_rw.yaml. Run with IQ1M_DATA = the batch's data root (data_s4/realworld_v4 for batch A) and IQ1M_STRIDE=4.

  rows     the label rows: test rows (every 4th GT row) in KEEP windows of realworld/curate.py, not static (D8), whose LiDAR scan exists
           within 1 ms and was run by the det-qual VoxelNeXt cache, minus its sparse scans -> labels/det_gt/work/rows.json, with one display gamma per capture (D4):
           lifted when the median grey level of its kept windows is below `brightness.lift_below_luma`, set before any label exists
  stage    per label row, in detect/openbox_pilot.py's staging layout (cache/det3d/openbox_pilot_in/<trace>/<row>.npz|.jpg, rows.json):
           the above-ground FOV LiDAR points with their fisheye pixels (as det-v1) and the camera frame nearest the scan (gamma-lifted
           per capture); plus `bev_xy`, the points 0.8-1.7 m above this capture's own ground within 30 m, for the label BEV view (§5)
  openbox  detect/openbox_pilot.py run (unchanged: public Grounding DINO base + SAM2) on the staged rows, envs/openbox, on a compute-8.6
           GPU only (0 or 1, never 2-3), each trace booked on the ledger line `rwdet` (stop 1 GPU-h) -> cache/det/openbox_rw_A/<trace>

  IQ1M_DATA=$CAPSTONE_ROOT/data_s4/realworld_v4 IQ1M_STRIDE=4 envs/grt/bin/python realworld/det_stage.py rows
  ... envs/grt/bin/python realworld/det_stage.py stage --jobs 5
  ... envs/grt/bin/python realworld/det_stage.py openbox --gpu 1      (in tmux; logs under $IQ1M_DATA/logs)
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):     # CPU rule: <= 8 threads in all (jobs x threads)
    os.environ[_v] = "1"

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from contextlib import contextmanager  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import yaml  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from iq1m_paths import DATA, SWEEP_DATA, THIRD_PARTY, env_python  # noqa: E402

from realworld.rw_protocol import load as load_protocol  # noqa: E402
RW = load_protocol()                                     # configs/det_protocol_rw.yaml (batch A) unless RW_PROTOCOL names another batch
WORK = DATA / "labels/det_gt/work"
STAGE = DATA / "cache/det3d/openbox_pilot_in"
BEV_R = 30.0


def gamma_for(luma: float, c: dict = RW["brightness"]) -> float:
    """Display gamma of a capture from its median grey level: 1 (no change) unless darker than lift_below_luma; maps luma to target."""
    if not (luma < c["lift_below_luma"]) or luma < 1:
        return 1.0
    return math.log(c["target_luma"] / 255) / math.log(luma / 255)


def apply_gamma(img: np.ndarray, g: float) -> np.ndarray:
    import cv2
    if g == 1.0:
        return img
    return cv2.LUT(img, (255 * (np.arange(256) / 255) ** g).clip(0, 255).astype(np.uint8))


def label_rows(rows: np.ndarray, ts: np.ndarray, lidar_ts: np.ndarray, scans: np.ndarray, keep: np.ndarray, static: np.ndarray,
               sparse_ts: set, tol: float, covered_ts: np.ndarray | None = None) -> np.ndarray:
    """Pure: test rows -> label rows. keep / static: bool per row (from the window); a row needs a scan within tol, not a sparse one,
    and (covered_ts given) a VoxelNeXt run on that scan, so that every label row has both candidate sources."""
    i = np.searchsorted(scans, lidar_ts).clip(1, len(scans) - 1)
    i = np.where(np.abs(scans[i] - lidar_ts) < np.abs(scans[i - 1] - lidar_ts), i, i - 1)
    ok = np.abs(scans[i] - lidar_ts) < tol
    sparse = np.array([any(abs(scans[j] - s) < tol for s in sparse_ts) for j in i], bool) if sparse_ts else np.zeros(len(rows), bool)
    cov = np.ones(len(rows), bool) if covered_ts is None else np.array([np.min(np.abs(covered_ts - scans[j])) < tol for j in i], bool)
    return rows[keep & ~static & ok & ~sparse & cov]


def cmd_rows(a) -> None:
    from realworld.curate import captures_of, load
    from sbev.data import test_rows
    out, summ = {"version": RW["version"], "batch": RW["batch"], "traces": {}, "gamma": {}}, {}
    for cap in captures_of(RW["batch"]):
        t = f"realworld/{cap}"
        k = load(cap)
        rows = test_rows(t)
        ts = np.load(DATA / "cache/lidar_bev/clean" / t / "ts.npy")[rows]
        lts = np.load(DATA / "cache/lidar_bev/clean" / t / "lidar_ts.npy")[rows]
        scans = np.fromfile(DATA / "iq1m" / t / "lidar/ts", "f8")
        W = k["windows"]
        win = np.floor((ts - k["t0_unix"]) / k["window_s"]).astype(int).clip(0, len(W) - 1)
        keep = np.array([W[w]["keep"] for w in win], bool)
        static = np.array([W[w]["static"] == "yes" for w in win], bool) if RW["rows"]["exclude_static"] else np.zeros(len(rows), bool)
        meta = json.load(open(DATA / "cache/det" / RW["vxn_cache"] / t / "meta.json"))
        det = np.load(DATA / "cache/det" / RW["vxn_cache"] / t / "det.npz")
        fts = dict(zip(det["frames"].tolist(), det["frame_ts"].tolist()))
        sparse_ts = {fts[f] for f in meta.get("sparse_frames_no_boxes", []) if f in fts} if RW["rows"]["drop_sparse_scans"] else set()
        lr = label_rows(rows, ts, lts, scans, keep, static, sparse_ts, RW["rows"]["frame_tolerance_s"], np.asarray(det["frame_ts"]))
        lumas = [w["luma"] for w in W if w["keep"] and w["static"] != "yes" and w["luma"] == w["luma"]]
        g = gamma_for(float(np.median(lumas)) if lumas else float("nan"))
        if len(lr):                                   # a capture with no label row (all its kept windows static) is left out
            out["traces"][t] = lr.tolist()
            out["gamma"][t] = round(g, 4)
        summ[cap] = {"label_rows": int(len(lr)), "median_luma": round(float(np.median(lumas)), 1) if lumas else None, "gamma": round(g, 4)}
    WORK.mkdir(parents=True, exist_ok=True)
    if (WORK / "rows.json").exists() and json.load(open(WORK / "rows.json"))["traces"] != out["traces"] and not a.force:
        sys.exit(f"{WORK / 'rows.json'} exists with other rows: pass --force only if nothing downstream was built")
    json.dump(out, open(WORK / "rows.json", "w"), indent=0)
    print(json.dumps(summ, indent=1), "\ntotal", sum(v["label_rows"] for v in summ.values()), "label rows")


def stage_trace(args) -> int:
    trace, rows, g = args
    import cv2
    from detect.camera_labels import LabelCamera
    from detect.iq1m_lidar import LidarFrames
    from detect.lifted_teacher import above_ground
    from eval.figures import FOV, RMAX
    os.nice(19)
    cv2.setNumThreads(1)
    lf = LidarFrames(trace, with_rfl=False)
    lts_rows = np.load(DATA / "cache/lidar_bev/clean" / trace / "lidar_ts.npy")
    h = lf.ground_height()
    cam = LabelCamera()
    cts = np.fromfile(DATA / "iq1m" / trace / "camera/ts", "f8")
    cap = cv2.VideoCapture(str(DATA / "iq1m" / trace / "camera/video.avi"))
    d = STAGE / trace
    d.mkdir(parents=True, exist_ok=True)
    tol = RW["rows"]["frame_tolerance_s"]
    lo, hi = RW["bev_band_above_ground_m"]
    staged, skipped = [], {}
    for row in rows:
        t = float(lts_rows[row])
        i = int(np.argmin(np.abs(lf.ts[:len(lf)] - t)))
        if abs(lf.ts[i] - t) > tol:
            skipped[row] = "no scan"
            continue
        ci = int(np.argmin(np.abs(cts - lf.ts[i])))
        if abs(cts[ci] - lf.ts[i]) > 0.05:
            skipped[row] = "no camera frame within 50 ms"
            continue
        cap.set(cv2.CAP_PROP_POS_FRAMES, ci)
        ok, img = cap.read()
        if not ok:
            skipped[row] = "camera frame unreadable"
            continue
        allp = lf.points(i)[:, :3]
        az = -np.degrees(np.arctan2(allp[:, 1], allp[:, 0]))
        r = np.hypot(allp[:, 0], allp[:, 1])
        pts = allp[(az > FOV[0]) & (az < FOV[1]) & (r < RMAX) & above_ground(allp, h)]
        uv, okp = cam.pixels(pts)
        band = (r < BEV_R) & (allp[:, 2] >= lo - h) & (allp[:, 2] <= hi - h)
        np.savez(d / f"{row:05d}.npz", pts=pts.astype(np.float32), uv=uv.astype(np.float32), ok=okp, frame=i, ts=float(lf.ts[i]),
                 bev_xy=allp[band, :2].astype(np.float16), cam_frame=ci, cam_ts=float(cts[ci]), gamma=g)
        cv2.imwrite(str(d / f"{row:05d}.jpg"), apply_gamma(img, g), [cv2.IMWRITE_JPEG_QUALITY, 92])
        staged.append(int(row))
    json.dump({"rows": staged, "lidar_height_m": h, "gamma": g, "skipped": {str(k): v for k, v in skipped.items()}}, open(d / "rows.json", "w"))
    return len(staged)


def cmd_stage(a) -> None:
    rj = json.load(open(WORK / "rows.json"))
    todo = [(t, rows, rj["gamma"][t]) for t, rows in rj["traces"].items() if a.force or not (STAGE / t / "rows.json").exists()]
    with Pool(max(1, min(a.jobs, len(todo), 8))) as p:
        for (t, rows, _), n in zip(todo, p.map(stage_trace, todo)):
            print(f"{t}: {n} of {len(rows)} rows staged -> {STAGE / t}", flush=True)


@contextmanager
def gpu_step(name: str, estimate_h: float):
    """The batch's own ledger line (`gpu.ledger`, stop `gpu.stop_h`) in the formal v4 store's ledger folder, as realworld/ledger.py."""
    g = RW["gpu"]
    env = dict(os.environ, V4_ROOT=str(SWEEP_DATA / "scoreboard_v4"), IQ1M_DATA=str(SWEEP_DATA))

    def budget(*args):
        subprocess.run([str(env_python("grt")), "-m", "sbev.budget", *args, "--file", g["ledger"], "--approved", str(g["stop_h"])], cwd=REPO, env=env, check=True)
    budget("check", "--stop", str(g["stop_h"]), "--margin", str(estimate_h))
    t0 = time.time()
    try:
        yield
    finally:
        budget("add", "--stage-name", name, "--seconds", f"{time.time() - t0:.0f}")


def check_gpu(gpu: int) -> None:
    cc = subprocess.run(["nvidia-smi", "-i", str(gpu), "--query-gpu=compute_cap", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    if cc != RW["gpu"]["compute_cap"]:
        raise SystemExit(f"GPU {gpu} has compute capability {cc!r}: this step runs on GPUs 0-1 only (A6000, {RW['gpu']['compute_cap']})")


def cmd_openbox(a) -> None:
    check_gpu(a.gpu)
    rj = json.load(open(WORK / "rows.json"))
    logs = DATA / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=str(a.gpu), HF_HOME=str(THIRD_PARTY / "hf_home"), IQ1M_DATA=str(DATA))
    for t in rj["traces"]:
        out = DATA / "cache/det" / RW["openbox_cache"] / t / "det.npz"
        if out.exists():
            print(f"{t}: done earlier ({out})", flush=True)
            continue
        n = len(json.load(open(STAGE / t / "rows.json"))["rows"])
        log = logs / f"rw_openbox_{t.replace('/', '_')}.log"
        with gpu_step(f"openbox {t}", n * 1.5 / 3600), open(log, "w") as f:
            r = subprocess.run([str(env_python("openbox")), "detect/openbox_pilot.py", "run", "--trace", t, "--name", RW["openbox_cache"], "--device", "cuda:0"],
                               cwd=REPO, env=env, stdout=f, stderr=subprocess.STDOUT)
        if r.returncode or not out.exists():
            raise SystemExit(f"{t}: OpenBox failed (exit {r.returncode}), see {log}")
        print(f"{t}: {log.read_text().strip().splitlines()[-1]}", flush=True)
    print("openbox done", flush=True)


def main() -> None:
    from iq1m_paths import DATA as _DATA
    from realworld.rw_protocol import check_root, load as _load
    check_root(_load(), _DATA)
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("cmd", choices=["rows", "stage", "openbox"])
    p.add_argument("--jobs", type=int, default=5)
    p.add_argument("--gpu", type=int, default=1)
    p.add_argument("--force", action="store_true")
    a = p.parse_args()
    {"rows": cmd_rows, "stage": cmd_stage, "openbox": cmd_openbox}[a.cmd](a)


if __name__ == "__main__":
    main()
