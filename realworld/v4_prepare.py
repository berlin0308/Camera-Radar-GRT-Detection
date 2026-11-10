"""Capture data root and caches for protocol v4 on the red-rover captures (docs/designs/v4-realworld.md). Replaces realworld/ingest.py's exports for v4.

The raw captures stay read-only. The capture root ($CAPSTONE_ROOT/data_s4/realworld_v4 by default) holds, per capture in configs/realworld_v4.yaml:
  iq1m/realworld/<c>/{radar,lidar,camera,imu,config.yaml}  symlinks to the raw capture;  iq1m/realworld/<c>/_radar/pose.npz  KISS-ICP pose (realworld/kiss_pose.py)
  iq1m-checkpoints -> data_s4/iq1m-checkpoints (GRT occ2d, read by the GT and GRT exporters)
  cache/lidar_bev/clean/realworld/<c>       GT (clean single-frame LiDAR) at IQ1M_STRIDE=4, as the development traces in data_s4
  cache/radar_bev/clean/realworld/<c>       GRT occ2d probability (GPU)
  scoreboard_v4/cache/rows/{clean_all,test}/realworld/<c>.npy   every 4th GT row (sbev.data.TEST_STRIDE), the rows scored
  scoreboard_v4/cache/frames/clean/...      camera cylinder images (sbev.frames_v4.write_group, camnet's path)
  scoreboard_v4/cache/cfar_meta/clean/...   CFAR detections with meta, 5 sweeps (bev/cfar_to_bev.py --meta, as scripts/run_v4_cache.sh)
  scoreboard_v4/cache/ra/clean/...          range-azimuth maps for C+R-RA (bev/ra_to_bev.py, configs/ra_freeze.yaml)
Every stage skips finished outputs. Only `grt` needs a GPU.

  python realworld/v4_prepare.py root gt rows pose frames cfar ra          # CPU stages (nice 19, <= 8 workers)
  python realworld/v4_prepare.py grt --device cuda:0                     # GPU: GRT probability maps (needs Po-Lin's OK with the estimate)
  python realworld/v4_prepare.py cpcal                                   # CPU: the GRT maps moved by the CP radar calibration (secondary columns)
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from iq1m_paths import FULL_DATA, SWEEP_DATA, env_python  # noqa: E402

RW_CFG = REPO / "configs/realworld_v4.yaml"
LINKS = ("radar", "lidar", "camera", "imu", "config.yaml")
STAGES = ("root", "gt", "rows", "pose", "frames", "cfar", "ra", "grt", "cpcal")
JOBS = 8


def captures() -> list:
    return list(yaml.safe_load(open(RW_CFG))["captures"])


def capture_root() -> Path:
    return Path(os.environ.get("RW_V4_ROOT") or SWEEP_DATA / "realworld_v4")


def make_root(root: Path, raw: Path, names: list, checkpoints: Path) -> None:
    """Symlinks to the raw captures and the checkpoints; never writes inside `raw`."""
    for c in names:
        src = raw / "realworld" / c
        if not src.is_dir():
            raise SystemExit(f"{src}: capture not found")
        dst = root / "iq1m/realworld" / c
        (dst / "_radar").mkdir(parents=True, exist_ok=True)
        for n in LINKS:
            if not (src / n).exists() or (dst / n).is_symlink():
                continue
            if (dst / n).exists():
                raise SystemExit(f"{dst / n} exists and is not a link to the raw capture: remove it")
            (dst / n).symlink_to(src / n)
    ck = root / "iq1m-checkpoints"
    if not ck.is_symlink():
        ck.symlink_to(checkpoints)
    (root / "scoreboard_v4").mkdir(parents=True, exist_ok=True)


def test_rows(n_gt: int, stride: int = 4) -> np.ndarray:
    """sbev.data.test_rows: every `stride`-th GT row."""
    return np.arange(0, n_gt, stride)


def write_rows(root: Path, trace: str) -> np.ndarray:
    gt = root / "cache/lidar_bev/clean" / trace / "ts.npy"
    if not gt.exists():
        raise SystemExit(f"{gt}: run the `gt` stage first")
    rows = test_rows(len(np.load(gt)))
    for kind in ("clean_all", "test"):
        f = root / "scoreboard_v4/cache/rows" / kind / f"{trace}.npy"
        if f.exists():
            assert np.array_equal(np.load(f), rows), f"{f}: other rows"
            continue
        f.parent.mkdir(parents=True, exist_ok=True)
        np.save(f, rows)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("stages", nargs="+", choices=STAGES)
    ap.add_argument("--captures", nargs="*", help="default: all of configs/realworld_v4.yaml")
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    names = a.captures or captures()
    unknown = sorted(set(names) - set(captures()))
    if unknown:
        raise SystemExit(f"not a pre-registered capture: {unknown}")
    root = capture_root()
    if root.resolve() in (SWEEP_DATA.resolve(), FULL_DATA.resolve()):
        raise SystemExit("the capture root must be its own folder, not a formal data root")
    v4 = root / "scoreboard_v4"
    env = dict(os.environ, IQ1M_DATA=str(root), IQ1M_STRIDE="4", V4_ROOT=str(v4), JAXTYPING_DISABLE="1", OMP_NUM_THREADS=str(JOBS))
    env.pop("IQ1M_FINAL_RUN", None)
    py, cfar = str(env_python("grt")), str(env_python("cfar"))

    def run(cmd: list) -> None:
        print("+", " ".join(cmd), flush=True)
        subprocess.run(["nice", "-n", "19", *cmd], cwd=REPO, env=env, check=True)

    for stage in a.stages:
        for c in names:
            t = f"realworld/{c}"
            if stage == "root":
                make_root(root, FULL_DATA / "iq1m", [c], SWEEP_DATA / "iq1m-checkpoints")
            elif stage == "gt":
                if not (root / "cache/lidar_bev/clean" / t / "occ.npy").exists():
                    run([py, "bev/export_lidar_bev.py", "--variant", "clean", "--traces", t, "--workers", str(JOBS)])
            elif stage == "rows":
                print(f"{t}: {len(write_rows(root, t))} rows", flush=True)
            elif stage == "pose":
                run([py, "realworld/kiss_pose.py", "--trace", t, "--out", str(root / "iq1m" / t / "_radar/pose.npz")])
            elif stage == "frames":
                rows = write_rows(root, t)
                run([py, "-c", "import sys, numpy as np; from sbev.frames_v4 import write_group; "
                     f"print(write_group(('clean', '{t}', np.load(sys.argv[1]), '{v4}')))", str(v4 / "cache/rows/test" / f"{t}.npy")])
            elif stage == "cfar":
                run([cfar, "bev/cfar_to_bev.py", "--meta", "--rows", str(v4 / "cache/rows/clean_all" / f"{t}.npy"), "--sweeps", "5", "--az-sign", "-1",
                     "--batch", "4", "--jobs", str(JOBS), "--degrade", "clean", "--out", str(v4 / "cache/cfar_meta/clean"), "--traces", t])
            elif stage == "ra":
                run([cfar, "bev/ra_to_bev.py", "--rows", str(v4 / "cache/rows/clean_all" / f"{t}.npy"), "--batch", "4", "--jobs", str(JOBS),
                     "--degrade", "clean", "--out", str(v4 / "cache/ra/clean"), "--traces", t])
            elif stage == "cpcal":
                run([py, "realworld/cp_calib.py", "--traces", t])
                if c in yaml.safe_load(open(RW_CFG))["mount_check"]["yawfix_captures"]:
                    run([py, "realworld/cp_calib.py", "--variant", "yawfix", "--traces", t])
            elif stage == "grt":
                if not (root / "cache/radar_bev/clean" / t / "prob.npy").exists():
                    from realworld.ledger import gpu_step
                    with gpu_step(f"grt_to_bev {t}", 0.15):
                        run([py, "bev/grt_to_bev.py", "--variant", "clean", "--traces", t, "--device", a.device])
    print(f"REALWORLD PREPARE {' '.join(a.stages)} DONE -> {root}", flush=True)


if __name__ == "__main__":
    main()
