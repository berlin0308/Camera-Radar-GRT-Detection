"""Which real capture batch the label code works on, and that batch's data root (docs/designs/realworld-det-labels.md; batch B: §11).

Every realworld/det_*.py module reads its constants through `load()`: configs/det_protocol_rw.yaml (batch A, frozen as det-gt-rw-A-v1)
unless RW_PROTOCOL names another batch's file (batch B: configs/det_protocol_rw_B.yaml). Run every det_* step of one batch with the same
RW_PROTOCOL and IQ1M_DATA = $CAPSTONE_ROOT/data_s4/<data_root>; `check_root` refuses a mismatch, so one batch's steps never write into
another batch's work folder.

`prepare` builds a later batch's data root the way realworld/v4_prepare.py built batch A's (same functions; raw captures only read):
  root   iq1m/realworld/<capture> symlinks to the raw capture, iq1m-checkpoints and checkpoints links
  gt     cache/lidar_bev/clean/realworld/<capture>: clean single-frame LiDAR GT at IQ1M_STRIDE=4 (bev/export_lidar_bev.py; its ts.npy and
         lidar_ts.npy give the label rows)
  rows   scoreboard_v4/cache/rows/{clean_all,test}/realworld/<capture>.npy: every 4th GT row (sbev.data.test_rows)
  vxn-rows  labels/det_gt/work/vxn_rows.json: every test row of every capture of the batch, for the VoxelNeXt teacher (the keep / drop
         pass counts its boxes as evidence in dark windows, as batch A's did)
  vxn    VoxelNeXt (detect/run_lidar_detector.py, envs/pcdet) on those rows, compute-8.6 GPU only (CLAUDE.md rule 14), any "Error!" fails;
         booked on the batch's ledger line -> cache/det/<vxn_cache>/<trace>

  RW_PROTOCOL=configs/det_protocol_rw_B.yaml envs/grt/bin/python realworld/rw_protocol.py root gt rows vxn-rows
  RW_PROTOCOL=configs/det_protocol_rw_B.yaml envs/grt/bin/python realworld/rw_protocol.py vxn --gpu 0     (runs envs/pcdet for the detector)
CPU stages: nice 19, <= 8 workers.
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
DEFAULT = "configs/det_protocol_rw.yaml"
PATH = REPO / os.environ.get("RW_PROTOCOL", DEFAULT)
JOBS = 8


def load() -> dict:
    return yaml.safe_load(open(PATH))


def rel() -> str:
    """The protocol file, relative to the repo (as recorded in manifests)."""
    return str(PATH.resolve().relative_to(REPO))


def root_of(rw: dict) -> Path:
    sys.path.insert(0, str(REPO))
    from iq1m_paths import SWEEP_DATA
    return SWEEP_DATA / rw["data_root"]


def check_root(rw: dict, data: Path) -> None:
    """IQ1M_DATA must be the batch's own data root."""
    want = root_of(rw)
    if Path(data).resolve() != want.resolve():
        raise SystemExit(f"IQ1M_DATA={data} but {rel()} (batch {rw['batch']}) lives in {want}: set IQ1M_DATA and RW_PROTOCOL together")


def captures(rw: dict) -> list:
    sys.path.insert(0, str(REPO))
    from realworld.curate import cfg
    return sorted(c for c, b in (cfg().get("batches") or {}).items() if b == rw["batch"])


def main() -> None:
    sys.path.insert(0, str(REPO))
    from iq1m_paths import FULL_DATA, SWEEP_DATA, env_python
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("stages", nargs="+", choices=["root", "gt", "rows", "vxn-rows", "vxn"])
    ap.add_argument("--gpu", type=int, default=0)
    a = ap.parse_args()
    rw = load()
    if rw["batch"] == "A":
        raise SystemExit("batch A's root was built by realworld/v4_prepare.py and is frozen: prepare is for later batches")
    root = root_of(rw)
    caps = captures(rw)
    env = dict(os.environ, IQ1M_DATA=str(root), IQ1M_STRIDE="4", JAXTYPING_DISABLE="1", OMP_NUM_THREADS=str(JOBS))
    env.pop("IQ1M_FINAL_RUN", None)

    def run(cmd: list, **kw) -> subprocess.CompletedProcess:
        print("+", " ".join(cmd), flush=True)
        return subprocess.run(["nice", "-n", "19", *cmd], cwd=REPO, env=env, **kw)

    from realworld.v4_prepare import make_root, write_rows
    work = root / "labels/det_gt/work"
    for stage in a.stages:
        if stage == "root":
            make_root(root, FULL_DATA / "iq1m", caps, SWEEP_DATA / "iq1m-checkpoints")
            if not (root / "checkpoints").is_symlink():
                (root / "checkpoints").symlink_to("../checkpoints")          # OpenPCDet weights, as batch A's root
            print(f"root: {len(caps)} captures -> {root}", flush=True)
        elif stage == "gt":
            todo = [f"realworld/{c}" for c in caps if not (root / "cache/lidar_bev/clean/realworld" / c / "occ.npy").exists()]
            if todo:
                run([str(env_python("grt")), "bev/export_lidar_bev.py", "--variant", "clean", "--traces", *todo, "--workers", str(JOBS)], check=True)
        elif stage == "rows":
            for c in caps:
                print(f"realworld/{c}: {len(write_rows(root, f'realworld/{c}'))} rows", flush=True)
        elif stage == "vxn-rows":
            import numpy as np
            rows = {f"realworld/{c}": np.load(root / "scoreboard_v4/cache/rows/test/realworld" / f"{c}.npy").tolist() for c in caps}
            work.mkdir(parents=True, exist_ok=True)
            json.dump(rows, open(work / "vxn_rows.json", "w"))
            print(f"vxn rows: {sum(map(len, rows.values()))} -> {work / 'vxn_rows.json'}", flush=True)
        elif stage == "vxn":
            cc = subprocess.run(["nvidia-smi", "-i", str(a.gpu), "--query-gpu=compute_cap", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
            if cc != rw["gpu"]["compute_cap"]:
                raise SystemExit(f"GPU {a.gpu} has compute capability {cc!r}: OpenPCDet runs on GPUs 0-1 only (CLAUDE.md rule 14)")
            rf = json.load(open(work / "vxn_rows.json"))
            env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
            (root / "logs").mkdir(parents=True, exist_ok=True)
            from realworld.det_stage import gpu_step
            with gpu_step(f"voxelnext batch {rw['batch']}", 0.15):
                for t in rf:
                    if (root / "cache/det" / rw["vxn_cache"] / t / "det.npz").exists():
                        continue
                    log = root / "logs" / f"vxn_{t.replace('/', '_')}.log"
                    with open(log, "w") as f:
                        r = run([str(env_python("pcdet")), "detect/run_lidar_detector.py", "--trace", t, "--rows-file", str(work / "vxn_rows.json"),
                                 "--gpu", str(a.gpu), "--name", rw["vxn_cache"], "--out", str(root / "cache/det"), "--empty-on-sparse"], stdout=f, stderr=subprocess.STDOUT)
                    text = log.read_text()
                    if r.returncode or "Error!" in text:
                        raise SystemExit(f"{t}: VoxelNeXt failed (exit {r.returncode}, {text.count('Error!')} NMS errors), see {log}")
                    print(f"{t}: {text.strip().splitlines()[-1]}", flush=True)
    print(f"PREPARE {' '.join(a.stages)} DONE -> {root}", flush=True)


if __name__ == "__main__":
    main()
