"""A small job queue for protocol v4's GPU runs: starts the next job whose inputs are ready on a free GPU, each in its own tmux session, until the list is done.

A GPU is free if no queue job holds it (the queue records what it launched, and waits 10 minutes after a launch) and nvidia-smi shows under 12 GB in use there (a run
started by hand holds about 24 GB; GPU 0 carries a foreign 5.5 GB process). A job is `run <column> <fold> <seed>`: scripts/run_v4_trackA.sh run, which trains, writes validation
logits, waits (outside any GPU stage, so no GPU-h) until the test inputs exist, and writes test logits. A job that ends without its done line is a failure: the queue stops
launching and exits non-zero, so a bad run is not repeated blindly. The GPU-hour stop (sbev.budget) is checked by the job itself.

  python -m sbev.queue --gpus 0 1 2 3 --jobs sbev_c:fifth:0 sbev_grt:fifth:0 ...     # on a GPU already held by a hand-started run, leave it out of --gpus
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

from sbev.common import sb_root_v4

REPO = Path(__file__).resolve().parents[1]


def tmux_alive(name: str) -> bool:
    return subprocess.run(["tmux", "has-session", "-t", name], capture_output=True).returncode == 0


def gpu_used_mib() -> dict:
    out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True).stdout
    return {int(a): int(b) for a, b in (ln.split(", ") for ln in out.strip().splitlines())}


def ready(col: str, fold: str) -> bool:
    from iq1m_paths import ROOT
    py = Path(ROOT) / "envs/grt/bin/python"
    return subprocess.run([str(py), "-m", "sbev.ready", "--stage", "train", "--column", col, "--fold", fold], cwd=REPO, capture_output=True).returncode == 0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--gpus", type=int, nargs="+", required=True)
    ap.add_argument("--jobs", nargs="+", required=True, help="column:fold:seed, in priority order")
    ap.add_argument("--poll", type=int, default=120)
    ap.add_argument("--stop-h", type=float, default=150.0, help="GPU-h stop passed to the jobs as SBEV_STOP_H (the driver's own default is 150 of the approved 157)")
    ap.add_argument("--adopt", nargs="*", default=[], help="gpu:column:fold:seed of a job already running in its tmux session v4q_<column>_<fold>_s<seed> (queue restart): held as running, never started again")
    a = ap.parse_args()
    v4 = sb_root_v4()
    log = v4 / "logs"
    pending = [tuple(j.split(":")) for j in a.jobs]
    running: dict = {}      # gpu -> (session, job, log file)
    launched: dict = {}
    for ad in a.adopt:
        g, col, fold, seed = ad.split(":")
        name = f"v4q_{col}_{fold}_s{seed}"
        if not tmux_alive(name):
            raise SystemExit(f"--adopt {ad}: no tmux session {name}")
        running[int(g)] = (name, (col, fold, seed), str(log / f"{col}_{fold}_s{seed}.log"))
        launched[int(g)] = time.time()
        print(f"{time.strftime('%m-%d %H:%M')} adopted {(col, fold, seed)} on GPU {g} ({name})", flush=True)
    while pending or running:
        for g, (s, job, lf) in list(running.items()):
            if not tmux_alive(s):
                marks = [x for x in Path(lf).read_text(errors="ignore").splitlines() if "V4 run" in x and ("START" in x or "FAILED" in x or f"{job[0]}_{job[1]}_s{job[2]} DONE" in x)]
                done = bool(marks) and marks[-1].endswith("DONE")      # the last mark only: logs are appended across reruns
                print(f"{time.strftime('%m-%d %H:%M')} {job} on GPU {g}: {'done' if done else 'FAILED'}", flush=True)
                del running[g]
                if not done:
                    print("a job failed: not launching more", flush=True)
                    sys.exit(1)
        used = gpu_used_mib()
        free = [g for g in a.gpus if g not in running and used.get(g, 1e9) < 12000 and time.time() - launched.get(g, 0) > 600]
        for job in list(pending):
            if not free:
                break
            col, fold, seed = job
            if not ready(col, fold):
                continue
            g = free.pop(0)
            name = f"v4q_{col}_{fold}_s{seed}"
            lf = log / f"{col}_{fold}_s{seed}.log"
            subprocess.run(["tmux", "new", "-d", "-s", name, f"SBEV_WORKERS=8 SBEV_STOP_H={a.stop_h} bash scripts/run_v4_trackA.sh run {col} {fold} {seed} {g} >> {lf} 2>&1"], cwd=REPO, check=True)
            gname = subprocess.run(["nvidia-smi", "-i", str(g), "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
            print(f"{time.strftime('%m-%d %H:%M')} started {job} on GPU {g} [{gname}] ({name})", flush=True)
            running[g] = (name, job, str(lf))
            launched[g] = time.time()
            pending.remove(job)
        time.sleep(a.poll)
    print("QUEUE DONE", flush=True)


if __name__ == "__main__":
    main()
