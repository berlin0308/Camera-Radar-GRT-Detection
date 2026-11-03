"""File-based job queue for unattended runs: one job per GPU, a small CPU pool, dependencies.

  tmux new -d -s sweep "python scripts/job_queue.py run --root $CAPSTONE_ROOT/data_s4 --gpus 1 2 3"
  python scripts/job_queue.py add --root ... --id c_clean_fifth --kind gpu --after a b -- <command>
  python scripts/job_queue.py status --root ...

<root>/queue/jobs.jsonl      one job per line: {id, kind: gpu | cpu, after: [ids], cmd}
<root>/queue/state/<id>.done | .failed | .running     (state survives restarts)
<root>/logs/jobs/<id>.log    stdout + stderr of the job
<root>/queue/STATUS.md       rewritten every loop: what is running / waiting / done / failed
<root>/queue/slots.json      optional {"gpus": [1, 2, 3], "cpu_jobs": 3}; re-read every loop, so the
                             load on the shared server can be changed while the queue runs

Start the runner only from the main checkout: the queue is shared, and jobs run in the runner's own checkout.

Rules: a job starts when every job in `after` is done and a slot of its kind is free. Commands run
with `bash -c` in the repo root with IQ1M_DATA=<root>, the root's stride (queue/stride.txt),
CUDA_VISIBLE_DEVICES=<gpu> (gpu jobs; "" for cpu jobs), 4 CPU threads, nice 10. A job that exits
non-zero is retried once, then marked failed; jobs that depend on it stay blocked, everything else
goes on. Jobs must be resumable / idempotent: after a crash or reboot, `run` starts unfinished jobs
again. The runner idles when nothing is runnable and picks up jobs appended later; `touch
<root>/queue/STOP` makes it exit once the running jobs finish.
"""
import argparse
import json
import os
import subprocess
import time
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def load_jobs(root: Path) -> dict[str, dict]:
    jobs = {}
    f = root / "queue/jobs.jsonl"
    if f.exists():
        for line in f.read_text().splitlines():
            if line.strip():
                j = json.loads(line)
                jobs[j["id"]] = j  # a later line with the same id replaces the earlier one
    return jobs


def state(root: Path, jid: str) -> str:
    for s in ("done", "failed"):
        if (root / "queue/state" / f"{jid}.{s}").exists():
            return s
    return "pending"


def write_status(root: Path, jobs: dict, running: dict, started: float) -> None:
    rows = []
    for jid, j in jobs.items():
        st = "running" if jid in running else state(root, jid)
        if st == "pending":
            waiting = [a for a in j.get("after", []) if state(root, a) != "done"]
            failed = [a for a in waiting if state(root, a) == "failed" or a not in jobs]
            st = f"blocked by {failed}" if failed else (f"waiting for {waiting}" if waiting else "queued")
        extra = ""
        if jid in running:
            extra = f"{running[jid]['kind']} slot {running[jid]['slot']}, {(time.time() - running[jid]['t0']) / 60:.0f} min"
        elif (root / "queue/state" / f"{jid}.done").exists():
            extra = (root / "queue/state" / f"{jid}.done").read_text().strip()
        rows.append(f"| {jid} | {j['kind']} | {st} | {extra} |")
    count = {k: sum(1 for r in rows if f"| {k}" in r) for k in ("done", "running", "failed")}
    txt = (f"# Sweep status\n\nUpdated {datetime.now():%F %T}; runner up {(time.time() - started) / 3600:.1f} h. "
           f"{count['done']} done, {count['running']} running, {count['failed']} failed, {len(rows)} total.\n\n"
           "| job | kind | state | info |\n|---|---|---|---|\n" + "\n".join(rows) + "\n")
    (root / "queue/STATUS.md").write_text(txt)


def run(args) -> None:
    root = Path(args.root)
    (root / "queue/state").mkdir(parents=True, exist_ok=True)
    (root / "logs/jobs").mkdir(parents=True, exist_ok=True)
    stride = (root / "queue/stride.txt").read_text().strip() if (root / "queue/stride.txt").exists() else "1"
    for f in (root / "queue/state").glob("*.running"):  # left over from a crash
        f.unlink()
    limits = {"gpu": list(args.gpus), "cpu": list(range(args.cpu_jobs))}
    running: dict[str, dict] = {}
    tries: dict[str, int] = {}
    started = time.time()
    while True:
        jobs = load_jobs(root)
        f = root / "queue/slots.json"  # optional, re-read every loop: {"gpus": [1, 2, 3], "cpu_jobs": 3}
        if f.exists():
            try:
                cfg = json.loads(f.read_text())
                limits = {"gpu": list(cfg.get("gpus", args.gpus)),
                          "cpu": list(range(int(cfg.get("cpu_jobs", args.cpu_jobs))))}
            except (ValueError, OSError):
                pass
        # a GPU listed twice may run two jobs at once (e.g. "gpus": [1, 2, 3, 3])
        slots = {}
        for k, v in limits.items():
            free = list(v)
            for r in running.values():
                if r["kind"] == k and r["slot"] in free:
                    free.remove(r["slot"])
            slots[k] = free
        for jid, r in list(running.items()):
            code = r["proc"].poll()
            if code is None:
                continue
            r["log"].close()
            (root / "queue/state" / f"{jid}.running").unlink(missing_ok=True)
            del running[jid]
            mins = (time.time() - r["t0"]) / 60
            if code == 0:
                (root / "queue/state" / f"{jid}.done").write_text(f"{mins:.0f} min, finished {datetime.now():%m-%d %H:%M}")
            elif tries.get(jid, 0) < 2:
                print(f"[{datetime.now():%T}] {jid} exited {code}, will retry", flush=True)
            else:
                (root / "queue/state" / f"{jid}.failed").write_text(f"exit {code} after {mins:.0f} min")
            print(f"[{datetime.now():%T}] {jid} exit {code} after {mins:.0f} min", flush=True)
        stop = (root / "queue/STOP").exists()
        for jid, j in jobs.items():
            if stop or jid in running or state(root, jid) != "pending" or not slots[j["kind"]]:
                continue
            if any(state(root, a) != "done" for a in j.get("after", [])):
                continue
            slot = slots[j["kind"]].pop(0)
            tries[jid] = tries.get(jid, 0) + 1
            env = os.environ | {"IQ1M_DATA": str(root), "IQ1M_STRIDE": stride, "JAXTYPING_DISABLE": "1",
                                "HF_HOME": str(root / "hf"), "HF_HUB_OFFLINE": "1",
                                "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4",
                                "CUDA_VISIBLE_DEVICES": str(slot) if j["kind"] == "gpu" else ""}
            log = open(root / "logs/jobs" / f"{jid}.log", "a")
            log.write(f"\n===== {datetime.now():%F %T} try {tries[jid]} slot {slot}: {j['cmd']}\n")
            log.flush()
            proc = subprocess.Popen(["bash", "-c", j["cmd"]], cwd=REPO, env=env, stdout=log,
                                    stderr=subprocess.STDOUT, preexec_fn=lambda: os.nice(10))
            (root / "queue/state" / f"{jid}.running").write_text(str(proc.pid))
            running[jid] = {"proc": proc, "slot": slot, "kind": j["kind"], "t0": time.time(), "log": log}
            print(f"[{datetime.now():%T}] start {jid} on {j['kind']} {slot}", flush=True)
        write_status(root, jobs, running, started)
        if stop and not running:
            print("STOP file found and nothing is running: exiting", flush=True)
            return
        time.sleep(args.poll)


def add(args) -> None:
    root = Path(args.root)
    (root / "queue").mkdir(parents=True, exist_ok=True)
    jobs = load_jobs(root)
    cmd = " ".join(args.cmd) if len(args.cmd) > 1 else args.cmd[0]
    job = {"id": args.id, "kind": args.kind, "after": args.after or [], "cmd": cmd}
    if jobs.get(args.id) == job:
        return
    with open(root / "queue/jobs.jsonl", "a") as f:
        f.write(json.dumps(job) + "\n")
    print("queued", args.id)


def status(args) -> None:
    root = Path(args.root)
    print((root / "queue/STATUS.md").read_text() if (root / "queue/STATUS.md").exists() else "no status yet")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="action", required=True)
    r = sub.add_parser("run")
    r.add_argument("--root", required=True)
    r.add_argument("--gpus", type=int, nargs="+", required=True)
    r.add_argument("--cpu-jobs", type=int, default=6)
    r.add_argument("--poll", type=float, default=15.0)
    r.set_defaults(fn=run)
    a = sub.add_parser("add")
    a.add_argument("--root", required=True)
    a.add_argument("--id", required=True)
    a.add_argument("--kind", choices=["gpu", "cpu"], required=True)
    a.add_argument("--after", nargs="*")
    a.add_argument("cmd", nargs=argparse.REMAINDER)
    a.set_defaults(fn=add)
    s = sub.add_parser("status")
    s.add_argument("--root", required=True)
    s.set_defaults(fn=status)
    args = p.parse_args()
    if getattr(args, "cmd", None) and args.cmd[0] == "--":
        args.cmd = args.cmd[1:]
    args.fn(args)


if __name__ == "__main__":
    main()
