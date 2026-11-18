"""Explore data root for the promo grid (eval/demo_clips/promo.yaml): batch A captures linked from the v4 capture root, batch B clips built here.

Root: $CAPSTONE_ROOT/data_s4/realworld_v4/explore/promo_root (an IQ1M_DATA root, written only here; raw data and realworld_v4 stay read only):
  iq1m/realworld/<A capture>            -> link to realworld_v4's capture folder (raw links + KISS-ICP pose)
  iq1m/realworld/<B clip>/{radar,lidar,camera,imu,config.yaml} links to the raw clip; _radar/pose.npz copied from data/results/realworld/pose/<clip>/
  iq1m-checkpoints                      -> data_s4/iq1m-checkpoints
  cache/{lidar_bev,radar_bev}/clean/realworld/<A>, cache/det3d/openbox_pilot_in, labels   -> links into realworld_v4
  cache/lidar_bev/clean/realworld/<B>   GT export at IQ1M_STRIDE=4 (bev/export_lidar_bev.py, CPU)
  cache/radar_bev/clean/realworld/<B>   GRT occ2d probability (bev/grt_to_bev.py, GPU)
  cache/grt_tokens/occ2d_small/scale/clean/<trace>   GRT occ2d decoder tokens on the promo rows (bev/grt_tokens_rows.py, GPU; C+R-tok's input)
Stages: root, gt (CPU); grt, tokens (GPU: server5 only, demo-only, booked in demo_v5det/gpu_log.jsonl).

  python eval/demo_clips/promo_prep.py root gt
  CUDA_VISIBLE_DEVICES=<idle> python eval/demo_clips/promo_prep.py grt tokens
"""
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from iq1m_paths import FULL_DATA, ROOT, SWEEP_DATA, env_python  # noqa: E402

HERE = Path(__file__).resolve().parent
PROMO = ROOT / "data_s4/realworld_v4/explore/promo_root"
RW4 = SWEEP_DATA / "realworld_v4"
STORE = ROOT / "data_s4/realworld_v4/explore/demo_v5det"
LINKS = ("radar", "lidar", "camera", "imu", "config.yaml")


def promo_segments() -> list:
    import csv
    win = {(r["capture"], int(r["window"])): r for r in csv.DictReader(open(FULL_DATA / "iq1m/realworld_curated/index.csv"))}
    out = []
    for s in yaml.safe_load(open(HERE / "promo.yaml")):
        r = win[(s["capture"], int(s["window"]))]
        assert r["batch"] == s["batch"], s
        t0, t1 = float(r["t0"]), float(r["t1"])
        if "start_s" in s:                                   # a custom span: seconds from the capture's first radar frame (the window gives batch / condition)
            r0 = float(np.fromfile(FULL_DATA / "iq1m/realworld" / s["capture"] / "radar/ts", "f8")[0])
            t0, t1 = r0 + float(s["start_s"]), r0 + float(s["start_s"]) + float(s["dur_s"])
        out.append({**s, "trace": f"realworld/{s['capture']}", "t0": t0, "t1": t1, "name": f"{s['id']}_{s['slug']}", "condition": r["condition"]})
    return out


def covered(p: Path, need) -> bool:
    """True when the per-trace output p (a rows.npy, or an .npz holding 'rows') exists and holds every needed row. When rows are missing (a new promo
    window on a trace that already has outputs), a rows.npy's folder <...>/<variant>/realworld/<capture> is moved to <variant>/_superseded_rows/ so its
    writer, which refuses a finished folder with other rows, rebuilds the trace on the union of rows; an .npz is simply overwritten by its stage."""
    if not p.exists():
        return False
    have = np.load(p)["rows"] if p.suffix == ".npz" else np.load(p)
    if np.isin(np.asarray(need), have).all():
        return True
    if p.suffix != ".npz":
        d = p.parent
        dst = d.parents[1] / "_superseded_rows" / f"{d.name}.{time.strftime('%Y%m%d-%H%M%S')}"
        dst.parent.mkdir(parents=True, exist_ok=True)
        os.replace(d, dst)
        print(f"{d}: needs more rows, moved to {dst}", flush=True)
    return False


def link(dst: Path, src: Path) -> None:
    if dst.is_symlink():
        assert dst.resolve() == src.resolve(), (dst, src)
        return
    if dst.exists():
        raise SystemExit(f"{dst} exists and is not a link")
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.symlink_to(src)


def stage_root() -> None:
    a_caps = sorted({p.name for p in (RW4 / "iq1m/realworld").iterdir()})
    for c in a_caps:
        link(PROMO / "iq1m/realworld" / c, RW4 / "iq1m/realworld" / c)
        for cache in ("lidar_bev", "radar_bev"):
            link(PROMO / "cache" / cache / "clean/realworld" / c, RW4 / "cache" / cache / "clean/realworld" / c)
    link(PROMO / "cache/det3d/openbox_pilot_in", RW4 / "cache/det3d/openbox_pilot_in")
    link(PROMO / "labels", RW4 / "labels")
    link(PROMO / "iq1m-checkpoints", SWEEP_DATA / "iq1m-checkpoints")
    for s in promo_segments():
        if s["batch"] != "B":
            continue
        src, dst = FULL_DATA / "iq1m/realworld" / s["capture"], PROMO / "iq1m/realworld" / s["capture"]
        for n in LINKS:
            link(dst / n, src / n)
        pose = dst / "_radar/pose.npz"
        if not pose.exists():
            pose.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(FULL_DATA / "results/realworld/pose" / s["capture"] / "pose.npz", pose)
    print(f"root ok: {PROMO}", flush=True)


def env() -> dict:
    e = dict(os.environ, IQ1M_DATA=str(PROMO), IQ1M_STRIDE="4", JAXTYPING_DISABLE="1", OMP_NUM_THREADS="4")
    e.pop("IQ1M_FINAL_RUN", None)
    return e


def run(cmd: list) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(["nice", "-n", "19", *cmd], cwd=REPO, env=env(), check=True)


def b_traces() -> list:
    return sorted({s["trace"] for s in promo_segments() if s["batch"] == "B"})


def book(what: str, sec: float, frames: int) -> None:
    import torch
    with open(STORE / "gpu_log.jsonl", "a") as f:
        f.write(json.dumps({"column": what, "frames": frames, "seconds": round(sec, 1), "gpu": torch.cuda.get_device_name(0), "host": os.uname().nodename,
                            "time": time.strftime("%Y-%m-%d %H:%M:%S")}) + "\n")


def main() -> None:
    py = str(env_python("grt"))
    for st in sys.argv[1:]:
        if st == "root":
            stage_root()
        elif st == "gt":
            todo = [t for t in b_traces() if not (PROMO / "cache/lidar_bev/clean" / t / "ts.npy").exists()]
            if todo:
                run([py, "bev/export_lidar_bev.py", "--variant", "clean", "--traces", *todo, "--workers", "6", "--batch", "16"])
        elif st == "grt":
            todo = [t for t in b_traces() if not (PROMO / "cache/radar_bev/clean" / t / "prob.npy").exists()]
            if todo:
                t0 = time.time()
                run([py, "bev/grt_to_bev.py", "--variant", "clean", "--traces", *todo, "--device", "cuda:0"])
                book("grt_to_bev " + " ".join(todo), time.time() - t0, 0)
        elif st == "tokens":
            sys.path.insert(0, str(HERE))
            os.environ["IQ1M_DATA"] = str(PROMO)
            rows = promo_rows()
            rd = STORE / "token_rows"
            todo = []
            for t, r in rows.items():
                f = rd / t / "clean.npy"
                f.parent.mkdir(parents=True, exist_ok=True)
                np.save(f, r)
                d = PROMO / "cache/grt_tokens/occ2d_small/scale/clean" / t
                if not (d / "meta.json").exists() or not covered(d / "rows.npy", r):
                    todo.append(t)
            if todo:
                t0 = time.time()
                run([py, "bev/grt_tokens_rows.py", "--variant", "clean", "--rows-dir", str(rd), "--traces", *todo, "--device", "cuda:0", "--batch", "8",
                     "--workers", "4"])
                book("grt_tokens " + " ".join(todo), time.time() - t0, int(sum(len(rows[t]) for t in todo)))
        else:
            raise SystemExit(f"unknown stage {st}")
    print("PROMO PREP DONE", flush=True)


def promo_rows() -> dict:
    """{trace: rows}: the batch-A demo rows (every stride-4 row of the 5 demo segments) plus every stride-4 row of the batch-B promo windows (+-0.3 s)."""
    out = {}
    for s in promo_segments() + [dict(s, batch="A") for s in _demo_a()]:
        ts = np.load(PROMO / "cache/lidar_bev/clean" / s["trace"] / "ts.npy")
        r = np.flatnonzero((ts >= s["t0"] - 0.3) & (ts <= s["t1"] + 0.3))
        out[s["trace"]] = np.union1d(out.get(s["trace"], np.zeros(0, int)), r).astype(np.int64)
    return out


def _demo_a() -> list:
    import demo_clips as D
    return [s for s in D.segments() if s["batch"] == "A"]


if __name__ == "__main__":
    main()
