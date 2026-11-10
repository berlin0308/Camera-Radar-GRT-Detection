"""Latency / compute of the compared systems (Protocol v4 Amendment A section 5, configs/v4_strata.yaml `latency`). No score, no label.

Per part, one JSON under $IQ1M_DATA/results/v4_amend/latency/<part>.json; `report` joins them into latency.md.
A frame's time = the call time / batch size; median and p95 over `frames` frames after `warmup_frames` warm-up calls, every call synchronised (GPU) or
blocked-until-ready (JAX). Parameters, peak GPU memory, precision and the device name are recorded with each row.

  sbev    C, C+R-GRT (also the C+R-RA network) and C+R-CFAR Simple-BEV forwards on synthetic inputs of the real shapes (fixed-shape network: its time does
          not depend on the values), bf16 autocast as in sbev/forward.py, batch 1 and 8, one GPU.     envs/grt
  grt     GRT occ2d-small from raw I/Q (transform + model) on real frames, batch 1 and 8, one GPU.          envs/grt
  cfar    CFAR-CASO detection + point cloud on real I/Q, batch 1, JAX CPU on ONE core.                      envs/cfar
  ra      the range-azimuth FFT magnitude map (bev/ra_to_bev.py) on real I/Q, batch 1, JAX CPU on ONE core. envs/cfar
Not timed: reading I/Q from disk, the 5-sweep ego-motion accumulation and voxelisation of C+R-CFAR (CPU numpy), the polar-to-Cartesian resample.
Numbers are for this server (RTX A6000 on GPU 1 unless --device says otherwise) and say nothing about embedded targets. Run on an idle GPU.

  CUDA_VISIBLE_DEVICES=1 envs/grt/bin/python eval/latency.py sbev
  CUDA_VISIBLE_DEVICES=1 envs/grt/bin/python eval/latency.py grt
  taskset -c 0 envs/cfar/bin/python eval/latency.py cfar        # and: ra
  envs/grt/bin/python eval/latency.py report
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


def cfg() -> dict:
    from detect.motion_labels import strata_config
    return strata_config()[0]["latency"]


def out_dir() -> Path:
    from iq1m_paths import DATA
    d = Path(DATA) / "results/v4_amend/latency"
    d.mkdir(parents=True, exist_ok=True)
    return d


def machine_load(device: str) -> dict:
    """GPU utilisation and memory of the visible device(s) (nvidia-smi, all processes) and the 1-minute load average, for the record."""
    import subprocess
    try:
        q = subprocess.run(["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20).stdout
        vis = os.environ.get("CUDA_VISIBLE_DEVICES")
        gpus = [x.strip().split(", ") for x in q.strip().splitlines()]
        gpus = [g for g in gpus if vis is None or g[0] in vis.split(",")]
        g = [{"gpu": int(a_), "util_pct": int(u), "mem_mb": int(m)} for a_, u, m in gpus]
    except Exception as e:                      # noqa: BLE001  nvidia-smi absent or slow: the latency still counts
        g = [{"error": str(e)}]
    return {"gpus": g, "loadavg_1min": os.getloadavg()[0]}


def summarise(times_s: list, batch: int) -> dict:
    """Per-call times (s) -> per-frame median and p95 in ms."""
    t = np.asarray(times_s, float) / batch * 1e3
    return {"batch": batch, "calls": len(t), "median_ms_per_frame": float(np.median(t)), "p95_ms_per_frame": float(np.percentile(t, 95))}


def timed(fn, warmup: int, calls: int, sync) -> list:
    for _ in range(warmup):
        fn()
    sync()
    out = []
    for _ in range(calls):
        t0 = time.perf_counter()
        fn()
        sync()
        out.append(time.perf_counter() - t0)
    return out


def part_sbev(a) -> dict:
    import torch
    from sbev import model as M
    dev = a.device
    L = cfg()
    rows = []
    for name, kind in (("C (camera only)", "none"), ("C+R-GRT / C+R-RA", "grt"), ("C+R-CFAR", "cfar")):
        net = M.SimpleBEVOcc(kind).to(dev).eval()
        params = sum(p.numel() for p in net.parameters())
        for b in L["batch_sizes"]:
            img = torch.randint(0, 256, (b, 3, *M.IMG), dtype=torch.uint8, device=dev)
            radar = None if kind == "none" else (torch.rand(b, 1024, 256, device=dev) if kind == "grt" else torch.rand(b, 4, M.Z, M.X, device=dev))
            ones = torch.ones(b, device=dev)

            def fn():
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    net(img, radar, None, ones, ones)
            torch.cuda.reset_peak_memory_stats(dev)
            row = {"system": name, "device": torch.cuda.get_device_name(dev), "precision": "bf16 autocast", "params": params, "batch": b}
            try:
                r = summarise(timed(fn, L["warmup_frames"], L["frames"] // b, torch.cuda.synchronize), b)
            except torch.OutOfMemoryError:          # the 48 GB A6000 may not hold batch 8; the fact is a result too
                torch.cuda.empty_cache()
                r = {"calls": 0, "median_ms_per_frame": float("nan"), "p95_ms_per_frame": float("nan"), "status": "out of memory"}
            rows.append({**row, "peak_gpu_mem_mb": torch.cuda.max_memory_allocated(dev) / 2 ** 20, **r})
            del img, radar, ones
        del net
        torch.cuda.empty_cache()
    return {"part": "sbev", "rows": rows}


def part_grt(a) -> dict:
    import hydra
    import optree
    import torch
    sys.path.insert(0, str(REPO / "GRT/nrdk/grt"))
    from nrdk.framework import Result
    from bev.export_lidar_bev import DATA, build_loader
    L = cfg()
    ckpt = DATA / "iq1m-checkpoints/occ2d/small"
    result = Result(str(ckpt))
    c = result.config()
    trace = "outdoor/fifth"
    c["meta"]["dataset"] = str(DATA / "iq1m")
    c["datamodule"]["batch_size"] = max(L["batch_sizes"])
    c["datamodule"]["num_workers"] = 4
    transforms = hydra.utils.instantiate(c["transforms"])
    net = hydra.utils.instantiate(c["lightningmodule"], transforms=transforms)
    net.load_weights(result.best)
    net = net.to(a.device).eval()
    batch = optree.tree_map(lambda x: x.to(a.device), next(iter(build_loader(c, str(DATA / "iq1m" / trace)))))
    params = sum(p.numel() for p in net.parameters())
    rows = []
    for b in L["batch_sizes"]:
        sub = optree.tree_map(lambda x: x[:b], batch)

        def fn():
            with torch.no_grad():
                net(net.transform(sub))
        torch.cuda.reset_peak_memory_stats(a.device)
        r = summarise(timed(fn, L["warmup_frames"], L["frames"] // b, torch.cuda.synchronize), b)
        rows.append({"system": "GRT occ2d-small (raw I/Q to occupancy)", "device": torch.cuda.get_device_name(a.device), "precision": "fp32 (no autocast in this harness)",
                     "params": params, "peak_gpu_mem_mb": torch.cuda.max_memory_allocated(a.device) / 2 ** 20, **r})
    return {"part": "grt", "rows": rows}


def _jax_part(name: str, build) -> dict:
    """One core: the caller pins the process (taskset -c 0) and the JAX CPU backend with one thread."""
    import jax
    from bev.cfar_to_bev import radar_frames, read_iq
    L = cfg()
    radar, idx, _, res, dres = radar_frames("outdoor/fifth", 1)
    fn = build(res, dres)
    n = L["warmup_frames"] + L["frames"]
    iqs = [read_iq(radar, [int(idx[i])]) for i in range(n)]          # one frame per call (batch 1), read outside the timed region
    k = {"i": 0}

    def call():
        out = fn(iqs[k["i"] % n])
        k["i"] += 1
        jax.block_until_ready(out)
    r = summarise(timed(call, L["warmup_frames"], L["frames"], lambda: None), 1)
    return {"part": name, "rows": [{"system": {"cfar": "CFAR-CASO detection + point cloud", "ra": "range-azimuth FFT magnitude map"}[name], "device": "CPU, one core (" + jax.devices()[0].device_kind + ")",
                                    "precision": "float32 / complex64", "params": 0, "peak_gpu_mem_mb": None, **r}]}


def part_cfar(a) -> dict:
    from bev.cfar_to_bev import make_detector
    return _jax_part("cfar", lambda res, dres: make_detector(res, dres))


def part_ra(a) -> dict:
    from bev.ra_to_bev import make_ra
    import jax.numpy as jnp
    ra = make_ra()
    return _jax_part("ra", lambda res, dres: (lambda iq: ra(jnp.asarray(iq))))


def part_report(a) -> dict:
    d = out_dir()
    parts = {p: json.load(open(d / f"{p}.json")) for p in ("sbev", "grt", "cfar", "ra") if (d / f"{p}.json").exists()}
    rows = [r for v in parts.values() for r in v["rows"]]
    L = ["# Latency and compute (Protocol v4 Amendment A)\n",
         "Per frame, median and p95 over the timed calls after warm-up; every call synchronised. This server only (not embedded). Not timed: disk reads, the 5-sweep accumulation "
         "and voxelisation of C+R-CFAR, the polar-to-Cartesian resample.\n",
         "| system | device | precision | batch | median ms | p95 ms | params (M) | peak GPU mem (MB) |", "|---|---|---|---:|---:|---:|---:|---:|"]
    for r in rows:
        mem = "n/a" if r["peak_gpu_mem_mb"] is None else f"{r['peak_gpu_mem_mb']:.0f}"
        t = r.get("status") or f"{r['median_ms_per_frame']:.1f} | {r['p95_ms_per_frame']:.1f}"
        t = f"{t} | -" if r.get("status") else t
        L.append(f"| {r['system']} | {r['device']} | {r['precision']} | {r['batch']} | {t} | {r['params'] / 1e6:.1f} | {mem} |")
    L += ["", "Load each part ran under (nvidia-smi, all processes, of the device it used; 1-minute load average on the 64-core host), before / after:\n",
          "| part | device util % before / after | device memory MB before / after | load average before / after |", "|---|---|---|---|"]
    for p, v in parts.items():
        gp = [g for g in v["load_before"]["gpus"] if "gpu" in g]
        ga = {g["gpu"]: g for g in v["load_after"]["gpus"] if "gpu" in g}
        if p in ("sbev", "grt") and gp:
            u = " / ".join(f"{g['util_pct']} / {ga[g['gpu']]['util_pct']}" for g in gp)
            m = " / ".join(f"{g['mem_mb']} / {ga[g['gpu']]['mem_mb']}" for g in gp)
        else:
            u = m = "CPU part (other GPUs were busy with training; not the timed device)"
        L.append(f"| {p} | {u} | {m} | {v['load_before']['loadavg_1min']:.1f} / {v['load_after']['loadavg_1min']:.1f} |")
    (d / "latency.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    return {}


PARTS = {"sbev": part_sbev, "grt": part_grt, "cfar": part_cfar, "ra": part_ra, "report": part_report}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("part", choices=sorted(PARTS))
    ap.add_argument("--device", default="cuda:0", help="inside CUDA_VISIBLE_DEVICES")
    ap.add_argument("--smoke", action="store_true", help="a handful of calls, written to latency/smoke (not a result)")
    a = ap.parse_args()
    if a.part != "report":
        os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    if a.smoke:
        global cfg
        real = cfg
        cfg = lambda: {**real(), "frames": 8, "warmup_frames": 2}          # noqa: E731
    load0 = machine_load(a.device)
    res = PARTS[a.part](a)
    if res:
        res["load_before"], res["load_after"] = load0, machine_load(a.device)      # a shared server: the numbers are read together with the load they ran under
        d = out_dir() / ("smoke" if a.smoke else "")
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{a.part}.json").write_text(json.dumps({**res, "strata_config_sha256": __import__("detect.motion_labels", fromlist=["x"]).strata_config()[1]}, indent=1))
        print(json.dumps(res["rows"], indent=1))


if __name__ == "__main__":
    main()
