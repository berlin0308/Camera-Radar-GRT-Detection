"""Inference latency of CFAR + densifier and of GRT under one protocol (EXPLORATORY, post hoc; main's 11/21 follow-up, Po-Lin "实测延迟").

Desktop numbers for a relative comparison, not automotive hardware. Real frames: 100 fifth test rows spread evenly over the trace, cycled.
  gpu   (grt env, one idle GPU): batch 1, input already on the GPU, 50 warm-up + 500 timed forwards with torch.cuda.synchronize, fp32 and fp16
        autocast; parameters, FLOPs (torch.utils.flop_counter), peak memory; host to device copy and threshold + copy back, timed apart.
  cpu   (grt env, pin it to cores with taskset): single-thread CPU steps (5-sweep accumulation, densifier raster, raw CFAR raster, GRT's numpy FFT
        spectrum = its sample transform), then CPU forwards at 8 threads (5 warm-up + 30 timed).
  cfar  (cfar env, one core): CFAR + angle FFT per frame from the raw cube, bev/cfar_to_bev.py:make_detector(meta=True) on the JAX CPU backend.
Writes data_s4/explore/densified-cfar/latency/<cmd>.json.

  CUDA_VISIBLE_DEVICES=0 python -m explore.densified_cfar.latency gpu
  taskset -c 0-7 python -m explore.densified_cfar.latency cpu
  taskset -c 0 envs/cfar/bin/python -m explore.densified_cfar.latency cfar
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "GRT/nrdk/grt"))   # GRT model classes (grt.models), as bev/grt_to_bev.py
from iq1m_paths import SWEEP_DATA  # noqa: E402

OUT = SWEEP_DATA / "explore" / "densified-cfar"
LAT = OUT / "latency"
TRACE = "outdoor/fifth"
N_FR, WARM, TIMED = 100, 50, 500
CPU_WARM, CPU_TIMED, CPU_THREADS = 5, 30, 8
DENS = ("d1_all", "d5_all")
GRT_THR = -4.0          # fold-fifth R-GRT cd_min logit (protocol v4 opoints), used only for the fp16 vs fp32 agreement check


def stats(t) -> dict:
    t = np.asarray(t, float) * 1e3
    return {"median_ms": float(np.median(t)), "p95_ms": float(np.percentile(t, 95)), "p99_ms": float(np.percentile(t, 99)),
            "mean_ms": float(t.mean()), "n": int(len(t))}


def items() -> list:
    """The 100 (trace, GT row) items: evenly spaced over the fifth test rows of the probe's point store."""
    it = [tuple(x) for x in json.load(open(OUT / "points/test_fifth/items.json"))]
    pos = np.linspace(0, len(it) - 1, N_FR).astype(int)
    return [(int(p), it[p][1]) for p in pos]       # (position in test_fifth, GT row)


def grt_model(dev):
    import hydra
    from nrdk.framework import Result
    result = Result(str(SWEEP_DATA / "iq1m-checkpoints/occ2d/small"))
    cfg = result.config()
    cfg["meta"]["dataset"] = str(SWEEP_DATA / "iq1m")
    transforms = hydra.utils.instantiate(cfg["transforms"])
    model = hydra.utils.instantiate(cfg["lightningmodule"], transforms=transforms)
    import torch
    load = torch.load
    if dev.type == "cpu":   # nrdk's load_weights calls torch.load without map_location; the checkpoint holds CUDA tensors
        torch.load = lambda *a, **k: load(*a, **{"map_location": "cpu", **k})
    try:
        model.load_weights(result.best)
    finally:
        torch.load = load
    return model.to(dev).eval(), cfg, transforms


def grt_dataset(cfg):
    """The trace's full-rate roverd dataset (same construction as bev/export_lidar_bev.py:build_loader) and the dataset index of each item's GT row.
    GT row r of the stride-4 root is dataset index 4 r; checked against the GT cache's radar timestamps."""
    import hydra
    ds = hydra.utils.instantiate(cfg["datamodule"]["dataset"])(paths=[str(SWEEP_DATA / "iq1m" / TRACE)])
    gt_ts = np.load(SWEEP_DATA / "cache/lidar_bev/clean" / TRACE / "ts.npy")
    return ds, gt_ts, 4


def grt_batches(model, cfg, transforms, dev):
    """Model inputs for the 100 items: sample transform (test mode, no augmentation) + collate + model.transform, on `dev`; plus the raw radar samples."""
    import optree
    from abstract_dataloader.generic import DatasetMeta
    from torch.utils.data import Subset
    ds, gt_ts, stride = grt_dataset(cfg)
    idx = [stride * r for _, r in items()]
    sub = DatasetMeta(Subset(ds, idx), meta={"train": False, "split": "test"})
    import hydra
    cfg["datamodule"]["batch_size"], cfg["datamodule"]["num_workers"] = 1, 2
    datamodule = hydra.utils.instantiate(cfg["datamodule"], transforms=transforms)
    loader = datamodule.dataloader(sub, mode="test")
    out = []
    for b in loader:
        bs = int(b["spectrum"].timestamps.shape[0])
        assert bs >= 1
        for k in range(bs):
            one = optree.tree_map(lambda x: x[k:k + 1], b)
            out.append(model.transform(optree.tree_map(lambda x: x.to(dev), one)))
    ts = np.array([float(x["spectrum"].timestamps[0, 0]) for x in out])
    assert np.allclose(ts, gt_ts[[r for _, r in items()]]), "GT rows do not map to dataset index stride * row"
    return out, ds, idx


def dens_model(v: str, dev):
    import torch
    from explore.densified_cfar.train import UNet
    m = UNet().to(dev)
    m.load_state_dict(torch.load(OUT / "runs" / v / "model.pt", map_location=dev))
    return m.eval().to(memory_format=torch.channels_last)


def dens_inputs(v: str) -> list:
    from explore.densified_cfar.common import VARIANTS, Points, raster, select
    P = Points("test_fifth")
    s, cap = VARIANTS[v]
    return [raster(select(P.get(p), s, cap), s)[None] for p, _ in items()]


def flops(fn, x) -> float:
    import torch
    from torch.utils.flop_counter import FlopCounterMode
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        fn(x)
    return float(fc.get_total_flops())


def time_gpu(fn, xs, dev, warm=WARM, timed=TIMED):
    import torch
    with torch.no_grad():
        for k in range(warm):
            fn(xs[k % len(xs)])
        torch.cuda.synchronize(dev)
        base = torch.cuda.memory_allocated(dev)
        torch.cuda.reset_peak_memory_stats(dev)
        t = []
        for k in range(timed):
            x = xs[k % len(xs)]
            torch.cuda.synchronize(dev)
            t0 = time.perf_counter()
            fn(x)
            torch.cuda.synchronize(dev)
            t.append(time.perf_counter() - t0)
        extra = torch.cuda.max_memory_allocated(dev) - base
    return stats(t), extra


def cmd_gpu(a) -> None:
    import torch
    torch.backends.cudnn.benchmark = True
    dev = torch.device("cuda:0")
    torch.cuda.set_per_process_memory_fraction(0.5, dev)
    res = {"gpu": torch.cuda.get_device_name(dev), "torch": torch.__version__, "protocol": f"batch 1, {WARM} warm-up + {TIMED} timed, {N_FR} real fifth frames cycled",
           "fp16": "torch.autocast float16 (TITAN RTX has no native bf16)", "peak_memory": "weights + one input + max extra allocation during a forward (torch allocator)",
           "models": {}}

    def run(name, model, xs_host, to_dev, fwd, post):
        xs = [to_dev(x) for x in xs_host]
        n_par = sum(p.numel() for p in model.parameters())
        w_mb = sum(p.numel() * p.element_size() for p in model.parameters()) / 2**20
        in_mb = xs[0]["spectrum"].spectrum.numel() * 4 / 2**20 if isinstance(xs[0], dict) else xs[0].numel() * 4 / 2**20
        r = {"params": int(n_par), "weights_mb": w_mb, "input_mb": in_mb, "gflops_fp32": flops(lambda x: fwd(x, False), xs[0]) / 1e9}
        outs = {}
        for prec in ("fp32", "fp16"):
            half = prec == "fp16"
            s, extra = time_gpu(lambda x: fwd(x, half), xs, dev)
            s["peak_mb"] = w_mb + in_mb + extra / 2**20
            r[prec] = s
            with torch.no_grad():
                outs[prec] = [post(fwd(x, half)) for x in xs[:N_FR]]
            print(name, prec, {k: round(v, 3) for k, v in s.items() if k != "n"}, flush=True)
        r["fp16_vs_fp32_cell_flips"] = float(np.mean([(o16 != o32).mean() for o16, o32 in zip(outs["fp16"], outs["fp32"])]))
        with torch.no_grad():   # threshold + copy of the mask back to the host, and host to device copy of the input, timed apart
            lg = fwd(xs[0], False)
        r["post_ms"] = time_gpu(lambda _: post(lg), [0], dev)[0]
        r["h2d_ms"] = time_gpu(lambda x: to_dev(x), xs_host, dev)[0]
        res["models"][name] = r
        del xs

    for v in DENS:
        m = dens_model(v, dev)
        thr = json.load(open(OUT / "runs" / v / "threshold.json"))["cdmin"]

        def fwd(x, half, m=m):
            with torch.autocast("cuda", dtype=torch.float16, enabled=half):
                return m(x)
        run(f"dens_{v}", m, dens_inputs(v), lambda x: torch.from_numpy(x).to(dev).to(memory_format=torch.channels_last),
            fwd, lambda lg, thr=thr: (lg[0, :638].float() > thr).cpu().numpy())
        res["models"][f"dens_{v}"]["thr"] = thr
        del m
        torch.cuda.empty_cache()

    import optree
    model, cfg, transforms = grt_model(dev)
    cpu_batches, _, _ = grt_batches(model.cpu(), cfg, transforms, torch.device("cpu"))
    model = model.to(dev)

    def gfwd(x, half):
        with torch.autocast("cuda", dtype=torch.float16, enabled=half):
            return model(x)["occ2d"]
    run("grt", model, cpu_batches, lambda x: optree.tree_map(lambda t: t.to(dev), x), gfwd, lambda lg: (lg[0, 0].float() > GRT_THR).cpu().numpy())
    res["models"]["grt"]["input_shape"] = list(cpu_batches[0]["spectrum"].spectrum.shape)
    res["models"]["grt"]["thr"] = GRT_THR
    LAT.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(LAT / "gpu.json", "w"), indent=1)


def time_cpu(fn, xs, passes=5, warm_passes=1):
    for _ in range(warm_passes):
        for x in xs:
            fn(x)
    t = []
    for _ in range(passes):
        for x in xs:
            t0 = time.perf_counter()
            fn(x)
            t.append(time.perf_counter() - t0)
    return stats(t)


def cmd_cpu(a) -> None:
    import torch
    torch.set_num_threads(1)
    from explore.densified_cfar.common import SRC, V4, Points, occupancy, raster, select
    from sbev.radar_meta import MetaSource
    res = {"cores": sorted(os.sched_getaffinity(0)), "steps_threads": 1}
    it = items()
    src = MetaSource(V4 / "cache/cfar_meta", SRC, sweeps=5)
    rows = [r for _, r in it]
    res["accumulate_5sweep"] = time_cpu(lambda r: src.points("clean", TRACE, r), rows)
    P = Points("test_fifth")
    pts = [P.get(p) for p, _ in it]
    res["n_points"] = {"d1_median": float(np.median([len(select(p, 1, None)) for p in pts])), "d5_median": float(np.median([len(p) for p in pts]))}
    res["select_1frame"] = time_cpu(lambda p: select(p, 1, None), pts)
    res["raster_d1"] = time_cpu(lambda p: raster(select(p, 1, None), 1), pts)
    res["raster_d5"] = time_cpu(lambda p: raster(p, 5), pts)
    res["occupancy_d1"] = time_cpu(lambda p: occupancy(select(p, 1, None)), pts)
    res["occupancy_d5"] = time_cpu(lambda p: occupancy(p), pts)
    print({k: round(v["median_ms"], 3) for k, v in res.items() if isinstance(v, dict) and "median_ms" in v}, flush=True)
    # GRT's sample transform for the radar: nrdk.roverd.Spectrum (xwr.rsp.numpy.AWR1843Boost FFT + PhaseAngle), numpy on the CPU in the dataloader
    import hydra
    model, cfg, transforms = grt_model(torch.device("cpu"))
    spec = hydra.utils.instantiate(cfg["transforms"]["sample"]["rsp"]["transform"])
    ds, _, stride = grt_dataset(cfg)
    raws = [ds[stride * r]["radar"] for r in rows]
    res["grt_spectrum"] = time_cpu(lambda iq: spec(iq, {}), raws)
    res["grt_raw_iq_shape"] = list(np.shape(raws[0].iq))
    print("grt_spectrum", round(res["grt_spectrum"]["median_ms"], 3), flush=True)
    # CPU forwards, 8 threads
    torch.set_num_threads(CPU_THREADS)
    res["forward_threads"] = CPU_THREADS
    with torch.no_grad():
        for v in DENS:
            m = dens_model(v, torch.device("cpu"))
            xs = [torch.from_numpy(x).to(memory_format=torch.channels_last) for x in dens_inputs(v)[:20]]
            res[f"cpu_forward_dens_{v}"] = _cpu_fw(lambda x: m(x), xs)
            print(v, "cpu fwd", round(res[f"cpu_forward_dens_{v}"]["median_ms"], 1), flush=True)
        batches, _, _ = grt_batches(model, cfg, transforms, torch.device("cpu"))
        res["cpu_forward_grt"] = _cpu_fw(lambda x: model(x)["occ2d"], batches[:20])
        print("grt cpu fwd", round(res["cpu_forward_grt"]["median_ms"], 1), flush=True)
    LAT.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(LAT / "cpu.json", "w"), indent=1)


def _cpu_fw(fn, xs) -> dict:
    for k in range(CPU_WARM):
        fn(xs[k % len(xs)])
    t = []
    for k in range(CPU_TIMED):
        t0 = time.perf_counter()
        fn(xs[k % len(xs)])
        t.append(time.perf_counter() - t0)
    return stats(t)


def cmd_cfar(a) -> None:
    """CFAR + angle FFT from the raw cube (bev/cfar_to_bev.py:make_detector(meta=True), JAX CPU; the JAX builds here have no GPU backend), on --threads
    cores; also the split: range-Doppler FFT + CFARCASO alone (the detection), the rest = dense elevation-azimuth FFT + point extraction."""
    if a.threads == 1:
        os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    import jax
    import jax.numpy as jnp
    from xwr.rsp import jax as rsp
    from bev.cfar_to_bev import AZ_SIZE, EL_SIZE, make_detector, radar_frames, read_iq
    radar, gt_idx, _, res_r, dres = radar_frames(TRACE, 1)
    detect = make_detector(res_r, dres, meta=True)
    proc = rsp.AWR1843Boost(window=True, size={"elevation": EL_SIZE, "azimuth": AZ_SIZE})
    cfar = rsp.CFARCASO()
    rd_cfar = jax.jit(lambda iq: jax.vmap(lambda x: cfar(jnp.abs(x))[0])(proc.doppler_range(iq)))
    frames = [int(gt_idx[r]) for _, r in items()]

    def run(iq):
        mask, xyzv, power, snr = map(np.asarray, detect(jnp.asarray(iq)))
        m = mask[0]
        return np.concatenate([xyzv[0][m][:, :3], 10 * np.log10(power[0][m])[:, None], xyzv[0][m][:, 3:4], snr[0][m][:, None]], axis=1)

    out = {"backend": f"jax {jax.__version__} cpu", "threads": a.threads, "cores": sorted(os.sched_getaffinity(0)), "xla_flags": os.environ.get("XLA_FLAGS", "")}
    out["read_iq"] = time_cpu(lambda f: read_iq(radar, [f]), frames, passes=2)
    iqs = [read_iq(radar, [f]) for f in frames]
    out["cfar_angle_fft"] = time_cpu(run, iqs, passes=5 if a.threads == 1 else 5)
    out["rd_fft_cfar_only"] = time_cpu(lambda iq: np.asarray(rd_cfar(jnp.asarray(iq))), iqs, passes=5)
    out["n_detections_median"] = float(np.median([len(run(x)) for x in iqs]))
    out["radar_frame_period_ms"] = float(np.median(np.diff(radar.metadata.timestamps)) * 1e3)
    print({k: (round(v["median_ms"], 2) if isinstance(v, dict) else v) for k, v in out.items()}, flush=True)
    LAT.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(LAT / ("cfar.json" if a.threads == 1 else f"cfar_t{a.threads}.json"), "w"), indent=1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=["gpu", "cpu", "cfar"])
    ap.add_argument("--threads", type=int, default=1, help="cfar: cores (pin them with taskset)")
    a = ap.parse_args()
    {"gpu": cmd_gpu, "cpu": cmd_cpu, "cfar": cmd_cfar}[a.cmd](a)


if __name__ == "__main__":
    main()
