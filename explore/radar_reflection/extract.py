"""Radar cubes and ego speed for the radar reflection check (docs/explore/radar-reflection-check-prereg.md). CPU only.

For each development trace in labels.csv: the stride-4 rows of the labelled boxes (pedestrian / reflection / depiction / other) plus up to
--calib evenly spaced label-free calibration rows with SLAM speed >= 1 m/s (they pick the Doppler sign and fit the vel-head scale). Per row:
  P     float32 [64 Doppler, 8 azimuth, 256 range]  GRT's Spectrum cube (nrdk.roverd.Spectrum), power = amplitude^2 summed over elevation
  vel   float32  raw output of GRT's vel/small head (speed = y[0]^2, units as in eval/ego_speed_curve.py)
Writes <OUT>/<trace with _>.npz; no labels are used to compute anything here. Final-fold traces are refused.

  IQ1M_DATA=.../data_s4 IQ1M_STRIDE=4 JAXTYPING_DISABLE=1 CUDA_VISIBLE_DEVICES= nice -n 19 python -m explore.radar_reflection.extract
"""
import argparse
import csv
import math
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "GRT/nrdk/grt"))

import numpy as np  # noqa: E402

from fusion.dev_split import refuse_final  # noqa: E402
from iq1m_paths import DATA, STRIDE  # noqa: E402

OUT = DATA / "explore/radar-reflection"
KEEP = {"pedestrian", "reflection", "depiction", "other"}
LABELS = REPO / "docs/explore/radar-reflection-check/labels.csv"
VEHICLES = REPO / "docs/explore/radar-reflection-check/vehicles.csv"


def label_rows() -> dict:
    out = {}
    for r in csv.DictReader(open(LABELS)):
        if r["label"] in KEEP:
            out.setdefault(r["trace"], set()).add(int(r["row"]))
    return out


def calib_rows(trace: str, ts: np.ndarray, n: int, vmin: float = 1.0) -> np.ndarray:
    from eval.ego_speed_curve import slam_speed
    v = slam_speed(trace, ts)
    ok = np.flatnonzero(v >= vmin)
    if len(ok) == 0:
        return np.zeros(0, int)
    return ok[np.linspace(0, len(ok) - 1, min(n, len(ok))).round().astype(int)]


def power(spec) -> np.ndarray:
    """spec [B, 1, 64, 2, 8, 256, 2] -> [B, 64, 8, 256] power, elevation summed (same convention as bev/radar_cube_stats.stats)."""
    x = spec[:, 0].float()
    if float(x[..., 1].min()) >= -1e-3 and float(x[..., 1].max()) <= 2 * math.pi + 1e-3 and bool((x[..., 0] >= 0).all()):
        p = x[..., 0] ** 2
    else:
        p = x[..., 0] ** 2 + x[..., 1] ** 2
    return p.sum(2).numpy()


def run(trace: str, rows: np.ndarray, batch: int, workers: int, suffix: str = "") -> None:
    import hydra
    import optree
    import torch
    from abstract_dataloader.generic import DatasetMeta
    from nrdk.framework import Result
    from torch.utils.data import Subset

    out = OUT / (trace.replace("/", "_") + suffix + ".npz")
    if out.exists():
        print(f"{trace}: done already", flush=True)
        return
    ts_all = np.load(DATA / "cache/lidar_bev/clean" / trace / "ts.npy")
    cfg = Result(str(DATA / "iq1m-checkpoints/occ2d/small")).config()
    cfg["meta"]["dataset"] = str(DATA / "iq1m")
    cfg["datamodule"]["batch_size"] = batch
    cfg["datamodule"]["num_workers"] = workers
    assert cfg["transforms"]["sample"]["rsp"]["transform"]["_target_"] == "nrdk.roverd.Spectrum"
    transforms = hydra.utils.instantiate(cfg["transforms"])
    datamodule = hydra.utils.instantiate(cfg["datamodule"], transforms=transforms)
    ds = hydra.utils.instantiate(cfg["datamodule"]["dataset"])(paths=[os.path.join(cfg["meta"]["dataset"], trace)])
    assert len(range(0, len(ds), STRIDE)) == len(ts_all), (trace, len(ds), len(ts_all))
    ds = Subset(ds, [int(i) * STRIDE for i in rows])
    loader = datamodule.dataloader(DatasetMeta(ds, meta={"train": False, "split": "test"}), mode="test")
    vel = Result(str(DATA / "iq1m-checkpoints/vel/small"))
    model = hydra.utils.instantiate(vel.config()["lightningmodule"], transforms=hydra.utils.instantiate(vel.config()["transforms"]))
    _load = torch.load                                       # the released weights are CUDA-saved; this run has no GPU
    torch.load = lambda *a, **k: _load(*a, **{"map_location": "cpu", **k})
    try:
        model.load_weights(vel.best)
    finally:
        torch.load = _load
    model = model.eval()
    P, V, t0 = [], [], time.perf_counter()
    with torch.no_grad():
        for b in loader:
            P.append(power(b["spectrum"].spectrum).astype(np.float32))
            y = model(model.transform(b))["vel"]
            V.append((y.reshape(y.shape[0], -1)[:, 0] ** 2).float().numpy())
    P, V = np.concatenate(P), np.concatenate(V)
    assert len(P) == len(rows), (len(P), len(rows))
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(out.with_suffix(".tmp.npz"), rows=rows, ts=ts_all[rows], P=P, vel=V)
    out.with_suffix(".tmp.npz").replace(out)
    print(f"{trace}: {len(rows)} rows, {time.perf_counter() - t0:.0f} s", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--calib", type=int, default=100)
    p.add_argument("--vehicles", action="store_true", help="extract the vehicle reference rows (vehicles.csv) into <trace>__veh.npz")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--threads", type=int, default=4)
    a = p.parse_args()
    import torch
    torch.set_num_threads(a.threads)
    if a.vehicles:
        veh = {}
        for r in csv.DictReader(open(VEHICLES)):
            veh.setdefault(r["trace"], set()).add(int(r["row"]))
        refuse_final(list(veh))
        for trace, rs in sorted(veh.items()):
            print(f"{trace}: {len(rs)} vehicle rows", flush=True)
            run(trace, np.array(sorted(rs), int), a.batch, a.workers, "__veh")
        return
    lab = label_rows()
    refuse_final(list(lab))
    for trace, rs in sorted(lab.items()):
        ts_all = np.load(DATA / "cache/lidar_bev/clean" / trace / "ts.npy")
        rows = np.array(sorted(rs | set(int(r) for r in calib_rows(trace, ts_all, a.calib))), int)
        print(f"{trace}: {len(rs)} label rows + calibration = {len(rows)}", flush=True)
        run(trace, rows, a.batch, a.workers)


if __name__ == "__main__":
    main()
