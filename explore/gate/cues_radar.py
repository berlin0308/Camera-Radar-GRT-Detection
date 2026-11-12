"""Radar cues that need the raw I/Q: the thermal noise floor of the (degraded) I/Q and GRT's input-cube statistics, per scored row, on CPU.

For a radar variant (`clean`, `rain_s3`, ...; the v3.2 degradation of augment/radar_degrade.py, as the v4 store's caches) and a trace, reads the test rows
(cache/rows/test/<trace>.npy of the v4 store = every 4th GT row), applies the variant's degradation to the I/Q, and writes
  <OUT>/radar/<variant>/<trace>.npz: rows, ts, floor (thermal_noise_floor, linear), cube (bev/radar_cube_stats.stats frame vector [median log10 P, max log10 P, Doppler entropy, zero-Doppler share])
No LiDAR, no GT, no score is read. The stride is the data root's (IQ1M_STRIDE: 4 for data_s4, 1 for the real-world root `data_s4/realworld_v4`, where the traces are `realworld/<capture>`).

  IQ1M_DATA=.../data_s4 IQ1M_STRIDE=4 JAXTYPING_DISABLE=1 CUDA_VISIBLE_DEVICES= python -m explore.gate.cues_radar --variant rain_s3 --traces outdoor/fifth
"""
import argparse
import os
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "bev"))
sys.path.insert(0, str(REPO / "GRT/nrdk/grt"))

import numpy as np  # noqa: E402

from explore.gate.paths import OUT, V4, refuse_final  # noqa: E402

LOG_ENV = "GATE_FLOOR_LOG_DIR"


def _floor_transform():
    """Class built lazily so importing this module does not need torch or nrdk."""
    from nrdk.roverd import Spectrum
    from xwr.rsp.generic import iq_from_iiqq
    import dataclasses

    from augment.radar_degrade import RadarDegradation, thermal_noise_floor

    class FloorSpectrum(Spectrum):
        """GRT's Spectrum with an optional I/Q degradation; also logs the thermal noise floor of each (degraded) frame to $GATE_FLOOR_LOG_DIR/<pid>.txt."""

        def __init__(self, condition: str | None = None, level: int = 0, **kwargs) -> None:
            super().__init__(**kwargs)
            self.degradation = RadarDegradation(condition, int(level)) if condition else None

        def __call__(self, iq, aug={}):
            cplx = iq_from_iiqq(np.asarray(iq.iq))      # [batch, t, chirps, tx, rx, samples]
            res = float(np.asarray(iq.range_resolution).reshape(-1)[0])
            out = np.empty_like(cplx)
            with open(Path(os.environ[LOG_ENV]) / f"{os.getpid()}.txt", "a") as log:
                for b in range(cplx.shape[0]):
                    for t in range(cplx.shape[1]):
                        ts = float(iq.timestamps[b, t])
                        out[b, t] = self.degradation(cplx[b, t], res, ts) if self.degradation else cplx[b, t]
                        fl = thermal_noise_floor(np.fft.fft(out[b, t].astype(np.complex64), axis=-1))
                        log.write(f"{ts!r} {fl!r}\n")
            return super().__call__(dataclasses.replace(iq, iq=out), aug)

    return FloorSpectrum


def read_floor_logs(logdir: Path) -> dict:
    d = {}
    for f in logdir.glob("*.txt"):
        for line in f.read_text().splitlines():
            a, b = line.split()
            d[round(float(a), 6)] = float(b)
    return d


def run(variant: str, trace: str, batch: int, workers: int) -> None:
    import hydra
    import torch
    from abstract_dataloader.generic import DatasetMeta
    from nrdk.framework import Result
    from torch.utils.data import Subset

    from bev.radar_cube_stats import stats
    from iq1m_paths import DATA, STRIDE

    refuse_final(trace)
    out = OUT / "radar" / variant / (trace.replace("/", "_") + ".npz")
    if out.exists():
        print(f"{variant} {trace}: done already", flush=True)
        return
    rows = np.load(V4 / "cache/rows/test" / (trace + ".npy"))
    ts_all = np.load(DATA / "cache/lidar_bev/clean" / trace / "ts.npy")
    cfg = Result(str(DATA / "iq1m-checkpoints/occ2d/small")).config()
    cfg["meta"]["dataset"] = str(DATA / "iq1m")
    cfg["datamodule"]["batch_size"] = batch
    cfg["datamodule"]["num_workers"] = workers
    rsp = cfg["transforms"]["sample"]["rsp"]["transform"]
    assert rsp["_target_"] == "nrdk.roverd.Spectrum", rsp["_target_"]
    rsp["_target_"] = "explore.gate.cues_radar.FloorSpectrum_"
    if variant != "clean":
        cond, lvl = variant.rsplit("_s", 1)
        rsp["condition"], rsp["level"] = cond, int(lvl)
    with tempfile.TemporaryDirectory(prefix="gatefloor_", dir=os.environ.get("TMPDIR")) as tmp:
        os.environ[LOG_ENV] = tmp
        transforms = hydra.utils.instantiate(cfg["transforms"])
        datamodule = hydra.utils.instantiate(cfg["datamodule"], transforms=transforms)
        ds = hydra.utils.instantiate(cfg["datamodule"]["dataset"])(paths=[os.path.join(cfg["meta"]["dataset"], trace)])
        assert len(range(0, len(ds), STRIDE)) == len(ts_all), (trace, len(ds), len(ts_all))
        ds = Subset(ds, [int(i) * STRIDE for i in rows])
        loader = datamodule.dataloader(DatasetMeta(ds, meta={"train": False, "split": "test"}), mode="test")
        cube, t0 = [], time.perf_counter()
        for b in loader:
            _, f = stats(b["spectrum"].spectrum)
            cube.append(f.numpy())
        cube = np.concatenate(cube)
        floors = read_floor_logs(Path(tmp))
    assert len(cube) == len(rows), (len(cube), len(rows))
    ts = ts_all[rows]
    floor = np.array([floors.get(round(float(t), 6), np.nan) for t in ts])
    assert not np.isnan(floor).any(), f"{int(np.isnan(floor).sum())} frames without a floor"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out.with_suffix(".tmp.npz"), rows=rows, ts=ts, floor=floor, cube=cube)
    out.with_suffix(".tmp.npz").replace(out)
    print(f"{variant} {trace}: {len(rows)} rows, {time.perf_counter() - t0:.0f} s, floor dB mean {10 * np.log10(floor).mean():.2f}, cube mean {cube.mean(0).round(3).tolist()}", flush=True)


def __getattr__(name):           # hydra target `FloorSpectrum_`: built on first use, once per process
    if name == "FloorSpectrum_":
        global FloorSpectrum_
        FloorSpectrum_ = _floor_transform()
        return FloorSpectrum_
    raise AttributeError(name)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--variant", nargs="+", required=True)
    p.add_argument("--traces", nargs="+", required=True)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    for v in a.variant:
        for t in a.traces:
            run(v, t, a.batch, a.workers)


if __name__ == "__main__":
    main()
