"""B1 gate (design section 9): the near-range noise-floor excess g_near of each radar frame, and the threshold tau from clean validation frames.

  g_near = mean over range bins 8..63 of 10 log10(floor_bin[b] / ref_floor_bin[b]),  floor_bin = explore.gate.normaliser.floor_profile of the frame's range spectra after the
  row's radar degradation (v3.2, as DegradedSpectrum). ref = the frozen b1/ref.npz. tau = the 99th percentile of g_near over the 141 clean validation frames of the reference set.

  python -m explore.gate.b1_gate tau                       # recompute the reference set, check it against ref.npz, write b1/gate.json
  python -m explore.gate.b1_gate cue --variant clean rain_s3 --traces outdoor/fifth   # g_near of every test row (CPU pool, nice it)
  python -m explore.gate.b1_gate check                     # identity checks against the A cue caches (thermal floor) on 20 frames

CPU only; no GRT, no GT, no score. Final folds are refused.
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402

from explore.gate.paths import OUT, V4, refuse_final  # noqa: E402
from iq1m_paths import DATA  # noqa: E402

B1 = OUT / "b1"
NEAR = (8, 64)
VALT = ["outdoor/shadyside.central", "bike/ptbreeze.back", "bike/ptbreeze.out"]
VARIANTS = ["clean"] + [f"{c}_s{l}" for c in ("rain", "snow", "smoke", "mud") for l in (1, 2, 3, 4)]
_R: dict = {}


def g_near(floor_bin: np.ndarray, ref_floor_bin: np.ndarray) -> float:
    return float(np.mean(10 * np.log10(floor_bin[NEAR[0]:NEAR[1]] / ref_floor_bin[NEAR[0]:NEAR[1]])))


def _radar(trace: str):
    if trace not in _R:
        from roverd.sensors import XWRRadar
        res = float(np.float32(json.load(open(DATA / "iq1m" / trace / "radar/radar.json"))["range_resolution"]))
        _R[trace] = (XWRRadar(str(DATA / "iq1m" / trace / "radar")), res, np.fromfile(DATA / "iq1m" / trace / "radar/ts", dtype="f8"))
    return _R[trace]


def read_iq(trace: str, radar_frame: int) -> np.ndarray:
    from xwr.rsp.generic import iq_from_iiqq
    rad, _, _ = _radar(trace)
    return np.asarray(iq_from_iiqq(np.asarray(rad[int(radar_frame)].iq[0, 0])))


def radar_index(trace: str, gt_ts: np.ndarray) -> np.ndarray:
    """GT row timestamp -> radar frame (the row's I/Q; as the Explore's `Trace.ridx` and sbev.radar_meta)."""
    _, _, rts = _radar(trace)
    idx = np.searchsorted(rts, gt_ts)
    assert np.array_equal(rts[idx], gt_ts), trace
    return idx


def frame_stats(iq: np.ndarray, variant: str, res: float, ts: float, ref_fb: np.ndarray) -> tuple:
    """(g_near, thermal floor) of one frame under the variant's degradation."""
    from augment.radar_degrade import degradation_of, thermal_noise_floor
    from explore.gate.normaliser import floor_profile
    deg = degradation_of(variant)
    y = deg(iq, res, ts) if deg is not None else iq
    x = np.fft.fft(y.astype(np.complex64), axis=-1)
    return g_near(floor_profile(x), ref_fb), thermal_noise_floor(x)


def _job(a) -> tuple:
    variant, trace, rows, ts, ref_fb = a
    _, res, _ = _radar(trace)
    idx = radar_index(trace, ts)
    out = [frame_stats(read_iq(trace, i), variant, res, float(t), ref_fb) for i, t in zip(idx, ts)]
    return rows, np.array(out)


def stage_tau() -> None:
    from explore.gate.normaliser import floor_profile, load_ref
    ref = load_ref(B1 / "ref.npz")
    rows_acc, fbs = [], []
    for t in VALT:
        refuse_final(t)
        gt_ts = np.load(DATA / "cache/lidar_bev/clean" / t / "ts.npy")
        vr = np.load(V4 / "logits/val_clean/fifth/s0/rgrt_CR/clean" / t.replace("/", "_") / "rows.npy")[::8]
        idx = radar_index(t, gt_ts[vr])
        for i in idx:
            fbs.append(floor_profile(np.fft.fft(read_iq(t, i).astype(np.complex64), axis=-1)))
    fbs = np.stack(fbs)
    med = np.median(fbs, 0)
    rel = float(np.max(np.abs(med - ref["floor_bin"]) / ref["floor_bin"]))
    if len(fbs) != 141 or rel > 1e-6:
        raise SystemExit(f"reference set not reproduced: {len(fbs)} frames, max relative difference of the median floor profile {rel:.2e}")
    g = np.array([g_near(f, ref["floor_bin"]) for f in fbs])
    tau = float(np.percentile(g, 99))
    gate = {"tau_db": tau, "frames": int(len(g)), "near_bins": list(NEAR), "g_near_percentiles_0_50_90_99_100": np.percentile(g, [0, 50, 90, 99, 100]).tolist(), "ref_median_rel_diff": rel,
            "rule": "tau = 99th percentile of g_near over the 141 clean validation frames of the reference set (design section 9)"}
    (B1 / "gate.json").write_text(json.dumps(gate, indent=1))
    print(json.dumps(gate), flush=True)


def stage_cue(variants: list, traces: list, jobs: int, chunk: int = 64) -> None:
    from explore.gate.normaliser import load_ref
    ref_fb = load_ref(B1 / "ref.npz")["floor_bin"]
    ctx = mp.get_context("fork")
    with ctx.Pool(jobs) as pool:
        for t in traces:
            refuse_final(t)
            rows = np.load(V4 / "cache/rows/test" / (t + ".npy"))
            ts = np.load(DATA / "cache/lidar_bev/clean" / t / "ts.npy")[rows]
            for v in variants:
                out = B1 / "gate" / v / (t.replace("/", "_") + ".npz")
                if out.exists():
                    continue
                t0 = time.perf_counter()
                tasks = [(v, t, rows[i:i + chunk], ts[i:i + chunk], ref_fb) for i in range(0, len(rows), chunk)]
                res = pool.map(_job, tasks)
                g = np.concatenate([r[1][:, 0] for r in res])
                fl = np.concatenate([r[1][:, 1] for r in res])
                out.parent.mkdir(parents=True, exist_ok=True)
                np.savez(out.with_suffix(".tmp.npz"), rows=rows, ts=ts, g_near=g, floor=fl)
                out.with_suffix(".tmp.npz").replace(out)
                print(f"{v} {t}: {len(rows)} rows, g_near median {np.median(g):.2f} dB, {time.perf_counter() - t0:.0f} s", flush=True)


def stage_check() -> None:
    """The degraded I/Q read here equals the one the A cue caches used: thermal floors agree on 20 frames of two variants."""
    from explore.gate.normaliser import load_ref
    ref_fb = load_ref(B1 / "ref.npz")["floor_bin"]
    t = "outdoor/fifth"
    rows = np.load(V4 / "cache/rows/test" / (t + ".npy"))[::130][:20]
    ts = np.load(DATA / "cache/lidar_bev/clean" / t / "ts.npy")
    for v in ("clean", "rain_s3"):
        z = np.load(OUT / "radar" / v / (t.replace("/", "_") + ".npz"))
        pos = {int(r): i for i, r in enumerate(z["rows"])}
        _, res, _ = _radar(t)
        idx = radar_index(t, ts[rows])
        got = np.array([frame_stats(read_iq(t, i), v, res, float(ts[r]), ref_fb)[1] for i, r in zip(idx, rows)])
        want = z["floor"][[pos[int(r)] for r in rows]]
        print(v, "max relative difference of the thermal floor:", float(np.max(np.abs(got - want) / want)))
        assert np.max(np.abs(got - want) / want) < 1e-4, v


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("stage", choices=["tau", "cue", "check"])
    ap.add_argument("--variant", nargs="+", default=VARIANTS)
    ap.add_argument("--traces", nargs="+", default=["outdoor/fifth", "outdoor/shadyside.central", "bike/ptbreeze.back", "bike/ptbreeze.out"])
    ap.add_argument("--jobs", type=int, default=6)
    a = ap.parse_args()
    {"tau": stage_tau, "cue": lambda: stage_cue(a.variant, a.traces, a.jobs), "check": stage_check}[a.stage]()
