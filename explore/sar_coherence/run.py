"""explore/sar-coherence, EXPLORATORY: the M4 SAR coherence gate on I/Q-1M indoor (kill criterion |gamma| < 0.3 at 250 ms).

How fast does the phase of a static scatterer decorrelate across radar frames once the rig's motion is compensated with the
I/Q-1M poses? Method and caveats: docs/explore/sar-coherence.md. Signal model and estimators: core.py.

  OMP_NUM_THREADS=8 nice -n 19 python explore/sar_coherence/run.py trace --trace indoor/gates/gates.3.lat
  OMP_NUM_THREADS=8 nice -n 19 python explore/sar_coherence/run.py synth
  OMP_NUM_THREADS=8 nice -n 19 python explore/sar_coherence/run.py report

Reads: $IQ1M_DATA/iq1m/indoor/<site>/<trace>/{config.yaml, radar/{iq,ts,valid}, _radar/pose.npz, _slam/trajectory.csv}, a few
hundred frames per trace through a memmap (never a whole trace). Indoor traces only (refuses anything else).
Writes: $IQ1M_DATA/explore/sar_coherence/ (per-trace npz + json, synth.json, coherence_vs_lag.png, table.md). Nothing else.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "8")
import numpy as np  # noqa: E402
import yaml  # noqa: E402
from scipy.interpolate import CubicSpline  # noqa: E402
from scipy.ndimage import maximum_filter  # noqa: E402
from scipy.spatial.transform import Rotation, RotationSpline  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from explore.sar_coherence import core  # noqa: E402

WIN = 31                 # frames per evaluation window (1.55 s)
LAGS = list(range(1, 11))  # 50 ... 500 ms
CHIRP_LAGS = [1, 4, 16, 32, 63]
N_SCAT = 12
R_MIN, R_MAX = 0.8, 9.5  # m
RIGCHECK = 40            # frames: a rig-fixed reflector sits in the same range bin, zero Doppler, 2 s before and after


def data_root() -> Path:
    from iq1m_paths import DATA
    return DATA


def out_dir() -> Path:
    d = data_root() / "explore" / "sar_coherence"
    d.mkdir(parents=True, exist_ok=True)
    return d


def check_trace(trace: str) -> str:
    """Indoor traces only: no outdoor / bike (final folds live there), no Tartan* / AOP (rule 10)."""
    parts = trace.split("/")
    if len(parts) != 3 or parts[0] != "indoor" or any(s in trace.lower() for s in ("tartan", "aop", "edgewood", "shadyside")):
        raise ValueError(f"{trace}: only indoor/<site>/<trace> traces may be read by this probe")
    return trace


class Trace:
    def __init__(self, trace: str):
        self.name = check_trace(trace)
        self.dir = data_root() / "iq1m" / trace
        self.cfg = yaml.safe_load((self.dir / "config.yaml").read_text())["radar"]["args"]["radar"]
        self.radar = core.Radar(self.cfg)
        self.ts_raw = np.fromfile(self.dir / "radar/ts", "<f8")
        self.valid = np.fromfile(self.dir / "radar/valid", "u1")
        self.iq = np.memmap(self.dir / "radar/iq", dtype="<i2", mode="r").reshape(-1, 64, 3, 4, 512)
        n = len(self.ts_raw)
        assert self.iq.shape[0] == n, "iq and ts lengths differ"
        idx = np.arange(n)
        b, a = np.polyfit(idx, self.ts_raw, 1)
        self.ts_reg = a + b * idx
        self.ts_fit = dict(period_s=float(b), resid_rms_ms=float(np.std(self.ts_raw - self.ts_reg) * 1e3),
                           resid_p99_ms=float(np.percentile(np.abs(self.ts_raw - self.ts_reg), 99) * 1e3),
                           max_gap_ms=float(np.max(np.diff(self.ts_raw)) * 1e3))
        z = np.load(self.dir / "_radar/pose.npz")
        self.mask = z["mask"]
        self.pose_meta = {k: float(z[k]) for k in ("smoothing", "start_threshold", "filter_size")}
        self.smooth = (CubicSpline(z["t"], z["pos"]), RotationSpline(z["t"], Rotation.from_matrix(z["rot"])), z["t"])
        tr = np.genfromtxt(self.dir / "_slam/trajectory.csv", delimiter=",", skip_header=1)
        tt = tr[:, 0] * 1e-9
        keep = np.concatenate([[True], np.diff(tt) > 0])
        tt, tr = tt[keep], tr[keep]
        self.slam = (CubicSpline(tt, tr[:, 5:8]), RotationSpline(tt, Rotation.from_quat(tr[:, 8:12])), tt)

    def pose_fns(self, source: str):
        if source == "static":
            return None
        pos, rot, _ = self.smooth if source == "smooth" else self.slam
        return pos, (lambda t: rot(t).as_matrix())

    def frames(self, i0: int, n: int) -> np.ndarray:
        assert self.valid[i0:i0 + n].all(), f"{self.name}: invalid frame in [{i0}, {i0 + n})"
        return core.iq_from_iiqq(np.asarray(self.iq[i0:i0 + n]))


def build_segment(tr: Trace, X: np.ndarray, i0: int, cal: dict, pose: str = "smooth", ts: str = "reg") -> tuple:
    """Segment for frames [i0, i0 + F) under a pose source / timestamp choice / calibration. Returns (segment, origin_fn)."""
    F = X.shape[0]
    frame_t = (tr.ts_reg if ts == "reg" else tr.ts_raw)[i0:i0 + F]
    t = core.chirp_times(frame_t, tr.radar, cal["delta"])
    if pose == "static":     # no motion compensation: the rig is taken to stand still at its pose at frame i0
        pos_fn0, rot_fn0 = tr.pose_fns("smooth")
        t0 = np.array([frame_t[0]])
        pos_fn = lambda tt: np.repeat(pos_fn0(t0), tt.size, axis=0)        # noqa: E731
        rot_fn = lambda tt: np.repeat(rot_fn0(t0), tt.size, axis=0)        # noqa: E731
    else:
        pos_fn, rot_fn = tr.pose_fns(pose)
    Ptx, Prx = core.element_positions(pos_fn, rot_fn, t, tr.radar, cal["lever"], cal["s_az"], cal["s_el"])
    seg = core.Segment(X, Ptx, Prx, tr.radar, cal["carrier"])

    def origin(fr):
        return Ptx[fr].reshape(-1, 3).mean(axis=0)
    return seg, origin


def rd_map(Xf: np.ndarray, radar: core.Radar) -> np.ndarray:
    """Range-Doppler power [64 doppler, n_samp range] of one frame (incoherent over channels), from oversampled spectra."""
    Xr = Xf[..., ::core.NFFT_OVERSAMPLE][..., :radar.n_samp]          # native range bins [L, T, R, n]
    w = np.hanning(radar.n_loop + 2)[1:-1][:, None, None, None]
    D = np.fft.fftshift(np.fft.fft(Xr * w, axis=0), axes=0)
    return np.sum(np.abs(D) ** 2, axis=(1, 2))


def detect(tr: Trace, X: np.ndarray, i0: int, n: int = N_SCAT) -> list[dict]:
    """Strongest range-Doppler peaks of the window's first frame that are not rig-fixed (selection uses frame i0 only, plus the
    rig-fixed test 2 s before and after; never the coherence being measured)."""
    rad = tr.radar
    P = rd_map(X[0], rad)
    peaks = (P == maximum_filter(P, size=(3, 3))) & (P > 1e3 * np.median(P))
    d_idx, r_idx = np.nonzero(peaks)
    rng = r_idx * rad.range_res
    ok = (rng > R_MIN) & (rng < R_MAX)
    d_idx, r_idx = d_idx[ok], r_idx[ok]
    order = np.argsort(-P[d_idx, r_idx])
    other = []
    for j in (i0 - RIGCHECK, i0 + RIGCHECK):
        if 0 <= j < len(tr.ts_raw):
            other.append(rd_map(core.range_spectra(tr.frames(j, 1), rad)[0], rad))
    out, taken = [], []
    for o in order:
        d, r = int(d_idx[o]), int(r_idx[o])
        if any(abs(r - rr) <= 2 for rr in taken):            # one scatterer per range neighbourhood (focus is range-local)
            continue
        rigfixed = abs(d - 32) <= 1 and all(Q[30:35, max(r - 1, 0):r + 2].max() > 0.3 * P[d, r] for Q in other)
        if rigfixed:
            continue
        out.append(dict(range=r * rad.range_res, dop=d, rbin=r, power_db=float(10 * np.log10(P[d, r] / np.median(P)))))
        taken.append(r)
        if len(out) == n:
            break
    return out


def init_point(seg: core.Segment, r: float, origin: np.ndarray, R0: np.ndarray) -> np.ndarray:
    """Direction search on frame 0 alone over the forward hemisphere (az +-75 deg, el +-30 deg) at the peak's range, then NM."""
    az = np.deg2rad(np.arange(-75, 75.1, 1.0))
    el = np.deg2rad(np.arange(-30, 30.1, 3.0))
    rr = r + np.arange(-2, 3) * seg.radar.range_res / 2
    A, E, Rr = np.meshgrid(az, el, rr, indexing="ij")
    d = np.stack([np.cos(E) * np.cos(A), np.cos(E) * np.sin(A), np.sin(E)], -1).reshape(-1, 3)
    cand = origin + Rr.reshape(-1, 1) * (d @ R0.T)
    J = seg.focus(cand, frames=np.arange(1))
    p = cand[int(np.argmax(J))]
    return core.fit_point(seg, p, np.arange(1), origin, nm_scale=0.01)


def fit_all(seg, origin, p_init: list[np.ndarray], full: bool = True, fine_only: bool = False) -> list[dict]:
    out = []
    for p0 in p_init:
        stops = (3, 5, 11) if not fine_only else (11,)
        fits = core.grow_fit(seg, p0, origin, stops=stops, last=seg.F if full else None)
        fits = {int(k): v for k, v in fits.items()}
        if not fine_only:
            fits[1] = np.asarray(p0)          # the frame-0-only fit (init_point): the self-focused reference
        out.append(fits)
    return out


def measure(seg: core.Segment, origin, fits: list[dict], extras: bool = True) -> dict:
    """Coherence per scatterer (full-window fit), extrapolation pairs (fit on frames [0, 11)), within-frame chirp coherence,
    coherent-gain fraction J/E, and both leave-one-out autofocus variants."""
    F = seg.F
    Z, U, res = [], [], {"gamma": [], "chirp": [], "JE": [], "ext": [], "self_chirp": [], "self_JE": []}
    for fit in fits:
        p = fit[F]
        y = seg.y(p)[0]
        z = y.sum(axis=1).reshape(F, -1)
        Z.append(z)
        org = seg.Ptx.mean(axis=(1, 2))                       # [F, 3] rig (array) position per frame
        u = p - org
        U.append(u / np.linalg.norm(u, axis=1, keepdims=True))
        res["gamma"].append([core.coherence(z, L) for L in LAGS])
        res["chirp"].append([core.chirp_coherence(y, l) for l in CHIRP_LAGS])
        res["JE"].append(float(seg.focus(p)[0] / seg.energy(p)))
        if 1 in fit:      # upper reference: frame 0 focused on its own (p fitted to that frame only; pose errors absorbed)
            f0 = np.arange(1)
            res["self_chirp"].append([core.chirp_coherence(seg.y(fit[1], f0)[0], l) for l in CHIRP_LAGS])
            res["self_JE"].append(float(seg.focus(fit[1], f0)[0] / seg.energy(fit[1], f0)))
        if extras and 11 in fit:
            ze = seg.z(fit[11])[0]
            a = ze[10]
            res["ext"].append([complex(np.sum(ze[10 + L] * np.conj(a)) / np.sqrt(np.sum(np.abs(a) ** 2) * np.sum(np.abs(ze[10 + L]) ** 2)))
                               for L in LAGS])
    if extras:
        res["gamma_pga"] = [[core.coherence(core.autofocus_pga(Z, k), L) for L in LAGS] for k in range(len(Z))]
        res["gamma_pos"] = [[core.coherence(core.autofocus_pos(Z, U, k, seg.radar.lam, seg.s), L) for L in LAGS]
                            for k in range(len(Z))]
    res["points"] = [fit[F].tolist() for fit in fits]
    return res


def rig_fixed(X: np.ndarray, radar: core.Radar) -> dict:
    """The radar's own frame-to-frame phase stability: the TX->RX coupling peak (range < 0.15 m), which does not move with the
    rig, read at its range bin with no compensation. z [F, ch] = coherent sum over loops of the spectrum at the peak bin."""
    Xr = X[..., :int(0.15 / radar.range_res * core.NFFT_OVERSAMPLE) + 1]
    pk = int(np.argmax(np.sum(np.abs(Xr[0]) ** 2, axis=(0, 1, 2))))
    z = Xr[..., pk].sum(axis=1).reshape(X.shape[0], -1)
    y = Xr[..., pk]
    return dict(bin_m=pk / core.NFFT_OVERSAMPLE * radar.range_res, gamma=[core.coherence(z, L) for L in LAGS],
                chirp=[core.chirp_coherence(y, l) for l in CHIRP_LAGS])


def calibrate(tr: Trace, i0: int, log) -> dict:
    """Global constants that no file gives: carrier sign, array axis signs, radar time offset delta, radar lever arm in the rig
    frame. Chosen to maximise the mean coherent-gain fraction J/E over 11 frames on one calibration window (not an evaluation
    window). Coordinate search, refitting every scatterer at every setting."""
    X = core.range_spectra(tr.frames(i0, 11), tr.radar)
    cal = dict(carrier=1.0, s_az=1.0, s_el=1.0, delta=0.0, lever=[0.0, 0.0, 0.0])
    scat = detect(tr, X, i0, n=8)
    seg, origin = build_segment(tr, X, i0, cal)
    R0 = tr.pose_fns("smooth")[1](np.array([tr.ts_reg[i0]]))[0]
    p_init = [init_point(seg, s["range"], origin(np.arange(1)), R0) for s in scat]
    trail = []

    def score(c, p_start, fine=False):
        sg, og = build_segment(tr, X, i0, c)
        fits = [core.grow_fit(sg, p, og, stops=(11,) if fine else (3, 5, 11)) for p in p_start]
        je = [float(sg.focus(f[11])[0] / sg.energy(f[11], np.arange(11))) for f in fits]
        return float(np.mean(je)), [f[11] for f in fits]

    best, p_best = score(cal, p_init)
    trail.append(dict(cal=json.loads(json.dumps(cal)), score=best))
    log(f"calib start {best:.3f}")
    for key in ("carrier", "s_az", "s_el"):
        c2 = dict(cal, **{key: -cal[key]})
        sc, pp = score(c2, p_init)
        trail.append(dict(cal=json.loads(json.dumps(c2)), score=sc))
        log(f"calib {key}=-1: {sc:.3f} (vs {best:.3f})")
        if sc > best:
            cal, best, p_best = c2, sc, pp
    for rnd in range(2):
        for d in np.arange(-0.030, 0.0301, 0.005) if rnd == 0 else cal["delta"] + np.arange(-0.004, 0.0041, 0.002):
            c2 = dict(cal, delta=float(d))
            sc, pp = score(c2, p_best, fine=True)
            trail.append(dict(cal=json.loads(json.dumps(c2)), score=sc))
            if sc > best:
                cal, best, p_best = c2, sc, pp
        log(f"calib delta round {rnd}: {cal['delta'] * 1e3:.1f} ms, {best:.3f}")
        for ax in range(3):
            for v in np.arange(-0.20, 0.201, 0.05) if rnd == 0 else cal["lever"][ax] + np.arange(-0.03, 0.031, 0.015):
                lev = list(cal["lever"])
                lev[ax] = float(v)
                c2 = dict(cal, lever=lev)
                sc, pp = score(c2, p_best, fine=True)
                trail.append(dict(cal=json.loads(json.dumps(c2)), score=sc))
                if sc > best:
                    cal, best, p_best = c2, sc, pp
            log(f"calib lever[{ax}] round {rnd}: {cal['lever']}, {best:.3f}")
    cal["score"] = best
    cal["trail"] = trail
    return cal


def cmd_trace(args):
    tr = Trace(args.trace)
    out = out_dir()
    tag = args.trace.split("/")[-1]
    logf = open(out / f"{tag}.log", "a")

    def log(msg):
        line = f"{time.strftime('%H:%M:%S')} {tag} {msg}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    m = np.nonzero(tr.mask)[0]
    lo, hi = int(m[0]) + 60, int(m[-1]) - 60 - WIN
    i_cal = lo
    starts = np.linspace(lo + 200, hi, args.windows).astype(int)
    log(f"frames {len(tr.ts_raw)}, pose mask [{m[0]}, {m[-1]}], calib window {i_cal}, eval windows {starts.tolist()}; ts fit {tr.ts_fit}")
    cal_path = out / f"{tag}_calib.json"
    if cal_path.exists():
        cal = json.loads(cal_path.read_text())
    else:
        cal = calibrate(tr, i_cal, log)
        cal_path.write_text(json.dumps(cal, indent=1))
    cal0 = dict(carrier=cal["carrier"], s_az=cal["s_az"], s_el=cal["s_el"], delta=0.0, lever=[0.0, 0.0, 0.0])
    log(f"calibration: carrier {cal['carrier']}, s_az {cal['s_az']}, s_el {cal['s_el']}, delta {cal['delta'] * 1e3:.1f} ms, lever {cal['lever']}")
    results = []
    res_path = out / f"{tag}.json"
    if res_path.exists():
        results = json.loads(res_path.read_text())["windows"]
    done = {r["i0"] for r in results}
    for i0 in starts:
        i0 = int(i0)
        if i0 in done:
            continue
        t0 = time.time()
        X = core.range_spectra(tr.frames(i0, WIN), tr.radar)
        scat = detect(tr, X, i0)
        seg, origin = build_segment(tr, X, i0, cal)
        R0 = tr.pose_fns("smooth")[1](np.array([tr.ts_reg[i0]]))[0]
        p_init = [init_point(seg, s["range"], origin(np.arange(1)), R0) for s in scat]
        fits = fit_all(seg, origin, p_init)
        rec = dict(i0=i0, t=float(tr.ts_reg[i0] - tr.ts_reg[0]), scat=scat, speed=float(np.median(np.linalg.norm(
            np.diff(seg.Ptx.mean(axis=(1, 2)), axis=0), axis=1) / tr.radar.frame_period)))
        rec["main"] = measure(seg, origin, fits)
        p_main = [f[WIN] for f in fits]
        for name, kw, c in (("raw_ts", dict(ts="raw"), cal), ("slam10", dict(pose="slam"), cal), ("uncal", {}, cal0)):
            sg, og = build_segment(tr, X, i0, c, **kw)
            rec[name] = measure(sg, og, fit_all(sg, og, p_main, fine_only=True), extras=False)
        sg, og = build_segment(tr, X, i0, cal, pose="static")
        p_static = [init_point(sg, s["range"], og(np.arange(1)), R0) for s in scat]
        rec["nocomp"] = measure(sg, og, fit_all(sg, og, p_static), extras=False)
        rec["rigfixed"] = rig_fixed(X, tr.radar)
        results.append(rec)
        g5 = np.median(np.array(rec["main"]["gamma"])[:, 4])
        log(f"window {i0}: {len(scat)} scatterers, speed {rec['speed']:.2f} m/s, median |g| @250ms main {g5:.3f}, "
            f"pos-AF {np.median(np.array(rec['main']['gamma_pos'])[:, 4]):.3f}, {time.time() - t0:.0f} s")
        res_path.write_text(json.dumps(dict(trace=args.trace, ts_fit=tr.ts_fit, pose_meta=tr.pose_meta,
                                            calib={k: v for k, v in cal.items() if k != "trail"}, windows=results),
                                       default=lambda o: [o.real, o.imag] if isinstance(o, complex) else str(o)))
    log("done")


# ------------------------------------------------------------------------------------------------ synthetic checks

def cmd_synth(args):
    """(1) point targets on a walking trajectory recover |gamma| ~ 1; (2) a decoherent control (random phase per frame) shows
    what the fit + estimator report when there is no coherence (the noise floor at each lag); (3) a known pose random walk
    maps residual rms position error to |gamma|, to read measured |gamma| as an equivalent relative pose error."""
    cfg = yaml.safe_load((REPO / "explore/sar_coherence/synth_radar.yaml").read_text())
    rad = core.Radar(cfg)
    rng = np.random.default_rng(0)
    F = WIN
    ft = np.arange(F) * rad.frame_period
    out = {}

    def walk(t):
        return np.stack([0.15 * t, 1.0 * t, 0.012 * np.sin(2 * np.pi * 1.9 * t)], -1)

    def rot(t):
        return Rotation.from_euler("zx", np.stack([0.06 * np.sin(2 * np.pi * 0.95 * t), 0.03 * np.sin(2 * np.pi * 1.9 * t)], -1)).as_matrix()

    t = core.chirp_times(ft, rad)
    Ptx, Prx = core.element_positions(walk, rot, t, rad)
    pts = np.array([[3.5, 0.8, 0.4], [5.0, -1.5, -0.3], [2.5, 2.0, 0.1], [6.5, 0.3, 0.8], [4.0, 3.0, -0.6], [3.0, -2.5, 0.2]])
    amps = np.array([1.0, 0.8, 0.6, 0.5, 0.7, 0.9])

    def run_case(name, frame_phase=None, pose_err=None, snr=10.0):
        iq = core.synth_iq(pts, amps, Ptx, Prx, rad, snr_db=snr, frame_phase=frame_phase, seed=1)
        X = core.range_spectra(iq, rad)
        if pose_err is not None:     # the processor's pose is off by pose_err [F, 3] (piecewise constant per frame)
            Ptx2 = Ptx + pose_err[:, None, None, :]
            Prx2 = Prx + pose_err[:, None, None, None, :]
        else:
            Ptx2, Prx2 = Ptx, Prx
        seg = core.Segment(X, Ptx2, Prx2, rad)

        def origin(fr):
            return Ptx2[fr].reshape(-1, 3).mean(axis=0)
        R0 = rot(np.array([ft[0]]))[0]
        p_init = [init_point(seg, np.linalg.norm(p - origin(np.arange(1))), origin(np.arange(1)), R0) for p in pts]
        fits = fit_all(seg, origin, p_init)
        res = measure(seg, origin, fits)
        err = [float(np.linalg.norm(np.array(f[F]) - p)) for f, p in zip(fits, pts)]
        g = np.array(res["gamma"])
        out[name] = dict(gamma_median=np.median(g, 0).tolist(), gamma_min=g.min(0).tolist(), pos_err_m=err,
                         gamma_pos=np.median(np.array(res["gamma_pos"]), 0).tolist(),
                         gamma_pga=np.median(np.array(res["gamma_pga"]), 0).tolist(), chirp=np.median(np.array(res["chirp"]), 0).tolist(),
                         JE=res["JE"])
        print(name, "median |g| lags 1..10:", np.round(out[name]["gamma_median"], 3), "pos err mm:", np.round(np.array(err) * 1e3, 2), flush=True)

    run_case("ideal")
    run_case("decoherent", frame_phase=rng.uniform(-np.pi, np.pi, (F, len(pts))))
    for sigma_mm in (0.1, 0.25, 0.5, 1.0):
        steps = rng.standard_normal((F, 3)) * sigma_mm * 1e-3
        steps[:, 2] *= 0.5
        run_case(f"walk_{sigma_mm}mm", pose_err=np.cumsum(steps, axis=0))
        out[f"walk_{sigma_mm}mm"]["step_sigma_mm"] = sigma_mm
    (out_dir() / "synth.json").write_text(json.dumps(out, indent=1))


# ------------------------------------------------------------------------------------------------ report

TRACES = ("gates.3.lat", "baker.1.fwd")
COL = dict(blue="#257de0", orange="#f47230", aqua="#00b894", yellow="#f2a600", ink="#191919", ink2="#666666", grid="#e6e6e6")


def _per_scatterer(wins, variant, key="gamma"):
    rows = [g for w in wins for g in w[variant][key]]
    return np.array(rows, float)


def _q(a):
    return np.nanmedian(a, 0), np.nanpercentile(a, 25, 0), np.nanpercentile(a, 75, 0)


def _ext(wins):
    """Extrapolation (fit on frames [0, 11), test frame 10 vs 10 + lag): pooled mean resultant length over all scatterers,
    with a 95 % bootstrap interval over windows."""
    per_win = [np.array([[complex(*c) for c in row] for row in w["main"]["ext"]]) for w in wins]
    def stat(ws):
        v = np.concatenate(ws)
        return np.abs(np.mean(v / np.abs(v), axis=0))
    rng = np.random.default_rng(0)
    boot = np.array([stat([per_win[i] for i in rng.integers(0, len(per_win), len(per_win))]) for _ in range(1000)])
    return stat(per_win), np.percentile(boot, 2.5, 0), np.percentile(boot, 97.5, 0)


def cmd_report(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out = out_dir()
    data = {t: json.loads((out / f"{t}.json").read_text()) for t in TRACES if (out / f"{t}.json").exists()}
    syn = json.loads((out / "synth.json").read_text())
    wins = [w for d in data.values() for w in d["windows"]]
    lag_ms = np.array(LAGS) * 50.0
    tl = 0.777 * np.array(CHIRP_LAGS)          # indoor loop period 777 us
    i250 = LAGS.index(5)
    V = dict(main="Poses (smoothed, regressed ts, calibrated)", raw_ts="Raw host timestamps", slam10="Raw SLAM 10 Hz poses",
             uncal="No lever / time-offset calibration", nocomp="No motion compensation")

    lines = ["| Curve | n scatterers | 50 ms | 250 ms | 500 ms |", "|---|---|---|---|---|"]
    def row(name, a):
        m, lo, hi = _q(a)
        cells = [f"{m[i]:.2f} [{lo[i]:.2f}, {hi[i]:.2f}]" for i in (0, i250, len(LAGS) - 1)]
        lines.append(f"| {name} | {len(a)} | " + " | ".join(cells) + " |")
    summary = {}
    for v, name in V.items():
        a = _per_scatterer(wins, v)
        row(name, a)
        summary[v] = _q(a)
    for v, name in (("gamma_pga", "+ autofocus: PGA common phase (leave-one-out)"), ("gamma_pos", "+ autofocus: per-frame 3-DoF position (leave-one-out)")):
        a = _per_scatterer(wins, "main", v)
        row(name, a)
        summary[v] = _q(a)
    for t, d in data.items():
        row(f"Poses, {t} only", _per_scatterer(d["windows"], "main"))
        row(f"+ 3-DoF autofocus, {t} only", _per_scatterer(d["windows"], "main", "gamma_pos"))
    rf = np.array([w["rigfixed"]["gamma"] for w in wins])
    row("Rig-fixed TX-RX coupling, no compensation (radar's own stability; n = windows)", rf)
    e, elo, ehi = _ext(wins)
    lines.append(f"| Extrapolation: fit on first 0.55 s, predict ahead (pooled, 95 % CI over windows) | {sum(len(w['main']['ext']) for w in wins)} | "
                 + " | ".join(f"{e[i]:.2f} [{elo[i]:.2f}, {ehi[i]:.2f}]" for i in (0, i250, len(LAGS) - 1)) + " |")
    for name in ("ideal", "decoherent"):
        g = np.array(syn[name]["gamma_median"])
        lines.append(f"| Synthetic, {name} (median of 6 targets) | 6 | {g[0]:.2f} | {g[i250]:.2f} | {g[-1]:.2f} |")
    for name in [k for k in syn if k.startswith("walk_")]:
        g = np.array(syn[name]["gamma_median"])
        lines.append(f"| Synthetic, pose random walk {syn[name]['step_sigma_mm']} mm/frame/axis | 6 | {g[0]:.2f} | {g[i250]:.2f} | {g[-1]:.2f} |")

    ch = np.array([c for w in wins for c in w["main"]["chirp"]])
    sch = np.array([c for w in wins for c in w["main"]["self_chirp"]])
    rch = np.array([w["rigfixed"]["chirp"] for w in wins])
    clines = ["| Within-frame lag | " + " | ".join(f"{x:.1f} ms" for x in tl) + " |", "|---" * (len(tl) + 1) + "|"]
    for name, a in (("Poses (window fit)", ch), ("Frame focused on itself (upper reference)", sch), ("Rig-fixed coupling", rch)):
        m, lo, hi = _q(a)
        clines.append(f"| {name} | " + " | ".join(f"{m[i]:.2f} [{lo[i]:.2f}, {hi[i]:.2f}]" for i in range(len(tl))) + " |")
    je = np.array([x for w in wins for x in w["main"]["JE"]])
    sje = np.array([x for w in wins for x in w["main"]["self_JE"]])

    g250 = summary["main"][0][i250]
    g250af = max(summary["gamma_pos"][0][i250], summary["gamma_pga"][0][i250])
    verdict = "PASS" if g250 >= 0.3 else "FAIL"
    verdict_af = "PASS" if g250af >= 0.3 else "FAIL"
    meta = dict(verdict=verdict, verdict_autofocus=verdict_af, g250=float(g250), g250_af=float(g250af),
                n_windows=len(wins), n_scatterers=int(len(_per_scatterer(wins, "main"))),
                JE_window_median=float(np.median(je)), JE_self_median=float(np.median(sje)),
                calib={t: d["calib"] for t, d in data.items()}, ts_fit={t: d["ts_fit"] for t, d in data.items()},
                windows={t: [w["i0"] for w in d["windows"]] for t, d in data.items()},
                speed={t: float(np.median([w["speed"] for w in d["windows"]])) for t, d in data.items()})
    text = "\n".join(lines) + "\n\n" + "\n".join(clines) + "\n\n```\n" + json.dumps(meta, indent=1) + "\n```\n"
    (out / "table.md").write_text(text)
    print(text)

    # ---- figure: two panels, shared y; lag on a log axis so within-frame chirp lags and frame lags share it
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": COL["ink2"], "axes.labelcolor": COL["ink"], "xtick.color": COL["ink2"],
                         "ytick.color": COL["ink2"], "axes.spines.top": False, "axes.spines.right": False})
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    floor = np.array(syn["decoherent"]["gamma_median"])
    for ax in axs:
        ax.set_xscale("log")
        ax.grid(True, color=COL["grid"], lw=0.6)
        ax.set_xlim(0.6, 560)
        ax.set_ylim(0, 1.05)
        ax.set_xlabel("lag (ms, log scale)")
        ax.fill_between(lag_ms, 0, floor, color="#d9d9d9", lw=0)
        ax.text(lag_ms[0] * 0.93, 0.02, "no-coherence floor\n(synthetic control) →", color=COL["ink2"], fontsize=7.5, va="bottom", ha="right")
        ax.axvline(250, color=COL["ink2"], lw=0.8, ls=":")
        ax.plot([250], [0.3], marker="D", color=COL["ink"], ms=6, zorder=5)
        ax.annotate("kill line: |γ| = 0.3 at 250 ms", (250, 0.3), (60, 0.42), fontsize=7.5, color=COL["ink"],
                    arrowprops=dict(arrowstyle="-", color=COL["ink2"], lw=0.6))
        ax.axvline(50, color=COL["grid"], lw=4, zorder=0)
        ax.text(50, 1.02, "frame period", fontsize=7, color=COL["ink2"], ha="center")

    def curve(ax, x, q, color, label, band=False, ls="-", marker="o"):
        m, lo, hi = q
        if band:
            ax.fill_between(x, lo, hi, color=color, alpha=0.18, lw=0)
        ax.plot(x, m, color=color, lw=2, ls=ls, marker=marker, ms=4, label=label)

    ax = axs[0]
    ax.set_title("Pose compensation only (median, IQR band)", fontsize=10, loc="left", color=COL["ink"])
    ax.set_ylabel("|γ| (static scatterer, pose-compensated)")
    curve(ax, tl, _q(ch), COL["blue"], None, band=True)
    curve(ax, lag_ms, summary["main"], COL["blue"], V["main"], band=True)
    curve(ax, lag_ms, summary["raw_ts"], COL["orange"], V["raw_ts"], ls="--", marker="s")
    curve(ax, lag_ms, summary["slam10"], COL["aqua"], V["slam10"], marker="^")
    curve(ax, lag_ms, summary["nocomp"], COL["ink2"], V["nocomp"], marker="x")
    ax.legend(loc="upper right", fontsize=7.5, frameon=False)

    ax = axs[1]
    ax.set_title("Autofocus and references", fontsize=10, loc="left", color=COL["ink"])
    curve(ax, lag_ms, summary["main"], COL["blue"], "Poses (as left)")
    curve(ax, lag_ms, summary["gamma_pga"], COL["orange"], "+ PGA common phase", marker="s")
    curve(ax, lag_ms, summary["gamma_pos"], COL["aqua"], "+ 3-DoF position autofocus", band=True, marker="^")
    curve(ax, tl, _q(sch), COL["yellow"], "Frame focused on itself (within-frame ceiling)", marker="v")
    curve(ax, np.concatenate([tl, lag_ms]), _q(np.concatenate([rch, rf], axis=1)), COL["ink"], "Rig-fixed coupling (radar's own phase)", ls="--", marker=".")
    ax.plot(lag_ms, syn["ideal"]["gamma_median"], color=COL["ink2"], lw=1, ls=":", label="Synthetic point, true pose")
    ax.legend(loc="center left", bbox_to_anchor=(0.0, 0.52), fontsize=7.5, frameon=False)
    fig.suptitle(f"I/Q-1M indoor ({', '.join(data)}): {meta['n_scatterers']} scatterers in {len(wins)} windows. "
                 f"Median |γ| at 250 ms = {g250:.2f} poses only, {g250af:.2f} with autofocus → {verdict}",
                 fontsize=10, x=0.01, ha="left", color=COL["ink"])
    fig.tight_layout()
    for path in (out / "coherence_vs_lag.png", REPO / "docs/explore/sar-coherence-assets/coherence_vs_lag.png"):
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150)
    if args.copy_table:
        (REPO / "docs/explore/sar-coherence-assets/table.md").write_text(text)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("trace")
    a.add_argument("--trace", required=True)
    a.add_argument("--windows", type=int, default=10)
    sub.add_parser("synth")
    r = sub.add_parser("report")
    r.add_argument("--copy-table", action="store_true", help="also write the table into docs/explore/sar-coherence-assets/")
    args = ap.parse_args()
    {"trace": cmd_trace, "synth": cmd_synth, "report": cmd_report}[args.cmd](args)


if __name__ == "__main__":
    main()
