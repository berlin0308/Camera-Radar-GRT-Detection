"""explore/sar-coherence, EXPLORATORY: the signal model, focus fit, coherence estimators and autofocus of the SAR coherence gate.

No data paths here (run.py reads the traces), so the synthetic checks run anywhere.

Model (TI AWR1843, TDM-MIMO, complex 1x ADC). For one chirp of TX m and RX q, a point at p gives the IF samples
    x_n = A exp(+j s 2 pi tau (f0 + S t_n)),   t_n = t_adc + n / fs,   tau = (|p - P_tx| + |p - P_rx|) / c
with s = +1 the carrier sign (checked on data in run.py). The matched filter at a hypothesised tau is
    y(tau) = sum_n w_n x_n exp(-j s 2 pi tau (f0 + S t_n)) = exp(-j s 2 pi tau f_c) X_c(S tau),
f_c = f0 + S t_mid the frequency at the middle ADC sample and X_c the windowed DTFT about the middle sample. X_c is read off
an 8x zero-padded FFT by linear interpolation (centred, so the spectrum is smooth near a peak). y is the per-chirp backprojection
value: range compression and carrier-phase compensation for the predicted round trip, in one step.

Per frame f and virtual channel (m, q) the coherent sum over the 64 chirp loops is z[f, ch]. Channel phase offsets are not
calibrated; every estimator below multiplies a channel only with itself (z[f, ch] z*[g, ch]), so the offsets cancel.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

C0 = 299_792_458.0
NFFT_OVERSAMPLE = 8


class Radar:
    """Chirp timing and array geometry from a trace's config.yaml `radar.args.radar` block."""

    def __init__(self, cfg: dict):
        r = cfg
        self.f0 = float(r["frequency"]) * 1e9
        self.S = float(r["freq_slope"]) * 1e12               # Hz/s
        self.fs = float(r["sample_rate"]) * 1e3              # complex samples/s
        self.n_samp = int(r["adc_samples"])
        self.n_loop = int(r["frame_length"])
        self.n_tx = int(r["num_tx"])
        self.n_rx = 4
        self.t_chirp = (float(r["idle_time"]) + float(r["ramp_end_time"])) * 1e-6   # one TX chirp
        self.t_loop = self.n_tx * self.t_chirp
        self.t_adc = float(r["adc_start_time"]) * 1e-6
        self.n_mid = (self.n_samp - 1) / 2
        self.t_mid = self.t_adc + self.n_mid / self.fs        # ADC window centre, from chirp start
        self.f_c = self.f0 + self.S * self.t_mid
        self.lam = C0 / self.f_c
        self.frame_period = float(r["frame_period"]) * 1e-3
        self.nfft = self.n_samp * NFFT_OVERSAMPLE
        self.range_res = C0 / (2 * self.S * self.n_samp / self.fs)

    def element_offsets(self, s_az: float = 1.0, s_el: float = 1.0):
        """TX [3, 3] and RX [4, 3] phase-centre offsets in the radar's FLU frame (x boresight, y left, z up).

        AWR1843Boost layout as xwr.rsp AWR1843Boost.mimo_virtual_array implies: RX at 0..3 x lam/2 along azimuth; TX0 at 0,
        TX2 at 4 x lam/2 (same row), TX1 at 2 x lam/2 and one row (lam/2) up. s_az / s_el: axis signs (checked on data)."""
        h = C0 / 77e9 / 2  # design half wavelength
        tx = np.array([[0, 0, 0], [0, s_az * 2 * h, s_el * h], [0, s_az * 4 * h, 0]], float)
        rx = np.array([[0, s_az * q * h, 0] for q in range(4)], float)
        return tx, rx


def iq_from_iiqq(raw: np.ndarray) -> np.ndarray:
    """int16 [..., 2n] IIQQ (xwr capture format) -> complex64 [..., n]. Same as xwr.rsp.iq_from_iiqq (numpy branch)."""
    raw = raw.astype(np.float32)
    out = np.empty(raw.shape[:-1] + (raw.shape[-1] // 2,), np.complex64)
    out[..., 0::2] = 1j * raw[..., 0::4] + raw[..., 2::4]
    out[..., 1::2] = 1j * raw[..., 1::4] + raw[..., 3::4]
    return out


def range_spectra(iq: np.ndarray, radar: Radar) -> np.ndarray:
    """complex IQ [..., n_samp] -> centred, 8x oversampled, Hann-windowed range spectra [..., nfft] (complex64)."""
    w = np.hanning(radar.n_samp + 2)[1:-1].astype(np.float32)
    w /= w.sum()
    X = np.fft.fft(iq * w, n=radar.nfft, axis=-1)
    k = np.arange(radar.nfft)  # beat frequencies are all positive (bin k <-> k fs / nfft), as GRT's range axis assumes
    return (X * np.exp(1j * 2 * np.pi * k * radar.n_mid / radar.nfft)).astype(np.complex64)


def chirp_times(frame_t: np.ndarray, radar: Radar, delta: float = 0.0) -> np.ndarray:
    """[F] frame start times -> [F, n_loop, n_tx] ADC-centre time of every chirp (TX chirps in index order within a loop)."""
    c = np.arange(radar.n_loop)[None, :, None] * radar.t_loop
    m = np.arange(radar.n_tx)[None, None, :] * radar.t_chirp
    return frame_t[:, None, None] + delta + c + m + radar.t_mid


def element_positions(pos_fn, rot_fn, t: np.ndarray, radar: Radar, lever=(0.0, 0.0, 0.0), s_az=1.0, s_el=1.0):
    """World positions of TX [F, L, T, 3] and RX [F, L, T, 4, 3] at chirp times t [F, L, T].

    pos_fn(t) -> [..., 3] rig position, rot_fn(t) -> [..., 3, 3] rig-to-world rotation. lever: radar origin in the rig frame."""
    tx_off, rx_off = radar.element_offsets(s_az, s_el)
    lever = np.asarray(lever, float)
    flat = t.reshape(-1)
    P = pos_fn(flat)
    R = rot_fn(flat)
    Ptx = P[:, None, :] + np.einsum("nij,kj->nki", R, lever + tx_off)          # [N, 3tx, 3]
    Prx = P[:, None, :] + np.einsum("nij,kj->nki", R, lever + rx_off)          # [N, 4rx, 3]
    F, L, T = t.shape
    idx_tx = np.arange(T)
    Ptx = Ptx.reshape(F, L, T, T, 3)[:, :, idx_tx, idx_tx, :]                  # the chirp's own TX
    Prx = Prx.reshape(F, L, T, 4, 3)
    return Ptx, Prx


class Segment:
    """Range spectra + element positions of F consecutive frames: everything the focus and coherence need."""

    def __init__(self, X: np.ndarray, Ptx: np.ndarray, Prx: np.ndarray, radar: Radar, carrier_sign: float = 1.0):
        self.X = X                      # [F, L, T, R, nfft]
        self.Ptx, self.Prx = Ptx, Prx   # [F, L, T, 3], [F, L, T, R, 3]
        self.radar = radar
        self.s = carrier_sign
        self.F = X.shape[0]
        self._flat = X.reshape(-1)
        self._base = (np.arange(np.prod(X.shape[:-1])) * X.shape[-1]).reshape(X.shape[:-1])

    def y(self, p: np.ndarray, frames=None) -> np.ndarray:
        """Backprojected per-chirp values for points p [K, 3] -> [K, F', L, T, R] (complex64)."""
        fr = slice(None) if frames is None else frames
        Ptx, Prx, base = self.Ptx[fr], self.Prx[fr], self._base[fr]
        p = np.asarray(p, float).reshape(-1, 3)
        dtx = np.linalg.norm(p[:, None, None, None, :] - Ptx[None], axis=-1)              # [K, F, L, T]
        drx = np.linalg.norm(p[:, None, None, None, None, :] - Prx[None], axis=-1)        # [K, F, L, T, R]
        tau = (dtx[..., None] + drx) / C0
        kf = self.radar.S * tau / self.radar.fs * self.radar.nfft
        k0 = np.floor(kf).astype(np.int64)
        a = (kf - k0).astype(np.float32)
        k0 = np.clip(k0, 0, self.radar.nfft - 2)
        flat = base[None] + k0
        v = (1 - a) * self._flat[flat] + a * self._flat[flat + 1]
        return v * np.exp(-1j * self.s * 2 * np.pi * self.radar.f_c * tau).astype(np.complex64)

    def z(self, p, frames=None) -> np.ndarray:
        """Per-frame, per-channel coherent sums over chirp loops: [K, F', T*R]."""
        y = self.y(p, frames)
        K, F = y.shape[:2]
        return y.sum(axis=2).reshape(K, F, -1)

    def focus(self, p, frames=None, chunk: int = 512) -> np.ndarray:
        """Focus J(p) = sum_ch |sum_{f, loop} y|^2 for p [K, 3] (channels incoherent, so offsets cancel)."""
        p = np.asarray(p, float).reshape(-1, 3)
        out = []
        for i in range(0, len(p), chunk):
            z = self.z(p[i:i + chunk], frames)
            out.append(np.sum(np.abs(z.sum(axis=1)) ** 2, axis=-1))
        return np.concatenate(out)

    def energy(self, p, frames=None) -> float:
        """Incoherent bound of J for one point: (frames x loops) x sum |y|^2. J / energy = coherent-gain fraction in (0, 1]."""
        y = self.y(p, frames)[0]
        n = y.shape[0] * y.shape[1]
        return float(n * np.sum(np.abs(y) ** 2))


def local_axes(p: np.ndarray, origin: np.ndarray):
    """LOS unit u (origin -> p), horizontal cross-range e1, and e2 = u x e1."""
    u = p - origin
    u = u / np.linalg.norm(u)
    e1 = np.cross([0.0, 0.0, 1.0], u)
    n = np.linalg.norm(e1)
    e1 = e1 / n if n > 1e-6 else np.array([0.0, 1.0, 0.0])
    e2 = np.cross(u, e1)
    return u, e1, e2


def fit_point(seg: Segment, p0: np.ndarray, frames: np.ndarray, origin: np.ndarray, grid_half=(0.0, 0.0, 0.0),
              grid_n=(1, 1, 1), nm_scale=0.005) -> np.ndarray:
    """Maximise J over p: a local grid (half widths along LOS, cross-range, elevation; metres) then Nelder-Mead."""
    u, e1, e2 = local_axes(p0, origin)
    axes = [np.linspace(-h, h, n) if n > 1 else np.zeros(1) for h, n in zip(grid_half, grid_n)]
    A, B, Cc = np.meshgrid(*axes, indexing="ij")
    cand = p0 + A.reshape(-1, 1) * u + B.reshape(-1, 1) * e1 + Cc.reshape(-1, 1) * e2
    J = seg.focus(cand, frames)
    best = cand[int(np.argmax(J))]
    basis = np.stack([u, e1, e2])

    def neg(x):
        return -float(seg.focus(best + x @ basis, frames)[0])

    simplex = np.vstack([np.zeros(3), np.eye(3) * nm_scale])
    res = minimize(neg, np.zeros(3), method="Nelder-Mead",
                   options=dict(initial_simplex=simplex, xatol=1e-4, fatol=1e-6 * max(1.0, -neg(np.zeros(3))), maxiter=300))
    return best + res.x @ basis


def grow_fit(seg: Segment, p0: np.ndarray, origin_fn, stops=(1, 3, 5, 11), last: int | None = None) -> dict:
    """Coarse-to-fine focus over a growing aperture that starts at frame 0: frames [0, n) for n in stops (+ the full window).

    The search box shrinks with the aperture (the focus lobe narrows as lambda R / 2B). Returns the fitted point after each
    stop. origin_fn(frames) -> rig position at the middle of those frames (sets LOS / cross-range axes)."""
    out = {}
    p = np.asarray(p0, float)
    lam = seg.radar.lam
    stops = list(stops) + ([last] if last else [])
    for i, n in enumerate(stops):
        fr = np.arange(n)
        org = origin_fn(fr)
        R = np.linalg.norm(p - org)
        base = 0.052 * n                                   # aperture ~ v * 50 ms * n at ~1 m/s
        lobe = lam * R / (2 * base)
        if i == 0:
            gh, gn = (0.03, 0.6 * R * np.deg2rad(20), 0.6 * R * np.deg2rad(15)), (7, 41, 15)
        else:
            gh, gn = (0.01, 3 * lobe, 3 * lobe), (5, 13, 7)
        p = fit_point(seg, p, fr, org, gh, gn, nm_scale=max(lobe / 4, 5e-4))
        out[n] = p.copy()
    return out


def coherence(z: np.ndarray, lag: int) -> float:
    """|gamma| between frames lag apart, pooled over frame pairs: z [F, ch]."""
    a, b = z[:-lag] if lag else z, z[lag:]
    num = np.abs(np.sum(a * np.conj(b)))
    den = np.sqrt(np.sum(np.abs(a) ** 2) * np.sum(np.abs(b) ** 2))
    return float(num / den) if den > 0 else np.nan


def coherence_pairs(z: np.ndarray, ref: int, lags) -> np.ndarray:
    """|gamma| between frame ref and frame ref + lag (one pair each), channels pooled: z [F, ch] -> [len(lags)]."""
    out = []
    for L in lags:
        a, b = z[ref], z[ref + L]
        out.append(np.abs(np.sum(a * np.conj(b))) / np.sqrt(np.sum(np.abs(a) ** 2) * np.sum(np.abs(b) ** 2)))
    return np.array(out)


def chirp_coherence(y: np.ndarray, lag: int) -> float:
    """Within-frame |gamma| between chirp loops lag apart: y [F, L, T, R] (pairs never cross a frame boundary)."""
    a, b = y[:, :-lag], y[:, lag:]
    num = np.abs(np.sum(a * np.conj(b)))
    den = np.sqrt(np.sum(np.abs(a) ** 2) * np.sum(np.abs(b) ** 2))
    return float(num / den)


def autofocus_pga(Z: list[np.ndarray], k: int) -> np.ndarray:
    """PGA-style common phase per frame from every scatterer but k (leave-one-out); returns Z[k] corrected.

    Phase gradient between neighbouring frames = arg sum_j sum_ch z_j[f] z_j*[f-1] (each scatterer normalised to unit rms),
    integrated over frames. Z: per-scatterer [F, ch]."""
    others = [z / np.sqrt(np.mean(np.abs(z) ** 2)) for j, z in enumerate(Z) if j != k]
    if not others:
        return Z[k]
    g = sum(np.sum(z[1:] * np.conj(z[:-1]), axis=1) for z in others)
    phi = np.concatenate([[0.0], np.cumsum(np.angle(g))])
    return Z[k] * np.exp(-1j * phi)[:, None]


def autofocus_pos(Z: list[np.ndarray], U: list[np.ndarray], k: int, lam: float, s: float = 1.0, ridge: float = 1e-2) -> np.ndarray:
    """Per-frame 3-DoF rig-position correction from every scatterer but k (leave-one-out); returns Z[k] corrected.

    A rig position error d_f moves the residual phase of scatterer j by -s (4 pi / lam) u_j . d_f. From the wrapped phase steps
    between neighbouring frames of the other scatterers, a weighted ridge least-squares gives the steps of d, integrated over
    frames, then applied to scatterer k with its own LOS. U: per-scatterer LOS units [F, 3]."""
    F = Z[k].shape[0]
    idx = [j for j in range(len(Z)) if j != k]
    if len(idx) < 3:
        return Z[k]
    d = np.zeros((F, 3))
    for f in range(1, F):
        rows, rhs, w = [], [], []
        for j in idx:
            c = np.sum(Z[j][f] * np.conj(Z[j][f - 1]))
            nrm = np.sqrt(np.sum(np.abs(Z[j][f]) ** 2) * np.sum(np.abs(Z[j][f - 1]) ** 2))
            if nrm <= 0:
                continue
            g = -s * 4 * np.pi / lam * 0.5 * (U[j][f] + U[j][f - 1])
            rows.append(g)
            rhs.append(np.angle(c))
            w.append(np.abs(c) / nrm)
        A, b, W = np.array(rows), np.array(rhs), np.array(w)
        AtW = A.T * W
        scale = np.trace(AtW @ A) / 3
        step = np.linalg.solve(AtW @ A + ridge * scale * np.eye(3), AtW @ b)
        d[f] = d[f - 1] + step
    gk = -s * 4 * np.pi / lam * U[k]
    return Z[k] * np.exp(-1j * np.sum(gk * d, axis=1))[:, None]


# ---------------------------------------------------------------- synthetic data (sanity checks)

def synth_iq(points: np.ndarray, amps: np.ndarray, Ptx: np.ndarray, Prx: np.ndarray, radar: Radar, snr_db: float = 30.0,
             frame_phase: np.ndarray | None = None, carrier_sign: float = 1.0, seed: int = 0) -> np.ndarray:
    """IF samples [F, L, T, R, n_samp] of point targets seen from element positions Ptx / Prx (the model in the docstring).

    frame_phase [F, n_points]: extra random phase per frame and target (the decoherent control). Noise per sample is set so
    that a single chirp's per-sample SNR of the weakest target is snr_db."""
    rng = np.random.default_rng(seed)
    n = np.arange(radar.n_samp)
    t_n = radar.t_adc + n / radar.fs
    out = np.zeros(Prx.shape[:-1] + (radar.n_samp,), np.complex64)
    for i, (p, a) in enumerate(zip(points, amps)):
        tau = (np.linalg.norm(p - Ptx, axis=-1)[..., None] + np.linalg.norm(p - Prx, axis=-1)) / C0   # [F, L, T, R]
        ph = carrier_sign * 2 * np.pi * tau[..., None] * (radar.f0 + radar.S * t_n)
        if frame_phase is not None:
            ph = ph + frame_phase[:, i][:, None, None, None, None]
        out += (a * np.exp(1j * ph)).astype(np.complex64)
    sigma = np.min(amps) / 10 ** (snr_db / 20)
    out += (sigma / np.sqrt(2) * (rng.standard_normal(out.shape) + 1j * rng.standard_normal(out.shape))).astype(np.complex64)
    return out
