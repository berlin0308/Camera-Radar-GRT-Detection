"""First-order weather / dirt model for the radar, applied to raw I/Q before GRT (Rule 4).

Everything happens in the range domain of each chirp (FFT over fast time, modify, inverse FFT), so
GRT's own signal processing and the GRT checkpoint see a physically degraded *measurement*:

  1. Two-way path attenuation        A(r) = 10^(-2 * gamma * r / 20),  gamma = k R^alpha [dB/km]
     (ITU-R P.838-3 for rain; literature values for snow).
  2. Sensor-cover loss               a constant two-way loss in dB (water film / slush / mud on the
     radome), plus a random phase error per virtual channel for an uneven layer (persistent 10 s).
  3. Volume clutter from particles   complex Gaussian, white over slow time and channels (a
     simplification: drops fill the whole beam, and their radial speed spread, about 1 m/s from wind,
     turbulence and fall speed times sin(elevation), is a large part of the +-1.8 m/s span; real rain
     clutter centres on the static scene's Doppler [Sezgin et al. 2023], which white clutter makes
     optimistic for static occupancy), with power set by the radar equation relative to the thermal
     noise floor measured in the same frame:
        CNR(r) = Pt Gt Gr lambda^2 eta V(r) / ((4 pi)^3 r^4 k T B F),
        V(r)   = (pi / (8 ln 2)) r^2 theta_az theta_el dr,      eta = eta_a R^eta_b  [m^2 / m^3]
     so CNR falls as 1/r^2. Receiver noise is not attenuated: after scaling the echoes, the noise
     floor is restored.

Thermal noise power per range bin (`thermal_noise_floor`, protocol v3.2, 2026-11-07): Doppler FFT
over the chirps, then the 25th percentile of |Y|^2 / n_chirps over all Doppler bins, channels and
range bins 100-230 (8.7-20 m), divided by -ln(0.75) (the 25th percentile of an exponential
variable is -ln(0.75) times its mean). A static or slow scene fills only a few Doppler bins, so the
lower quartile is noise. Up to v3.1 the floor was the median of the 10% quietest bins of the mean
range profile mean(|X|^2); by Parseval that mean still holds the scene's energy spread over
Doppler, so it sat 1.7-3.1 dB above the thermal floor on I/Q-1M and made all clutter and the
restored noise that much too strong (a bug against this definition, not a tuning step; Notion
"Radar degradation audit vs sources", 2026-11-07).

Parameters and their sources live in configs/degradation.yaml (and docs/experiments.md).
Darkness does not change a radar measurement, so `night` uses the clean radar cache *by
construction*. Smoke is nearly transparent at 77 GHz (path attenuation only, no clutter).
"""
import os
from pathlib import Path

import numpy as np
import yaml

CONFIG = Path(os.environ.get("IQ1M_DEGRADATION_CONFIG", Path(__file__).resolve().parents[1] / "configs/degradation.yaml"))
K_B = 1.380649e-23


def load_config(path: Path = CONFIG) -> dict:
    return yaml.safe_load(open(path))


def clutter_to_noise(r: np.ndarray, eta: float, sys: dict, range_res: float) -> np.ndarray:
    """CNR(r) (linear) of volume clutter with reflectivity eta [1/m] in one range bin."""
    lam = sys["wavelength_m"]
    g = 10 ** (sys["gain_dbi"] / 10)
    pt = 1e-3 * 10 ** (sys["pt_dbm"] / 10)
    vol = np.pi / (8 * np.log(2)) * r**2 * np.radians(sys["az_bw_deg"]) * np.radians(
        sys["el_bw_deg"]) * range_res
    p_c = pt * g * g * lam**2 * eta * vol / ((4 * np.pi) ** 3 * r**4)
    p_n = K_B * 290.0 * sys["range_bin_bw_hz"] * 10 ** (sys["nf_db"] / 10)
    return p_c / p_n


NOISE_BINS = (100, 230)   # range bins (of 256) for the noise floor: 8.7-20 m, past the near-range
                          # leakage and before the decimation-filter roll-off at 21-22.4 m
NOISE_Q = 0.25            # percentile of |Y|^2 / n_chirps used, as a fraction


def thermal_noise_floor(x: np.ndarray) -> float:
    """Mean thermal noise power per range bin and chirp, E|X|^2, from range spectra x [..., chirps, tx, rx, n].

    Range bins NOISE_BINS are scaled with n (n = 256 in I/Q-1M). Deterministic: no random numbers.
    """
    n = x.shape[-1]
    lo, hi = NOISE_BINS[0] * n // 256, NOISE_BINS[1] * n // 256
    y = np.fft.fft(x[..., lo:hi], axis=-4)  # Doppler: unnormalised, so noise power grows by n_chirps
    py = np.abs(y) ** 2 / x.shape[-4]
    return float(np.quantile(py, NOISE_Q) / -np.log(1 - NOISE_Q))


def mean_profile_floor(x: np.ndarray) -> float:
    """The v3.1 estimator (median of the 10% quietest bins of the mean range profile); biased high by
    the scene energy. Kept only to measure that bias (tests, docs/experiments.md v3.2)."""
    n = x.shape[-1]
    p = np.mean(np.abs(x) ** 2, axis=tuple(range(x.ndim - 1)))
    return float(np.median(np.sort(p)[: max(4, n // 10)]))


class RadarDegradation:
    """condition in {rain, snow, smoke, mud}; level 1..4. Call with complex I/Q [..., chirps, tx, rx, n]."""

    def __init__(self, condition: str, level: int, config: dict | None = None) -> None:
        cfg = (config or load_config())["radar"]
        if condition not in cfg:
            raise ValueError(f"radar has no model for {condition!r} (clean by construction?)")
        c = cfg[condition]
        self.condition, self.level, self.sys = condition, level, cfg["system"]
        i = level - 1
        rate = c["rate_mm_h"][i] if "rate_mm_h" in c else 0.0
        self.gamma_db_km = c["k"] * rate ** c["alpha"] if "k" in c else 0.0
        if "gamma_db_km" in c:  # given directly (smoke)
            self.gamma_db_km = float(c["gamma_db_km"][i])
        self.eta = c["eta_a"] * rate ** c["eta_b"] if "eta_a" in c else 0.0
        self.cover_db = c["cover_two_way_db"][i]
        self.phase_deg = c["phase_error_deg"][i]
        self.period_s = cfg.get("cover_period_s", 10.0)

    def summary(self, range_res: float) -> dict:
        r = np.array([2.0, 5.0, 10.0, 20.0])
        return {"gamma_db_per_km": float(self.gamma_db_km), "eta_per_m": float(self.eta),
                "cover_two_way_db": float(self.cover_db), "phase_error_deg": float(self.phase_deg),
                "path_two_way_db_at_22m": float(2 * self.gamma_db_km * 22 / 1000),
                "cnr_db_at_2_5_10_20m": (10 * np.log10(np.maximum(clutter_to_noise(
                    r, self.eta, self.sys, range_res), 1e-30))).round(1).tolist()}

    def __call__(self, iq: np.ndarray, range_res: float, timestamp: float) -> np.ndarray:
        n = iq.shape[-1]
        x = np.fft.fft(iq.astype(np.complex64), axis=-1)  # range bin k <-> k * range_res
        r = np.maximum(np.arange(n) * range_res, range_res)
        p_noise = thermal_noise_floor(x)  # thermal noise power per bin, from this frame's range-Doppler map
        loss_db = 2 * self.gamma_db_km * r / 1000.0 + self.cover_db
        a = 10 ** (-loss_db / 20)
        x = x * a.astype(np.float32)
        # The receiver's own noise is not attenuated by the path or the cover: put back what the
        # scaling removed, so the noise floor stays where it was and only the echoes get weaker.
        var = p_noise * (1 - a**2)
        if self.eta > 0:  # volume clutter inside the cover: the full two-way cover loss (TX out and RX back)
            var = var + p_noise * clutter_to_noise(r, self.eta, self.sys, range_res) * 10 ** (
                -self.cover_db / 10)
        rng = np.random.default_rng((int(timestamp * 1000) % (2**31), self.level))
        noise = rng.standard_normal(x.shape, dtype=np.float32) + 1j * rng.standard_normal(
            x.shape, dtype=np.float32)
        x = x + noise * np.sqrt(var / 2).astype(np.float32)
        if self.phase_deg > 0:  # uneven layer: one phase error per (tx, rx), fixed for period_s
            seed = (int(np.floor(timestamp / self.period_s)) % (2**31), 7)
            err = np.random.default_rng(seed).normal(0, np.radians(self.phase_deg), iq.shape[-3:-1])
            x = x * np.exp(1j * err).astype(np.complex64)[..., None]
        return np.fft.ifft(x, axis=-1).astype(np.complex64)


def degradation_of(variant: str | None) -> "RadarDegradation | None":
    """`rain_s2` -> its degradation; None or `clean` -> no degradation."""
    if variant is None or variant == "clean":
        return None
    cond, level = variant.rsplit("_s", 1)
    return RadarDegradation(cond, int(level))


def degrade_frame(degradation: RadarDegradation, iq: np.ndarray, range_res: float, timestamp: float) -> np.ndarray:
    """One frame, with the range resolution as GRT's dataloader gives it (float32), so a non-GRT path (bev/cfar_to_bev.py) gets the same noise and attenuation as bev.radar_degraded."""
    return degradation(iq, float(np.float32(range_res)), float(timestamp))
