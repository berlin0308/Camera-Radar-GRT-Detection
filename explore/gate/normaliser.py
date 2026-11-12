"""EXPLORATORY: radar protocol v3.2's rain split into its components, and test-time noise-floor normalisers (numpy only, so GRT's and CFAR's envs both import it).

augment.radar_degrade.RadarDegradation.__call__ does, in the range domain of each chirp (x = FFT over fast time):
  path     two-way path attenuation 10^(-2 gamma r / 20), gamma = k R^alpha dB/km
  cover    a constant two-way radome-film loss (cover_two_way_db)
           (both attenuations put the removed thermal noise back, p_noise (1 - a^2), so the noise floor stays where it was and only echoes get weaker)
  clutter  white complex Gaussian volume clutter, power p_noise * CNR(r) * 10^(-cover / 10): CNR from the radar equation (falls as 1 / r^2),
           seen through the full two-way cover loss
  phase    one random phase error per virtual channel (tx, rx), fixed for 10 s
PartialDegradation keeps any subset. With every component it is RadarDegradation exactly (same arithmetic, same random draws); "clutter" alone keeps the
cover factor on the clutter power, i.e. the clutter as it enters the full model, so the components are the full model's own pieces.

Normaliser (applied to the range spectra after the degradation, before GRT's own processing), each scaling to a reference measured on clean *validation*
frames only (explore/rain_mechanism.py ref):
  frame   one gain per frame: thermal noise floor (augment.radar_degrade.thermal_noise_floor) -> the clean median
  bin     one gain per range bin: the same estimator per range bin -> the clean median profile (whitens the 1 / r^2 clutter, CFAR-like)
  signal  one gain per frame: the 99th percentile of |x|^2 over range bins 5-229 (the strong echoes) -> the clean median (undoes the attenuation)
"""
import numpy as np

from augment.radar_degrade import NOISE_Q, RadarDegradation, clutter_to_noise, thermal_noise_floor

COMPONENTS = ("path", "cover", "clutter", "phase")
NORMS = ("frame", "bin", "signal")
SIG_BINS, SIG_Q = (5, 230), 0.99


class PartialDegradation(RadarDegradation):
    def __init__(self, condition: str, level: int, keep=COMPONENTS) -> None:
        super().__init__(condition, level)
        bad = set(keep) - set(COMPONENTS)
        assert not bad, bad
        self.keep = tuple(keep)

    def __call__(self, iq: np.ndarray, range_res: float, timestamp: float) -> np.ndarray:
        """RadarDegradation.__call__ (augment/radar_degrade.py, protocol v3.2) with each component switchable."""
        n = iq.shape[-1]
        x = np.fft.fft(iq.astype(np.complex64), axis=-1)
        r = np.maximum(np.arange(n) * range_res, range_res)
        p_noise = thermal_noise_floor(x)
        loss_db = (2 * self.gamma_db_km * r / 1000.0 if "path" in self.keep else 0.0 * r) + (self.cover_db if "cover" in self.keep else 0.0)
        a = 10 ** (-loss_db / 20)
        x = x * a.astype(np.float32)
        var = p_noise * (1 - a**2)
        if self.eta > 0 and "clutter" in self.keep:
            var = var + p_noise * clutter_to_noise(r, self.eta, self.sys, range_res) * 10 ** (-self.cover_db / 10)
        rng = np.random.default_rng((int(timestamp * 1000) % (2**31), self.level))
        noise = rng.standard_normal(x.shape, dtype=np.float32) + 1j * rng.standard_normal(x.shape, dtype=np.float32)
        x = x + noise * np.sqrt(var / 2).astype(np.float32)
        if self.phase_deg > 0 and "phase" in self.keep:
            seed = (int(np.floor(timestamp / self.period_s)) % (2**31), 7)
            err = np.random.default_rng(seed).normal(0, np.radians(self.phase_deg), iq.shape[-3:-1])
            x = x * np.exp(1j * err).astype(np.complex64)[..., None]
        return np.fft.ifft(x, axis=-1).astype(np.complex64)


def floor_profile(x: np.ndarray) -> np.ndarray:
    """Thermal noise power per range bin [n] from range spectra x [chirps, tx, rx, n]: thermal_noise_floor's estimator (Doppler FFT, lower quartile / -ln 0.75) per bin."""
    y = np.fft.fft(x, axis=-4)
    py = (np.abs(y) ** 2 / x.shape[-4]).reshape(-1, x.shape[-1])
    return np.quantile(py, NOISE_Q, axis=0) / -np.log(1 - NOISE_Q)


def signal_level(x: np.ndarray) -> float:
    return float(np.quantile(np.abs(x[..., SIG_BINS[0]:SIG_BINS[1]]) ** 2, SIG_Q))


def stats(iq: np.ndarray) -> dict:
    """The three normalisers' statistics of one frame of complex I/Q [chirps, tx, rx, n]."""
    x = np.fft.fft(iq.astype(np.complex64), axis=-1)
    return {"floor": thermal_noise_floor(x), "floor_bin": floor_profile(x), "signal": signal_level(x)}


class Normaliser:
    def __init__(self, form: str, ref: dict) -> None:
        assert form in NORMS, form
        self.form, self.ref = form, ref

    def gain(self, x: np.ndarray) -> np.ndarray:
        if self.form == "frame":
            return np.sqrt(self.ref["floor"] / thermal_noise_floor(x))
        if self.form == "bin":
            return np.sqrt(self.ref["floor_bin"] / floor_profile(x))
        return np.sqrt(self.ref["signal"] / signal_level(x))

    def __call__(self, iq: np.ndarray) -> np.ndarray:
        x = np.fft.fft(iq.astype(np.complex64), axis=-1)
        g = np.asarray(self.gain(x), np.float32)
        return np.fft.ifft(x * g, axis=-1).astype(np.complex64)


def load_ref(path) -> dict:
    z = np.load(path)
    return {"floor": float(z["floor"]), "floor_bin": z["floor_bin"].astype(np.float64), "signal": float(z["signal"])}
