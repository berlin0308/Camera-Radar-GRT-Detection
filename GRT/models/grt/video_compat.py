"""Compatibility helpers for video.py (roverp API removed in 0.3.x)."""

from __future__ import annotations

from einops import rearrange
import jax
from jax import lax
from jax import numpy as jnp


def doppler_range_azimuth_elevation(iq):
    """Approximate DRAE tensor from IQ using spatial FFT over antennas."""
    x = jnp.asarray(iq)
    if x.ndim == 5:
        x = x[0]
    range_fft = jnp.fft.fft(x, axis=-1)
    az_bins = int(max(8, x.shape[1] * 2))
    el_bins = int(max(8, x.shape[2] * 2))
    spatial = jnp.fft.fftshift(
        jnp.fft.fftn(range_fft, s=(az_bins, el_bins), axes=(1, 2)),
        axes=(1, 2))
    power = jnp.log10(jnp.abs(spatial) + 1e-6)
    return rearrange(power, "d a e r -> d r a e")


def cfar_points(iq, max_points: int = 256, threshold: float = 0.001):
    """CA-CFAR-style point extraction in range/azimuth/elevation."""
    x = jnp.asarray(iq)
    if x.ndim == 5:
        x = x[0]

    # 1) Build a higher-resolution angular spectrum.
    range_fft = jnp.fft.fft(x, axis=-1)
    az_bins = int(max(64, x.shape[1] * 16))
    el_bins = int(max(32, x.shape[2] * 8))
    spatial = jnp.fft.fftshift(
        jnp.fft.fftn(range_fft, s=(az_bins, el_bins), axes=(1, 2)),
        axes=(1, 2))
    pwr = jnp.abs(spatial) + 1e-6
    mag = jnp.log10(pwr)

    # 2) Collapse doppler: (d, a, e, r) -> (a, e, r)
    pwr = pwr.mean(axis=0)
    mag = mag.mean(axis=0)
    na, ne, nr = pwr.shape

    # Suppress near-field/DC-dominated bins.
    min_range = int(min(4, max(nr - 1, 0)))
    pwr = pwr[..., min_range:]
    mag = mag[..., min_range:]
    nr_eff = int(pwr.shape[-1])

    # 3) 1D CA-CFAR along range for each (a,e).
    guard = 2
    train = 8
    train_total = 2 * train
    r = jnp.arange(nr_eff)

    left_start = r - guard - train
    left_end = r - guard
    right_start = r + guard + 1
    right_end = r + guard + train + 1

    valid = (left_start >= 0) & (right_end <= nr_eff)

    csum = jnp.pad(jnp.cumsum(pwr, axis=-1), ((0, 0), (0, 0), (1, 0)))
    left_sum = csum[..., jnp.clip(left_end, 0, nr_eff)] - csum[..., jnp.clip(left_start, 0, nr_eff)]
    right_sum = csum[..., jnp.clip(right_end, 0, nr_eff)] - csum[..., jnp.clip(right_start, 0, nr_eff)]
    noise_mean = (left_sum + right_sum) / float(train_total)

    # Map legacy `cfar_threshold` into a CA-CFAR false-alarm probability.
    pfa = jnp.exp(-100.0 * jnp.asarray(threshold, dtype=jnp.float32))
    pfa = jnp.clip(pfa, 1e-6, 0.99)
    alpha = train_total * (pfa ** (-1.0 / train_total) - 1.0)
    cfar_threshold = noise_mean * alpha

    local_max = lax.reduce_window(
        pwr, -jnp.inf, lax.max,
        window_dimensions=(3, 3, 3),
        window_strides=(1, 1, 1),
        padding=((1, 1), (1, 1), (1, 1)))
    is_peak = pwr >= local_max

    det_mask = (pwr > cfar_threshold) & is_peak & valid[None, None, :]
    det_vals = jnp.where(det_mask, mag, -jnp.inf)

    # 4) Global top-K detections.
    flat_vals = det_vals.reshape(-1)
    k = int(min(max_points, flat_vals.shape[0]))
    top_vals, top_idx = lax.top_k(flat_vals, k)
    keep = jnp.isfinite(top_vals)

    rr = top_idx % nr_eff
    tmp = top_idx // nr_eff
    ee = tmp % ne
    aa = tmp // ne

    rr = jnp.where(keep, rr + min_range, 0)
    ee = jnp.where(keep, ee, 0)
    aa = jnp.where(keep, aa, 0)
    intensity = jnp.where(keep, top_vals, 0.0).astype(jnp.float32)

    az = (
        aa.astype(jnp.float32) / jnp.maximum(na - 1, 1) - 0.5
    ) * jnp.pi
    el = (
        ee.astype(jnp.float32) / jnp.maximum(ne - 1, 1) - 0.5
    ) * (jnp.pi / 2)
    rng = rr.astype(jnp.float32)
    return rng, az, el, intensity


class CFARProcessing:
    """Compatibility wrapper matching roverp.CFARProcessing interface."""

    def __init__(
        self, _sample, max_points: int = 256, cfar_threshold: float = 0.001
    ) -> None:
        self.max_points = int(max_points)
        self.cfar_threshold = float(cfar_threshold)

    def __call__(self, iq_batch):
        x = jnp.asarray(iq_batch)
        if x.ndim == 4:
            x = x[None, ...]
        return jax.vmap(
            lambda iq: cfar_points(
                iq, max_points=self.max_points,
                threshold=self.cfar_threshold))(x)
