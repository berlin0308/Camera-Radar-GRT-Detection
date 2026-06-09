"""CA-CFAR doppler-range mask generation for GRT radar training."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import fft


@dataclass(frozen=True)
class CFARConfig:
    """CA-CFAR parameters aligned with the GRT FFT training pipeline."""

    guard: int = 2
    train: int = 8
    threshold: float = 0.001
    min_range: int = 4
    iq_scale: float = 1e-3
    peak_window: int = 3


def iiqq_to_iq(iiqq: np.ndarray, scale: float) -> np.ndarray:
    """Convert IIQQ int16 to complex64 (matches IIQQtoIQ)."""
    shape = (*iiqq.shape[:-1], iiqq.shape[-1] // 2)
    iq = np.zeros(shape, dtype=np.complex64)
    iq[..., 0::2] = 1j * iiqq[..., 0::4] + iiqq[..., 2::4]
    iq[..., 1::2] = 1j * iiqq[..., 1::4] + iiqq[..., 3::4]
    return iq * scale


def fft_array_cube(iq_dtxr: np.ndarray) -> np.ndarray:
    """Virtual-aperture 4D FFT (matches FFTArray with pad=0, axes=[0,1,2,3])."""
    d, tx, rx, r = iq_dtxr.shape
    if tx != 3 or rx != 4:
        raise ValueError(f"Expected 3x4 antennas, got {iq_dtxr.shape}")

    iq_daer = np.zeros((d, 8, 2, r), dtype=np.complex64)
    iq_daer[:, 0:4, 0, :] = iq_dtxr[:, 0, :, :]
    iq_daer[:, 4:8, 0, :] = iq_dtxr[:, 2, :, :]
    iq_daer[:, 2:6, 1, :] = iq_dtxr[:, 1, :, :]

    daer = fft.fftn(iq_daer, axes=(0, 1, 2, 3))
    return fft.fftshift(daer, axes=(0, 1, 2))


def _alpha(train_total: int, threshold: float) -> float:
    """Map legacy threshold to CA-CFAR scale (same mapping as video_compat)."""
    pfa = np.exp(-100.0 * float(threshold))
    pfa = float(np.clip(pfa, 1e-6, 0.99))
    return train_total * (pfa ** (-1.0 / train_total) - 1.0)


def _ca_cfar_along_range(
    pwr: np.ndarray,
    guard: int,
    train: int,
    alpha: float,
) -> tuple[np.ndarray, np.ndarray]:
    """1D CA-CFAR along the trailing range axis.

    Args:
        pwr: power array with shape (..., R).

    Returns:
        det_mask: bool array, same shape as pwr.
        valid: bool array over range bins.
    """
    nr = pwr.shape[-1]
    train_total = 2 * train
    r = np.arange(nr)

    left_start = r - guard - train
    left_end = r - guard
    right_start = r + guard + 1
    right_end = r + guard + 1 + train
    valid = (left_start >= 0) & (right_end <= nr)

    csum = np.concatenate(
        [np.zeros((*pwr.shape[:-1], 1), dtype=pwr.dtype),
         np.cumsum(pwr, axis=-1)],
        axis=-1,
    )
    ls = np.clip(left_start, 0, nr)
    le = np.clip(left_end, 0, nr)
    rs = np.clip(right_start, 0, nr)
    re = np.clip(right_end, 0, nr)
    left_sum = np.take(csum, le, axis=-1) - np.take(csum, ls, axis=-1)
    right_sum = np.take(csum, re, axis=-1) - np.take(csum, rs, axis=-1)

    noise_mean = (left_sum + right_sum) / float(train_total)
    cfar_thr = noise_mean * alpha

    det = pwr > cfar_thr
    det &= valid
    return det, valid


def _local_max_3d(pwr: np.ndarray, window: int) -> np.ndarray:
    """Trailing 3D local-max filter over (A, E, R)."""
    from numpy.lib.stride_tricks import sliding_window_view

    if window < 3:
        return np.ones_like(pwr, dtype=bool)

    pad = window // 2
    padded = np.pad(
        pwr,
        ((0, 0), (pad, pad), (pad, pad), (pad, pad)),
        mode="constant",
        constant_values=-np.inf,
    )
    windows = sliding_window_view(padded, (window, window, window), axis=(1, 2, 3))
    local_max = windows.max(axis=(-1, -2, -3))
    return pwr >= local_max


def doppler_range_cfar_mask(
    iiqq: np.ndarray,
    cfg: CFARConfig | None = None,
) -> np.ndarray:
    """Build a sparse (D, R) bool mask from one IIQQ frame.

    Pipeline mirrors repr/cfar training transforms up to ComplexAmplitude:
    IIQQtoIQ -> FFTArray -> CA-CFAR in FFT power domain.
    """
    cfg = cfg or CFARConfig()
    iq = iiqq_to_iq(iiqq, scale=cfg.iq_scale)
    fft_cube = fft_array_cube(iq)
    pwr = (np.abs(fft_cube) ** 2).astype(np.float64)

    min_range = int(min(cfg.min_range, max(pwr.shape[-1] - 1, 0)))
    if min_range > 0:
        pwr = pwr[..., min_range:]

    alpha = _alpha(2 * cfg.train, cfg.threshold)
    det, _ = _ca_cfar_along_range(pwr, cfg.guard, cfg.train, alpha)
    det &= _local_max_3d(pwr, cfg.peak_window)

    # Collapse azimuth/elevation: any detection at (d,a,e,r) marks (d,r).
    mask_crop = det.any(axis=(1, 2))
    mask = np.zeros((pwr.shape[0], fft_cube.shape[-1]), dtype=np.uint8)
    mask[:, min_range:] = mask_crop.astype(np.uint8)
    return mask


def cfar_points_numpy(
    iq: np.ndarray,
    max_points: int = 256,
    threshold: float = 0.001,
) -> np.ndarray:
    """CA-CFAR point extraction matching video_compat.cfar_points (numpy).

    Args:
        iq: complex IQ cube (D, Tx, Rx, R) or (T, D, Tx, Rx, R).

    Returns:
        Float32 array (max_points, 4) with columns [rng, az, el, intensity].
        Unused rows are zero-padded.
    """
    x = np.asarray(iq, dtype=np.complex64)
    if x.ndim == 5:
        x = x[0]

    range_fft = fft.fft(x, axis=-1)
    az_bins = int(max(64, x.shape[1] * 16))
    el_bins = int(max(32, x.shape[2] * 8))
    spatial = fft.fftshift(
        fft.fftn(range_fft, s=(az_bins, el_bins), axes=(1, 2)),
        axes=(1, 2))
    pwr = np.abs(spatial) + 1e-6
    mag = np.log10(pwr)

    pwr = pwr.mean(axis=0)
    mag = mag.mean(axis=0)
    na, ne, nr = pwr.shape

    min_range = int(min(4, max(nr - 1, 0)))
    pwr = pwr[..., min_range:]
    mag = mag[..., min_range:]
    nr_eff = int(pwr.shape[-1])

    guard = 2
    train = 8
    train_total = 2 * train
    alpha = _alpha(train_total, threshold)

    det, valid = _ca_cfar_along_range(pwr, guard, train, alpha)
    det &= _local_max_3d_points(pwr, peak_window=3)
    det &= valid[np.newaxis, np.newaxis, :]

    det_vals = np.where(det, mag, -np.inf)
    flat_vals = det_vals.reshape(-1)
    order = np.argsort(flat_vals)[::-1]
    top_idx = order[:max_points]
    top_vals = flat_vals[top_idx]
    finite = np.isfinite(top_vals)
    top_idx = top_idx[finite]
    top_vals = top_vals[finite]
    k = len(top_idx)

    rr = top_idx % nr_eff
    tmp = top_idx // nr_eff
    ee = tmp % ne
    aa = tmp // ne
    rr = rr + min_range
    az = (aa.astype(np.float32) / max(na - 1, 1) - 0.5) * np.pi
    el = (ee.astype(np.float32) / max(ne - 1, 1) - 0.5) * (np.pi / 2)
    rng = rr.astype(np.float32)
    intensity = top_vals.astype(np.float32)

    out = np.zeros((max_points, 4), dtype=np.float32)
    if k == 0:
        return out
    n = min(k, max_points)
    out[:n, 0] = rng[:n]
    out[:n, 1] = az[:n]
    out[:n, 2] = el[:n]
    out[:n, 3] = intensity[:n]
    return out


def _local_max_3d_points(pwr: np.ndarray, peak_window: int = 3) -> np.ndarray:
    """3D local-max filter over (A, E, R) for point extraction."""
    if peak_window < 3:
        return np.ones_like(pwr, dtype=bool)
    from scipy.ndimage import maximum_filter

    local_max = maximum_filter(
        pwr, size=(peak_window, peak_window, peak_window),
        mode="constant", cval=-np.inf)
    return pwr >= local_max



def mask_stats(mask: np.ndarray) -> dict[str, float]:
    """Summarize sparsity for one (D, R) mask."""
    total = int(mask.size)
    active = int(mask.sum())
    return {
        "active_cells": active,
        "total_cells": total,
        "sparsity": 1.0 - (active / max(total, 1)),
        "active_fraction": active / max(total, 1),
    }
