"""Oracles and the share of the oracle gap a selector recovers (design 3.6). Pure numpy."""
import numpy as np


def frame_oracle(a: np.ndarray, b: np.ndarray, higher_better: bool = False) -> np.ndarray:
    """Per-frame best of two columns (min of Chamfer, max of F)."""
    return np.maximum(a, b) if higher_better else np.minimum(a, b)


def row_oracle_mean(mean_a: float, mean_b: float, higher_better: bool = False) -> float:
    """Per-row oracle: the better of the two columns' row means."""
    return max(mean_a, mean_b) if higher_better else min(mean_a, mean_b)


def select(a: np.ndarray, b: np.ndarray, choose_a: np.ndarray) -> np.ndarray:
    """Per-frame value of the selector: column A where `choose_a`, else B."""
    return np.where(choose_a, a, b)


def share_recovered(best_fixed, selector, oracle):
    """(B - S) / (B - O): 1 = the selector reaches the oracle, 0 = it is no better than the best fixed column, < 0 = worse. Chamfer-like (lower is better); for F pass negated
    values. nan when the oracle gap is zero. Works on scalars or on arrays of bootstrap draws."""
    gap = np.asarray(best_fixed, np.float64) - np.asarray(oracle, np.float64)
    out = np.where(np.abs(gap) > 1e-12, (np.asarray(best_fixed, np.float64) - np.asarray(selector, np.float64)) / np.where(np.abs(gap) > 1e-12, gap, 1.0), np.nan)
    return float(out) if out.ndim == 0 else out
