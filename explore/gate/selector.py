"""Selectors between two finished columns from per-frame cues: single-threshold rule, L2 logistic regression, and the AUC of a cue. numpy + scipy only.

Convention: `y = 1` means "column A (C+R-GRT) is better on this frame"; a selector's `choose(X)` returns True where it picks A. Design: docs/designs/explore-classical-learned.md 3.4.
"""
import numpy as np
from scipy.optimize import minimize
from scipy.stats import rankdata

TIE = 1e-6          # |Chamfer difference| below this (m): no target, weight 0 in fitting


def target(cd_a: np.ndarray, cd_b: np.ndarray, higher_better: bool = False) -> tuple:
    """(y, w): y = 1 where A is better (lower Chamfer, or higher F with `higher_better`), w = 0 on ties else 1."""
    d = (cd_b - cd_a) if not higher_better else (cd_a - cd_b)
    return (d > 0).astype(np.float64), (np.abs(d) >= TIE).astype(np.float64)


def regret_weights(cd_a: np.ndarray, cd_b: np.ndarray, base: np.ndarray) -> np.ndarray:
    """Weights |difference| normalised to mean 1 over the frames that count (base > 0): minimising the weighted error is minimising the selected mean."""
    w = np.abs(cd_a - cd_b) * base
    m = w[base > 0].mean() if (base > 0).any() else 1.0
    return w / m if m > 0 else base


class Preproc:
    """Winsorise each column to its [lo, hi] training percentiles, then z-score with the training mean and standard deviation."""

    def __init__(self, lo: float = 0.5, hi: float = 99.5) -> None:
        self.lo, self.hi = lo, hi

    def fit(self, X: np.ndarray) -> "Preproc":
        self.a, self.b = np.percentile(X, [self.lo, self.hi], axis=0)
        Z = np.clip(X, self.a, self.b)
        self.mu, self.sd = Z.mean(0), Z.std(0)
        self.sd = np.where(self.sd > 0, self.sd, 1.0)
        return self

    def __call__(self, X: np.ndarray) -> np.ndarray:
        return (np.clip(X, self.a, self.b) - self.mu) / self.sd


def auc(score: np.ndarray, y: np.ndarray, w: np.ndarray | None = None) -> float:
    """Area under the ROC curve of `score` for `y` (ties get mid-ranks); frames with w == 0 are left out. nan if one class is missing."""
    if w is not None:
        keep = w > 0
        score, y = score[keep], y[keep]
    pos = y > 0.5
    n1, n0 = int(pos.sum()), int((~pos).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(score)
    return float((r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


class Logistic:
    """sklearn-style L2 logistic regression: minimise 0.5 |beta|^2 + C sum_i w_i logloss_i (intercept unpenalised, w normalised to mean 1 over w > 0), L-BFGS."""

    def __init__(self, C: float = 1.0, max_iter: int = 500) -> None:
        self.C, self.max_iter = C, max_iter

    def fit(self, X: np.ndarray, y: np.ndarray, w: np.ndarray | None = None) -> "Logistic":
        w = np.ones(len(y)) if w is None else np.asarray(w, np.float64)
        pos = w > 0
        w = w / w[pos].mean() if pos.any() else w
        A = np.hstack([X, np.ones((len(X), 1))])

        def fg(b):
            z = A @ b
            loss = np.logaddexp(0.0, z) - y * z
            g = A.T @ (w * (1 / (1 + np.exp(-z)) - y)) * self.C
            reg = b.copy()
            reg[-1] = 0.0
            return self.C * (w * loss).sum() + 0.5 * reg @ reg, g + reg

        r = minimize(fg, np.zeros(A.shape[1]), jac=True, method="L-BFGS-B", options={"maxiter": self.max_iter})
        self.beta, self.n_iter, self.converged = r.x, r.nit, bool(r.success)
        return self

    def proba(self, X: np.ndarray) -> np.ndarray:
        return 1 / (1 + np.exp(-(X @ self.beta[:-1] + self.beta[-1])))

    def choose(self, X: np.ndarray) -> np.ndarray:
        return self.proba(X) >= 0.5


class ThresholdRule:
    """One cue, one direction, one threshold among the 99 training percentiles (1..99), chosen to maximise the (weighted) training accuracy for `y`; with several columns,
    the column with the best training accuracy. Picks A when sign * (x - t) >= 0."""

    def __init__(self, names: list | None = None) -> None:
        self.names = names

    def fit(self, X: np.ndarray, y: np.ndarray, w: np.ndarray | None = None) -> "ThresholdRule":
        w = np.ones(len(y)) if w is None else np.asarray(w, np.float64)
        best = (-1.0, 0, 1, 0.0)
        for j in range(X.shape[1]):
            for t in np.unique(np.percentile(X[:, j], np.arange(1, 100))):
                for s in (1, -1):
                    pred = s * (X[:, j] - t) >= 0
                    acc = (w * (pred == (y > 0.5))).sum() / max(w.sum(), 1e-12)
                    if acc > best[0] + 1e-12:
                        best = (acc, j, s, float(t))
        self.train_acc, self.col, self.sign, self.thr = best
        return self

    def choose(self, X: np.ndarray) -> np.ndarray:
        return self.sign * (X[:, self.col] - self.thr) >= 0

    def describe(self) -> str:
        n = self.names[self.col] if self.names else f"col{self.col}"
        return f"{n} {'>=' if self.sign > 0 else '<='} {self.thr:.3f}"
