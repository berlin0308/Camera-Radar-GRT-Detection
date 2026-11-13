"""Pure functions of the radar reflection check (docs/explore/radar-reflection-check-prereg.md): ROI scores of a radar cube, ego-motion
compensation, the matched-pair AUC and its 10 s block bootstrap. numpy only."""
import numpy as np

N_DOP, N_AZ_BIN, N_RNG = 64, 8, 256
RES = 0.08737720774357578              # range bin (m)
HALF = 6                               # range window: +-6 bins = +-0.52 m
BG = 34                                # background: +-3 m


def v_axis(dres: float, nd: int = N_DOP) -> np.ndarray:
    """Doppler bin -> radial velocity (m/s); zero at bin nd/2 (fftshifted, as bev/radar_cube_stats.CENTRAL assumes)."""
    return (np.arange(nd) - nd // 2) * dres


def wrap(v, period: float):
    """Wrap into [-period/2, period/2)."""
    return (np.asarray(v) + period / 2) % period - period / 2


def az_bin(theta_deg: float) -> int:
    """GRT polar column (1024 over -90..90 deg) -> cube azimuth bin (128 columns each)."""
    col = int(round((theta_deg + 90.0) / 180.0 * 1023))
    return int(min(max(col // 128, 0), N_AZ_BIN - 1))


def az_bin_centre(b: int) -> float:
    return -90.0 + 22.5 * (b + 0.5)


def rng_bin(r: float) -> int:
    return int(min(max(round(r / RES), 0), N_RNG - 1))


def window(P: np.ndarray, abin: int, rbin: int, half: int = HALF, nbins: int = 1) -> np.ndarray:
    """P [64, 8, 256] -> [64, nr] ROI: azimuth bins abin +- (nbins // 2), range rbin +- half (clipped at the grid edge)."""
    lo, hi = max(rbin - half, 0), min(rbin + half + 1, N_RNG)
    a0, a1 = max(abin - nbins // 2, 0), min(abin + nbins // 2 + 1, N_AZ_BIN)
    return P[:, a0:a1, lo:hi].sum(1)


def v_static(v_ego: float, theta_deg: float, sigma: int) -> float:
    """Radial velocity of a static point at azimuth theta for forward ego speed v_ego, heading along the boresight."""
    return sigma * v_ego * float(np.cos(np.deg2rad(theta_deg)))


def tau(v_ego: float) -> float:
    return 0.5 + 0.1 * v_ego


def residual(vax: np.ndarray, vstat: float) -> np.ndarray:
    return wrap(vax - vstat, len(vax) * (vax[1] - vax[0]))


def s2_nonstatic(X: np.ndarray, vres: np.ndarray, thr: float) -> float:
    """Share of ROI power at |v_res| >= thr."""
    w = X.sum(1)
    tot = w.sum()
    return float(w[np.abs(vres) >= thr].sum() / tot) if tot > 0 else float("nan")


def s2_points(X: np.ndarray, P: np.ndarray, vres: np.ndarray, thr: float) -> float:
    """Post-hoc: S2 over the ROI's 'point' cells only (power > 10 x the frame median, as S4); NaN when there is none."""
    Y = np.where(X > 10.0 * np.median(P), X, 0.0)
    return s2_nonstatic(Y, vres, thr)


def s3_spread(X: np.ndarray, vres: np.ndarray) -> float:
    w = X.sum(1)
    tot = w.sum()
    if tot <= 0:
        return float("nan")
    m = (w * vres).sum() / tot
    return float(np.sqrt((w * (vres - m) ** 2).sum() / tot))


def s1_contrast(P: np.ndarray, abin: int, rbin: int, half: int = HALF) -> float:
    """dB: peak over the window of the Doppler-summed range profile of the azimuth bin, minus the median of that profile over +-3 m outside the window."""
    prof = P[:, abin, :].sum(0)
    lo, hi = max(rbin - half, 0), min(rbin + half + 1, N_RNG)
    blo, bhi = max(rbin - BG, 0), min(rbin + BG + 1, N_RNG)
    bg = np.concatenate([prof[blo:lo], prof[hi:bhi]])
    if len(bg) == 0 or np.median(bg) <= 0:
        return float("nan")
    return float(10 * np.log10(max(prof[lo:hi].max(), 1e-30) / np.median(bg)))


def s4_points(X: np.ndarray, P: np.ndarray) -> int:
    """ROI cells above 10 x the frame's median cube power (10 dB)."""
    return int((X > 10.0 * np.median(P)).sum())


def sign_votes(P: np.ndarray, v_ego: float, dres: float, sigma: int) -> float:
    """Label-free sign check: share of the power of ranges 2-20 m inside |v_res| < 1 m/s of the static line, azimuth by bin-centre."""
    vax = v_axis(dres)
    tot = ok = 0.0
    for b in range(N_AZ_BIN):
        res = np.abs(residual(vax, v_static(v_ego, az_bin_centre(b), sigma)))
        Q = P[:, b, 23:230].sum(1)
        tot += Q.sum()
        ok += Q[res < 1.0].sum()
    return ok / tot


def amp_scores(Pdc: np.ndarray, abin: int, rbin: int, r: float, base: np.ndarray | None = None, half: int = HALF) -> tuple:
    """Addendum 1 B. Pdc [64, 8, 256] DC-masked. Doppler-summed ROI power: S7 = peak (dB) + 40 log10 r, S8 = mean (dB) + 40 log10 r,
    S9 = peak (dB) minus the per-cell baseline `base` [8, 256] (Doppler-summed power, linear)."""
    lo, hi = max(rbin - half, 0), min(rbin + half + 1, N_RNG)
    roi = Pdc[:, abin, lo:hi].sum(0)
    pk, mn = float(roi.max()), float(roi.mean())
    db = lambda x: 10 * np.log10(max(x, 1e-30))
    s9 = db(pk) - db(float(base[abin, lo:hi].max())) if base is not None else float("nan")
    return db(pk) + 40 * np.log10(max(r, 0.1)), db(mn) + 40 * np.log10(max(r, 0.1)), s9


def pair_matrix(rng_n, tr_n, rng_p, tr_p, tol: float) -> np.ndarray:
    """Admissible (n, p) pairs: same trace and |range difference| <= tol."""
    return (np.asarray(tr_n)[:, None] == np.asarray(tr_p)[None, :]) & (np.abs(np.asarray(rng_n)[:, None] - np.asarray(rng_p)[None, :]) <= tol)


def pair_auc(sn, sp, A, wn=None, wp=None) -> float:
    """P(score_p > score_n) over admissible pairs, ties 0.5, optional box weights. NaN if no pair or a NaN score."""
    sn, sp = np.asarray(sn, float), np.asarray(sp, float)
    wn = np.ones(len(sn)) if wn is None else wn
    wp = np.ones(len(sp)) if wp is None else wp
    W = wn[:, None] * wp[None, :] * A
    tot = W.sum()
    if tot == 0:
        return float("nan")
    gt = (sp[None, :] > sn[:, None]) + 0.5 * (sp[None, :] == sn[:, None])
    return float((W * gt).sum() / tot)


def block_bootstrap_auc(sn, sp, A, blk_n, blk_p, n_boot: int = 2000, seed: int = 0) -> tuple:
    """(auc, lo, hi): 95 % percentile interval resampling 10 s blocks (both classes share the block draw)."""
    sn, sp = np.asarray(sn, float), np.asarray(sp, float)
    ok_n, ok_p = ~np.isnan(sn), ~np.isnan(sp)
    sn, sp, A = sn[ok_n], sp[ok_p], A[np.ix_(ok_n, ok_p)]
    blk_n, blk_p = np.asarray(blk_n)[ok_n], np.asarray(blk_p)[ok_p]
    est = pair_auc(sn, sp, A)
    blocks = np.unique(np.concatenate([blk_n, blk_p]))
    idx_n = {b: np.flatnonzero(blk_n == b) for b in blocks}
    idx_p = {b: np.flatnonzero(blk_p == b) for b in blocks}
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        draw = rng.choice(len(blocks), len(blocks))
        cnt = np.bincount(draw, minlength=len(blocks))
        wn, wp = np.zeros(len(sn)), np.zeros(len(sp))
        for k, c in enumerate(cnt):
            if c:
                wn[idx_n[blocks[k]]] = c
                wp[idx_p[blocks[k]]] = c
        v = pair_auc(sn, sp, A, wn, wp)
        if not np.isnan(v):
            vals.append(v)
    if not vals:
        return est, float("nan"), float("nan")
    return est, float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def dc_mask(P: np.ndarray) -> np.ndarray:
    """Zero Doppler bins 31-33: the cube has a narrow zero-Doppler line that does not follow ego speed (addendum 1 to the pre-registration)."""
    Q = P.copy()
    Q[N_DOP // 2 - 1:N_DOP // 2 + 2] = 0.0
    return Q


def logistic_fit(X: np.ndarray, y: np.ndarray, l2: float = 1.0, iters: int = 50) -> np.ndarray:
    """Ridge-penalised logistic regression by Newton steps; X is standardised by the caller. Returns [bias, w...]."""
    A = np.c_[np.ones(len(X)), X]
    w = np.zeros(A.shape[1])
    reg = l2 * np.eye(A.shape[1])
    reg[0, 0] = 0.0
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(A @ w).clip(-30, 30)))
        g = A.T @ (p - y) + reg @ w
        H = (A * (p * (1 - p))[:, None]).T @ A + reg + 1e-9 * np.eye(len(w))
        step = np.linalg.solve(H, g)
        w -= step
        if np.abs(step).max() < 1e-8:
            break
    return w


def logistic_cv_scores(X: np.ndarray, y: np.ndarray, groups, k: int = 5, seed: int = 0) -> np.ndarray:
    """Held-out logistic scores, folds grouped by `groups` (10 s blocks)."""
    groups = np.asarray(groups)
    ug = np.unique(groups)
    rng = np.random.default_rng(seed)
    fold = dict(zip(ug, rng.permutation(len(ug)) % k))
    f = np.array([fold[g] for g in groups])
    out = np.full(len(y), np.nan)
    for j in range(k):
        tr, te = f != j, f == j
        if te.sum() == 0 or len(np.unique(y[tr])) < 2:
            continue
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
        w = logistic_fit((X[tr] - mu) / sd, y[tr])
        out[te] = np.c_[np.ones(te.sum()), (X[te] - mu) / sd] @ w
    return out
