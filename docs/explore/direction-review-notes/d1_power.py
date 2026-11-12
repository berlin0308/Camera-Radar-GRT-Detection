"""Outcome probabilities of v5 claim D1 under its own rule (analytic Monte Carlo, no data).
Assumptions (EXPLORATORY): per-fold estimate ~ Normal(true delta, h/1.96), CI = est +- h,
h = proxy half-widths from docs/v5-phase0.md (0.061 / 0.035 / 0.033); the two seeds on fifth share the
test-sampling error and differ by an extra seed term (sd_seed, unknown for AP; swept).
Ignores S0-S3 and the control rule (both can only move PASS/KILL toward NOT DECIDED)."""
import numpy as np
rng = np.random.default_rng(0)
H = np.array([0.061, 0.035, 0.033]); SD = H / 1.96; M = 0.05; N = 400_000
def run(delta, sd_seed, fold_sd=0.0):
    d = delta + rng.normal(0, fold_sd, (N, 3)) if fold_sd > 0 else np.full((N, 3), delta)
    e = d + rng.normal(0, SD, (N, 3))
    # training-seed noise: one draw per run; fifth has two seeds on the same test rows
    s = rng.normal(0, sd_seed, (N, 4)) if sd_seed > 0 else np.zeros((N, 4))
    f0, f1 = e[:, 0] + s[:, 0], e[:, 0] + s[:, 1]
    c, p = e[:, 1] + s[:, 2], e[:, 2] + s[:, 3]
    need = lambda x, h: x - h >= M
    good = lambda x, h: x + h < M
    PASS = need(f0, H[0]) & need(f1, H[0]) & need(c, H[1]) & need(p, H[2])
    KILL = good(f0, H[0]) & good(f1, H[0]) & good(c, H[1]) & good(p, H[2])
    return PASS.mean(), KILL.mean(), 1 - PASS.mean() - KILL.mean()
for sd_seed, fold_sd in [(0.0, 0.0), (0.02, 0.0), (0.02, 0.03)]:
    print(f"\nseed sd {sd_seed}, between-fold sd of the true delta {fold_sd}")
    print("true delta | P(PASS) | P(KILL, before controls) | P(NOT DECIDED)")
    for delta in [-0.10, -0.05, -0.02, 0.0, 0.02, 0.05, 0.08, 0.10, 0.12, 0.15, 0.20]:
        a, b, c = run(delta, sd_seed, fold_sd)
        print(f"  {delta:+.2f}    |  {a:5.3f}  |  {b:5.3f}  |  {c:5.3f}")
