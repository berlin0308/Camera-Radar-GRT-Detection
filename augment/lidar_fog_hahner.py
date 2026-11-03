# NOT FOR THE OSHKOSH DELIVERABLE: uses CC BY-NC 4.0 code (third_party/LiDAR_fog_sim)
"""Mismatched LiDAR weather simulator (implementation plan P2.4, 10/08): Hahner et al., ICCV 2021 fog simulation
(github.com/MartinHahner/LiDAR_fog_sim @ 1cb9e07, CC BY-NC 4.0, used unmodified from $CAPSTONE_ROOT/
third_party/LiDAR_fog_sim) applied to I/Q-1M range images, as a second, independent model of the medium next to
augment/lidar_weather.py. Research evaluation only (CLAUDE.md rule 11).

Their model, per LiDAR return at range r0 with intensity I: the hard target is attenuated, I' = round(I exp(-2 alpha r0));
the soft-target (fog) return of the same pulse peaks at a precomputed range r_fog(r0) with strength
I r0^2 (beta / beta_0) S(r0) (S = the pulse / overlap integral of Rasshofer et al.); if that beats I', the return moves
to r_fog, plus their range noise (variant "v4", noise = 10 m, the default of their viewer pointcloud_viewer.py; their
batch script also uses noise 10): r_fog + 10 Beta(2, 20) m, i.e. +0.9 m on average. Without it every moved return of a
frame lands at the same r_fog, a ring the LiDAR filter keeps (found 10/08 on the first export; superseded). Returns are
never dropped and beams without a target get no fog return (both unlike our simulator).
Intensity = the Ouster reflectivity channel `lidar/rfl` (their sensor reports raw intensity: a stated mismatch).
Their shipped integral tables stop at alpha = 0.2 / m, so `table(alpha)` computes ours with their own functions
(same settings as their "original" tables: n = 2000 samples over 0 .. 200 m, no pulse-peak shift; rows 0 .. 120 m in
0.1 m; checked against their shipped alpha 0.06 table).

  python augment/lidar_fog_hahner.py --tables 0.0782 0.1956 0.7824     # smoke S2-S4 (V = 50 / 20 / 5 m)
"""
import argparse
import pickle
import sys
import types
from functools import partial
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from iq1m_paths import FULL_DATA, THIRD_PARTY  # noqa: E402

HAHNER = THIRD_PARTY / "LiDAR_fog_sim"
TABLES = FULL_DATA / "cache/hahner_tables"
R_MAX, STEP = 120.0, 0.1
NOISE = 10.0  # m, their noise level; variant v4: additive range noise NOISE * Beta(2, 20) on every fog return


def _import_hahner():
    """theory.py imports PyQt5 / a Qt matplotlib backend for its GUI only: stub them; SciPy >= 1.14 renamed simps."""
    class _Stub:
        def __init__(self, *a, **k):
            pass
    for name in ("PyQt5", "PyQt5.QtGui", "PyQt5.QtCore", "PyQt5.QtWidgets", "matplotlib.backends.backend_qt5agg"):
        if name not in sys.modules:
            m = types.ModuleType(name)
            for attr in ("QMainWindow", "QLabel", "QSlider", "QPushButton", "QDesktopWidget", "QWidget", "Qt",
                         "QGridLayout", "QApplication", "FigureCanvas", "NavigationToolbar2QT"):
                setattr(m, attr, _Stub)
            m.__all__ = [a for a in dir(m) if not a.startswith("_")]
            sys.modules[name] = m
    import scipy.integrate
    if not hasattr(scipy.integrate, "simps"):
        scipy.integrate.simps = scipy.integrate.simpson
    sys.path.insert(0, str(HAHNER))
    import fog_simulation
    import theory
    return fog_simulation, theory


def _entry(alpha: float, r0: float) -> tuple[float, float]:
    """One row of their integral table (generate_integral_lookup_table.py, shift off): (r_fog, S)."""
    fs, th = _import_hahner()
    p = fs.ParameterSet(n=2000, r_range=200, alpha=alpha)  # their tables: n = n_steps = 10 x 200 m
    p.r_0 = round(r0, 2)
    x = np.linspace(0, p.r_range, p.n)
    y = [0.0 if R > p.r_0 else th.P_R_fog_soft(p, R) for R in x]
    k = int(np.argmax(y))
    return float(x[k]), float(y[k] / (p.c_a * p.p_0 * p.beta))


def table(alpha: float, jobs: int = 8) -> dict:
    path = TABLES / f"integral_0m_to_{R_MAX:g}m_step_{STEP:g}m_alpha_{alpha:g}.pickle"
    if path.exists():
        return pickle.load(open(path, "rb"))
    keys = [round(i * STEP, 1) for i in range(int(round(R_MAX / STEP)) + 1)]
    with Pool(jobs) as pool:
        rows = pool.map(partial(_entry, alpha), keys)
    out = dict(zip(keys, rows))
    TABLES.mkdir(parents=True, exist_ok=True)
    pickle.dump(out, open(path, "wb"))
    return out


class HahnerFog:
    """Callable like augment/lidar_weather.LidarWeather, plus the reflectivity image: (rng_mm, ts, rfl) -> rng_mm."""
    needs_rfl = True

    def __init__(self, alpha: float) -> None:
        fs, _ = _import_hahner()
        self.p = fs.ParameterSet(alpha=alpha)
        self.alpha = alpha
        t = table(alpha)
        self.keys = np.array(sorted(t))
        self.r_fog = np.array([t[k][0] for k in self.keys])
        self.s = np.array([t[k][1] for k in self.keys])

    def __call__(self, rng_mm: np.ndarray, timestamp: float, rfl: np.ndarray, noise: float = NOISE) -> np.ndarray:
        """Vectorised form of their P_R_fog_soft loop (noise variant v4, gain off: gain only rescales intensity):
        same table lookup, same comparison; the noise is seeded by the timestamp."""
        r0 = rng_mm.astype(np.float64) / 1000.0
        hit = r0 > 0
        intensity = rfl.astype(np.float64)
        hard = np.round(np.exp(-2 * self.alpha * r0) * intensity)
        idx = np.clip(np.rint(r0 / STEP).astype(int), 0, len(self.keys) - 1)  # their key = round(r0, 1), capped
        soft = np.minimum(self.s[idx] * intensity * r0**2 * self.p.beta / self.p.beta_0, 255)
        fog = hit & (soft > hard)
        out = rng_mm.copy()
        r = self.r_fog[idx[fog]]
        if noise > 0:
            r = r + noise * np.random.default_rng((int(timestamp * 1000) % (2**31), 17)).beta(2, 20, r.shape)
        out[fog] = np.rint(r * 1000.0).astype(rng_mm.dtype)
        return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--tables", type=float, nargs="+", help="alphas (1/m) to tabulate")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--check", action="store_true", help="compare our table code with their shipped alpha 0.06 table")
    args = ap.parse_args()
    if args.check:
        ref = pickle.load(open(HAHNER / "integral_lookup_tables/original/integral_0m_to_200m_stepsize_0.1m_tau_h_20ns_alpha_0.06.pickle", "rb"))
        for r0 in (0.5, 2.0, 5.0, 10.0, 30.0, 80.0):
            print(r0, "theirs", ref[r0], "ours", _entry(0.06, r0))
    for a in args.tables or []:
        print(a, len(table(a, args.jobs)), "rows")
