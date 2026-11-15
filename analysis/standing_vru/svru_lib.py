"""Shared helpers of explore/standing-vru (CPU, dev folds only): load the match tables, operating points, block bootstrap, AP by stratum."""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from eval import det_score as S  # noqa: E402
from iq1m_paths import DATA  # noqa: E402

MN = DATA / "explore/model-next/tables"
TAB = DATA / "explore/standing-vru/tables"
FOLDS = ("fifth", "central", "ptbreeze")
B = 2000
NEAR = 10.0
EGO_BINS = [("ego<0.3", -1, 0.3), ("ego 0.3-1.2", 0.3, 1.2), ("ego>=1.2", 1.2, 99)]


def _blocks(df: pd.DataFrame) -> np.ndarray:
    """10 s block id per row (trace-specific), as analysis/model_next/report.load."""
    ts, out = {}, []
    for tr, row in zip(df.trace, df.row):
        if tr not in ts:
            ts[tr] = np.load(DATA / "cache/radar_bev/clean" / tr / "ts.npy")
        out.append(hash((tr, int(np.floor((ts[tr][row] - ts[tr][0]) / 10.0)))))
    return np.array(out)


def truths(fold: str) -> pd.DataFrame:
    """model-next's per-truth table for the fold (clean R-tok / R-map / R-logits columns, motion, ego speed, GRT map response, ...) + block id + stratum labels."""
    T = pd.read_pickle(MN / f"clean_{fold}_s0_truths.pkl")
    T["block"] = _blocks(T)
    T["near_vru"] = (T.group == "vru") & T.in_region & (T.range < NEAR)
    T["egobin"] = pd.cut(T.ego_v, [-1, 0.3, 1.2, 99], labels=[b[0] for b in EGO_BINS], right=False)
    return T


def col_tables(fold: str, col: str, row: str) -> dict | None:
    p = TAB / f"{fold}_{col}__{row}.pkl"
    return pd.read_pickle(p) if p.exists() else None


def attach(T: pd.DataFrame, fold: str, col: str, row: str, tag: str | None = None) -> bool:
    """Add {tag}_hit, {tag}_score, {tag}_cand (tag default col|row) from the stage-1 table."""
    d = col_tables(fold, col, row)
    if d is None:
        return False
    tag = tag or f"{col}|{row}"
    m = T[["trace", "row", "ti"]].merge(d["T"], on=["trace", "row", "ti"], how="left")
    assert len(m) == len(T) and m.hit.notna().all(), (fold, col, row)
    for k in ("hit", "score", "cand", "cand_raw"):
        T[f"{tag}_{k}"] = m[k].to_numpy()
    T[f"{tag}_hit"] = T[f"{tag}_hit"].astype(bool)
    return True


def rtok_tag(T: pd.DataFrame) -> None:
    """Copy the model-next R-tok columns under the same naming (rtok|clean_*)."""
    for k in ("hit", "score", "cand", "cand_raw"):
        T[f"rtok|clean_{k}"] = T[f"rtok_{k}"].to_numpy()
    T["rtok|clean_hit"] = T["rtok|clean_hit"].fillna(False).astype(bool)


def det_table(fold: str, col: str, row: str) -> pd.DataFrame:
    if col == "rtok":
        D = pd.read_pickle(MN / f"clean_{fold}_s0_dets.pkl")
        return D[D.kind == "rtok"]
    return col_tables(fold, col, row)["D"]


def op_threshold(D: pd.DataFrame, nframes: int, group: str = "vru", target: float = 0.1) -> float:
    """Lowest score whose false positives (fp + dup, all ranges) number <= target per frame (model-next report.op_thresholds)."""
    d = D[(D.group == group) & D.out.isin(["fp", "dup"])].score.sort_values(ascending=False).to_numpy()
    allow = int(target * nframes)
    return float(d[allow]) + 1e-9 if len(d) > allow else 0.0


class Boot:
    """Block bootstrap over 10 s blocks of one pooled table; weights drawn once (seed 0) so differences between columns are paired."""

    def __init__(self, T: pd.DataFrame, n_boot: int = B, seed: int = 0):
        self.codes, self.uniq = pd.factorize(T.block)
        nb = len(self.uniq)
        self.W = np.random.default_rng(seed).multinomial(nb, np.full(nb, 1 / nb), size=n_boot).astype(float)
        self.nb = nb

    def _sums(self, x: np.ndarray) -> np.ndarray:
        return np.bincount(self.codes, weights=x.astype(float), minlength=self.nb)

    def rate(self, hit: np.ndarray, mask: np.ndarray) -> tuple:
        """(rate, lo, hi, n) of hit among masked truths."""
        n = int(mask.sum())
        if n == 0:
            return (np.nan, np.nan, np.nan, 0)
        num, den = self._sums(hit & mask), self._sums(mask)
        r = (self.W @ num) / np.maximum(self.W @ den, 1e-9)
        return (float((hit & mask).sum() / n), *map(float, np.nanpercentile(r, [2.5, 97.5])), n)

    def diff(self, hit_a: np.ndarray, hit_b: np.ndarray, mask: np.ndarray) -> tuple:
        n = int(mask.sum())
        if n == 0:
            return (np.nan, np.nan, np.nan, 0)
        da, db, den = self._sums(hit_a & mask), self._sums(hit_b & mask), self._sums(mask)
        d = (self.W @ da - self.W @ db) / np.maximum(self.W @ den, 1e-9)
        return (float((hit_a & mask).sum() / n - (hit_b & mask).sum() / n), *map(float, np.nanpercentile(d, [2.5, 97.5])), n)


def fmt(t: tuple, ci: bool = True) -> str:
    if t[3] == 0:
        return "n/a"
    return f"{t[0]:.2f} [{t[1]:.2f}, {t[2]:.2f}]" if ci else f"{t[0]:.2f}"


def fmtd(t: tuple) -> str:
    if t[3] == 0:
        return "n/a"
    return f"{t[0]:+.2f} [{t[1]:+.2f}, {t[2]:+.2f}]"


def stratum_ap(T: pd.DataFrame, D: pd.DataFrame, tag: str, stratum: np.ndarray, near: float = NEAR) -> float:
    """Near-VRU AP restricted to a stratum of counted truths: a detection matched to a counted VRU outside the stratum is ignored (neither right nor wrong);
    false positives / duplicates are those of the whole frame set within `near` m. 101-point AP of eval/det_score (S.ap)."""
    d = D[D.group == "vru"]
    tp_idx = T.loc[stratum & T.near_vru.to_numpy() & T[f"{tag}_hit"].to_numpy(), ["trace", "row", "ti"]]
    tpm = d[d.out == "tp"].merge(tp_idx.rename(columns={"ti": "truth"}), on=["trace", "row", "truth"], how="inner")
    fp = d[d.out.isin(["fp", "dup"]) & (d.range < near)]
    sc = np.r_[tpm.score.to_numpy(), fp.score.to_numpy()]
    is_tp = np.r_[np.ones(len(tpm), bool), np.zeros(len(fp), bool)]
    o = np.argsort(-sc, kind="stable")
    return S.ap(sc[o], is_tp[o], float((stratum & T.near_vru.to_numpy()).sum()))
