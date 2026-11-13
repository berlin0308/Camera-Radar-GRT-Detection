"""Which rows protocol v4 reads, per trace (docs/experiments.md "Protocol v4"). Row lists only; written to $V4/cache/rows/<tag>/<trace>.npy.

  train  union over the three development folds of the clean-split training and validation items' rows (every row of v3.1's guard, all under a clean scenario in v4),
         restricted to the traces any fold trains on
  test   every 4th GT row of each development test trace (the rows protocol v3.1 scores)
  clean_all   train + test rows of a trace: the rows whose CLEAN radar (CFAR) and clean camera image a v4 run can read

  python -m sbev.v4_rows            # writes the files and prints counts
"""
import json

import numpy as np

from fusion.dev_split import refuse_final
from iq1m_paths import DATA
from sbev.common import sb_root_v4
from scoreboard.defs import FOLD_LONG as _UNUSED, FOLDS

from sbev.common import FOLD_LONG  # noqa: E402
FOLD_NAMES = ["fifth", "central", "ptbreeze"]
STRIDE = 4


def test_rows(trace: str) -> np.ndarray:
    n = len(np.load(DATA / "cache/lidar_bev/clean" / trace / "ts.npy"))
    return np.arange(0, n, STRIDE)


def train_rows() -> dict:
    """{trace: rows} of the training and validation items of every development fold."""
    from fusion.token_adapter_scale import fold_items
    out = {}
    for fold in FOLD_NAMES:
        train, val, _ = fold_items(FOLD_LONG[fold])
        for t, r, _ in train + val:
            out.setdefault(t, set()).add(int(r))
    return {refuse_final(t)[0]: np.array(sorted(v)) for t, v in sorted(out.items())}


def fold_rows(fold: str) -> dict:
    """{trace: rows} of one fold's training and validation items."""
    from fusion.token_adapter_scale import fold_items
    train, val, _ = fold_items(FOLD_LONG[fold])
    out = {}
    for t, r, _ in train + val:
        out.setdefault(t, set()).add(int(r))
    return {t: np.array(sorted(v)) for t, v in sorted(out.items())}


def main() -> None:
    root = sb_root_v4() / "cache/rows"
    dev = sorted({t for ts in FOLDS.values() for t in ts})
    tr = train_rows()
    clean_all = {}
    for t in sorted(set(tr) | set(dev)):
        rows = np.union1d(tr.get(t, np.array([], int)), test_rows(t) if t in dev else np.array([], int))
        clean_all[t] = rows
    for tag, d in (("train", tr), ("test", {t: test_rows(t) for t in dev}), ("clean_all", clean_all)):
        for t, rows in d.items():
            f = root / tag / f"{t}.npy"
            f.parent.mkdir(parents=True, exist_ok=True)
            np.save(f, rows.astype(np.int64))
    summary = {tag: {"traces": len(d), "rows": int(sum(len(r) for r in d.values()))} for tag, d in (("train", tr), ("test", {t: test_rows(t) for t in dev}), ("clean_all", clean_all))}
    (root / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
