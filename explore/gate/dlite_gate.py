"""EXPLORATORY D-lite gate (design section 11): experiment A's S-ii selector (logistic regression on the 8 radar cues), fitted on the folds central and ptbreeze (all 23 rows),
i.e. A's leave-one-fold-out model for fifth, as a probability per fifth test frame. Frozen: written once to <out>/dlite_gate.npz before any D-lite number; D-lite never fits it.

Needs SCOREBOARD_PROFILE=v31, SCOREBOARD_ROOT = the formal v4 store, IQ1M_DATA = the stride-4 root, and the cue table of experiment A (<OUT>/cue_table.npz). CPU only.

  python -m explore.gate.dlite_gate --out <dir>
"""
import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402

from explore.gate.analysis import FOLDS, IDX, Data, Fitted  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    D = Data()
    train = [(f, r) for f in FOLDS if f != "fifth" for r in D.rows]
    fit = Fitted("S-ii", D, train)
    print("S-ii fitted on central + ptbreeze:", fit.info, flush=True)
    out = {}
    for r in D.rows:
        X = D.X[("fifth", r)][:, [IDX[c] for c in fit.cols]]
        out[r] = fit.m.proba(fit.pre(X)).astype(np.float32)
        out[r + "|bit"] = fit.m.choose(fit.pre(X)).astype(np.uint8)
    a.out.mkdir(parents=True, exist_ok=True)
    np.savez(a.out / "dlite_gate.npz", **out)
    print("gate written; mean p per row:", {r: round(float(out[r].mean()), 2) for r in D.rows}, flush=True)


if __name__ == "__main__":
    main()
