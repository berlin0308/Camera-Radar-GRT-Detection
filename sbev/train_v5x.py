"""Train v5 extra 1, C+R-tok (docs/designs/v5-extra-rtok.md section 2): sbev/train_v5.py's main(), the same code and the same recipe, with three names swapped in.

  column   cr_tok ("C+R-tok", radar kind "tok") added to train_v5's column table (COLUMNS_V5 itself is not edited)
  model    sbev.model_v5x.SimpleBEVDetTok for kind "tok" (the released init loads into model.net as for every v5 column; the adapter is outside net)
  data     sbev.data_v5x.RowSetV5x (RowSetV5 with token sources)
  hashes   the recorded weight hashes are weight_hashes_v5() plus the v5x files (V5X_FILES), so a resume or a forward refuses if either set changed
Everything else (draws, flips, optimiser, schedule, accumulation, bf16, checkpoints, validation log) is train_v5.main unchanged. Runs go to
$V5_ROOT/v5x/runs/<column>_<fold>_s<seed> (smoke: $V5_ROOT/v5x/smoke_runs) unless --run-root says otherwise. Fold fifth only (the addendum's scope).

  python -m sbev.train_v5x --column cr_tok --fold fifth --seed 0
  python -m sbev.train_v5x --column cr_tok --fold fifth --smoke         # 3 steps: crash test and speed; numbers not read
"""
import contextlib
import hashlib
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
COLUMNS_V5X = {"cr_tok": ("C+R-tok (GRT occ2d decoder tokens, 1 frame)", "tok")}
V5X_FILES = ["sbev/model_v5x.py", "sbev/data_v5x.py", "sbev/train_v5x.py", "detect/rtok.py"]      # detect/rtok.py: depth_to_space and GRT's unpatch


def weight_hashes_v5x() -> dict:
    from sbev.common_v5 import weight_hashes_v5
    return {**weight_hashes_v5(), **{f: hashlib.sha256((REPO / f).read_bytes()).hexdigest() for f in V5X_FILES}}


def v5x_root() -> Path:
    from sbev.common_v5 import sb_root_v5
    return sb_root_v5() / "v5x"


@contextlib.contextmanager
def v5x_names():
    """Swap the column table, the model, the dataset and the hashes into train_v5 / forward_v5 for the duration; restored afterwards."""
    import sbev.data_v5 as D
    import sbev.model_v5 as M
    import sbev.train_v5 as T
    from sbev.common_v5 import COLUMNS_V5
    from sbev.data_v5x import RowSetV5x
    from sbev.model_v5x import SimpleBEVDetTok
    saved = (T.COLUMNS_V5, T.NC_DERIVED_V5, M.SimpleBEVDet, D.RowSetV5, D.model_kind_v5, T.weight_hashes_v5)
    base_model, base_kind = M.SimpleBEVDet, D.model_kind_v5

    def model(radar):
        return SimpleBEVDetTok() if radar == "tok" else base_model(radar)

    T.COLUMNS_V5 = {**COLUMNS_V5, **COLUMNS_V5X}
    T.NC_DERIVED_V5 = set(T.NC_DERIVED_V5) | set(COLUMNS_V5X)      # starts from the nuScenes camera encoder, as every v5 column
    M.SimpleBEVDet = model
    D.RowSetV5 = RowSetV5x
    D.model_kind_v5 = lambda kind: "tok" if kind == "tok" else base_kind(kind)
    T.weight_hashes_v5 = weight_hashes_v5x
    try:
        yield
    finally:
        T.COLUMNS_V5, T.NC_DERIVED_V5, M.SimpleBEVDet, D.RowSetV5, D.model_kind_v5, T.weight_hashes_v5 = saved


def main(argv: list | None = None) -> None:
    import sbev.train_v5 as T
    argv = list(sys.argv[1:] if argv is None else argv)
    opt = lambda k: argv[argv.index(k) + 1] if k in argv[:-1] else None      # noqa: E731
    if opt("--column") not in COLUMNS_V5X:
        raise SystemExit(f"sbev.train_v5x trains {sorted(COLUMNS_V5X)} only; use sbev.train_v5 for the registered columns")
    if opt("--fold") != "fifth":
        raise SystemExit("v5 extra 1 is pre-registered on fold fifth only")
    if "--run-root" not in argv:
        argv += ["--run-root", str(v5x_root() / ("smoke_runs" if "--smoke" in argv else "runs"))]
    with v5x_names():
        sys.argv = ["sbev.train_v5x", *argv]
        T.main()


if __name__ == "__main__":
    os.environ.setdefault("JAXTYPING_DISABLE", "1")
    main()
