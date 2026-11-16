"""Train v5 extra 2, C+L and C+L+R (docs/designs/v5-extra-lidar.md section 2): sbev/train_v5.py's main(), the same code and recipe, with the column table,
the model (sbev.model_v5xl.SimpleBEVDetL), the dataset (sbev.data_v5xl.RowSetV5xl) and the recorded weight hashes (the v5 set plus V5XL_FILES) swapped in,
as sbev/train_v5x.py does for C+R-tok. Fold fifth only. Runs go to $V5_ROOT/v5x/runs/<column>_fifth_s<seed> (smoke: $V5_ROOT/v5x/smoke_runs).

  python -m sbev.train_v5xl --column c_l --fold fifth --seed 0
"""
import contextlib
import hashlib
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
COLUMNS_V5XL = {"c_l": ("C+L (LiDAR u_*)", "l"), "cl_r_grt": ("C+L+R-GRT (LiDAR u_*, GRT map)", "lgrt"),
                "cl_r_tok": ("C+L+R-tok (LiDAR u_*, GRT decoder tokens)", "ltok")}
RADAR_OF_KIND = {"l": "none", "lgrt": "grt", "ltok": "tok"}
V5XL_FILES = ["sbev/model_v5xl.py", "sbev/data_v5xl.py", "sbev/train_v5xl.py", "sbev/model_v5x.py", "sbev/data_v5x.py", "detect/rtok.py",
              "augment/lidar_corrupt.py"]


def weight_hashes_v5xl() -> dict:
    from sbev.common_v5 import weight_hashes_v5
    return {**weight_hashes_v5(), **{f: hashlib.sha256((REPO / f).read_bytes()).hexdigest() for f in V5XL_FILES}}


@contextlib.contextmanager
def v5xl_names():
    import sbev.data_v5 as D
    import sbev.model_v5 as M
    import sbev.train_v5 as T
    from sbev.common_v5 import COLUMNS_V5
    from sbev.data_v5xl import RowSetV5xl
    from sbev.model_v5xl import SimpleBEVDetL
    saved = (T.COLUMNS_V5, T.NC_DERIVED_V5, M.SimpleBEVDet, D.RowSetV5, D.model_kind_v5, T.weight_hashes_v5)
    base_model, base_kind = M.SimpleBEVDet, D.model_kind_v5
    T.COLUMNS_V5 = {**COLUMNS_V5, **COLUMNS_V5XL}
    T.NC_DERIVED_V5 = set(T.NC_DERIVED_V5) | set(COLUMNS_V5XL)
    M.SimpleBEVDet = lambda radar: SimpleBEVDetL(RADAR_OF_KIND[radar]) if radar in RADAR_OF_KIND else base_model(radar)
    D.RowSetV5 = RowSetV5xl
    D.model_kind_v5 = lambda kind: kind if kind in RADAR_OF_KIND else base_kind(kind)
    T.weight_hashes_v5 = weight_hashes_v5xl
    try:
        yield
    finally:
        T.COLUMNS_V5, T.NC_DERIVED_V5, M.SimpleBEVDet, D.RowSetV5, D.model_kind_v5, T.weight_hashes_v5 = saved


def main(argv: list | None = None) -> None:
    import sbev.train_v5 as T
    from sbev.train_v5x import v5x_root
    argv = list(sys.argv[1:] if argv is None else argv)
    opt = lambda k: argv[argv.index(k) + 1] if k in argv[:-1] else None      # noqa: E731
    if opt("--column") not in COLUMNS_V5XL:
        raise SystemExit(f"sbev.train_v5xl trains {sorted(COLUMNS_V5XL)} only")
    if opt("--fold") != "fifth":
        raise SystemExit("v5 extra 2 is pre-registered on fold fifth only")
    if "--run-root" not in argv:
        argv += ["--run-root", str(v5x_root() / ("smoke_runs" if "--smoke" in argv else "runs"))]
    with v5xl_names():
        sys.argv = ["sbev.train_v5xl", *argv]
        T.main()


if __name__ == "__main__":
    os.environ.setdefault("JAXTYPING_DISABLE", "1")
    main()
