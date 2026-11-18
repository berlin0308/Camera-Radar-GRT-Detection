"""Train v5 robust, option C (docs/designs/v5-robust-train.md): sbev/train_v5.py's main(), the same code and recipe, run through sbev/train_v5xl.py's swaps (C+L's
and C+L+R-GRT's network and inputs), with the v5r dataset (sbev.v5r.rowset_class: degradation mixture + modality dropout), the v5r weight hashes and a
run config that records the draws. Fold fifth, seed 0. Runs go to $V5_ROOT/v5r/runs/<column>_fifth_s<seed> (smoke: $V5_ROOT/v5r/smoke_runs).

  python -m sbev.train_v5r --column c_l_v5r --fold fifth --seed 0
  python -m sbev.train_v5r --column cl_r_grt_v5r --fold fifth --seed 0 --smoke
"""
import contextlib
import os
import sys


@contextlib.contextmanager
def v5r_names(column: str, seed: int, smoke: bool):
    import fusion.dev_split as DS
    import sbev.data_v5 as D
    import sbev.train_v5 as T
    from sbev.train import ACCUM, MICRO, STEPS
    from sbev.v5r import COLUMNS_V5R, rowset_class, summary, train_items, weight_hashes_v5r
    label, kind, base = COLUMNS_V5R[column]
    n_items = len(train_items("fifth"))
    n_draws = (T.SMOKE_STEPS if smoke else STEPS) * MICRO * ACCUM
    saved = (T.COLUMNS_V5, T.NC_DERIVED_V5, D.RowSetV5, T.weight_hashes_v5, DS.write_run_config)
    write = DS.write_run_config

    def write_run_config(run_dir, train, val, test, **extra):
        extra["training"] = ("v5r option C: frames clean with p 0.25, else their assigned seen condition (rain / snow S1-S2, camera + LiDAR + radar); then "
                             "modality dropout p_md 0.5, one modality, uniform; train_v5's uniform draws")
        extra["v5r"] = {**summary(seed, n_items, n_draws, kind), "mirrors": base}
        return write(run_dir, train, val, test, **extra)

    T.COLUMNS_V5 = {**T.COLUMNS_V5, column: (label, kind)}
    T.NC_DERIVED_V5 = set(T.NC_DERIVED_V5) | {column}
    D.RowSetV5 = rowset_class(seed, n_items, n_draws)
    T.weight_hashes_v5 = weight_hashes_v5r
    DS.write_run_config = write_run_config
    try:
        yield
    finally:
        T.COLUMNS_V5, T.NC_DERIVED_V5, D.RowSetV5, T.weight_hashes_v5, DS.write_run_config = saved


def main(argv: list | None = None) -> None:
    import sbev.train_v5 as T
    from sbev.train_v5xl import v5xl_names
    from sbev.v5r import COLUMNS_V5R, v5r_root
    argv = list(sys.argv[1:] if argv is None else argv)
    opt = lambda k: argv[argv.index(k) + 1] if k in argv[:-1] else None      # noqa: E731
    col = opt("--column")
    if col not in COLUMNS_V5R:
        raise SystemExit(f"sbev.train_v5r trains {sorted(COLUMNS_V5R)} only")
    if opt("--fold") != "fifth":
        raise SystemExit("v5r is pre-registered on fold fifth only")
    seed = int(opt("--seed") or 0)
    if seed != 0:
        raise SystemExit("v5r is pre-registered on seed 0 only")
    if "--run-root" not in argv:
        argv += ["--run-root", str(v5r_root() / ("smoke_runs" if "--smoke" in argv else "runs"))]
    with v5xl_names(), v5r_names(col, seed, "--smoke" in argv):
        sys.argv = ["sbev.train_v5r", *argv]
        T.main()


if __name__ == "__main__":
    os.environ.setdefault("JAXTYPING_DISABLE", "1")
    main()
