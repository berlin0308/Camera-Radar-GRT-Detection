"""Forwards of v5 robust (docs/designs/v5-robust-train.md section 6): sbev/forward_v5xl.py's main() unchanged, on a v5r run. Same rows, same inputs
(the formal test caches), pre-NMS detections only; output det/<column>/<row>/<trace>/det.npz with the v5r column name (c_l_v5r, cl_r_grt_v5r).
Refuses a run whose recorded weight hashes differ from sbev.v5r.weight_hashes_v5r(), exactly: sbev/v5x_equiv.py's audited equivalences map today's
hashes back to what the older v5x runs recorded, and a v5r run recorded today's hashes, so the comparison here has no replacements.

  python -m sbev.forward_v5r --column cl_r_grt_v5r --fold fifth --seed 0 --split test
"""
import contextlib
import os
import sys


@contextlib.contextmanager
def v5r_forward_names():
    import sbev.train_v5x as TX
    import sbev.train_v5xl as TL
    import sbev.v5x_equiv as EQ
    from sbev.v5r import COLUMNS_V5R, v5r_root, weight_hashes_v5r
    saved = (TL.COLUMNS_V5XL, TL.weight_hashes_v5xl, TX.v5x_root, EQ.check_weight_code)
    TL.COLUMNS_V5XL = {c: (label, kind) for c, (label, kind, _) in COLUMNS_V5R.items()}
    TL.weight_hashes_v5xl = weight_hashes_v5r
    TX.v5x_root = v5r_root                     # run root and smoke_det of forward_v5xl
    EQ.check_weight_code = check_exact
    try:
        yield
    finally:
        TL.COLUMNS_V5XL, TL.weight_hashes_v5xl, TX.v5x_root, EQ.check_weight_code = saved


def check_exact(recorded: dict, now: dict, what: str = "v5r") -> None:
    """SystemExit unless the recorded weight hashes equal the checkout's (no audited replacements)."""
    if recorded != now:
        raise SystemExit(f"v5r weight code differs from what trained this run: "
                         + str(sorted(k for k in set(recorded) | set(now) if recorded.get(k) != now.get(k))))


def main(argv: list | None = None) -> None:
    import sbev.forward_v5xl as F
    argv = list(sys.argv[1:] if argv is None else argv)
    with v5r_forward_names():
        F.main(argv)


if __name__ == "__main__":
    os.environ.setdefault("JAXTYPING_DISABLE", "1")
    main()
