"""Rate and budget guard of the v5r trainings (docs/designs/v5-robust-train.md sections 5 and 7; line `v5r`, approved 56 GPU-h, hard stop 62).

The driver keeps $V5_ROOT/v5r/logs/active.json: {column: {"log": run log.jsonl, "skip": lines of earlier attempts, "start": epoch, "gpu": index}} for every
training running now. The projection of the line is
    booked (ledger/v5r.jsonl; a running stage books when it ends) + for each active run: its elapsed wall time + its remaining steps at its measured rate
    + FORWARD_H (the forwards still to run) [+ a run about to start: --new <column>, its 25,000 steps at the slowest measured rate, or FALLBACK_RATE]
A run's rate is measured on wall time over a sliding window (--window-s, 2 h as the C+L+R chain's) once it is --after steps past its first row.

  python -m sbev.v5r_guard watch --column c_l_v5r --state .../guard_c_l_v5r.json      # "wait", "ok ...", or "stop ..." (floor or hard stop)
  python -m sbev.v5r_guard project --new cl_r_grt_v5r --limit 56                        # exit 1 if the projection with that run passes the limit
"""
import argparse
import json
import time
from pathlib import Path

APPROVED, HARD_STOP = 56.0, 62.0
FORWARD_H = 1.6          # ESTIMATE: C+L 0.55 + C+L+R-GRT 0.95 GPU-h at 45 GB (ledger v5x), plus 0.1
FALLBACK_RATE = 0.33     # steps/s: C+L+R-GRT's last, shared segment (docs/experiments.md, 11/18), when no v5r rate is measured yet


def rows_of(log: Path, skip: int) -> list:
    if not log.exists():
        return []
    return [json.loads(x) for x in log.read_text().splitlines()[skip:] if x.strip() and "steps_per_s" in x]


def window_rate(rows: list, ref: tuple | None, now: float, after: int, window_s: float) -> tuple:
    """(rate or None, new ref). ref = (time, step) of the window start."""
    if not rows or rows[-1]["step"] - rows[0]["step"] < after:
        return None, None
    step = rows[-1]["step"]
    if ref is None:
        return None, (now, step)
    if now - ref[0] < window_s:
        return (ref[2] if len(ref) > 2 else None), ref
    rate = (step - ref[1]) / max(now - ref[0], 1e-9)
    return rate, (now, step, rate)


def projection(booked: float, runs: dict, rates: dict, now: float, steps: int, new: str | None = None) -> float:
    """A run with no window rate yet uses its trainer's own rate since its start (log.jsonl steps_per_s), else the slowest known rate."""
    last = {col: rows_of(Path(r["log"]), r["skip"]) for col, r in runs.items()}
    rate = {col: rates.get(col) or (last[col][-1]["steps_per_s"] if last[col] else None) for col in runs}
    known = [r for r in rate.values() if r]
    slow = min(known) if known else FALLBACK_RATE
    p = booked + FORWARD_H
    for col, r in runs.items():
        step = last[col][-1]["step"] if last[col] else 0
        p += (now - r["start"]) / 3600 + (steps - step) / max(rate[col] or slow, 1e-9) / 3600
    if new is not None:
        p += steps / slow / 3600
    return p


def main() -> None:
    from sbev.budget import ledger_rows
    from sbev.common import sb_root_v4
    from sbev.train import STEPS
    from sbev.v5r import v5r_root
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("what", choices=["watch", "project"])
    ap.add_argument("--column")
    ap.add_argument("--state", help="watch: this run's window state")
    ap.add_argument("--new", help="project: a run about to start")
    ap.add_argument("--limit", type=float, default=APPROVED)
    ap.add_argument("--after", type=int, default=200)
    ap.add_argument("--window-s", type=float, default=7200)
    ap.add_argument("--min-rate", type=float, default=0.25)
    ap.add_argument("--stop", type=float, default=HARD_STOP - 0.7, help="training stop on the line (the hard stop less a margin)")
    a = ap.parse_args()
    logs = v5r_root() / "logs"
    active = json.loads((logs / "active.json").read_text()) if (logs / "active.json").exists() else {}
    booked = sum(r["gpu_s"] for r in ledger_rows(sb_root_v4() / "ledger", "v5r")) / 3600
    now = time.time()
    rates = {}
    for col in active:                     # the other runs' last window rates, from their own state files
        st = logs / f"guard_{col}.json"
        if st.exists():
            s = json.loads(st.read_text())
            rates[col] = s[2] if len(s) > 2 else None
    if a.what == "project":
        p = projection(booked, active, rates, now, STEPS, a.new)
        print(f"projected v5r line {p:.2f} GPU-h with {sorted(active)}{' + ' + a.new if a.new else ''} (booked {booked:.2f}, limit {a.limit})")
        raise SystemExit(0 if p <= a.limit else 1)
    r = active[a.column]
    st = Path(a.state)
    ref = tuple(json.loads(st.read_text())) if st.exists() else None
    rate, ref = window_rate(rows_of(Path(r["log"]), r["skip"]), ref, now, a.after, a.window_s)
    if ref is not None:
        st.write_text(json.dumps(list(ref)))
    if rate is None:
        print("wait")
        return
    rates[a.column] = rate
    p = projection(booked, active, rates, now, STEPS)
    msg = f"{a.column}: {rate:.3f} steps/s over the last window, projected v5r line {p:.2f} GPU-h (booked {booked:.2f}, training stop {a.stop})"
    if rate < a.min_rate:
        print(f"stop: rate below {a.min_rate} steps/s; {msg}")
    elif p > a.stop:
        print(f"stop: projection passes the training stop; {msg}")
    else:
        print(f"ok: {msg}")


if __name__ == "__main__":
    main()
