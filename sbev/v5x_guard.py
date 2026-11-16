"""Rate and projection guard of the C+R-tok training (scripts/run_v5x_tok.sh train; docs/designs/v5-extra-rtok.md sections 4 and 5).

Called every poll for the whole run. It reads the trainer's log.jsonl from line --skip-lines on (rows of an earlier attempt are ignored) and measures the rate
on wall time, not train_v5's cumulative steps_per_s (which counts start-up): the first poll past --after steps stores (time, step) in --state; once --window-s
has passed it compares, then slides the reference. Prints "wait", "ok ..." or "stop ...": stop if the rate is below --min-rate, or if the v5x line's booked GPU-h
plus this run's elapsed wall time plus the remaining steps at the measured rate plus the forwards (FORWARD_H) passes --stop.

  python -m sbev.v5x_guard --log .../log.jsonl --skip-lines 0 --start-epoch 1763190000 --state .../guard.json --after 200 --min-rate 0.55 --stop 20
"""
import argparse
import json
import time
from pathlib import Path

FORWARD_H = 0.7          # ESTIMATE: val + 39 test shards x 2,725 frames (C+R-CFAR-1 took 0.57 h for 106,353 frames)


def verdict(step0: int, step: int, ref: tuple | None, now: float, start: float, booked_h: float, after: int, window_s: float, min_rate: float,
            stop: float, steps: int) -> tuple:
    """-> (text, new reference). ref = (time, step) of the last reference or None."""
    if step - step0 < after:
        return "wait", None
    if ref is None or now - ref[0] < window_s:
        return "wait", ref or (now, step)
    rate = (step - ref[1]) / max(now - ref[0], 1e-9)
    proj = booked_h + (now - start) / 3600 + (steps - step) / max(rate, 1e-9) / 3600 + FORWARD_H
    msg = f"step {step}: {rate:.3f} steps/s over the last {now - ref[0]:.0f} s, projected v5x line {proj:.2f} GPU-h (booked {booked_h:.2f}, stop {stop})"
    if rate < min_rate:
        return f"stop: rate below {min_rate} steps/s; {msg}", (now, step)
    if proj > stop:
        return f"stop: projection passes the stop; {msg}", (now, step)
    return f"ok: {msg}", (now, step)


def main() -> None:
    from sbev.budget import ledger_rows
    from sbev.common import sb_root_v4
    from sbev.train import STEPS
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--log", required=True)
    ap.add_argument("--skip-lines", type=int, default=0)
    ap.add_argument("--start-epoch", type=float, required=True)
    ap.add_argument("--state", required=True)
    ap.add_argument("--after", type=int, default=200)
    ap.add_argument("--window-s", type=float, default=1800)       # 30 min: one slow window (host load, a NAS burst) does not stop a 12 h run
    ap.add_argument("--min-rate", type=float, default=0.55)
    ap.add_argument("--stop", type=float, default=20.0)
    a = ap.parse_args()
    p, st = Path(a.log), Path(a.state)
    lines = p.read_text().splitlines()[a.skip_lines:] if p.exists() else []
    rated = [json.loads(x) for x in lines if x.strip() and "steps_per_s" in x]
    if not rated:
        print("wait")
        return
    ref = tuple(json.loads(st.read_text())) if st.exists() else None
    booked = sum(r["gpu_s"] for r in ledger_rows(sb_root_v4() / "ledger", "v5x")) / 3600
    text, ref = verdict(rated[0]["step"], rated[-1]["step"], ref, time.time(), a.start_epoch, booked, a.after, a.window_s, a.min_rate, a.stop, STEPS)
    if ref is not None:
        st.write_text(json.dumps(list(ref)))
    print(text)


if __name__ == "__main__":
    main()
