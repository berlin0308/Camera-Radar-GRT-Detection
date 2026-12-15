"""Rate and budget guard of the robust C+R pair (docs/designs/v5-robust-train.md section 0a; ledger line `v5rcr`, 42 GPU-h, training stop 41.3).

State under $V5_ROOT/v5r/cr/logs:
  active.json            {column: {"log": run log.jsonl, "skip": lines of earlier attempts, "start": epoch, "gpu": index}} of the training running now
  window_<column>.json   this process's window: {"step0", "ref": [time, step] or null, "rates": [window rates of this process]}
  rates.json             every window rate measured in this package {column: [rates]}
  smoke_<column>.ok, forwarded_<column>.ok    stages done (the driver writes them)
The window of a process starts at its step 300 (first logged step - 50 + 300) and closes after WINDOW_S of wall time; a resume is a new process.
Projection = booked + this stage's elapsed + its remaining steps at its last window rate + the other column's 25,000 steps (if not trained) at the lowest
window rate of the package (FALLBACK_RATE before any), that time x 1.1 + SMOKE_H per column not smoked + FORWARD_H per column not forwarded.

  python -m sbev.v5r_cr_guard watch --column cr_grt_v5r          # "wait ...", "ok ..." or "stop ..."
  python -m sbev.v5r_cr_guard project --new cr_cfar_v5r          # exit 1 if starting that training projects past the training stop
  python -m sbev.v5r_cr_guard fits --estimate 0.8                # exit 1 if booked + estimate passes the hard stop
"""
import argparse
import json
import time
from pathlib import Path

LINE, HARD_STOP, TRAIN_STOP = "v5rcr", 42.0, 41.3
WINDOW_S, AFTER = 3600.0, 300
FALLBACK_RATE, SLACK, MIN_RATE = 0.35, 1.1, 0.25
SMOKE_H, FORWARD_H = 0.15, 0.8
COLUMNS = ("cr_grt_v5r", "cr_cfar_v5r")


def logs() -> Path:
    from sbev.v5r import v5r_root
    return v5r_root() / "cr" / "logs"


def run_dir(col: str) -> Path:
    from sbev.v5r import v5r_root
    return v5r_root() / "runs" / f"{col}_fifth_s0"


def booked() -> float:
    from sbev.budget import ledger_rows
    from sbev.common import sb_root_v4
    return sum(r["gpu_s"] for r in ledger_rows(sb_root_v4() / "ledger", LINE)) / 3600


def rows_of(log: Path, skip: int) -> list:
    if not log.exists():
        return []
    return [json.loads(x) for x in log.read_text().splitlines()[skip:] if x.strip() and "steps_per_s" in x]


def read(p: Path, default):
    return json.loads(p.read_text()) if p.exists() else default


def step_window(state: dict, rows: list, now: float) -> tuple:
    """(state, new rate or None): advance this process's window with its log rows."""
    if not rows:
        return state, None
    step = rows[-1]["step"]
    if state.get("step0") is None:
        state["step0"] = rows[0]["step"] - 50
    if state.get("ref") is None:
        if step >= state["step0"] + AFTER:
            state["ref"] = [now, step]
        return state, None
    t, s = state["ref"]
    if now - t < WINDOW_S:
        return state, None
    rate = (step - s) / max(now - t, 1e-9)
    state["ref"] = [now, step]
    state.setdefault("rates", []).append(rate)
    return state, rate


def other_runs(done: dict, current: str | None, rates: list) -> float:
    """GPU-h of the trainings not done yet besides the current one: 25,000 steps at the package's lowest window rate (FALLBACK_RATE before any), x SLACK."""
    from sbev.train import STEPS
    slow = min(rates) if rates else FALLBACK_RATE
    return sum(STEPS / slow / 3600 * SLACK for c in COLUMNS if c != current and not done["trained"][c])


def fixed_rest(done: dict) -> float:
    """GPU-h of the smoke tests and forwards not done yet."""
    return sum((0 if done["smoke"][c] else SMOKE_H) + (0 if done["forwarded"][c] else FORWARD_H) for c in COLUMNS)


def done_now() -> dict:
    L = logs()
    return {"trained": {c: (run_dir(c) / "trained.ok").exists() for c in COLUMNS}, "smoke": {c: (L / f"smoke_{c}.ok").exists() for c in COLUMNS},
            "forwarded": {c: (L / f"forwarded_{c}.ok").exists() for c in COLUMNS}}


def watch(col: str, now: float, b: float, active: dict, done: dict, state: dict, all_rates: dict) -> tuple:
    """(verdict line, state, all_rates)."""
    from sbev.train import STEPS
    r = active[col]
    rows = rows_of(Path(r["log"]), r["skip"])
    state, rate = step_window(state, rows, now)
    if rate is not None:
        all_rates.setdefault(col, []).append(rate)
    rates = [x for v in all_rates.values() for x in v]
    elapsed = (now - r["start"]) / 3600
    floor = b + elapsed + fixed_rest(done)
    if floor > TRAIN_STOP:
        return f"stop: booked {b:.2f} + elapsed {elapsed:.2f} + forwards and smoke still to run pass {TRAIN_STOP}", state, all_rates
    mine = state.get("rates", [])
    if not mine:
        return f"wait: no window rate yet (step0 {state.get('step0')}, window from {state.get('ref')}); elapsed {elapsed:.2f} h, booked {b:.2f}", state, all_rates
    step = rows[-1]["step"]
    p = b + elapsed + (STEPS - step) / mine[-1] / 3600 + other_runs(done, col, rates) + fixed_rest(done)
    msg = f"{col}: {mine[-1]:.3f} steps/s over the last window, projected line {p:.2f} GPU-h (booked {b:.2f}, training stop {TRAIN_STOP})"
    if len(mine) >= 2 and mine[-1] < MIN_RATE and mine[-2] < MIN_RATE:
        return f"stop: two window rates below {MIN_RATE} steps/s; {msg}", state, all_rates
    if p > TRAIN_STOP:
        return f"stop: projection passes the training stop; {msg}", state, all_rates
    return f"ok: {msg}", state, all_rates


def project_new(col: str, b: float, done: dict, all_rates: dict) -> tuple:
    """(projection, ok) for starting `col`'s training now (nothing else running)."""
    rates = [x for v in all_rates.values() for x in v]
    assert col in COLUMNS and not done["trained"][col], col
    p = b + other_runs(done, None, rates) + fixed_rest(done)
    return p, p <= TRAIN_STOP


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("what", choices=["watch", "project", "fits"])
    ap.add_argument("--column")
    ap.add_argument("--new")
    ap.add_argument("--estimate", type=float, default=0.0)
    a = ap.parse_args()
    L = logs()
    L.mkdir(parents=True, exist_ok=True)
    b, done, now = booked(), done_now(), time.time()
    all_rates = read(L / "rates.json", {})
    if a.what == "fits":
        print(f"line {LINE}: booked {b:.2f} + estimate {a.estimate:.2f} vs hard stop {HARD_STOP}")
        raise SystemExit(0 if b + a.estimate <= HARD_STOP else 1)
    if a.what == "project":
        p, ok = project_new(a.new, b, done, all_rates)
        print(f"projected line {p:.2f} GPU-h starting {a.new} (booked {b:.2f}, rates {all_rates}, training stop {TRAIN_STOP})")
        raise SystemExit(0 if ok else 1)
    active = read(L / "active.json", {})
    st = L / f"window_{a.column}.json"
    line, state, all_rates = watch(a.column, now, b, active, done, read(st, {}), all_rates)
    st.write_text(json.dumps(state))
    (L / "rates.json").write_text(json.dumps(all_rates))
    print(line)


if __name__ == "__main__":
    main()
