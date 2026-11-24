"""GPU-hour ledger of protocol v4 (approved: 157 GPU-h including the 3.4 of the radar caches). Wall time x 1 GPU per stage, failed stages included, in $V4/ledger.

  python -m sbev.budget add --stage-name x --seconds 3600
  python -m sbev.budget check --stop 150 --margin 12      # exits non-zero if ledger + margin passes the stop (needs Po-Lin past it)
  python -m sbev.budget show
  --file amend    a separate ledger line: add writes ledger/amend.jsonl and check / show read only that file (Amendment A: 50 GPU-h of its own, stop 50)
Without --file, check / show read the Track A line: every ledger file except the ones that have a line of their own (OWN_LINES), so bookings of the own lines (amend, explore, realworld, v5, v5x, v5r, v5rcr) never count against Track A's stop.
"""
import argparse
import fcntl
import json
import os
import socket
import time

from scoreboard import store
from sbev.common import sb_root_v4

# ledger files with their own approval and stop, excluded from the default (Track A) total: amend (Amendment A, stop 65), explore (Explore B1, stop 4.5), realworld (real-world forwards, stop 2),
# v5 (Protocol v5; Phase 0 approved 10.7 GPU-h on 2026-11-12, stop raised 13 -> 15 by Po-Lin the same day; Phases 1a-1c need their own approval),
# v5x (v5 extras: C+R-tok, 15 GPU-h, stop 20, Po-Lin 2026-11-15), v5r (v5 robust training, option C: 56 GPU-h, stop 62, Po-Lin 2026-11-19)
OWN_LINES = {"amend", "explore", "realworld", "v5", "v5x", "v5r", "v5rcr"}


def ledger_rows(ledger, file=None) -> list:
    """Bookings of one line: `file` -> ledger/<file>.jsonl only; none -> every ledger file except OWN_LINES."""
    if not ledger.exists():
        return []
    files = [ledger / f"{file}.jsonl"] if file else [f for f in sorted(ledger.glob("*.jsonl")) if f.stem not in OWN_LINES]
    return [json.loads(x) for f in files if f.exists() for x in f.read_text().splitlines()]


def book(ledger, file, stage, seconds) -> None:
    """Appends one booking. Two machines share this NAS: O_APPEND is not atomic across NFS clients, so the append holds an exclusive lock on the file (flock is a byte-range lock on NFSv4, honoured
    across clients, and taking it refreshes the client's view of the file end) and goes out as one write; `host` says which machine booked."""
    ledger.mkdir(parents=True, exist_ok=True)
    row = json.dumps({"stage": stage, "gpu_s": seconds, "time": time.strftime("%Y-%m-%d %H:%M:%S"), "host": socket.gethostname()}) + "\n"
    fd = os.open(ledger / f"{file or 'driver'}.jsonl", os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        os.write(fd, row.encode())
        os.fsync(fd)
    finally:
        os.close(fd)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("what", choices=["add", "check", "show"])
    ap.add_argument("--stage-name")
    ap.add_argument("--seconds", type=float)
    ap.add_argument("--stop", type=float, default=150.0)
    ap.add_argument("--margin", type=float, default=0.0)
    ap.add_argument("--file", help="own ledger line: ledger/<file>.jsonl only (default: driver.jsonl for add; for check / show every ledger file except the own lines, i.e. Track A)")
    ap.add_argument("--approved", type=float, default=157.0)
    a = ap.parse_args()
    root = sb_root_v4()
    ledger = root / "ledger"
    if a.what == "add":
        book(ledger, a.file, a.stage_name, a.seconds)
    rows = ledger_rows(ledger, a.file)
    h = sum(r["gpu_s"] for r in rows) / 3600
    if a.what == "show":
        for r in rows:
            print(f"{r['time']}  {r['gpu_s'] / 3600:6.2f} GPU-h  {r['stage']}")
    print(f"ledger {h:.2f} GPU-h (approved {a.approved:g}; stop {a.stop}; margin {a.margin})", flush=True)
    if a.what == "check" and h + a.margin > a.stop:
        raise SystemExit(f"budget stop: {h:.2f} + {a.margin} GPU-h passes {a.stop}; needs Po-Lin")
