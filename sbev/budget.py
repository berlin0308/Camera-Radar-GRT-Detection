"""GPU-hour ledger of protocol v4 (approved: 157 GPU-h including the 3.4 of the radar caches). Wall time x 1 GPU per stage, failed stages included, in $V4/ledger.

  python -m sbev.budget add --stage-name x --seconds 3600
  python -m sbev.budget check --stop 150 --margin 12      # exits non-zero if ledger + margin passes the stop (needs Po-Lin past it)
  python -m sbev.budget show
"""
import argparse
import json
import time

from scoreboard import store
from sbev.common import sb_root_v4

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("what", choices=["add", "check", "show"])
    ap.add_argument("--stage-name")
    ap.add_argument("--seconds", type=float)
    ap.add_argument("--stop", type=float, default=150.0)
    ap.add_argument("--margin", type=float, default=0.0)
    a = ap.parse_args()
    root = sb_root_v4()
    ledger = root / "ledger"
    if a.what == "add":
        ledger.mkdir(parents=True, exist_ok=True)
        with open(ledger / "driver.jsonl", "a") as f:
            f.write(json.dumps({"stage": a.stage_name, "gpu_s": a.seconds, "time": time.strftime("%Y-%m-%d %H:%M:%S")}) + "\n")
    rows = [json.loads(x) for f in sorted(ledger.glob("*.jsonl")) for x in f.read_text().splitlines()] if ledger.exists() else []
    h = sum(r["gpu_s"] for r in rows) / 3600
    if a.what == "show":
        for r in rows:
            print(f"{r['time']}  {r['gpu_s'] / 3600:6.2f} GPU-h  {r['stage']}")
    print(f"ledger {h:.2f} GPU-h (approved 157; stop {a.stop}; margin {a.margin})", flush=True)
    if a.what == "check" and h + a.margin > a.stop:
        raise SystemExit(f"budget stop: {h:.2f} + {a.margin} GPU-h passes {a.stop}; needs Po-Lin")
