#!/usr/bin/env bash
# Waiter for the robust C+R pair (docs/designs/v5-robust-train.md section 0b, item 5): reruns `run_v5r_cr.sh pair` after a contention-watchdog
# stop. The driver itself waits for a Blackwell card that passes the quiet rule and resumes from last.pt with the guards armed.
# Any other exit (rate guard, failure, budget) ends the waiter with the driver's code. Third contention stop on one column: a "tell main" line, keep waiting.
#   bash scripts/v5r_cr_waiter.sh            (in tmux; the driver's output goes to the same log)
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$(dirname "${BASH_SOURCE[0]}")/lib/paths.sh"
L=${IQ1M_DATA:-$CAPSTONE_ROOT/data_s4}/scoreboard_v5/v5r/cr/logs
[ -n "${V5_ROOT:-}" ] && L=$V5_ROOT/v5r/cr/logs
say() { echo "===== $(date '+%m-%d %H:%M %Z') waiter: $*"; }
while :; do
  rc=0; bash "$here/run_v5r_cr.sh" pair || rc=$?
  [ "$rc" -eq 0 ] && { say "pair finished"; exit 0; }
  col=
  for c in cr_grt_v5r cr_cfar_v5r; do [ -e "$L/contention_$c.stopped" ] && col=$c; done
  [ -n "$col" ] || { say "driver exit $rc, not a contention stop: stop (tell main)"; exit "$rc"; }
  n=$(grep -c "$col stopped by the contention watchdog" "$L/pair.log" || true)
  say "$col contention stop number $n; rerunning the driver, which waits for a quiet card"
  [ "$n" -eq 3 ] && say "third contention stop on $col: tell main (keep waiting)"
  sleep "${V5RCR_WAITER_PAUSE:-60}"
done
