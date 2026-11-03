#!/usr/bin/env bash
# Mark a queue job as done by hand (e.g. `calib` once the extrinsics are final):  scripts/mark_done.sh calib "note"
source "$(dirname "${BASH_SOURCE[0]}")/lib/paths.sh"
R=${IQ1M_DATA:-$CAPSTONE_ROOT/data_s4}
echo "${2:-marked done by hand} $(date '+%m-%d %H:%M')" > "$R/queue/state/$1.done"
