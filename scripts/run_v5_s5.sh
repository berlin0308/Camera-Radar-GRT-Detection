#!/bin/bash
# Protocol v5 Phase 0 CPU stages on server5 (berlin-berlin-2, CLAUDE.md rule 15, docs/second-workspace.md); main moved them there on 2026-11-12 (Po-Lin, "1-3 都做").
# Same code, data and outputs as scripts/run_v5_phase0.sh (this checkout, $IQ1M_DATA/scoreboard_v5, logs on the NAS); nothing here uses a GPU or the ledger.
#   tail cfar|ra <fold>...   the rebuilt rain / snow / mud test rows of run_v5_phase0.sh's cfar / ra chain, walked from the LAST item backwards while that chain
#                            walks forwards on server3. An item is skipped once finished (rows.npy), and the tail stops when it comes within V5_S5_MARGIN items
#                            (default 3) of the newest item the forward chain has started (its output folder exists), so the two never write one item;
#                            the forward chain then skips what the tail finished.
#   combine <set>            sbev.grt5 combine for a set whose GRT 20 Hz library is complete (refuses otherwise).
# CPU limits as on server3: nice 19, pinned to 8 cores (V5_CPUS), <= 8 workers (CFAR_JOBS / RA_JOBS / COMBINE_JOBS).
#   ssh berlin-berlin-2 'tmux new -d -s v5s5_cfar "cd REPO && V5_CPUS=0-7 bash scripts/run_v5_s5.sh tail cfar fifth central ptbreeze >> $L/s5_cfar.log 2>&1"'
set -euo pipefail

main() {
  source "$(dirname "${BASH_SOURCE[0]}")/lib/paths.sh"
  local what=$1; shift
  unset IQ1M_FINAL_RUN V4_ROOT
  export IQ1M_DATA=${IQ1M_DATA:-$CAPSTONE_ROOT/data_s4} IQ1M_STRIDE=4 JAXTYPING_DISABLE=1
  require_dir "$IQ1M_DATA"
  export V5_ROOT=${V5_ROOT:-$IQ1M_DATA/scoreboard_v5}
  local V5=$V5_ROOT V4=$IQ1M_DATA/scoreboard_v4 REPO_DIR
  REPO_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
  local PY=$CAPSTONE_ROOT/envs/grt/bin/python CFAR=$CAPSTONE_ROOT/envs/cfar/bin/python
  say() { echo "===== $(date '+%m-%d %H:%M') [$(hostname)] $*"; }
  cpu() { nice -n 19 taskset -c "${V5_CPUS:-0-7}" "$@"; }
  stamp() { $PY -m sbev.common_v5 stamp "$1" </dev/null; }
  fold_traces() { case "$1" in fifth) echo "outdoor/fifth";; central) echo "outdoor/shadyside.central";; ptbreeze) echo "bike/ptbreeze.back bike/ptbreeze.out";; *) return 1;; esac; }
  case "$what" in
    tail)
      local kind=$1; shift
      local dir; case $kind in cfar) dir=cfar_meta;; ra) dir=ra;; *) echo "tail: $kind is not cfar or ra" >&2; exit 2;; esac
      export IQ1M_DEGRADATION_CONFIG=$REPO_DIR/configs/degradation_v5.yaml
      local items=() fold v lvl t
      for fold in "$@"; do for v in rain snow mud; do for lvl in 1 2 3 4; do for t in $(fold_traces "$fold"); do items+=("${v}_s$lvl $t"); done; done; done; done
      local margin=${V5_S5_MARGIN:-3} k j front out
      for ((k = ${#items[@]} - 1; k >= 0; k--)); do
        read -r v t <<< "${items[$k]}"
        out=$V5/cache/$dir/$v/$t
        if [ -e "$out/rows.npy" ]; then [ -e "$out/v5_degradation.json" ] || stamp "$out"; continue; fi
        if [ -e "$out" ]; then say "item $k ($v $t) was started elsewhere: tail stops"; break; fi
        front=-1
        for ((j = 0; j < k; j++)); do read -r v2 t2 <<< "${items[$j]}"; [ -e "$V5/cache/$dir/$v2/$t2" ] && front=$j; done
        if [ "$front" -ge 0 ] && [ "$front" -ge $((k - margin)) ]; then say "item $k ($v $t) is within $margin of the forward chain (item $front): tail stops"; break; fi
        if [ "$kind" = cfar ]; then
          cpu $CFAR bev/cfar_to_bev.py --meta --rows "$V4/cache/rows/test/$t.npy" --sweeps 5 --az-sign -1 --batch 4 --jobs "${CFAR_JOBS:-8}" --degrade "$v" \
            --out "$V5/cache/cfar_meta/$v" --traces "$t" </dev/null
        else
          cpu $CFAR bev/ra_to_bev.py --rows "$V4/cache/rows/test/$t.npy" --batch 4 --jobs "${RA_JOBS:-8}" --degrade "$v" --out "$V5/cache/ra/$v" --traces "$t" </dev/null
        fi
        stamp "$out"
        say "MILESTONE s5 $kind $v $t done (item $k)"
      done
      say "V5 S5 tail $kind DONE"
      ;;
    combine)
      local s=$1 left
      left=$($PY -m sbev.grt5 todo --set "$s" </dev/null | grep -c . || true)
      if [ "$left" != 0 ]; then echo "combine: the $s library has $left unfinished items" >&2; exit 1; fi
      OMP_NUM_THREADS=1 cpu $PY -m sbev.grt5 combine --set "$s" --jobs "${COMBINE_JOBS:-8}" </dev/null
      say "V5 S5 combine $s DONE"
      ;;
    *) echo "unknown: $what" >&2; exit 2 ;;
  esac
}

main "$@"
