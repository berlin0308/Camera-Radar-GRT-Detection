#!/bin/bash
# Protocol v5 Phase 0 (docs/designs/v5-detection-first.md sections 3.1, 3.3, 5.1, 12), all under $V5_ROOT = $IQ1M_DATA/scoreboard_v5; v4 stores are only read.
# One chain per first argument, started by hand in its own tmux session; every stage skips finished outputs, so a rerun resumes. Logs in $V5/logs.
# GPU stages are booked on the `v5` ledger line (wall time x 1 GPU, failed stages included) and stop before the line passes V5_STOP_H (default 13 GPU-h).
#   V5=$IQ1M_DATA/scoreboard_v5; L=$V5/logs
#   tmux new -d -s v5_links "bash scripts/run_v5_phase0.sh links >> $L/links.log 2>&1"                  # read-only links into scoreboard_v4 + plan.json (CPU, seconds)
#   tmux new -d -s v5_grt   "bash scripts/run_v5_phase0.sh grt 0 rain snow mud >> $L/grt.log 2>&1"       # GRT maps of the rebuilt rows on GPU <gpu> (5.1)
#   tmux new -d -s v5_cfar  "bash scripts/run_v5_phase0.sh cfar fifth central ptbreeze >> $L/cfar.log 2>&1"   # CFAR meta, 5 sweeps, rebuilt test rows (CPU)
#   tmux new -d -s v5_ra    "bash scripts/run_v5_phase0.sh ra fifth central ptbreeze >> $L/ra.log 2>&1"       # RA maps, rebuilt test rows (CPU)
#   tmux new -d -s v5_check "bash scripts/run_v5_phase0.sh check >> $L/check.log 2>&1"                  # every rebuilt cache carries the v5 degradation (CPU)
#   tmux new -d -s v5_vxn   "bash scripts/run_v5_phase0.sh vxn <rows.json> >> $L/vxn.log 2>&1"           # VoxelNeXt on the target gap (GPUs 0-1 only, rule 14)
#   tmux new -d -s v5_grt5  "bash scripts/run_v5_phase0.sh grt5 <gpu> <set>... >> $L/grt5.log 2>&1"      # GRT 20 Hz -> GRT-5 maps (sbev/grt5.py; sets: test, val, train)
# The rebuilt radar rows read configs/degradation_v5.yaml through IQ1M_DEGRADATION_CONFIG, exported here for the radar chains only (never globally).
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib/paths.sh"
chain=$1
unset IQ1M_FINAL_RUN V4_ROOT
export IQ1M_DATA=${IQ1M_DATA:-$CAPSTONE_ROOT/data_s4} IQ1M_STRIDE=4 JAXTYPING_DISABLE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
require_dir "$IQ1M_DATA"
export V5_ROOT=${V5_ROOT:-$IQ1M_DATA/scoreboard_v5}
V5=$V5_ROOT
V4=$IQ1M_DATA/scoreboard_v4
mkdir -p "$V5/logs" "$V5/cache"
PY=$CAPSTONE_ROOT/envs/grt/bin/python
CFAR=$CAPSTONE_ROOT/envs/cfar/bin/python
PCDET=$CAPSTONE_ROOT/envs/pcdet/bin/python
STOP_H=${V5_STOP_H:-13}
DEV="outdoor/fifth outdoor/shadyside.central bike/ptbreeze.back bike/ptbreeze.out"
say() { echo "===== $(date '+%m-%d %H:%M') $*"; }
fold_traces() { case "$1" in fifth) echo "outdoor/fifth";; central) echo "outdoor/shadyside.central";; ptbreeze) echo "bike/ptbreeze.back bike/ptbreeze.out";; *) return 1;; esac; }
radar_v5() { export IQ1M_DEGRADATION_CONFIG=$REPO/configs/degradation_v5.yaml; }
gpu_step() {  # <stage name> <margin GPU-h> <command...>: budget check, run, book the wall time on the v5 line whether it passed or failed
  local name=$1 margin=$2 t0 rc=0; shift 2
  $PY -m sbev.budget check --file v5 --stop "$STOP_H" --margin "$margin" --approved 10.7 </dev/null
  t0=$(date +%s)
  "$@" </dev/null || rc=$?
  $PY -m sbev.budget add --file v5 --stage-name "$name" --seconds $(($(date +%s) - t0)) --approved 10.7 </dev/null
  if [ "$rc" != 0 ]; then say "FAILED ($rc): $name"; return "$rc"; fi
}
cpu() { nice -n 19 taskset -c "${V5_CPUS:-0-7}" "$@"; }   # CPU chains: nice 19, pinned to 8 cores (cfar_to_bev / ra_to_bev size their workers from os.cpu_count())
stamp() { $PY -m sbev.common_v5 stamp "$1" </dev/null; }   # <cache dir of one trace>: record the degradation config it was built with

case "$chain" in
  links)
    $PY -m sbev.common_v5 links </dev/null
    $PY -m sbev.common_v5 plan </dev/null
    say "V5 links DONE"
    ;;
  grt)   # grt <gpu> <condition>...: levels 1-4 of rain / snow / mud on the 4 development traces under degradation_v5.yaml
    gpu=$2; shift 2
    radar_v5
    for cond in "$@"; do
      case $cond in rain|snow|mud) ;; *) echo "grt: $cond is not a rebuilt condition" >&2; exit 2;; esac
      for lvl in 1 2 3 4; do
        for t in $DEV; do
          out=$V5/cache/radar_bev/${cond}_s$lvl
          if [ -L "$out" ]; then echo "$out is a link: rebuilt rows are never linked" >&2; exit 1; fi
          if [ -e "$out/$t/meta.json" ]; then [ -e "$out/$t/v5_degradation.json" ] || stamp "$out/$t"; continue; fi
          gpu_step "grt v5 ${cond}_s$lvl $t (GPU $gpu)" 0.1 env CUDA_VISIBLE_DEVICES="$gpu" $PY bev/grt_to_bev.py --variant "${cond}_s$lvl" --degrade "$cond:$lvl" --traces "$t" \
            --out "$V5/cache/radar_bev" --device cuda:0 --workers 8
          stamp "$out/$t"
        done
      done
    done
    say "V5 grt $gpu DONE"
    ;;
  cfar|ra)  # cfar|ra <fold>...: rebuilt test rows of rain / snow / mud (CPU, nice 19, <= 8 workers)
    shift
    radar_v5
    for fold in "$@"; do
      for v in rain snow mud; do
        for lvl in 1 2 3 4; do
          for t in $(fold_traces "$fold"); do
            if [ "$chain" = cfar ]; then
              cpu $CFAR bev/cfar_to_bev.py --meta --rows "$V4/cache/rows/test/$t.npy" --sweeps 5 --az-sign -1 --batch 4 --jobs "${CFAR_JOBS:-8}" --degrade "${v}_s$lvl" \
                --out "$V5/cache/cfar_meta/${v}_s$lvl" --traces "$t" </dev/null
              stamp "$V5/cache/cfar_meta/${v}_s$lvl/$t"
            else
              cpu $CFAR bev/ra_to_bev.py --rows "$V4/cache/rows/test/$t.npy" --batch 4 --jobs "${RA_JOBS:-8}" --degrade "${v}_s$lvl" --out "$V5/cache/ra/${v}_s$lvl" --traces "$t" </dev/null
              stamp "$V5/cache/ra/${v}_s$lvl/$t"
            fi
          done
        done
      done
    done
    say "V5 $chain $* DONE"
    ;;
  check)
    radar_v5
    $PY -m sbev.common_v5 check </dev/null
    say "V5 check DONE"
    ;;
  vxn)   # vxn <rows.json>: VoxelNeXt on the rows of the training-target gap (sbev/targets_v5.py gap), compute-8.6 GPUs only, any "Error!" fails
    rows=$2
    for t in $($PY -c "import json, sys; print(' '.join(sorted(json.load(open(sys.argv[1])))))" "$rows"); do
      case $t in *west*|*edgewood*) echo "final-fold trace refused: $t" >&2; exit 1;; esac
      if [ -e "$IQ1M_DATA/cache/det/voxelnext_v5_gap/$t/det.npz" ]; then continue; fi
      g=${VXN_GPU:-0}
      cc=$(nvidia-smi --query-gpu=index,compute_cap --format=csv,noheader,nounits | awk -F', ' -v g="$g" '$1 == g {print $2}')
      if [ "$cc" != "8.6" ]; then echo "GPU $g has compute capability '$cc', not 8.6 (rule 14)" >&2; exit 1; fi
      log=$V5/logs/vxn_${t//\//_}.log
      gpu_step "vxn v5 gap $t (GPU $g)" 0.2 nice -n 10 $PCDET detect/run_lidar_detector.py --trace "$t" --rows-file "$rows" --gpu "$g" --name voxelnext_v5_gap --out "$IQ1M_DATA/cache/det" > "$log" 2>&1 \
        || { tail -5 "$log"; exit 1; }
      n=$(grep -c 'Error!' "$log" || true)
      if [ "$n" != 0 ]; then say "FAILED: $n NMS errors in $log"; exit 1; fi
      say "MILESTONE vxn $t done"
    done
    say "V5 vxn DONE"
    ;;
  grt5)  # grt5 <gpu> <set>...: GRT on every radar frame the GRT-5 windows of the set need, then the combined maps (sbev/grt5.py)
    gpu=$2; shift 2
    radar_v5
    for s in "$@"; do
      for item in $($PY -m sbev.grt5 todo --set "$s" </dev/null); do
        gpu_step "grt5 $s $item (GPU $gpu)" 0.3 env CUDA_VISIBLE_DEVICES="$gpu" $PY -m sbev.grt5 run --set "$s" --item "$item" --device cuda:0
      done
    done
    say "V5 grt5 $gpu $* DONE"
    ;;
  *) echo "unknown chain $chain" >&2; exit 2 ;;
esac
