#!/usr/bin/env bash
# B1 GPU stages on GPU 1 (ledger line `explore`, stop 4.5 GPU-h; resumable: finished maps and shards are skipped).
#   bash explore/gate/run_b1_gpu.sh maps | forward | control
source "$(dirname "${BASH_SOURCE[0]}")/../../scripts/lib/paths.sh"
set -uo pipefail
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="${B1_GPU:-1}" JAXTYPING_DISABLE=1 IQ1M_STRIDE=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
D="${D:-$CAPSTONE_ROOT/data_s4}"
OUT="$D/explore/classical-learned"
PY=/home/nas/Personal/Andy/envs/grt/bin/python
TRACK_A=/home/nas/Personal/Andy/MSCV-Capstone-trackA-code
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
case "$1" in
  maps)
    IQ1M_DATA="$D" bash explore/gate/gpu_step.sh "b1 normalised GRT maps (gated rows)" 0.5 nice -n 19 $PY -m explore.gate.b1_maps --device cuda:0 --workers 8 ;;
  forward)
    IQ1M_DATA="$OUT/b1/data" V4_ROOT="$OUT/b1/v4" SCOREBOARD_ROOT="$OUT/b1/v4" B1_ROOT="$OUT/b1" bash explore/gate/gpu_step.sh "b1 forward C+R-GRT on gated frames" 0.6 \
      nice -n 19 $PY explore/gate/b1_forward.py --code-root "$TRACK_A" --run-root "$D/scoreboard_v4/runs" --device cuda:0 ;;
  control)
    IQ1M_DATA="$D" V4_ROOT="$OUT/b1/ctl" SCOREBOARD_ROOT="$OUT/b1/ctl" B1_ROOT="$OUT/b1" bash explore/gate/gpu_step.sh "b1 control: stored maps re-forwarded, rain_s3 fifth" 0.1 \
      nice -n 19 $PY explore/gate/b1_forward.py --code-root "$TRACK_A" --run-root "$D/scoreboard_v4/runs" --device cuda:0 --control --rows rain_s3 --folds fifth ;;
  rw-maps)
    RW="$D/realworld_v4"; CAPS=$(for c in 2026-10-29.15-49-40 2026-10-29.16-12-38 2026-10-29.16-27-55 2026-11-03.17-11-37 2026-11-05.19-11-08; do echo -n "realworld/$c "; done)
    IQ1M_DATA="$RW" bash explore/gate/gpu_step.sh "b1 real-world normalised GRT maps (gated rows)" 0.05 nice -n 19 $PY -m explore.gate.b1_maps --device cuda:0 --workers 6 --variant clean --traces $CAPS ;;
  rw-forward)
    RW="$D/realworld_v4"; ROUT="$RW/explore/classical-learned"; CAPS=$(for c in 2026-10-29.15-49-40 2026-10-29.16-12-38 2026-10-29.16-27-55 2026-11-03.17-11-37 2026-11-05.19-11-08; do echo -n "$c "; done)
    IQ1M_DATA="$ROUT/b1/data" V4_ROOT="$ROUT/b1/v4" SCOREBOARD_ROOT="$ROUT/b1/v4" B1_ROOT="$ROUT/b1" bash explore/gate/gpu_step.sh "b1 real-world forward C+R-GRT fold fifth on gated frames" 0.05 \
      nice -n 19 $PY explore/gate/b1_forward.py --code-root "$TRACK_A" --run-root "$D/scoreboard_v4/runs" --device cuda:0 --captures $CAPS ;;
esac
echo "b1 gpu stage $1 exit $?"
