#!/usr/bin/env bash
# Second-workspace probe (Explore, 11/12). Run on either machine (ssh or pasted into a terminal); everything it writes goes under data_s4/explore/server5/ on the NAS, so the other machine's
# session reads it from there. Reads data; no v5 work. Final folds are never opened (dev fold fifth only).
#   bash scripts/s5_probe.sh info                          # host, GPUs (incl. foreign load), mounts, torch + sm support, code hash; no GPU work
#   bash scripts/s5_probe.sh forward [N_FRAMES]            # one sbev_cfar1 forward on N clean fifth val frames on an idle GPU, booked on the `explore` ledger line
#   bash scripts/s5_probe.sh train [STEPS]                 # training speed: STEPS smoke steps of sbev_cfar1 fifth (Track A recipe) into data_s4/explore/server5/train_smoke_<host>, booked on `explore`
#   bash scripts/s5_probe.sh loader TAG CHUNK [START_EPOCH]  # dataloader throughput, up to 40 s, 8 workers, nice 19, no GPU; CHUNK picks a disjoint slice of the frames
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib/paths.sh"
source "$REPO/scripts/gpu_pick.sh"
PY=$CAPSTONE_ROOT/envs/grt/bin/python
OUT=$CAPSTONE_ROOT/data_s4/explore/server5
mkdir -p "$OUT"
export SCOREBOARD_PROFILE=v31 SCOREBOARD_ROOT=$CAPSTONE_ROOT/data_s4/scoreboard_v4 V4_ROOT=$CAPSTONE_ROOT/data_s4/scoreboard_v4 IQ1M_DATA=$CAPSTONE_ROOT/data_s4 JAXTYPING_DISABLE=1
export PYTHONPATH=$REPO${PYTHONPATH:+:$PYTHONPATH}
H=$(hostname -s)
cmd=${1:-info}
case $cmd in
info)
  {
    echo "== $H $(date '+%F %T') user=$(id -un) cpus=$(nproc) mem_gb=$(free -g | awk '/Mem:/ {print $2}')"
    echo "== GPUs"; nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu,compute_cap --format=csv
    echo "== processes on GPUs"; nvidia-smi --query-compute-apps=gpu_bus_id,pid,used_memory --format=csv || true
    echo "== NAS mounts"; grep -E ' /home(/nas[0-9]?)? ' /proc/mounts | awk '{print $1, $2, $3}'
    echo "== paths"; for p in data_s4 data envs/grt data_s4/scoreboard_v4/ledger; do [ -e "$CAPSTONE_ROOT/$p" ] && echo "ok $p" || echo "MISSING $p"; done
    echo "== tmux"; tmux ls 2>&1 || true
    echo "== torch"
    "$PY" -c "
import torch, json
print(torch.__version__, 'cuda', torch.version.cuda, 'arch list', torch.cuda.get_arch_list())
for i in range(torch.cuda.device_count()):
    p = torch.cuda.get_device_properties(i)
    x = torch.ones(4, device=f'cuda:{i}') @ torch.ones(4, device=f'cuda:{i}')
    print(i, p.name, f'sm_{p.major}{p.minor}', 'matmul ok', float(x))
"
    echo "== code hash"
    "$PY" -c "from sbev.common import code_hashes; import json, hashlib; print(hashlib.sha256(json.dumps(code_hashes(), sort_keys=True).encode()).hexdigest()[:12])"
  } 2>&1 | tee "$OUT/info_$H.txt"
  ;;
forward)
  N=${2:-48}
  g=${S5_GPU:-$(gpu)}; t0=$(date +%s)   # S5_GPU=n forces a GPU (this machine has none idle while v5 runs)
  echo "$H: forward on GPU $g"
  CUDA_VISIBLE_DEVICES=$g "$PY" scripts/s5_smoke.py forward --out "$OUT" --frames "$N" --device cuda:0 --batch "${S5_BATCH:-16}" 2>&1 | tee "$OUT/forward_$H.log"
  "$PY" -m sbev.budget add --file explore --stage-name "server5 probe: forward $N clean fifth frames on $H GPU $g" --seconds $(( $(date +%s) - t0 ))
  ;;
train)
  N=${2:-30}
  g=${S5_GPU:-$(gpu)}; t0=$(date +%s)
  echo "$H: train smoke on GPU $g"
  "$PY" -c "import torch; print('bf16 supported', torch.cuda.is_bf16_supported(), 'native', torch.cuda.is_bf16_supported(including_emulation=False))" | tee "$OUT/train_$H.log"
  rm -rf "$OUT/train_smoke_$H"
  CUDA_VISIBLE_DEVICES=$g "$PY" -m sbev.train --column sbev_cfar1 --fold fifth --run-root "$OUT/train_smoke_$H" --smoke --steps "$N" --workers 8 2>&1 | grep -v Warning | tee -a "$OUT/train_$H.log"
  rm -f "$OUT/train_smoke_$H"/*/final.pt
  "$PY" -m sbev.budget add --file explore --stage-name "server5 probe: train smoke $N steps sbev_cfar1 fifth on $H GPU $g" --seconds $(( $(date +%s) - t0 ))
  ;;
loader)
  [ $# -ge 3 ] || { echo "usage: s5_probe.sh loader TAG CHUNK [START_EPOCH]" >&2; exit 2; }
  nice -n 19 "$PY" scripts/s5_smoke.py loader --out "$OUT" --tag "$2" --chunk "$3" --start-at "${4:-0}" --seconds 40 --workers 8 2>&1 | tee -a "$OUT/loader_$H.log"
  ;;
*) echo "usage: s5_probe.sh info | forward [N] | train [STEPS] | loader TAG CHUNK [START]" >&2; exit 2;;
esac
