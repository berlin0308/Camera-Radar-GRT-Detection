# Sourced by the drivers. GPU indices are per machine, so each machine has its own picks file and lock: gpu_picks (the original host, GPU_PICKS_LEGACY_HOST, so chains
# already running keep sharing it) or gpu_picks.<hostname> on any other (the second workspace on the same NAS); one file would make a pick on one machine skip a GPU on the other.
# gpu: an idle GPU if any, else the one with the most free memory, skipping GPUs another chain
# picked in the last 15 min (a job's memory shows up only after it has loaded; 10/18 four chains chose one GPU at once
# and ran out of memory). Picks are serialised with a lock and logged in data_s4/logs/jobs/gpu_picks.
# nvidia-smi numbers GPUs by PCI bus; CUDA's default puts the fastest first, so without this CUDA_VISIBLE_DEVICES=0 ran on nvidia-smi GPU 2 or 3 (checked 11/05).
GPU_PICKS_LEGACY_HOST=${GPU_PICKS_LEGACY_HOST:-berlin-capstone}
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
gpu() {
  local R=$CAPSTONE_ROOT/data_s4/logs/jobs/gpu_picks now recent pick h; h=$(hostname -s)
  [ "$h" = "$GPU_PICKS_LEGACY_HOST" ] || R=$R.$h
  exec 9>$R.lock; flock 9
  touch $R; now=$(date +%s)
  recent=$(awk -v n=$now '$1 > n - 900 {print $2}' $R | sort -u | tr '\n' ' ')
  pick=$(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits | \
         awk -F', ' -v skip=" $recent" '{idle = ($2 < 500 && $3 < 5) ? 0 : 1; s = (index(skip, " " $1 " ") ? 1 : 0); print s, idle, $2, $1}' | \
         sort -n -k1,1 -k2,2 -k3,3 | head -1 | awk '{print $4}') || pick=
  if [ -z "$pick" ]; then   # an empty CUDA_VISIBLE_DEVICES would hide every GPU from the job
    flock -u 9; exec 9>&-
    echo "gpu_pick: nvidia-smi gave no GPU" >&2
    return 1
  fi
  echo "$now $pick" >> $R
  flock -u 9; exec 9>&-
  echo $pick
}
