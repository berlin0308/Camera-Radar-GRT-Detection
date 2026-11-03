#!/bin/bash
# End-to-end check of the path chain: raw data -> nrdk -> checkpoint -> GPU -> radar cache -> Chamfer, from this checkout, in a
# data root of its own, against the existing R_clean_fov56 result (docs/designs/path-migration.md, G3 and G6). About 10 GPU-min.
#   tmux new -d -s smoke-paths "bash scripts/smoke_paths.sh <gpu> >> <log> 2>&1"
# Exits non-zero unless the frames are identical, the mean per-frame difference is within 0.01% of the mean (a chosen limit; R
# agreed with the authors' files to 0.008% on 2026-09-24) and the recorded commit is this checkout's HEAD.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib/paths.sh"
GPU=$1
PY=$CAPSTONE_ROOT/envs/grt/bin/python
if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
    echo "smoke_paths: tracked changes present; commit first, since the run records only the commit" >&2
    exit 1
fi
HEAD=$(git rev-parse --short HEAD)
S=$CAPSTONE_ROOT/migrations/smoke/$HEAD   # keyed by commit: a rerun on new code cannot reuse an old cache
BASE=$CAPSTONE_ROOT/data_s4/results/chamfer/R_clean_fov56/outdoor/fifth/metrics.npz
export JAXTYPING_DISABLE=1 IQ1M_STRIDE=4 CUDA_VISIBLE_DEVICES=$GPU

mkdir -p "$S/cache/lidar_bev"
[ -L "$S/iq1m" ] || ln -s "$(realpath --relative-to="$S" "$CAPSTONE_ROOT/data/iq1m")" "$S/iq1m"
[ -L "$S/iq1m-checkpoints" ] || ln -s "$(realpath --relative-to="$S" "$CAPSTONE_ROOT/data/iq1m-checkpoints")" "$S/iq1m-checkpoints"
[ -L "$S/cache/lidar_bev/clean" ] || ln -s "$(realpath --relative-to="$S/cache/lidar_bev" "$CAPSTONE_ROOT/data_s4/cache/lidar_bev/clean")" "$S/cache/lidar_bev/clean"
export IQ1M_DATA=$S

echo "===== $(date '+%m-%d %H:%M') REPO $REPO HEAD $HEAD GPU $GPU data root $S"
"$PY" -c 'import nrdk; print("nrdk from", nrdk.__file__)'
nice -n 10 "$PY" bev/grt_to_bev.py --variant clean --traces outdoor/fifth </dev/null
nice -n 10 "$PY" eval/chamfer_eval.py --name smoke --pred "bev:$S/cache/radar_bev/clean" --az-min -55.9 --az-max 56.3 --traces outdoor/fifth </dev/null

"$PY" - "$S" "$BASE" "$HEAD" <<'PYEOF'
import json, sys
import numpy as np
smoke_root, base_file, head = sys.argv[1:]
a = np.load(f"{smoke_root}/results/chamfer/smoke/outdoor/fifth/metrics.npz")
b = np.load(base_file)
meta = json.load(open(f"{smoke_root}/cache/radar_bev/clean/outdoor/fifth/meta.json"))
same_ts = np.array_equal(a["ts"], b["ts"])
frames = len(a["ts"])
diff = float(np.abs(a["chamfer_m"] - b["chamfer_m"]).mean()) if same_ts else float("nan")
mean = float(b["chamfer_m"].mean())
print(f"frames {frames}, ts identical {same_ts}, mean {float(a['chamfer_m'].mean()):.6f} vs baseline {mean:.6f}, "
      f"mean abs difference {diff:.6g} = {100 * diff / mean:.5f}% (limit 0.01%), frames differing {int((a['chamfer_m'] != b['chamfer_m']).sum()) if same_ts else 'n/a'}")
print(f"commit in meta.json {meta['commit']}, HEAD {head}")
ok = same_ts and frames == 10907 and diff <= 1e-4 * mean and meta["commit"] == head
print("SMOKE OK" if ok else "SMOKE FAILED")
sys.exit(0 if ok else 1)
PYEOF
