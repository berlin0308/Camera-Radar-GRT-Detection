#!/bin/bash
# D*-v3 (10/13): waits for the cube statistics of the training traces (tmux `cube`, log cube_stats_all.log), sets H_OK from
# the clean cubes of the training traces, runs the validation grid, writes the chosen combo into the configs, then the same
# pipeline as run_dstar2.sh (shared threshold -> 28 scenarios -> tables / CIs vs g1, D* v1, D*-v2 -> Hahner -> selector).
# Usage: tmux new -d -s dstar3 "bash scripts/run_dstar3.sh"   (log data_s4/logs/jobs/dstar3_eval.log)
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib/paths.sh"
export IQ1M_DATA=${IQ1M_DATA:-$CAPSTONE_ROOT/data_s4} IQ1M_STRIDE=4 JAXTYPING_DISABLE=1 CUDA_VISIBLE_DEVICES=0
require_dir "$IQ1M_DATA"
PY=$CAPSTONE_ROOT/envs/grt/bin/python
ROOT=$IQ1M_DATA
L=$ROOT/logs/jobs/dstar3_eval.log
exec > >(tee -a $L) 2>&1
RUN=pp_dstar3; CFG=configs/fusion/pp_dstar3.yaml; REF=avail_resid_g1; H=pp_h_dstar3
echo "===== $(date) D*-v3: waiting for cube statistics"
# Accepted exception to wait_for_chain: tmux `cube` was started by hand and no driver in the repo writes a failed line.
until grep -q CUBE_ALL_DONE $ROOT/logs/jobs/cube_stats_all.log 2>/dev/null; do sleep 300; done
echo "===== $(date) cube statistics done; setting H_OK"
$PY - <<'PYEOF'
import numpy as np, re, sys
from pathlib import Path
sys.path.insert(0, '.')
from iq1m_paths import DATA
from eval.availability import TRAIN
ent = np.concatenate([np.load(DATA / 'cache/radar_bev/clean' / t / 'cube_frame.npy')[:, 2] for t in TRAIN])
h_ok = float(np.percentile(ent, 90))
p = Path('eval/availability.py'); s = p.read_text()
s2 = re.sub(r'SPEED_RAMP, SPEED_FLOOR, H_OK = 0.2, 0.0, [0-9.]+', f'SPEED_RAMP, SPEED_FLOOR, H_OK = 0.2, 0.0, {h_ok:.3f}', s)
assert s2 != s or f'{h_ok:.3f}' in s; p.write_text(s2)
print(f'H_OK = clean p90 of the frame-mean Doppler entropy over {len(ent)} training frames = {h_ok:.3f} (p50 {np.percentile(ent, 50):.3f}, p99 {np.percentile(ent, 99):.3f})')
PYEOF
echo "===== $(date) validation grid"
nice -n 5 $PY fusion/evidential.py --pick --config $CFG --val-frames 300 --device cuda:0
$PY - <<'PYEOF'
import json, yaml, re
from pathlib import Path
from iq1m_paths import DATA
pick = json.load(open(DATA / 'results/sweep/dstar_pick_physics_v3.json'))
ch = pick['chosen']; print('chosen', ch, 'mean', round(pick['chosen_mean_m'], 3))
for cfg in ('configs/fusion/pp_dstar3.yaml', 'configs/fusion/pp_h_dstar3.yaml'):
    p = Path(cfg); s = p.read_text()
    for k in ('b_lidar', 'b_camera', 'c_camera', 'c_shadow', 'c_radar', 'occ_floor'):
        s = re.sub(rf'^  {k}: .*$', f'  {k}: {float(ch[k])}', s, flags=re.M)
    for k in ('er', 'use_cell', 'alive_switch'):
        s = re.sub(rf'^  {k}: .*$', f'  {k}: {str(bool(ch[k])).lower()}', s, flags=re.M)
    p.write_text(s)
print(open('configs/fusion/pp_dstar3.yaml').read().split('model:')[1].split('predict_drops')[0])
PYEOF
echo "===== $(date) D* $RUN full evaluation"
nice -n 5 $PY fusion/evidential.py --init --run $RUN --config $CFG
nice -n 5 $PY fusion/pick_threshold.py --run $RUN --fold fifth --config $CFG --thresholds 2 1 0 -1 -2 -3 -4 -5 -6 --write --shared
nice -n 5 $PY fusion/train.py --run $RUN --fold fifth --config $CFG --folds configs/fusion/folds_s4.yaml --device cuda:0 --predict-only --resume
nice -n 5 $PY eval/make_tables.py --run $RUN --fold fifth --camera tc_ --radar t_ --lidar g_
nice -n 5 $PY eval/claim_report.py --run $RUN --ref $REF --rows 16 21 21nomud
nice -n 5 $PY eval/bootstrap_ci.py --run $RUN --ref $REF
nice -n 5 $PY eval/bootstrap_ci.py --run $RUN --ref pp_dstar2 --name ci_${RUN}_vs_pp_dstar2
F=$ROOT/results/fusion
mkdir -p $F/$H/fold_fifth
cp $F/$RUN/fold_fifth/best.pt $F/$RUN/fold_fifth/trained.ok $F/$RUN/fold_fifth/thresholds.json $F/$H/fold_fifth/
nice -n 5 $PY fusion/train.py --run $H --fold fifth --config configs/fusion/$H.yaml --folds configs/fusion/folds_s4.yaml --device cuda:0 --predict-only --resume --scenarios hsmoke_s2 hsmoke_s3 hsmoke_s4
PAIRS=""; for l in 2 3 4; do for m in CLR CR LR; do PAIRS="$PAIRS --pair fusion_${H}_hsmoke_s${l}_${m} fusion_${RUN}_smoke_s${l}_${m}"; done; done
nice -n 5 $PY eval/bootstrap_ci.py $PAIRS --name ci_${H}_vs_own_simulator
nice -n 5 $PY eval/selector.py --run $RUN --hahner $H --config $CFG
echo "===== $(date) D*-v3 done"
