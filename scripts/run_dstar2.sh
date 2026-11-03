#!/bin/bash
# D*-v2 (10/12): same pipeline as run_dstar.sh for pp_dstar2 (layout physics_v2, shared threshold), CIs vs g1 and vs D* v1.
# Steps: init best.pt from the config (credibilities chosen by fusion/evidential.py --pick) -> validation thresholds ->
# predict every scenario -> tables / claim report / CIs vs g1 -> Hahner prediction + CI -> selector floor with Hahner rows.
# Usage: nohup bash scripts/run_dstar.sh > data_s4/logs/jobs/dstar_eval.log 2>&1 < /dev/null &
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib/paths.sh"
export IQ1M_DATA=${IQ1M_DATA:-$CAPSTONE_ROOT/data_s4} IQ1M_STRIDE=4 JAXTYPING_DISABLE=1 CUDA_VISIBLE_DEVICES=0
require_dir "$IQ1M_DATA"
PY=$CAPSTONE_ROOT/envs/grt/bin/python
ROOT=$IQ1M_DATA
RUN=pp_dstar2; CFG=configs/fusion/pp_dstar2.yaml; REF=avail_resid_g1; H=pp_h_dstar2
echo "===== $(date) D* $RUN"
nice -n 5 $PY fusion/evidential.py --init --run $RUN --config $CFG
nice -n 5 $PY fusion/pick_threshold.py --run $RUN --fold fifth --config $CFG --thresholds 2 1 0 -1 -2 -3 -4 -5 -6 --write --shared
nice -n 5 $PY fusion/train.py --run $RUN --fold fifth --config $CFG --folds configs/fusion/folds_s4.yaml --device cuda:0 --predict-only --resume
nice -n 5 $PY eval/make_tables.py --run $RUN --fold fifth --camera tc_ --radar t_ --lidar g_
nice -n 5 $PY eval/claim_report.py --run $RUN --ref $REF --rows 16 21 21nomud
nice -n 5 $PY eval/bootstrap_ci.py --run $RUN --ref $REF
nice -n 5 $PY eval/bootstrap_ci.py --run $RUN --ref pp_dstar --name ci_${RUN}_vs_pp_dstar
# Hahner smoke S2-S4 with the same head (no checkpoint to copy: --init writes the same state)
F=$ROOT/results/fusion
mkdir -p $F/$H/fold_fifth
cp $F/$RUN/fold_fifth/best.pt $F/$RUN/fold_fifth/trained.ok $F/$RUN/fold_fifth/thresholds.json $F/$H/fold_fifth/
nice -n 5 $PY fusion/train.py --run $H --fold fifth --config configs/fusion/$H.yaml --folds configs/fusion/folds_s4.yaml --device cuda:0 --predict-only --resume --scenarios hsmoke_s2 hsmoke_s3 hsmoke_s4
PAIRS=""; for l in 2 3 4; do for m in CLR CR LR; do PAIRS="$PAIRS --pair fusion_${H}_hsmoke_s${l}_${m} fusion_${RUN}_smoke_s${l}_${m}"; done; done
nice -n 5 $PY eval/bootstrap_ci.py $PAIRS --name ci_${H}_vs_own_simulator
nice -n 5 $PY eval/selector.py --run $RUN --hahner $H --config $CFG
echo "===== $(date) D* done"
