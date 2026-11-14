# R-tok ledger line (results/det_v1/rtok/ledger.tsv: time, tag, stage, GPU seconds, host), sourced by run_rtok.sh and run_rtok_weather.sh
# after paths.sh. Each GPU step is booked at wall time x 1 GPU, failed steps included. A step does not start if the line's booked total plus
# RTOK_MARGIN_H passes RTOK_STOP_H (Po-Lin 11/15: raised from 8 to 10.5 GPU-h for the weather run), or if LEDGER_TAG's own rows plus the
# margin pass TAG_STOP_H when that is set (the weather run: 3.5 GPU-h, Po-Lin 11/15). The caller sets LEDGER_TAG and defines say().
LEDGER=$IQ1M_DATA/results/det_v1/rtok/ledger.tsv
booked_h() {  # [tag]: GPU-h booked on the line, or by one tag
    if [ -f "$LEDGER" ]; then awk -F'\t' -v t="${1:-}" 't == "" || $2 == t {s += $4} END {printf "%.2f", s / 3600}' "$LEDGER"; else echo 0; fi
}
check_budget() {  # stop before a step that could carry the line (or this tag) past its stop; soft: the margin must exceed the longest step
    local h m=${RTOK_MARGIN_H:-0.7} s=${RTOK_STOP_H:-10.5}
    h=$(booked_h)
    if awk -v h="$h" -v m="$m" -v s="$s" 'BEGIN {exit !(h + m > s)}'; then
        say "STOP: R-tok ledger $h GPU-h + margin $m passes the stop $s GPU-h"; exit 1
    fi
    if [ -n "${TAG_STOP_H:-}" ]; then
        h=$(booked_h "$LEDGER_TAG")
        if awk -v h="$h" -v m="$m" -v s="$TAG_STOP_H" 'BEGIN {exit !(h + m > s)}'; then
            say "STOP: R-tok ledger tag $LEDGER_TAG $h GPU-h + margin $m passes its stop $TAG_STOP_H GPU-h"; exit 1
        fi
    fi
}
book() {  # <stage> <seconds>
    mkdir -p "$(dirname "$LEDGER")"
    printf '%s\t%s\t%s\t%s\t%s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$LEDGER_TAG" "$1" "$2" "$(hostname)" >> "$LEDGER"
    say "GPU_SECONDS $1 $2 (R-tok ledger $(booked_h) GPU-h)"
}
gpu_step() {  # <stage> <command...>: run, book its wall time whether it passed or failed, keep its exit status
    local stage=$1 t rc=0; t=$(date +%s); shift
    "$@" || rc=$?
    book "$stage" $(( $(date +%s) - t ))
    return $rc
}
check_gpus_present() {  # <comma list>: every listed GPU must exist, or a wait for it would never end
    local present g
    present=$(nvidia-smi --query-gpu=index --format=csv,noheader | cut -d, -f1)
    for g in ${1//,/ }; do grep -qx "$g" <<<"$present" || { say "RTOK_GPUS names GPU $g, which is not present" >&2; exit 1; }; done
}
