# Sourced by drivers that another driver waits on, and by the drivers that wait: source scripts/lib/chain.sh
#   chain_begin <name>                      logs "<name> START", and "<name> FAILED" if the driver exits non-zero
#   wait_for_chain <log> <name> <done text> blocks until the last of those lines in <log> is <done text>;
#                                           stops this driver if it is "<name> FAILED", so a failure cannot hang a waiter
# Only the last line counts, because logs are appended across reruns of a resumable driver. CHAIN_POLL_S: seconds between checks.

chain_begin() {
    CHAIN_NAME=$1
    echo "===== $(date '+%m-%d %H:%M') $CHAIN_NAME START"
    trap 'rc=$?; if [ "$rc" != 0 ]; then echo "===== $(date "+%m-%d %H:%M") $CHAIN_NAME FAILED (exit $rc)"; fi' EXIT
}

wait_for_chain() {
    local log=$1 name=$2 done_text=$3 last
    echo "===== $(date '+%m-%d %H:%M') waiting for \"$done_text\" in $log"
    while true; do
        last=$(grep -a -E "$name (START|FAILED)|$done_text" "$log" 2>/dev/null | tail -1) || true
        case "$last" in
            *"$name FAILED"*) echo "===== $(date '+%m-%d %H:%M') stopping: $name failed (see $log)"; exit 1 ;;
            *"$done_text"*) return 0 ;;
        esac
        sleep "${CHAIN_POLL_S:-300}"
    done
}
