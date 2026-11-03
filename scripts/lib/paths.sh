# Sourced first by every driver: source "$(dirname "${BASH_SOURCE[0]}")/lib/paths.sh"
# Sets REPO to the checkout this script is in (so a worktree runs its own code), exports CAPSTONE_ROOT (the project root:
# data/, data_s4/, envs/, third_party/; default in configs/paths.env), stops the driver if a root is missing, and cd's to
# REPO. Sets no shell options; the driver keeps its own.
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)" || exit 1

require_dir() {  # <path>: stop the driver unless it is a directory
    if [ ! -d "$1" ]; then
        echo "paths.sh: $1 is not a directory" >&2
        exit 1
    fi
}

if [ -z "${CAPSTONE_ROOT:-}" ]; then
    if [ ! -f "$REPO/configs/paths.env" ]; then
        echo "paths.sh: $REPO/configs/paths.env is missing and CAPSTONE_ROOT is not set" >&2
        exit 1
    fi
    source "$REPO/configs/paths.env"
fi
if [ -z "${CAPSTONE_ROOT:-}" ]; then
    echo "paths.sh: $REPO/configs/paths.env has no CAPSTONE_ROOT=<path> line" >&2
    exit 1
fi
export CAPSTONE_ROOT

require_dir "$CAPSTONE_ROOT"
if [ -n "${IQ1M_DATA:-}" ]; then
    require_dir "$IQ1M_DATA"
    echo "paths.sh: using the caller's IQ1M_DATA=$IQ1M_DATA" >&2  # drivers run stride 4: never point them at the full root
fi
cd "$REPO" || exit 1
