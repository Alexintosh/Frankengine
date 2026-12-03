#!/usr/bin/env bash
# Launch Frankengine on 1x NVIDIA B200 / B300 Blackwell (192 GB HBM3e, sm_100a / sm_103a, 148 SM).
# Usage:
#   ./scripts/serve_b200.sh [fast|exact] [extra ingine-serve args...]
#   PRESET=exact ./scripts/serve_b200.sh
# Override any knob via scripts/local.sh, .env, or exported environment variables.
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)

preset=${PRESET:-fast}
if [[ $# -gt 0 && "$1" != -* ]]; then
  preset=$1
  shift
fi

case "$preset" in
  fast)  export FRANK_PROFILE="b200" ;;
  exact) export FRANK_PROFILE="b200-exact" ;;
  *)
    printf '[E_CONFIG] serve_b200.sh preset must be fast or exact (got: %s)\n' "$preset" >&2
    exit 1
    ;;
esac

exec "$SCRIPT_DIR/serve_tp1.sh" "$@"
