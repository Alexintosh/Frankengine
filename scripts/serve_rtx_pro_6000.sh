#!/usr/bin/env bash
# Launch Frankengine on 1x NVIDIA RTX PRO 6000 Blackwell (96 GB, sm_120a, 188 SM).
# Usage:
#   ./scripts/serve_rtx_pro_6000.sh [fast|exact] [extra ingine-serve args...]
#   PRESET=exact ./scripts/serve_rtx_pro_6000.sh
# Override any knob via scripts/local.sh, .env, or exported environment variables.
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)

preset=${PRESET:-fast}
if [[ $# -gt 0 && "$1" != -* ]]; then
  preset=$1
  shift
fi

case "$preset" in
  fast)  export FRANK_PROFILE="rtx-pro-6000" ;;
  exact) export FRANK_PROFILE="rtx-pro-6000-exact" ;;
  *)
    printf '[E_CONFIG] serve_rtx_pro_6000.sh preset must be fast or exact (got: %s)\n' "$preset" >&2
    exit 1
    ;;
esac

exec "$SCRIPT_DIR/serve_tp1.sh" "$@"
