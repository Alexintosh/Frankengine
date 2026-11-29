#!/usr/bin/env bash
# Launch Frankengine on 1x NVIDIA RTX 5090 (32 GB, sm_120a, 170 SM).
# Usage:
#   ./scripts/serve_rtx_5090.sh [mixed|solo256k|batch64|exact] [extra ingine-serve args...]
#   PROFILE=batch64 ./scripts/serve_rtx_5090.sh
#
# Verified 32 GB profiles (docs/RTX5090_AGENT_RUNBOOK.md):
#   mixed    : 128K solo + 16x4K BatchDFlash2 (FP8 KV + FP8 rings, Vision off)
#   solo256k : 256K solo qualification (FP8 KV, MAX_BATCH=1, 26.1 GiB peak)
#   batch64  : 128K solo + 64x1K BatchDFlash2 (Q4 KV + FP8 rings, 28.0 GiB, 330/330 validated)
#   exact    : 100% bit-exact lossless PICO12 + CERT_HEAD (128K solo, MAX_BATCH=1)
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)

profile=${PROFILE:-mixed}
if [[ $# -gt 0 && "$1" != -* ]]; then
  profile=$1
  shift
fi

case "$profile" in
  mixed|solo256k|batch64|exact)
    export FRANK_PROFILE="rtx-5090-${profile}"
    ;;
  *)
    printf '[E_CONFIG] serve_rtx_5090.sh profile must be mixed, solo256k, batch64, or exact (got: %s)\n' "$profile" >&2
    exit 1
    ;;
esac

exec "$SCRIPT_DIR/serve_tp1.sh" "$@"
