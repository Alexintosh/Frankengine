#!/usr/bin/env bash
# Shared configuration and validation helpers for Frankengine Dual-Node TP=2 launchers.
# Precedence: defaults here < .env < scripts/local.sh < exported environment.

REPO_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)

_FRANK_VARS=(
  WORKER HOST PORT SERVED_NAME MAX_CTX PARK_MB MAX_BATCH BATCH_CTX BATCH_SPEC BATCH_SPEC_THRESHOLD BATCH_SPEC_MIN MAX_QUEUE
  BATCH_MIN_CONCURRENCY BATCH_PREFILL_CHUNK_WHILE_DECODING BATCH_DECODE_STEPS_PER_PREFILL BATCH_SPEC_ADAPTIVE
  BATCH_DFLASH2_SHORTLIST BATCH_TC_MOE BATCH_TC_MOE_MIN_T BATCH_TC_MOE_TILE
  VISION IMAGE_MAX_TOKENS MAX_IMAGES MAX_IMAGE_TOKENS
  PREFILL_CHUNK PREFILL_FUSED_COMBINE INGINE_PREFILL_FUSED_COMBINE INGINE_PREFILL_MOE_COMBINE_GN
  SPEC SPEC_WIDTHS SPEC_THRESHOLD DRAFT_TYPE DFLASH2_DIR DFLASH2_ADAPTIVE
  DFLASH2_THRESHOLD DFLASH2_MAX_CTX BATCH_DFLASH2_MAX_CTX DFLASH2_SAMPLED DRAFT_NVFP4 HEAD_NVFP4 DENSE_FP8 DENSE_PICO12 CERT_HEAD KV_FP8 KV_RING_FP8 KV_Q4 TP_WIRE
  ROCE_RAILS COMM_PORT COMM_RENDEZVOUS_IP PROXY_CPU
  COMM_BOOTSTRAP_TIMEOUT_MS COMM_TIMEOUT_MS
  HEAD_MODEL_DIR WORKER_MODEL_DIR BUILD_DIR STATE_DIR LOG_DIR
  SERVE_EXTRA_ARGS DRY_RUN
)
declare -A _FRANK_EXPORTED=()
for _v in "${_FRANK_VARS[@]}"; do
  if [[ ${!_v+x} ]]; then
    _FRANK_EXPORTED[$_v]=${!_v}
  fi
done

# Generic production-qualified Dual-Spark TP=2 defaults (override in scripts/local.sh or .env)
WORKER="worker-node"
HOST="127.0.0.1"
PORT=8834
SERVED_NAME="inkling-2-mini"
MAX_CTX=262144
PARK_MB=2048
MAX_BATCH=32
BATCH_CTX=32768
BATCH_SPEC=7
BATCH_SPEC_THRESHOLD=0.30
BATCH_SPEC_MIN=2
BATCH_MIN_CONCURRENCY=3
BATCH_PREFILL_CHUNK_WHILE_DECODING=512
BATCH_DECODE_STEPS_PER_PREFILL=2
BATCH_SPEC_ADAPTIVE=1
BATCH_DFLASH2_SHORTLIST=1
BATCH_TC_MOE=0
BATCH_TC_MOE_MIN_T=512
BATCH_TC_MOE_TILE=128
MAX_QUEUE=64

VISION=1
IMAGE_MAX_TOKENS=4096
MAX_IMAGES=16
MAX_IMAGE_TOKENS=32768
PREFILL_CHUNK=8192
PREFILL_FUSED_COMBINE="auto"

SPEC=1
SPEC_WIDTHS=fine2
SPEC_THRESHOLD=0.65
DRAFT_TYPE="hybrid"
DFLASH2_DIR="$REPO_ROOT/models/Inkling-2-Mini-DFlash2"
DFLASH2_ADAPTIVE=1
DFLASH2_THRESHOLD="0.50"
DFLASH2_MAX_CTX=6144
BATCH_DFLASH2_MAX_CTX=32768
DFLASH2_SAMPLED=1
DRAFT_NVFP4=1
HEAD_NVFP4=1
DENSE_FP8=1
DENSE_PICO12=0
CERT_HEAD=0
KV_FP8=1
KV_RING_FP8=0
KV_Q4=0
TP_WIRE="fp32"

ROCE_RAILS=2
COMM_PORT=29620
COMM_RENDEZVOUS_IP="10.42.101.1"
PROXY_CPU=14
COMM_BOOTSTRAP_TIMEOUT_MS=60000
COMM_TIMEOUT_MS=15000

HEAD_MODEL_DIR="$REPO_ROOT/models/Inkling-2-Mini"
WORKER_MODEL_DIR="$REPO_ROOT/models/Inkling-2-Mini"
BUILD_DIR="$REPO_ROOT/engine/native/build-gb10-tp"
STATE_DIR="$REPO_ROOT/state"
LOG_DIR="$REPO_ROOT/logs"
SERVE_EXTRA_ARGS=""
DRY_RUN=0

# Optional hardware profile defaults (precedence: base < profile < .env < scripts/local.sh < caller env)
case "${FRANK_PROFILE:-}" in
  ""|gb10-tp1)
    ;;
  gb10-tp2)
    MAX_CTX=1048576
    MAX_BATCH=4
    BATCH_CTX=270336
    BATCH_MIN_CONCURRENCY=2
    PARK_MB=16384
    DFLASH2_MAX_CTX=1048576
    BATCH_DFLASH2_MAX_CTX=270336
    TP_WIRE="bf16-moe"
    PREFILL_CHUNK=8192
    PREFILL_FUSED_COMBINE="auto"
    VISION=0
    BATCH_DFLASH2_SHORTLIST=1
    BATCH_TC_MOE=0
    ;;
  b200)
    BUILD_DIR="$REPO_ROOT/engine/native/build-100a"
    if [[ ! -x "$BUILD_DIR/apps/serve/ingine-serve" && -x "$REPO_ROOT/engine/native/build-103a/apps/serve/ingine-serve" ]]; then
      BUILD_DIR="$REPO_ROOT/engine/native/build-103a"
    fi
    MAX_CTX=1048576
    MAX_BATCH=128
    MAX_QUEUE=256
    BATCH_CTX=32768
    PREFILL_CHUNK=8192
    PREFILL_FUSED_COMBINE="auto"
    VISION=1
    PARK_MB=4096
    DENSE_FP8=1
    KV_FP8=1
    KV_RING_FP8=0
    KV_Q4=0
    HEAD_NVFP4=1
    DRAFT_NVFP4=1
    DENSE_PICO12=0
    CERT_HEAD=0
    BATCH_DFLASH2_SHORTLIST=1
    BATCH_TC_MOE=1
    BATCH_TC_MOE_MIN_T=128
    BATCH_TC_MOE_TILE=128
    ;;
  b200-exact)
    BUILD_DIR="$REPO_ROOT/engine/native/build-100a"
    if [[ ! -x "$BUILD_DIR/apps/serve/ingine-serve" && -x "$REPO_ROOT/engine/native/build-103a/apps/serve/ingine-serve" ]]; then
      BUILD_DIR="$REPO_ROOT/engine/native/build-103a"
    fi
    MAX_CTX=1048576
    MAX_BATCH=64
    MAX_QUEUE=128
    BATCH_CTX=32768
    PREFILL_CHUNK=8192
    PREFILL_FUSED_COMBINE="auto"
    VISION=1
    PARK_MB=4096
    DENSE_FP8=0
    KV_FP8=0
    KV_RING_FP8=0
    KV_Q4=0
    HEAD_NVFP4=0
    DRAFT_NVFP4=1
    DENSE_PICO12=1
    CERT_HEAD=1
    BATCH_DFLASH2_SHORTLIST=1
    BATCH_TC_MOE=0
    ;;
  rtx-pro-6000)
    BUILD_DIR="$REPO_ROOT/engine/native/build-120a"
    MAX_CTX=262144
    MAX_BATCH=32
    BATCH_CTX=32768
    PREFILL_CHUNK=8192
    PREFILL_FUSED_COMBINE="auto"
    VISION=1
    PARK_MB=2048
    DENSE_FP8=1
    KV_FP8=1
    KV_RING_FP8=0
    KV_Q4=0
    HEAD_NVFP4=1
    DRAFT_NVFP4=1
    DENSE_PICO12=0
    CERT_HEAD=0
    BATCH_DFLASH2_SHORTLIST=1
    BATCH_TC_MOE=1
    BATCH_TC_MOE_MIN_T=512
    BATCH_TC_MOE_TILE=128
    ;;
  rtx-pro-6000-exact)
    BUILD_DIR="$REPO_ROOT/engine/native/build-120a"
    MAX_CTX=262144
    MAX_BATCH=32
    BATCH_CTX=32768
    PREFILL_CHUNK=8192
    PREFILL_FUSED_COMBINE="auto"
    VISION=1
    PARK_MB=2048
    DENSE_FP8=0
    KV_FP8=0
    KV_RING_FP8=0
    KV_Q4=0
    HEAD_NVFP4=0
    DRAFT_NVFP4=1
    DENSE_PICO12=1
    CERT_HEAD=1
    BATCH_DFLASH2_SHORTLIST=1
    BATCH_TC_MOE=0
    ;;
  rtx-5090-mixed)
    BUILD_DIR="$REPO_ROOT/engine/native/build-120a"
    MAX_CTX=131072
    MAX_BATCH=16
    BATCH_CTX=4096
    BATCH_SPEC=7
    PREFILL_CHUNK=4096
    PREFILL_FUSED_COMBINE="auto"
    VISION=0
    PARK_MB=0
    DENSE_FP8=1
    KV_FP8=1
    KV_RING_FP8=1
    KV_Q4=0
    HEAD_NVFP4=1
    DRAFT_NVFP4=1
    DENSE_PICO12=0
    CERT_HEAD=0
    BATCH_DFLASH2_SHORTLIST=1
    BATCH_TC_MOE=1
    BATCH_TC_MOE_MIN_T=512
    BATCH_TC_MOE_TILE=128
    ;;
  rtx-5090-solo256k)
    BUILD_DIR="$REPO_ROOT/engine/native/build-120a"
    MAX_CTX=262144
    MAX_BATCH=1
    BATCH_SPEC=0
    PREFILL_CHUNK=8192
    PREFILL_FUSED_COMBINE="auto"
    VISION=0
    PARK_MB=2048
    DENSE_FP8=1
    KV_FP8=1
    KV_RING_FP8=0
    KV_Q4=0
    HEAD_NVFP4=1
    DRAFT_NVFP4=1
    DENSE_PICO12=0
    CERT_HEAD=0
    BATCH_DFLASH2_SHORTLIST=1
    BATCH_TC_MOE=0
    ;;
  rtx-5090-batch64)
    BUILD_DIR="$REPO_ROOT/engine/native/build-120a"
    MAX_CTX=131072
    MAX_BATCH=64
    BATCH_CTX=1024
    BATCH_SPEC=7
    PREFILL_CHUNK=4096
    PREFILL_FUSED_COMBINE="auto"
    VISION=0
    PARK_MB=0
    DENSE_FP8=1
    KV_FP8=0
    KV_RING_FP8=1
    KV_Q4=1
    HEAD_NVFP4=1
    DRAFT_NVFP4=1
    DENSE_PICO12=0
    CERT_HEAD=0
    BATCH_DFLASH2_SHORTLIST=1
    BATCH_TC_MOE=1
    BATCH_TC_MOE_MIN_T=512
    BATCH_TC_MOE_TILE=128
    ;;
  rtx-5090-exact)
    BUILD_DIR="$REPO_ROOT/engine/native/build-120a"
    MAX_CTX=131072
    MAX_BATCH=1
    BATCH_SPEC=0
    PREFILL_CHUNK=4096
    PREFILL_FUSED_COMBINE="auto"
    VISION=0
    PARK_MB=0
    DENSE_FP8=0
    KV_FP8=0
    KV_RING_FP8=0
    KV_Q4=0
    HEAD_NVFP4=0
    DRAFT_NVFP4=1
    DENSE_PICO12=1
    CERT_HEAD=1
    BATCH_DFLASH2_SHORTLIST=1
    BATCH_TC_MOE=0
    ;;
  *)
    printf '[E_CONFIG] Unknown FRANK_PROFILE: %s\n' "$FRANK_PROFILE" >&2
    exit 1
    ;;
esac

# Optional local overrides (gitignored)
if [[ -f "$REPO_ROOT/.env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "$REPO_ROOT/.env"
  set +a
fi
if [[ -f "$REPO_ROOT/scripts/local.sh" ]]; then
  # shellcheck disable=SC1091
  source "$REPO_ROOT/scripts/local.sh"
fi

# Re-apply caller-exported environment variables (highest precedence)
for _v in "${_FRANK_EXPORTED[@]}"; do
  :
done
for _v in "${!_FRANK_EXPORTED[@]}"; do
  printf -v "$_v" '%s' "${_FRANK_EXPORTED[$_v]}"
done
unset _v _FRANK_VARS _FRANK_EXPORTED
INGINE_PREFILL_FUSED_COMBINE=${INGINE_PREFILL_FUSED_COMBINE-$PREFILL_FUSED_COMBINE}
INGINE_PREFILL_MOE_COMBINE_GN=${INGINE_PREFILL_MOE_COMBINE_GN:-auto}

EXE="$BUILD_DIR/apps/serve/ingine-serve"
BENCH_EXE="$BUILD_DIR/apps/bench/ingine-bench"
VALIDATE_EXE="$BUILD_DIR/apps/validate/ingine-validate"
REMOTE_BASE="/tmp/frankengine_tp"

fail() { printf '[%s] %s\n' "$1" "$2" >&2; exit 1; }

validate_config() {
  case "$SPEC" in 0|1) ;; *) fail E_CONFIG "SPEC must be 0 or 1 (got: $SPEC)" ;; esac
  case "$SPEC_WIDTHS" in coarse|fine|fine2) ;; *) fail E_CONFIG "SPEC_WIDTHS must be coarse, fine, or fine2" ;; esac
  case "$DRAFT_TYPE" in dspark|dflash2|hybrid) ;; *) fail E_CONFIG "DRAFT_TYPE must be dspark, dflash2, or hybrid" ;; esac
  case "$DFLASH2_ADAPTIVE" in 0|1) ;; *) fail E_CONFIG "DFLASH2_ADAPTIVE must be 0 or 1" ;; esac
  case "$DRAFT_NVFP4" in 0|1) ;; *) fail E_CONFIG "DRAFT_NVFP4 must be 0 or 1" ;; esac
  case "$HEAD_NVFP4" in 0|1) ;; *) fail E_CONFIG "HEAD_NVFP4 must be 0 or 1" ;; esac
  case "$DENSE_FP8" in 0|1) ;; *) fail E_CONFIG "DENSE_FP8 must be 0 or 1" ;; esac
  case "$DENSE_PICO12" in 0|1) ;; *) fail E_CONFIG "DENSE_PICO12 must be 0 or 1" ;; esac
  case "$CERT_HEAD" in 0|1) ;; *) fail E_CONFIG "CERT_HEAD must be 0 or 1" ;; esac
  [[ "$DENSE_FP8" == "1" && "$DENSE_PICO12" == "1" ]] && fail E_CONFIG "DENSE_FP8 and DENSE_PICO12 are mutually exclusive"
  [[ "$PREFILL_CHUNK" =~ ^[0-9]+$ && "$PREFILL_CHUNK" -ge 256 ]] || fail E_CONFIG "Invalid PREFILL_CHUNK: $PREFILL_CHUNK"
  case "$INGINE_PREFILL_FUSED_COMBINE" in ""|auto|0|1) ;; *) fail E_CONFIG "Invalid INGINE_PREFILL_FUSED_COMBINE: $INGINE_PREFILL_FUSED_COMBINE" ;; esac
  [[ "$INGINE_PREFILL_MOE_COMBINE_GN" == auto || "$INGINE_PREFILL_MOE_COMBINE_GN" =~ ^0*([0-9]|1[0-8])$ ]] ||
    fail E_CONFIG "INGINE_PREFILL_MOE_COMBINE_GN must be auto or 0..18"
  case "$BATCH_DFLASH2_SHORTLIST" in 0|1) ;; *) fail E_CONFIG "BATCH_DFLASH2_SHORTLIST must be 0 or 1" ;; esac
  case "$BATCH_TC_MOE" in 0|1) ;; *) fail E_CONFIG "BATCH_TC_MOE must be 0 or 1" ;; esac
  [[ "$BATCH_TC_MOE_MIN_T" =~ ^[0-9]+$ && "$BATCH_TC_MOE_MIN_T" -ge 1 ]] || fail E_CONFIG "Invalid BATCH_TC_MOE_MIN_T: $BATCH_TC_MOE_MIN_T"
  case "$BATCH_TC_MOE_TILE" in 32|64|128) ;; *) fail E_CONFIG "BATCH_TC_MOE_TILE must be 32, 64, or 128" ;; esac
  case "$DRY_RUN" in 0|1) ;; *) fail E_CONFIG "DRY_RUN must be 0 or 1" ;; esac
  case "$KV_FP8" in 0|1) ;; *) fail E_CONFIG "KV_FP8 must be 0 or 1" ;; esac
  case "$KV_RING_FP8" in 0|1) ;; *) fail E_CONFIG "KV_RING_FP8 must be 0 or 1" ;; esac
  case "$KV_Q4" in 0|1) ;; *) fail E_CONFIG "KV_Q4 must be 0 or 1" ;; esac
  [[ "$KV_FP8" == "1" && "$KV_Q4" == "1" ]] && fail E_CONFIG "KV_FP8 and KV_Q4 are mutually exclusive"
  case "$BATCH_SPEC_ADAPTIVE" in 0|1) ;; *) fail E_CONFIG "BATCH_SPEC_ADAPTIVE must be 0 or 1" ;; esac
  case "$VISION" in 0|1) ;; *) fail E_CONFIG "VISION must be 0 or 1 (got: $VISION)" ;; esac
  [[ "$IMAGE_MAX_TOKENS" =~ ^[0-9]+$ && "$IMAGE_MAX_TOKENS" -ge 1 && "$IMAGE_MAX_TOKENS" -le 10609 ]] || fail E_CONFIG "IMAGE_MAX_TOKENS must be 1..10609 (got: $IMAGE_MAX_TOKENS)"
  [[ "$MAX_IMAGES" =~ ^[0-9]+$ ]] || fail E_CONFIG "Invalid MAX_IMAGES: $MAX_IMAGES"
  [[ "$MAX_IMAGE_TOKENS" =~ ^[0-9]+$ ]] || fail E_CONFIG "Invalid MAX_IMAGE_TOKENS: $MAX_IMAGE_TOKENS"
  case "$TP_WIRE" in fp32|bf16|bf16-moe) ;; *) fail E_CONFIG "TP_WIRE must be fp32, bf16, or bf16-moe" ;; esac
  [[ "$PORT" =~ ^[0-9]+$ && "$PORT" -ge 1 && "$PORT" -le 65535 ]] || fail E_CONFIG "Invalid PORT: $PORT"
  [[ "$COMM_PORT" =~ ^[0-9]+$ && "$COMM_PORT" -ge 1 && "$COMM_PORT" -le 65535 ]] || fail E_CONFIG "Invalid COMM_PORT: $COMM_PORT"
  [[ "$MAX_CTX" =~ ^[0-9]+$ && "$MAX_CTX" -ge 1024 ]] || fail E_CONFIG "Invalid MAX_CTX: $MAX_CTX"
  [[ "$BATCH_SPEC" =~ ^[0-7]$ ]] || fail E_CONFIG "BATCH_SPEC must be 0..7 (got: $BATCH_SPEC)"
  [[ "$BATCH_SPEC_MIN" =~ ^[0-7]$ ]] || fail E_CONFIG "BATCH_SPEC_MIN must be 0..7 (got: $BATCH_SPEC_MIN)"
  [[ "$BATCH_CTX" =~ ^[0-9]+$ && "$BATCH_CTX" -ge 1024 ]] || fail E_CONFIG "Invalid BATCH_CTX: $BATCH_CTX"
  if [[ "$BATCH_SPEC" -gt 0 ]]; then
    [[ "$MAX_BATCH" =~ ^[0-9]+$ && "$MAX_BATCH" -ge 1 && "$MAX_BATCH" -le 128 ]] || fail E_CONFIG "MAX_BATCH must be 1..128 (got: $MAX_BATCH)"
  else
    [[ "$MAX_BATCH" =~ ^[1-8]$ ]] || fail E_CONFIG "MAX_BATCH must be 1..8 (got: $MAX_BATCH)"
  fi
  [[ "$DFLASH2_MAX_CTX" =~ ^[0-9]+$ && "$DFLASH2_MAX_CTX" -ge 1 ]] || fail E_CONFIG "Invalid DFLASH2_MAX_CTX: $DFLASH2_MAX_CTX"
  [[ "$BATCH_DFLASH2_MAX_CTX" =~ ^[0-9]+$ ]] || fail E_CONFIG "Invalid BATCH_DFLASH2_MAX_CTX: $BATCH_DFLASH2_MAX_CTX"
}
