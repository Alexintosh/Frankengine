#!/usr/bin/env bash
# One-command 1x B200 / B300 (sm_100a / sm_103a) bring-up: build, tcgen05 parity CTest, and optional benchmarks.
# Usage:
#   ./scripts/b200_bringup.sh [--skip-build] [--skip-tests] [--skip-bench] [--arch 100a|103a] [--model-dir PATH]
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd -- "$SCRIPT_DIR/.." && pwd)

SKIP_BUILD=0
SKIP_TESTS=0
SKIP_BENCH=0
CUDA_ARCH=${CUDA_ARCH:-}
MODEL_DIR=${HEAD_MODEL_DIR:-$REPO_ROOT/models/Inkling-2-Mini}
DFLASH2_DIR=${DFLASH2_DIR:-$REPO_ROOT/models/Inkling-2-Mini-DFlash2}
BUILD_JOBS=${BUILD_JOBS:-$(nproc 2>/dev/null || echo 16)}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --skip-build) SKIP_BUILD=1; shift ;;
    --skip-tests) SKIP_TESTS=1; shift ;;
    --skip-bench) SKIP_BENCH=1; shift ;;
    --arch) CUDA_ARCH=$2; shift 2 ;;
    --model-dir) MODEL_DIR=$2; shift 2 ;;
    --dflash2-dir) DFLASH2_DIR=$2; shift 2 ;;
    -h|--help)
      sed -n '2,6p' "$0"
      exit 0
      ;;
    *)
      printf '[E_ARGS] Unknown option: %s\n' "$1" >&2
      exit 1
      ;;
  esac
done

export PATH="/usr/local/cuda/bin:$PATH"

if command -v nvidia-smi >/dev/null 2>&1; then
  echo "=== GPU Inventory ==="
  nvidia-smi --query-gpu=index,name,compute_cap,memory.total,driver_version --format=csv,noheader
  if [[ -z "$CUDA_ARCH" ]]; then
    cc=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader -i 0 | tr -d '[:space:]')
    case "$cc" in
      10.3) CUDA_ARCH="103a" ;;
      10.0) CUDA_ARCH="100a" ;;
      *)
        printf '[WARN] Detected compute capability %s; defaulting CMAKE_CUDA_ARCHITECTURES=100a\n' "$cc" >&2
        CUDA_ARCH="100a"
        ;;
    esac
  fi
else
  CUDA_ARCH=${CUDA_ARCH:-100a}
fi

BUILD_DIR="$REPO_ROOT/engine/native/build-${CUDA_ARCH}"
echo "=== Config: arch=sm_${CUDA_ARCH}, build=${BUILD_DIR}, jobs=${BUILD_JOBS} ==="

if [[ "$SKIP_BUILD" == "0" ]]; then
  echo "=== [1/3] Configuring and building engine/native (sm_${CUDA_ARCH}) ==="
  cmake -S "$REPO_ROOT/engine/native" -B "$BUILD_DIR" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCH" \
    -DINGINE_BUILD_TESTS=ON \
    -DINGINE_BUILD_APPS=ON
  cmake --build "$BUILD_DIR" -j "$BUILD_JOBS"
fi

if [[ "$SKIP_TESTS" == "0" ]]; then
  echo "=== [2/3] Running tcgen05 descriptor and kernel parity CTests ==="
  TEST_REGEX='^(kernels_tcgen05_desc|prefill_moe|prefill_batch_moe|prefill_rows|prefill_attention|kernels_dense|kernels_moe|kernels_head|kernels_batch_reject_tp2|kernels_pico12)$'

  echo "--- Pass A: INGINE_SM100_TCGEN05=0 (fallback baseline) ---"
  INGINE_SM100_TCGEN05=0 ctest --test-dir "$BUILD_DIR" --output-on-failure -R "$TEST_REGEX"

  echo "--- Pass B: INGINE_SM100_TCGEN05=1 (tcgen05 UMMA kernels) ---"
  INGINE_SM100_TCGEN05=1 ctest --test-dir "$BUILD_DIR" --output-on-failure -R "$TEST_REGEX"
fi

if [[ "$SKIP_BENCH" == "0" ]]; then
  echo "=== [3/3] Running 1x B200 decode, prefill, and batch benchmarks ==="
  if [[ ! -d "$MODEL_DIR" ]]; then
    echo "Skipping benchmarks: model directory not found at $MODEL_DIR"
    echo "Re-run with --model-dir /path/to/Inkling-2-Mini once weights are staged."
    exit 0
  fi

  BENCH_EXE="$BUILD_DIR/apps/bench/ingine-bench"
  BATCH_BENCH_EXE="$BUILD_DIR/apps/batch/ingine-batch-bench"
  BENCH_DRAFT_ARGS=(--spec --draft-nvfp4)
  BATCH_DRAFT_ARGS=(--spec 7)
  if [[ -d "$DFLASH2_DIR" ]]; then
    BENCH_DRAFT_ARGS+=(--draft-type hybrid --dflash2-dir "$DFLASH2_DIR")
    BATCH_DRAFT_ARGS+=(--dflash2-dir "$DFLASH2_DIR")
  fi

  if [[ -x "$BENCH_EXE" ]]; then
    echo "--- Solo c=1 decode + prefill (INGINE_SM100_TCGEN05=1) ---"
    INGINE_SM100_TCGEN05=1 "$BENCH_EXE" --model-dir "$MODEL_DIR" --tokens 512 \
      --dense-fp8 --kv-fp8 --head-nvfp4 "${BENCH_DRAFT_ARGS[@]}" || true
  fi

  if [[ -x "$BATCH_BENCH_EXE" ]]; then
    for c in 32 64 128; do
      echo "--- Batch c=${c} aggregate decode (INGINE_SM100_TCGEN05=1, TC_MOE=1) ---"
      INGINE_SM100_TCGEN05=1 INGINE_BATCH_TC_MOE=1 INGINE_BATCH_TC_MOE_MIN_T=128 INGINE_BATCH_TC_MOE_TILE=128 \
        "$BATCH_BENCH_EXE" --model-dir "$MODEL_DIR" --seqs "$c" --tokens 256 --ignore-eos \
        --dense-fp8 --kv-fp8 --head-nvfp4 "${BATCH_DRAFT_ARGS[@]}" || true
    done
  fi
fi

echo "=== B200 bring-up finished ==="
