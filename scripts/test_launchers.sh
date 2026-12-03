#!/usr/bin/env bash
# Offline verification suite for Frankengine per-hardware launcher scripts.
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)

SCRIPTS=(
  "$SCRIPT_DIR/config.sh"
  "$SCRIPT_DIR/serve_tp1.sh"
  "$SCRIPT_DIR/serve_tp2.sh"
  "$SCRIPT_DIR/run_tp2.sh"
  "$SCRIPT_DIR/serve_b200.sh"
  "$SCRIPT_DIR/b200_bringup.sh"
  "$SCRIPT_DIR/serve_rtx_pro_6000.sh"
  "$SCRIPT_DIR/serve_rtx_5090.sh"
)

for s in "${SCRIPTS[@]}"; do
  bash -n "$s"
done
echo "PASS bash -n syntax (${#SCRIPTS[@]} scripts)"

assert_contains() {
  local label=$1 text=$2 needle=$3
  if [[ "$text" != *"$needle"* ]]; then
    printf 'FAIL [%s]: expected %q in:\n%s\n' "$label" "$needle" "$text" >&2
    exit 1
  fi
}

assert_not_contains() {
  local label=$1 text=$2 needle=$3
  if [[ "$text" == *"$needle"* ]]; then
    printf 'FAIL [%s]: did not expect %q in:\n%s\n' "$label" "$needle" "$text" >&2
    exit 1
  fi
}

# 1. Generic TP=1 (1x GB10 default)
out=$(DRY_RUN=1 "$SCRIPT_DIR/serve_tp1.sh")
assert_contains "tp1" "$out" "profile=gb10-tp1"
assert_contains "tp1" "$out" "--tp-size 1"
assert_contains "tp1" "$out" "--prefill-chunk 8192"
assert_contains "tp1" "$out" "--dense-fp8"
assert_contains "tp1" "$out" "--kv-fp8"
assert_contains "tp1" "$out" "INGINE_PREFILL_FUSED_COMBINE=auto"
assert_contains "tp1" "$out" "INGINE_BATCH_DFLASH2_SHORTLIST=1"
assert_contains "tp1" "$out" "INGINE_BATCH_TC_MOE=0"
echo "PASS serve_tp1.sh (default GB10 TP=1)"

# 2. Dual-Spark TP=2 (4 x 256K real-work batch, full-ctx DFlash2, bf16-moe wire, 8192 chunk + L2-aware auto fused combine)
out=$(DRY_RUN=1 "$SCRIPT_DIR/serve_tp2.sh")
assert_contains "tp2" "$out" "profile=gb10-tp2"
assert_contains "tp2" "$out" "--max-ctx 1048576"
assert_contains "tp2" "$out" "--max-batch 4"
assert_contains "tp2" "$out" "--batch-ctx 270336"
assert_contains "tp2" "$out" "--park-mb 16384"
assert_contains "tp2" "$out" "--dflash2-max-ctx 1048576"
assert_contains "tp2" "$out" "--tp-wire bf16-moe"
assert_contains "tp2" "$out" "--prefill-chunk 8192"
assert_contains "tp2" "$out" "--no-vision"
assert_contains "tp2" "$out" "INGINE_BATCH_MIN_CONCURRENCY=2"
assert_contains "tp2" "$out" "INGINE_BATCH_DFLASH2_MAX_CTX=270336"
assert_contains "tp2" "$out" "INGINE_PREFILL_FUSED_COMBINE=auto"
assert_contains "tp2" "$out" "INGINE_BATCH_DFLASH2_SHORTLIST=1"
assert_contains "tp2" "$out" "INKLING_TP_WIRE=bf16-moe"
assert_contains "tp2" "$out" "RANK1_CMD:"
# Confirm caller env overrides beat profile defaults
out_ov=$(DRY_RUN=1 TP_WIRE=fp32 PREFILL_CHUNK=4096 PREFILL_FUSED_COMBINE=0 INGINE_PREFILL_MOE_COMBINE_GN=5 "$SCRIPT_DIR/serve_tp2.sh")
assert_contains "tp2-ov" "$out_ov" "--tp-wire fp32"
assert_contains "tp2-ov" "$out_ov" "--prefill-chunk 4096"
assert_contains "tp2-ov" "$out_ov" "INGINE_PREFILL_FUSED_COMBINE=0"
assert_contains "tp2-rank1" "${out_ov##*RANK1_CMD:}" "INGINE_PREFILL_MOE_COMBINE_GN=5"
echo "PASS serve_tp2.sh (default + overrides + rank1 NET_ENV)"

# 3. RTX PRO 6000 96 GB (fast + exact)
out=$(DRY_RUN=1 "$SCRIPT_DIR/serve_rtx_pro_6000.sh" fast)
assert_contains "pro6000-fast" "$out" "profile=rtx-pro-6000"
assert_contains "pro6000-fast" "$out" "build-120a/apps/serve/ingine-serve"
assert_contains "pro6000-fast" "$out" "--max-ctx 262144"
assert_contains "pro6000-fast" "$out" "--max-batch 32"
assert_contains "pro6000-fast" "$out" "--batch-ctx 32768"
assert_contains "pro6000-fast" "$out" "--image-max-tokens 4096"
assert_contains "pro6000-fast" "$out" "INGINE_BATCH_TC_MOE=1"
assert_not_contains "pro6000-fast" "$out" "--kv-ring-fp8"

out=$(DRY_RUN=1 "$SCRIPT_DIR/serve_rtx_pro_6000.sh" exact)
assert_contains "pro6000-exact" "$out" "profile=rtx-pro-6000-exact"
assert_contains "pro6000-exact" "$out" "--dense-pico12"
assert_contains "pro6000-exact" "$out" "--cert-head"
assert_contains "pro6000-exact" "$out" "INGINE_BATCH_TC_MOE=0"
assert_not_contains "pro6000-exact" "$out" "--dense-fp8"
assert_not_contains "pro6000-exact" "$out" "--kv-fp8"
echo "PASS serve_rtx_pro_6000.sh (fast + exact)"

# 3b. B200 / B300 192 GB (fast + exact)
out=$(DRY_RUN=1 "$SCRIPT_DIR/serve_b200.sh" fast)
assert_contains "b200-fast" "$out" "profile=b200"
assert_contains "b200-fast" "$out" "build-100a/apps/serve/ingine-serve"
assert_contains "b200-fast" "$out" "--max-ctx 1048576"
assert_contains "b200-fast" "$out" "--max-batch 128"
assert_contains "b200-fast" "$out" "--batch-ctx 32768"
assert_contains "b200-fast" "$out" "--park-mb 4096"
assert_contains "b200-fast" "$out" "INGINE_BATCH_TC_MOE=1"
assert_contains "b200-fast" "$out" "INGINE_BATCH_TC_MOE_MIN_T=128"
assert_not_contains "b200-fast" "$out" "--kv-ring-fp8"

out=$(DRY_RUN=1 "$SCRIPT_DIR/serve_b200.sh" exact)
assert_contains "b200-exact" "$out" "profile=b200-exact"
assert_contains "b200-exact" "$out" "--max-ctx 1048576"
assert_contains "b200-exact" "$out" "--max-batch 64"
assert_contains "b200-exact" "$out" "--dense-pico12"
assert_contains "b200-exact" "$out" "--cert-head"
assert_contains "b200-exact" "$out" "INGINE_BATCH_TC_MOE=0"
assert_not_contains "b200-exact" "$out" "--dense-fp8"
assert_not_contains "b200-exact" "$out" "--kv-fp8"
echo "PASS serve_b200.sh (fast + exact)"

# 4. RTX 5090 32 GB (mixed, solo256k, batch64, exact)
out=$(DRY_RUN=1 "$SCRIPT_DIR/serve_rtx_5090.sh" mixed)
assert_contains "5090-mixed" "$out" "profile=rtx-5090-mixed"
assert_contains "5090-mixed" "$out" "--max-ctx 131072"
assert_contains "5090-mixed" "$out" "--max-batch 16"
assert_contains "5090-mixed" "$out" "--batch-ctx 4096"
assert_contains "5090-mixed" "$out" "--kv-fp8"
assert_contains "5090-mixed" "$out" "--kv-ring-fp8"
assert_contains "5090-mixed" "$out" "--no-vision"

out=$(DRY_RUN=1 "$SCRIPT_DIR/serve_rtx_5090.sh" solo256k)
assert_contains "5090-solo" "$out" "--max-ctx 262144"
assert_contains "5090-solo" "$out" "--max-batch 1"
assert_contains "5090-solo" "$out" "--batch-spec 0"
assert_not_contains "5090-solo" "$out" "--kv-ring-fp8"

out=$(DRY_RUN=1 "$SCRIPT_DIR/serve_rtx_5090.sh" batch64)
assert_contains "5090-batch64" "$out" "--max-batch 64"
assert_contains "5090-batch64" "$out" "--batch-ctx 1024"
assert_contains "5090-batch64" "$out" "--kv-q4"
assert_contains "5090-batch64" "$out" "--kv-ring-fp8"
assert_not_contains "5090-batch64" "$out" "--kv-fp8"

out=$(DRY_RUN=1 "$SCRIPT_DIR/serve_rtx_5090.sh" exact)
assert_contains "5090-exact" "$out" "--dense-pico12"
assert_contains "5090-exact" "$out" "--cert-head"
assert_contains "5090-exact" "$out" "--max-ctx 131072"
assert_contains "5090-exact" "$out" "--max-batch 1"
assert_contains "5090-exact" "$out" "INGINE_BATCH_TC_MOE=0"
echo "PASS serve_rtx_5090.sh (mixed + solo256k + batch64 + exact)"

# 5. Flag passthrough without positional profile + invalid config rejection
out_pt=$(DRY_RUN=1 "$SCRIPT_DIR/serve_rtx_5090.sh" --log-level DEBUG)
assert_contains "5090-passthrough" "$out_pt" "profile=rtx-5090-mixed"
assert_contains "5090-passthrough" "$out_pt" "--log-level DEBUG"

if DRY_RUN=1 PREFILL_FUSED_COMBINE=bogus "$SCRIPT_DIR/serve_tp1.sh" >/dev/null 2>&1; then
  echo "FAIL: expected invalid PREFILL_FUSED_COMBINE to fail" >&2
  exit 1
fi
if DRY_RUN=1 INGINE_PREFILL_MOE_COMBINE_GN=19 "$SCRIPT_DIR/serve_tp2.sh" >/dev/null 2>&1; then
  echo "FAIL: expected invalid INGINE_PREFILL_MOE_COMBINE_GN to fail" >&2
  exit 1
fi
if DRY_RUN=1 "$SCRIPT_DIR/serve_rtx_5090.sh" bogus >/dev/null 2>&1; then
  echo "FAIL: expected invalid 5090 profile to fail" >&2
  exit 1
fi
if DRY_RUN=1 "$SCRIPT_DIR/serve_rtx_pro_6000.sh" bogus >/dev/null 2>&1; then
  echo "FAIL: expected invalid PRO 6000 preset to fail" >&2
  exit 1
fi
if DRY_RUN=1 "$SCRIPT_DIR/serve_b200.sh" bogus >/dev/null 2>&1; then
  echo "FAIL: expected invalid B200 preset to fail" >&2
  exit 1
fi
echo "PASS passthrough and invalid config guards"
echo "ALL LAUNCHER CHECKS PASSED"
