# Frankengine on Google Colab G4 (RTX PRO 6000 Blackwell 96 GB)

One-command launcher and benchmark harness for running **Frankengine TP=1** (`Inkling-2-Mini` + `DFlash 2`, `sm_120a`) on **Google Colab G4** (`1× NVIDIA RTX PRO 6000 Blackwell 96 GB`, 48 vCPU, 176 GiB RAM, `~10.05 CU/hr`).

## Prerequisites

1. A Google Colab account with Compute Units (Colab Pro / Pro+ / Google AI Pro / Ultra).
2. `google-colab-cli` (`colab`) installed and authenticated locally:
   ```bash
   pipx install google-colab-cli   # or: uv tool install google-colab-cli
   colab auth
   ```

## Quickstart

```bash
cd scripts/colab-g4

# 1. Provision Colab G4, build Frankengine (sm_120a, CUDA 13+), download weights, start server + SSH tunnel
./start.sh fp8                    # Fast FP8 flagship (256K solo + 32x32K BatchDFlash2, BF16 rings, Shortlist, Vision ON, ~54.6 GB)
# or high-concurrency 64-slot mode (opt-in FP8 sliding rings, ~56.9 GB):
./start.sh fp8 --max-batch 64 --batch-ctx 16384 --kv-ring-fp8
# or:
./start.sh exact                  # 100% bit-exact lossless (PICO12 + CERT_HEAD, BF16 KV & rings, TC_MOE=0, Vision ON)

# 2. Provision without opening a foreground tunnel (ready for automated benchmarking)
./start.sh fp8 --no-tunnel

# 3. Run full spark-bench (cmpbench.sh) inside the G4 VM, pull results locally, and auto-stop billing
./bench.sh --suite spark-bench --preset fp8 --auto-stop

# Run BOTH FP8 and 100% Lossless presets back-to-back (+ optional 3x295 quality inkqc)
./bench.sh --suite spark-bench --preset both --steps "sbf think dt lc needle guard quality" --auto-stop

# Run Frankengine's bench_matrix.py --full
./bench.sh --suite matrix --preset fp8 --auto-stop

# 4. Optional: launch MiaAI-Lab/sparkDash inside the G4 VM (zero-latency Decode/Quality/Tool Bench + live nvidia-smi)
./sparkdash.sh --session frank-g4 --ui-port 13000
# Open http://127.0.0.1:13000 in your browser

# 5. Always verify billing is stopped when done
./stop.sh
```

## Verified RTX PRO 6000 (`sm_120a`, 96 GB) Recipe Defaults

- **`fp8` flagship (default, `~54.6 / 97.9 GiB`, `3 s` boot):**
  - `DENSE_FP8=1` (optimal for solo `c=1` decode and `25k tok/s` prefill), `KV_FP8=1`, `KV_RING_FP8=0` (BF16 sliding rings avoid solo/prefill dequant overhead on 96 GB), `HEAD_NVFP4=1`, `DRAFT_NVFP4=1`, `PREFILL_CHUNK=8192`, `VISION=1`.
  - `MAX_CTX=262144` (`256K` solo), `MAX_BATCH=32`, `BATCH_CTX=32768`, `BATCH_SPEC=7`, `BATCH_SPEC_THRESHOLD=0.30`.
  - `INGINE_BATCH_DFLASH2_SHORTLIST=1` (4.2x faster draft head, -20%..-33% draft latency, zero acceptance loss).
  - `INGINE_BATCH_TC_MOE=1`, `INGINE_BATCH_TC_MOE_MIN_T=512`, `INGINE_BATCH_TC_MOE_TILE=128` (keeps fast `batch/moe.cu` at `c<=64` and switches to native Blackwell TC MoE at `T>=512` where it wins `+8%`).
  - Live verified on RTX PRO 6000 (`Code, temp 0.7`): `c=1` `692-732 tok/s` (`31 ms` TTFT), `c=24` `2,475-2,598 tok/s` (`162-166 tok/s/stream`), `c=32` `2,694-3,227 tok/s` (`156-161 tok/s/stream`).
- **Opt-in `--kv-ring-fp8` (`--max-batch 64 --batch-ctx 16384 --kv-ring-fp8`):** saves `80 MiB/slot` (`-5.0 GiB` at `c=64`) to unlock 64 concurrent slots or 32 GB RTX 5090 fit (`28.0 GB` at `c=64 x 1024`).
- **`exact` lossless:** `DENSE_PICO12=1`, `CERT_HEAD=1`, BF16 KV & rings, `INGINE_BATCH_DFLASH2_SHORTLIST=1`, `INGINE_BATCH_TC_MOE=0` (strictly bit-exact).

## Notes

- **CUDA 13 auto-check:** `start.sh` checks `nvcc --version` inside the Colab G4 VM and automatically installs `cuda-toolkit-13-*` from NVIDIA's Ubuntu repository if the image ships with CUDA 12.x.
- **Cold start:** ~3–4 minutes total (~1–2 min to download ~21.2 GB of weights + <60 s Ninja build on 48 vCPUs + ~8 s model load).
- **Results:** `bench.sh` downloads all JSONs, logs, `nvidia-smi`, and `/metrics` snapshots into `colab-g4-results/<timestamp>-rtxpro6000-<preset>/`.
