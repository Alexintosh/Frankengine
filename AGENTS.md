# Frankengine Engineering & Promotion Protocol

This repository serves `thinkingmachines/Inkling-2-Mini` (`30B-A3.6B` looped MoE) in production on Blackwell GPUs (`TP=1`, Dual-Node `TP=2` RoCEv2, and `1x/8x B200` `sm_100a`/`sm_103a` `TP=1/2/4/8` NVLS/P2P).
Every optimization or serving change MUST follow this strict quality-first protocol before promotion to `main` or live production.

## Non-Negotiable Rules
1. **Strict-Lossless Default:** Production defaults MUST remain strict-lossless (`TP_WIRE=fp32`, official `NVFP4/MXFP8` weights, `KV_FP8=1`). Any lossy optimization (e.g. `--kv-q4`) MUST be strictly opt-in behind an explicit CLI flag and gated by KLD validation.
2. **Never Trust Micro-Benchmarks Alone:** Isolated synthetic benchmarks have repeatedly missed real coding-agent regressions (e.g. `c=2` batch trapping, Solo telemetry blind spots, chunked-prefill starvation, long-context acceptance drift). Every change MUST be qualified with **authentic multi-turn `omp` coding-agent sessions** in `tmux`.
3. **Separate Branches & Clean A/B:** Implement each improvement on its own feature branch (`feat/<name>`). Compare against a saved baseline JSON using `scripts/real_agent_eval.py --baseline <baseline.json>` before merging or promoting.
4. **Safe Process Lifecycle:** Never use `pkill -f`. Always stop (`./stop.sh`) *before* rebuilding the serving binary in-place, then run `./prepare.sh && ./start.sh`.
5. **Privacy Hygiene:** Never commit private hostnames, LAN/Tailscale IPs, private domain names, or local usernames to this public repository.

## Mandatory Pre-Promotion Checklist
Run all 4 gates in order and record exact numbers:

1. **C++ Unit Tests:**
   ```bash
   ctest --test-dir engine/native/build-gb10-tp -R "serve_scheduler|serve_server" --output-on-failure
   ```
2. **Numerical Parity (`ingine-validate`, 330 stages):**
   ```bash
   ingine-validate --model-dir <MODEL_DIR> --golden engine/native/tests/golden/model \
     --dense-fp8 --head-nvfp4 --draft-nvfp4 --spec-widths fine2
   ```
   - Gate: `PASS` (`top1 >= 0.950`, `KL mean <= 0.010`, `KL max <= 0.250`).
3. **Launcher / Lifecycle Tests (on TP=2 host):**
   ```bash
   PYTHONPATH=scripts python3 -m unittest scripts/test_lifecycle.py -v
   ```
4. **End-to-End Authentic Coding-Agent Regression Suite (Suites 1–5 + Probe C):**
   ```bash
   python3 scripts/real_agent_eval.py \
     --base-url http://127.0.0.1:8834/v1 \
     --server-log <PATH_TO_RANK0_LOG> \
     --omp-model <PROVIDER>/inkling-2-mini \
     --baseline <BASELINE_RESULTS_JSON>
   ```
   - **Hard Quality & Stability Gates (must ALL pass):**
     - Zero special-token leaks (`<|...|>`).
     - `100%` functional pass on real `omp` multi-turn tasks (`unittest`, multi-file refactor, `>BATCH_CTX` huge prompt, `c=4` parallel `omp` fan-out).
     - `interrupted=false` on all `c=1` and `c=2` turns (no accidental `BatchDecoder` drop).
     - Solo `/v1/telemetry` counters active (`total_decode_tokens > 0`, `total_prefill_tokens > 0`).
     - Prefill pacing under concurrent `2×15K` cold burst keeps streaming decode `>= 15 tok/s` (no single-digit starvation).
     - `100%` exact Needle-in-a-Haystack passkey retrieval (`16K` and `65K`) and clean 4-way mid-stream cancel recovery (`active=0, decoding=0`).

## Verified Single-GPU Blackwell Launch Recipes (`sm_120a`: RTX PRO 6000 96 GB / RTX 5090 32 GB)

### 1. RTX PRO 6000 96 GB Flagship Recipe (Colab G4 or Bare-Metal Linux)
- **One-command Colab G4 + sparkDash:**
  ```bash
  cd scripts/colab-g4
  ./start.sh fp8 --no-tunnel          # 256K solo + 32x32K BatchDFlash2, Vision ON (~54.6 GiB, 3s boot)
  ./sparkdash.sh --bg                 # UI http://127.0.0.1:13000, OpenAI API http://127.0.0.1:8834/v1
  # Always stop billing when finished:
  ./stop.sh frank-g4 8834
  ```
- **Direct bare-metal launch (`scripts/serve_tp1.sh`, after `sm_120a` Release build in `engine/native/build-120a`):**
  ```bash
  export BUILD_DIR="$(pwd)/engine/native/build-120a"
  export HEAD_MODEL_DIR="$(pwd)/models/Inkling-2-Mini"
  export DFLASH2_DIR="$(pwd)/models/Inkling-2-Mini-DFlash2"
  export HOST=127.0.0.1 PORT=8834 SERVED_NAME=inkling-2-mini
  export MAX_CTX=262144 MAX_BATCH=32 BATCH_CTX=32768 BATCH_SPEC=7 BATCH_SPEC_THRESHOLD=0.30 BATCH_SPEC_MIN=2
  export MAX_QUEUE=64 PARK_MB=2048 PREFILL_CHUNK=8192 VISION=1
  export DENSE_FP8=1 KV_FP8=1 KV_RING_FP8=0 HEAD_NVFP4=1 DRAFT_NVFP4=1 DENSE_PICO12=0 CERT_HEAD=0
  export INGINE_BATCH_DFLASH2_SHORTLIST=1
  export INGINE_BATCH_TC_MOE=1 INGINE_BATCH_TC_MOE_MIN_T=512 INGINE_BATCH_TC_MOE_TILE=128
  ./scripts/serve_tp1.sh
  ```
- **Critical `sm_120a` (`1,792 GB/s`) rules for agents:**
  1. Keep `DENSE_FP8=1` and `KV_RING_FP8=0` on 96 GB `ingine-serve`: turning `DENSE_FP8=0` or `KV_RING_FP8=1` hurts solo `c=1` decode and `25k tok/s` cold prefill.
  2. Keep `INGINE_BATCH_DFLASH2_SHORTLIST=1`: cuts `BatchDFlash2` head by `4.2x` (`-20%..-33%` draft latency) with zero acceptance loss.
  3. Keep `INGINE_BATCH_TC_MOE_MIN_T=512`: below `T=512` (`c<=64`) `batch/moe.cu` is faster; above `T=512` (`c>=128`) native TC MoE wins by `+8%` (`5,812` agg / `6,913` decode tok/s).
  4. For 100% bit-exact lossless mode (`exact`: `DENSE_PICO12=1 CERT_HEAD=1 DENSE_FP8=0 KV_FP8=0 KV_RING_FP8=0 HEAD_NVFP4=0`), ALWAYS set `INGINE_BATCH_TC_MOE=0` (and keep `INGINE_BATCH_DFLASH2_SHORTLIST=1`).
- **Opt-in high-slot / 32 GB RTX 5090 mode (`--kv-ring-fp8`):**
  - 96 GB 64-slot server: `./start.sh fp8 --max-batch 64 --batch-ctx 16384 --kv-ring-fp8` (`~56.9 GiB`).
  - 32 GB RTX 5090 `c=64 x 1024 BatchDFlash2`: pass `--kv-q4 --kv-ring-fp8` (`KV_FP8=0 KV_Q4=1 KV_RING_FP8=1`, `28.0 GB` VRAM vs `33.9 GB` BF16 rings; `330/330` `ingine-validate` PASS).
- **Agent / Harness Endpoint Defaults:** Base URL `http://127.0.0.1:8834/v1`, API key `dummy`, model `inkling-2-mini`, context window `262144` (`32768` per concurrent batch slot), recommended `max_tokens` `32768` (or `65536` for long single-stream reasoning).
- Full step-by-step build, download, and benchmark instructions: see [`docs/RTX5090_AGENT_RUNBOOK.md`](docs/RTX5090_AGENT_RUNBOOK.md) and [`scripts/colab-g4/README.md`](scripts/colab-g4/README.md).

### 2. NVIDIA B200 / B300 (`192 GB HBM3e`, `sm_100a` / `sm_103a`, `tcgen05` UMMA)
- **One-command `1x B200` bring-up (build + `INGINE_SM100_TCGEN05=0/1` CTest parity + `c=1` & `c=32/64/128` benchmarks):**
  ```bash
  ./scripts/b200_bringup.sh --model-dir models/Inkling-2-Mini --dflash2-dir models/Inkling-2-Mini-DFlash2
  ```
- **Production server (`1M` solo + `128x32K` fast / `64x32K` exact, auto-selects `build-100a` or `build-103a`):**
  ```bash
  ./scripts/serve_b200.sh fast   # INGINE_SM100_TCGEN05=auto (enabled on sm_100a/103a), BATCH_TC_MOE=1
  ./scripts/serve_b200.sh exact  # PICO12 + CERT_HEAD, 100% bit-exact lossless
  ```
- **10,000 tok/s Stage 0-4 status & `8x B200` (`TP=8` NVLS/P2P + `wide16`) bring-up:** see [`docs/ROADMAP_10K_TOKS.md`](docs/ROADMAP_10K_TOKS.md).
