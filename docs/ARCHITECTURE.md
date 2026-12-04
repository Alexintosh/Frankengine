# Frankengine - Architecture & Kernels

Frankengine is a C++/CUDA inference engine built for **`Inkling-2-Mini` (`30B-A3.6B` Looped MoE)** on NVIDIA Blackwell GPUs (`sm_120a` RTX 5090 / RTX PRO 6000, `sm_121a` DGX Spark GB10, `sm_100a` / `sm_103a` B200 / B300).

## Core Technical Highlights

### 1. Native Blackwell Kernels (`sm_120a` / `sm_121a` & `sm_100a` / `sm_103a` `tcgen05`) & Wave 4.5 Lossless Prefill
- **Datacenter Blackwell `tcgen05` UMMA (`kernels/common/tcgen05.cuh`, `S1.1`):** CUTLASS-verified SMEM/UMMA descriptors (`version=1`, CuTe `Swizzle<B,4,3>`, `SfKMajorAtom` TMEM scale staging via `tcgen05.cp.32x128b.warpx4`, PTX 8.7+ `tcgen05.fence::after/before_thread_sync`, cached per-device dispatch, `INGINE_SM100_TCGEN05=auto|1|0`) powering `prefill/wgemm.cu` (`UTCOMMA`/`UTCQMMA`), `batch/moe.cu` (`128x{16,32}` NVFP4/MXFP8), `prefill/fp8_gemm.cu` (`128x128` `UTCQMMA`), and `batch/dense.cu::head_sample_nvfp4` (`128x64` BF16 `UTCHMMA`) with `STACK:0` and `LOCAL:0` in `sm_100a` SASS.
- **Block-Scaled MoE & Wave 4.5 Lossless Prefill:** Native `mxf4nvf4` and `mxf8f6f4` Tensor Core kernels for both prefill and batched decode (`BatchDecoder::expert_kernel` hits `99.3%` of GB10's `231.38 GB/s` streaming DRAM roofline). Wave 4 + Wave 4.5 fused 4-tap `static_conv` inside `dense::mix`, fused last-CTA NVFP4 act-quant with hardware `discard.global.L2` (`CCTL.E.RML2`), and 1-barrier double-buffered FP8 sliding attention deliver **`37,524 tok/s` (`8K`) / `26,786` (`128K`)** on `1x RTX PRO 6000` and **`6,667 tok/s` (`8K`) / `4,891` (`128K`)** on `1x GB10`.
- **Custom FP8 Dense GEMM (`fp8_gemm.cu`):**
  - `128x128` prefill MMA (`mma.sync.m16n8k32` on `sm_120a`/`sm_121a`, `149.4 TFLOP/s` on GB10; `tcgen05.mma.kind::f8f6f4` on `sm_100a`/`sm_103a`) with fused `OUTER_VEC_32F` epilogue.
  - High-occupancy small-grid decode tiles (`64x64`, `32x32`, `16x32`, `16x16`, `16x8`, zero spills) that lift narrow `BatchDecoder` projections (`K`/`V`/`K_dyn`/`V_dyn`/`Wo`) by **`2.1-2.7x`** on 48-SM GPUs while leaving the `128x128` prefill machine code byte-identical.
- **Stage 0 & Step 1 Low-Latency Decode (`c = 1`):** `CL=16` `router_mma`/`gates_mma`, fused `mix_router` prologue (`-24` launches/step), `INGINE_PDL_HOIST=auto` pre-`pdl_wait` weight/scale hoisting (`-35..-36 us/verify` on `1x PRO 6000`), opt-in `--spec-widths wide16` (`BLOCK=16` / `Gamma=15` verify across `attn`/`moe`/`dense`/`head`/`selector`, `S3.2`), and opt-in O(1) `--prompt-lookup` (`PromptLookupIndex`, greedy `min_match=16`).
- **Fused BF16 Gates & Relative Logits:** Fused `gate_fg_apply_bf16` (both FP8 and PICO12 paths), BF16 MMA `rel_logits`, and zero-copy `NVFP4` LM head (`head_sample_nvfp4` / `head_topk16_nvfp4`).

### 2. Bit-Exact 100% Lossless Mode (`PICO12` + `CERT_HEAD`)
- **`PICO12` (`--dense-pico12`):** Bit-exact 12-bit BF16-native dense weight packing (`75.1%` of BF16 bytes, `0` bits reconstruction error via per-row CSR outliers and 7-op `decode4`), paired with a fused tiled BF16 MMA GEMM (`kb::pico12_gemm`, zero spills, **`1.75–1.84×`** faster than unpack+cuBLASLt on `wproj`, `-38.1 MiB` scratch VRAM).
- **`CERT_HEAD` (`--cert-head`):** Mathematically certified Cauchy-Schwarz greedy LM head using an NVFP4 proxy (`~259 MB`) plus outward-rounded row error bounds to discard provably suboptimal rows and verify all remaining candidates with exact PICO12/BF16 arithmetic — guaranteeing **100% bit-exact greedy (`T=0`) parity**.

### 3. `BatchDFlash2`, AngelSpec `D-cut` & Single-Pass Exact Rejection Sampling
- **`BatchDFlash2` (`GAMMA=7`):** 5-layer batched block-diffusion drafter (`MXFP8` weights + `FP8` KV rings = `1.545 GB` for 32 slots, WMMA GQA, auto-selected when `--dflash2-dir` and `--batch-spec >= 5`), with `32×32K` continuous batching and automatic `256K` solo fallback.
- **Zero-Logit-Buffer Single-Pass Exact Leviathan Rejection Sampling (`INGINE_BATCH_REJECTION_SAMPLE=1`):**
  - `BatchDFlash2` samples from the temperature-scaled top-16 support and returns device-side `(support_ids, support_probs, support_picked)` (`+29 KiB` VRAM).
  - The fused `BF16`, `PICO12`, and `NVFP4` batch heads accumulate exact target support logits and outside-support online softmax/Gumbel-max statistics in a **single pass** with **zero vocab-sized logits buffer** and **zero register spills**.
  - Preserves the **100% exact target distribution** (verified over 8,192 CUDA graph replays and `3×295` `inkqc`) while raising `avg_accept_len` from **`2.86 → 3.74`** at `T=0.8`.
- **AngelSpec-Inspired `D-cut` Verification (`INGINE_BATCH_DCUT=1`):** Global marginal-gain prefix allocation across all active batch lanes (`theta=0.15` auto-tuned for GB10 MoE) with 16-row CUDA graph bucketing (`INGINE_BATCH_DCUT_BUCKET=16`) and collapsed `M_exec` keys.

### 4. Batched Short-Prompt Prefill & Zero-VRAM Persistent Prefix Cache
- **GPU `clone_slot` Forking (`INGINE_MIN_FORK_PREFIX=32`):** Automatically forks shared prefixes (`>=32` net tokens) across concurrent arrivals in a single pass.
- **Batched Short-Prompt Prefill (`INGINE_BATCH_SHORT_PREFILL=1`):** Prefills short prompt suffixes (`<=256` tokens) across all ready slots simultaneously via `BatchDecoder::step` followed by a single batched `batch_draft_slots` call, cutting `c=24` burst TTFT by **45–60%**.
- **Persistent Prefix Anchors:** LRU anchor pool detecting `<|end_message|>` / `<|im_end|>` boundaries with zero extra VRAM allocation (up to **`19.9×`** TTFT reduction on repeated 6K system prompts).

### 5. Multi-Rank Tensor Parallelism (`TP in {1, 2, 4, 8}`) & Live Observability
- **Generalized `TP=1/2/4/8` Engine (`S2.1`):** All attention, MoE (all 6 widths `{1152, 576, 288, 160, 144, 128}`, including exact `160/128` MXFP8 `L20-23` sharding at `TP=8`), dense, prefill, batch, `DFlash2`, and `head_reject_merge_tpN` (`TpVocabBounds` for uneven `200,058` vocab shards) paths scale cleanly across 1, 2, 4, or 8 ranks, with TCP `TpControl` fan-out (`1/3/7` workers) and preserved `TP=2` stdio compatibility.
- **Pluggable `tp_comm/` Backends (`S2.2`):**
  - `roce_uma`: Dual-rail 200 GbE RoCEv2 UMA backend (`2x DGX Spark` `TP=2`, 48-CTA FP32/BF16 AllReduce, CUDA-Graph-safe `K=4` pipelined bulk RDMA `>=8 MiB`, `bf16-moe` wire, `6.3x` 32-CTA sampled gather). See [`docs/tp2_architecture.md`](tp2_architecture.md).
  - `nvls`: CUDA VMM `cuMulticast*` + `multimem.ld_reduce` / `multimem.st` backend for intra-node `TP=2/4/8` on NVLink 5 (`8x B200`).
  - `p2p` & `loopback`: Direct CUDA peer-access backend with Unix-socket `SCM_RIGHTS` bootstrap (coordinated `auto` fallback from `nvls`) plus single-GPU multi-rank `loopback` for `$0` pre-flight testing. `libibverbs` is optional. See [`tp_comm/README.md`](../tp_comm/README.md).
- **Vision ON & Live Telemetry:** Built-in ViT multimodal support enabled by default (`TP=1`), OpenAI SSE `timings`, lock-free `GET /v1/telemetry` (JSON) & `GET /metrics` (Prometheus), plus bundled [`.omp/extensions/frankengine-parallel.ts`](../.omp/extensions/frankengine-parallel.ts) for single-chat multi-lane fan-out.

## Repository Layout

```text
Frankengine/
├── engine/         # C++/CUDA Blackwell engine (TP=1/2/4/8, sm_120a/121a/100a/103a tcgen05, FP8/PICO12/NVFP4, DFlash2, BatchDFlash2)
├── tp_comm/        # Pluggable CommBackend: RoCEv2 UMA (TP=2), NVLS multimem / P2P / loopback (TP=2/4/8)
├── scripts/        # Hardware launchers (GB10, RTX 5090, RTX PRO 6000, B200/B300), b200_bringup.sh, colab-g4 kit, bench_matrix.py
├── .omp/           # Single-chat parallel fan-out extension (frankengine-parallel.ts)
├── docs/           # 10K tok/s roadmap, benchmarks, architecture, RTX 5090/Blackwell runbook, optimization ledger
├── reports/        # Full interleaved qualification & ablation reports
├── LICENSE         # Apache-2.0
└── NOTICE          # Upstream & third-party copyright and license attributions
```
