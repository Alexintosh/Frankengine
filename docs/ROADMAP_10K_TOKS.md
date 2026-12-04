# Frankengine - Engineering Roadmap to `10,000 tok/s`

<p align="center">
  <img src="assets/frankengine_ascent_10k.png" alt="Frankengine - The Ascent to 10,000 tok/s" width="900"/>
</p>

> **Central North Star (Goal B):** **`10,000 tok/s` single-stream (`c = 1`, `<= 100 us/token`)** on `thinkingmachines/Inkling-2-Mini` (`30B-A3.6B` Looped MoE, 48 layer visits/token) running on **`8x B200 NVLink 5`** (or higher-bandwidth fabric), grounded in real measurements from **`1x DGX Spark (GB10)`**, **`2x DGX Spark (TP=2 RoCEv2)`**, and **`1x RTX PRO 6000 Blackwell (96 GB)`**.
>
> **Last updated:** 2026-12-04 (`1x NVIDIA B200` live silicon qualification complete: **Goal A ACHIEVED at `10,654.3 tok/s` aggregate / `11,735 tok/s` pure decode / `13,161 tok/s` steady-state (`c=768`)** with `SWIZZLE_128B K_STEP=256` `tcgen05` UMMA; all 4 `tcgen05` kernels 100% parity PASS + `ingine-validate` `330/330` `98.2%` top-1; `c=1` B200 dual-die launch floor measured via `nsys`)

---

## 1. Two Distinct `10,000 tok/s` Goals

Always separate **single-stream latency throughput (Central North Star)** from **aggregate serving throughput** - they sit on completely different hardware curves:

| Goal | Definition | Minimum Hardware | Current Best Measured (`2026-12-04`) | Achievable Target |
|---|---|---|---|---|
| **Goal B (Central North Star) - Single-Stream `10,000 tok/s`** | `c = 1` (`<= 100 us/token`, 1 user!) | **`8x B200` (`TP=8` NVLink 5)** | **`726.3` Code / `711.7` Chat** (`1x B200` lossless, `fine2`/`wide16` adaptive) · `438.3` geo / `732.5` Code (`1x PRO 6000`) · `142-264` (`2x Spark`) | **`10,000-12,500 tok/s`** (`8x B200` + `Gamma=15` + NVLS + megakernel) |
| **Goal A (Milestone) - Aggregate `10,000 tok/s`** | Multi-user batched serving (`c = 64..768`) | **`1x B200` (183 GB HBM3e)** | **`ACHIEVED: 10,654.3 tok/s` agg / `11,735` dec / `13,161` steady (`c=768`, `1x B200`)** · `9,528` agg (`c=512`) · `5,812` agg (`c=128`, `1x PRO 6000`) | **`10,000-15,000 tok/s`** (`1x B200`, DONE!) · **`60K-100K`** (`8x B200`, `DP=8`) |
| *Supporting - Lossless Cold Prefill* | `8K..128K` single-stream TTFT & `S3.1` rollout speed | `1x GB10` / `1x PRO 6000` / `1x B200` | **`37,524` (`8K`) / `26,786` (`128K`)** (`1x PRO 6000`) · **`26,784` (`2K` chunks, `+84.5%` from `tcgen05`)** (`1x B200`) · **`6,667` (`8K`) / `4,891` (`128K`)** (`1x GB10`, #1 public) | `> 120K tok/s` (`1x B200` `sm_100a`) |

> **Hard Physical Wall on `1x B200` for `c = 1` (Calibrated on Live B200 Silicon, 2026-12-04):** Even with `0 us` launch overhead and `Gamma=15` (`M=16`, ~`9 GB` HBM3e reads per verify), `9 GB / 6-8 TB/s = 1.125-1.50 ms` minimum HBM read time -> theoretical `1x B200` `c = 1` ceiling is **`~2,500-4,200 tok/s`**. Real B200 `nsys` traces (`M=1` `2.65 ms` / `377.6 tok/s`, `M=8` `5.15 ms` / `726.3 tok/s`) further revealed a **`~1.2-1.5 ms` dual-die launch/barrier floor** (`4.4-9.5 us/kernel` across 48 visits) plus warp-MMA `moe.cu` running at `~2.0 TB/s` (33% HBM3e). Closing `c=1` on `1x B200` past `1,500-2,500 tok/s` requires `tcgen05` decode MoE + persistent Megakernel fusion; reaching **`10,000 tok/s` single-stream (`c = 1`) strictly requires `8x B200 NVLink 5` (`64 TB/s`)** (or `NVL72`).

---

## 1B. Live Progress Dashboard Toward Goal B (`10,000 tok/s` `c = 1`)

| Stage / Track | Status (`2026-12-04`) | Key Verified Progress | Next Concrete Action |
|---|---|---|---|
| **Stage 0 (`T_fixed` & `sm_120a` `c=1`)** | **`[DONE - Merged @ efddfd9]`** | `S0.1/0.2/0.3` R1-R3 + `DRAFT-01..04` + `S0.3b` PDL hoisting (`-35..-36 us/verify`, `0` variance) + `S0.3c` `PromptLookupIndex` (`+1.9%` copy, `0` regr.) merged. `1x PRO 6000`: `ALL 73` `438.3` geo, `Thinking c=1` `455.0`, Code `c=1` **`732.5 tok/s`**. | Optional: single-weight-read `M=16` `gemv`/`gates` + `S0.4` solo `M=15` warp-GEMV top-16. |
| **Prefill & Batch (`Wave 3 + 4 + 4.5`)** | **`[DONE - Merged @ 6536cdd]`** | Lossless prefill **`37,524 tok/s`** (`1x PRO 6000`) & **`6,667 tok/s`** (`1x GB10`, beats TensorFold v3 across `8K..128K`); Wave 3B/3C `BatchDFlash2` `58%` graph hit, **`4,106 tok/s`** (`c=64`). Accelerates `S3.1` rollout collection `~2x`. | Follow-up batch item: bucketize `BatchDecoder` graphs (`81/115` bypasses at `c=64`). |
| **Stage 1 (`1x B200` `sm_100a` `tcgen05`)** | **`[DONE - GOAL A ACHIEVED ON LIVE B200!]`** | All 4 `tcgen05` UMMA kernels passed 100% parity on real `1x NVIDIA B200` (`CUDA 13.2.86`, `5,982 GB/s` D2D probe, `ingine-validate` `330/330` `98.2%` top-1, `KL 0.006266`). Upgrading `wgemm_sm100` & `native_expert_sm100` to `SWIZZLE_128B` `K_STEP=256` + 3-stage `cp.async` pipelining boosted prefill **`+84.5%`** (`14.5K -> 26.8K`), `c=128` to **`5,542 agg / 6,958 dec`**, `c=512` to **`9,528 agg / 10,697 dec`**, and **`c=768` to `10,654.3 agg / 11,735 dec / 13,161 steady-state`** (153.8 GB VRAM, 37 GB free). | `c=1` B200 follow-up: `tcgen05` decode MoE + Stage 4 persistent Megakernel (high ROI even on `1x B200` due to measured `1.2-1.5 ms` dual-die launch floor). |
| **Stage 2 (`8x B200` `TP=8` + `NvlsBackend`)** | **`[PRE-FLIGHT DONE - GB10 Verified]`** | **`S2.1` (`TP in {1, 2, 4, 8}` across kernels, `TpRuntime`, `Decoder`, `Prefiller`, `BatchDecoder`, `DFlash2`, `TpControl`, uneven `200,058` vocab, `L20-23` MXFP8 `160/128` split, odd TP=8 projection rows) & `S2.2` (`NvlsBackend` `multimem` + `P2PBackend` + `loopback`, optional `libibverbs`, `sm_100a`/`sm_121a`) implemented and verified on GB10 (`compute-sanitizer` 0 errors, `$0` B200 cost)!** | **Live `8x B200` bring-up:** benchmark `NvlsBackend` AR latency (`< 2.5 us`), `TP=8` `c=1` round time (`<= 0.80 ms`), and `33/33` golden parity. |
| **Stage 3 (`DFlash2-G15`, `BLOCK=16`)** | **`[ENGINE S3.2 DONE @ efddfd9; S3.1 PILOT MERGED]`** | **`S3.2` engine `BLOCK=16` (`--spec-widths wide16`, `240`-edge selector, `M=16` `attn`/`moe`/`dense`/`head` live on `Inkling-2-Mini`, `+40 MB` VRAM, `0` spills) MERGED!** `Looped2LDFlash2` pilot merged (`30a662f`). | **`S3.1` (`1x B200`, ~6-10h):** Full `15M-30M` token `tv_accept` distillation (`lr=2e-4..5e-4`, `15K-30K` steps) to prove `alpha+1 >= 8.5`. |
| **Stage 4 (`Persistent Loop-Core Megakernel`)** | **`[TODO - 8x B200 Sprint]`** | Roofline & microsecond budget locked (`120 us -> < 40 us` visit overhead). | **`S4.1`:** Persistent `sm_100a` megakernel for `layers 6..17 x 3` with inline `multimem` NVLS reductions. |

---

## 2. Two-Point Calibrated Roofline (What `RTX PRO 6000` Revealed)

With two real single-GPU Blackwell data points on identical code (`spark-bench` FP8, `ALL 73`, `c = 1`):

| Hardware | Streaming BW | SMs | `ALL 73` (`c=1`) | Median Step | `Thinking c=24` | `Decode @128K` (Exact) |
|---|---:|---:|---:|---:|---:|---:|
| `1× DGX Spark (GB10, sm_121a)` | `231.4 GB/s` | `48` | `82.1 tok/s` | `34.0 ms` | `522.7 tok/s` | `42.8 tok/s` |
| `1× RTX PRO 6000 (sm_120a)` | `1,792 GB/s` (`7.75×`) | `188` | `398.4 tok/s` (`4.85×`) | `7.0 ms` | `2,339.9 tok/s` (`4.48×`) | `241.0 tok/s` (`5.63×`) |

Fitting the linear roofline $T_{\text{step}}(BW) = T_{\text{fixed}} + \frac{\text{Bytes}}{BW}$ across both measured GPUs:

$$\text{Bytes}_{\text{eff}} = \frac{34.0 - 7.0}{\frac{1}{231.4} - \frac{1}{1792}} \approx \mathbf{7.17\text{ GB/round}} \qquad \Longrightarrow \qquad T_{\text{fixed}} = 7.0 - \frac{7.17}{1.792} \approx \mathbf{3.00\text{ ms/round}}$$

### Why `T_fixed ≈ 3.0 ms` Is the #1 Enemy of Fast GPUs

| GPU Topology | BW Time (`7.17 GB / BW`) | Current `T_fixed` | Share of Round Spent in `T_fixed` | Out-of-the-Box `c=1` (`2.8–4.5` tok/step) |
|---|---:|---:|---:|---:|
| `1× DGX Spark` (`231 GB/s`) | `31.0 ms` | `3.0 ms` | `9%` | `82–155 tok/s` *(BW-bound)* |
| `1× RTX PRO 6000` (`1,792 GB/s`) | `4.0 ms` | `3.0 ms` | **`43%`** | `398–445 tok/s` *(half launch-bound!)* |
| `1× B200` (`8,000 GB/s`) | `0.90 ms` | `3.0 ms` | **`77%`** | `~800–1,300 tok/s` *(wasted HBM3e!)* |
| `8× B200 TP=8` (`64,000 GB/s`) | `0.11 ms` | `3.0 ms` | **`96%`** | `~1,000–1,500 tok/s` *(completely stalled!)* |

**Where the `3.0 ms` comes from today:**
1. **`SpecLoop::generate_host_verified` (`src/model/spec.cpp`):** Unlike TP=1 DSpark (which uses a device-side CUDA Graph conditional switch with zero CPU roundtrip), solo `DFlash2` still synchronizes the host every round (`proposal_host_` D2H → CPU width dispatch → `set_inputs` H2D → verify → `done_` sync → commit).
2. **`~680` discrete CUDA kernel launches per round:** `48` target visits × `~12` micro-kernels (`mix`, `gates`, `wproj`, `attn`, `wo`, `conv`, `mix`, `gates`, `router`, `moe_select`, `moe_up`, `moe_down`, `conv`) + `~100` `DFlash2` kernels (`commit` + `5` layers + `head` + `selector`). At `~3–4 µs` per launch/barrier boundary, launches alone consume `~2.0–2.5 ms`.
3. **Unfused solo `DFlash2` `M=7` head + commit:** `head::project_nvfp4` materializes `7 × 200K` floats (`5.6 MB`) → `topk_candidates` → `best16` (3 kernels; batch `head_topk16_nvfp4` uses `TM=32` MMA tiles which regressed `M=7` solo by `+0.88 ms`).

---

## 3. Why `Inkling-2-Mini` Fits `8x B200` (`TP=8` or `TP=8 Attn + EP=8 MoE`)

Nearly every sharded dimension of both `Inkling-2-Mini` and `DFlash2` divides cleanly by 8:

| Dimension | Full Model (`TP=1`) | Per-GPU Shard (`TP=8`) | Block Alignment Note |
|---|---:|---:|---|
| Target Q / KV Heads | `24 Q / 8 KV` (3:1 GQA) | **`3 Q / 1 KV`** | Exact |
| Target MoE Intermediate `I` (L0-19 NVFP4) | `1,152` | **`144`** (`9x` 16-elem NVFP4 blocks) | Exact |
| Target MoE Intermediate `I` (L20-23 MXFP8) | `1,152` | **`160` (ranks 0..5) / `128` (ranks 6..7)** | Exact `6*160 + 2*128 = 1,152` (`S2.1` implemented!) |
| Target Vocabulary `V` | `200,058` | **`25,008`** (`v_end` uneven last shard) | Exact (`TpVocabBounds` in `S2.1`) |
| `DFlash2` Q / KV Heads | `32 Q / 8 KV` (4:1 GQA) | **`4 Q / 1 KV`** | Exact |
| `DFlash2` MLP Intermediate `I` | `6,912` | **`864`** (`27x` 32-elem blocks) | Exact |

> **`S2.1` Implemented Solution for `L20-23` MXFP8 (`9076d61`):**
> - **Implemented (`Pure TP=8`, zero weight padding):** Ranks `0..5` own `I_local = 160` (`5 x 32` MXFP8 blocks) and ranks `6..7` own `I_local = 128` (`4 x 32` blocks), summing to exact `1,152` across all 8 ranks with zero wasted MoE bytes and exact 32-element MXFP8 block alignment on every rank. All 6 widths (`{1152, 576, 288, 160, 144, 128}`) are supported across decode, prefill, and batch MoE (`sm_120a`/`sm_121a` and `sm_100a`/`sm_103a` `tcgen05`).
> - **Optional future A/B on live `8x B200`:** Benchmark `TP=8` Attention + `EP=8` MoE (`16` full `I = 1,152` experts/GPU) vs pure `TP=8` once `8x B200` silicon is live.

---

## 4. Microsecond Budget for `10,000+ tok/s` (`c = 1` on `8× B200 NVLink 5`)

$$\text{tok/s} = \frac{\alpha + 1}{T_{\text{verify,BW}} + T_{\text{NVLS}} + T_{\text{launch}} + T_{\text{draft}}}$$

| Component (`8× B200`, `TP=8`, `M = 16` verify, `Γ = 15` `DFlash2`) | Budget (`µs`) | How It Is Achieved |
|---|---:|---|
| **Target Verify HBM3e Reads** (`~9.0 GB / 64 TB/s` @ 85% eff.) | **`165 µs`** | `sm_100a` `tcgen05` NVFP4/FP8 MMA, 8-way sharded weights + KV |
| **96× Target AllReduces (`NVLink 5 NVLS / SHARP`)** | **`240 µs`** | Hardware `multimem.ld_reduce` / `multimem.st` (`~2.5 µs`/AR, 0 CPU proxy) |
| **Fused Visit Overhead / Persistent Megakernel Barriers** | **`120 µs`** | Fused `mix+gates+norm`, `conv+res`, `router+topk`, persistent loop-core `6..17`, zero host sync |
| **`DFlash2` `Γ=15` Draft (`TP=8` sharded)** | **`190 µs`** | `64 MB/GPU` (`~10 µs` BW) + `10×` NVLS (`25 µs`) + `M=15` fused GEMV top-16 head (`45 µs`) + fused selector (`20 µs`) + commit (`30 µs`) + launch (`60 µs`) |
| **Sharded Head + Exact Sample/Reject (`80 B/row × 16 = 1.28 KB`)** | **`35 µs`** | Single-pass `RejectShardPartial` over `NVLS` allgather (`1.28 KB`/rank) |
| **Total Round Time ($T_{\text{round}}$)** | **`750–850 µs`** | **`0.75–0.85 ms/round`** |

### Resulting Throughput (`c = 1`)

| Drafter Horizon | Expected `α + 1` (Code / Math / Reasoning) | At `0.80 ms/round` | At `0.85 ms/round` |
|---|---:|---:|---:|
| Current `DFlash2` (`Γ = 7`) | `4.5 – 5.5` | `5,625 – 6,875 tok/s` | `5,294 – 6,471 tok/s` |
| **Distilled `DFlash2` (`Γ = 15`, `ARCH-06b`)** | **`8.5 – 10.0`** | **`10,625 – 12,500 tok/s`** | **`10,000 – 11,765 tok/s`** |

*(Even with `Γ = 7`, `8× B200` hits `~6–7K tok/s`; crossing **`10,000 tok/s`** strictly requires **BOTH** `T_round ≤ 0.85 ms` **AND** `Γ = 15` distillation `α + 1 ≥ 8.5`!)*

---

## 5. Phased Execution Plan ("Prove Locally on PRO 6000 First, Rent B200 Last")

Every stage has an objective **Go/No-Go gate** on cheaper hardware before spending compute on the next tier.

### Stage 0 - Kill `T_fixed` (`3.0 ms -> < 0.8 ms`) on `1x RTX PRO 6000` (`sm_120a`) `[CORE DONE - Optional Polish]`
*Zero B200 rental cost! Every microsecond cut here directly compounds on `1x PRO 6000`, `1x/2x Spark`, and `8x B200`.*

- **`S0.1` (`[DONE]` - `EXP-046`) - Nsight Systems Trace on `1x RTX PRO 6000`:**
  - Captured exact us breakdown (`moe_up 2.57 ms`, `gemv_mma 1.95 ms`, `moe_down 1.61 ms`, `attn 0.76 ms`, `gates 0.66 ms`, `mix 0.55 ms`, `router 0.43 ms`).
- **`S0.2` (`[DONE]` - `EXP-045`) - Zero-Host-Sync Device-Conditional `SpecLoop` for `DFlash2` (`src/model/spec.cpp`):**
  - Ported solo `DFlash2` onto `capture_switch` (`INGINE_DFLASH2_DEVICE_LOOP=1`, default ON) with overlapped `DFlash2::advance()`, eliminating mid-round host sync.
- **`S0.3` (`[DONE]` - `EXP-046/047/048/053`) - Per-Visit Micro-Kernel Fusion & Fast Draft (`R1/R2/R3` + `DRAFT-01..04`):**
  - Landed `CL=16` `router_mma` (`-51%`, `-237 us`), `gates_mma` (`-16%`, `-273 us`), `mix_router` prologue fusion (`-24` launches/step, `-87 us`), `R2-A` fast `DFlash2` kernels + high-SM GQA (`-20.8%` draft), `DRAFT-01..04` fused FP8 commit (`15 -> 2` launches, `-14.8%` GB10 draft), and `DpWidthPolicy` (`EXP-049`).
  - *Result on `1x RTX PRO 6000`:* `ALL 73` geomean **`398.4 -> 438.3 tok/s`**, `Thinking c=1` **`412.2 -> 455.0 tok/s`** (`487` med), Live API Code `c=1` **`732.5 tok/s`** (`535.8` thinking on), `quality guard 30/30 PASS` (`450.6` geo).
- **`S0.3b` (`[DONE]` - Merged @ `efddfd9`, `EXP-058`) - Pre-`pdl_wait` Hoisting & Post-Loop `lm_head` `pdl_trigger()`:**
  - Implemented `INGINE_PDL_HOIST=auto|0|1` (default ON): hoisted first weight/scale loads ahead of `pdl_wait_fenced(zero)` in `nvfp4_head`, `gates`, `gemv`, `mix`, and deferred `pdl_trigger()` post-loop in `nvfp4_head.cu` (confirmed in `sm_120a` SASS, `44` regs / `0` spills). Verified A-B-B-A on `1x RTX PRO 6000`: **`-35.3 to -36.0 us/verify`** (`0` variance; chat `553.0->555.8`, code `540.1->542.7 tok/s`), `100%` identical on FP8 greedy, `exact` (`PICO12+CERT`), and `T=0.8` sampled.
- **`S0.3c` (`[DONE]` - Merged @ `efddfd9`, `EXP-058`) - Opt-In O(1) `PromptLookupIndex` (`min_match_len=16`, Greedy `B=8/16`):**
  - Zero-malloc 2-way hash ring (`8,192` tokens, `min_match_len=16`, strictly `T=0` greedy, guards negative multimodal image tiles & `>= UNPADDED_VOCAB`). Verified on `1x RTX PRO 6000`: `+1.9%` on verbatim C++ copy (`679.6 -> 692.7 tok/s` `B=8`, `0` regression on normal coding `556.6 vs 556.5`) and drives live `M=16` bursts (`5.45 -> 6.50 tok/verify` with `--spec-widths wide16`).
- **`S0.4` (`[PARTIAL - Opt-In Only]`) - Solo `M=7..15` Native Fused NVFP4 Top-16 Draft Head:**
  - `project_topk16_small` (`EXP-045`) passed bit-exact (`0` spills) but regressed on 48-SM GB10 (`REG:62` vs `44`) -> kept opt-in (`INGINE_DFLASH2_GEMV_TOPK=1`). Revisit for `M=15` (`BLOCK=16`) on high-SM `sm_100a` / `sm_120a`.

---

### Stage 1 - Goal A (`10,000+ tok/s` Aggregate) on `1x B200` (`sm_100a`) `[PRE-FLIGHT DONE - Ready for 1x B200]`
- **Supporting Prefill Foundation (`[DONE]` - Wave 4 `2caf3f0` + Wave 4.5 `f8b10a2`):**
  - 100% lossless prefill acceleration merged: fused loop gates + FP8 MMA sliding attention + fused post-conv (`4.5A`) + fused NVFP4 MoE act-quant with hardware `discard.global.L2` `CCTL.E.RML2` (`4.5B`) + 1-barrier double-buffered sliding attention (`4.5C`).
  - Verified **`37,524 tok/s`** (`8K`) / **`26,786 tok/s`** (`128K`) on `1x RTX PRO 6000` (`+27%` vs pre-Wave 4) and **`6,667 tok/s`** (`8K`) / **`4,891 tok/s`** (`128K`) on `1x GB10` (**beating TensorFold v3 across all 8K-128K**). Also cuts `S3.1` rollout generation time `~2x`.
- **`S1.1` (`[PRE-FLIGHT DONE]` - `sm_100a` SASS Verified, Ready for `1x B200`) - `sm_100a` / `sm_103a` `tcgen05` Native Blackwell Kernels:**
  - Added `kernels/common/tcgen05.cuh` (CUTLASS-verified SMEM/instruction descriptors, CuTe `Swizzle<B,4,3>` helpers, `SfKMajorAtom` scale layout, TMEM alloc/dealloc/cp/mma/ld/fence PTX wrappers, cached per-device dispatch, `INGINE_SM100_TCGEN05=auto|1|0` kill switch) + host-side `kernels_tcgen05_desc` bitfield test.
  - Ported all 4 hot GEMM kernels to `sm_100a`/`sm_103a` `tcgen05` UMMA: `prefill/wgemm.cu` (NVFP4/MXFP8 block-scaled `UTCOMMA`/`UTCQMMA`, fused SwiGLU/quant/DownCombine, clean BF16 fallback when disabled), `batch/moe.cu` (`128x{16,32}` NVFP4/MXFP8 `UTCOMMA`/`UTCQMMA` across all 6 TP widths + PDL), `prefill/fp8_gemm.cu` (`128x128` FP8 `UTCQMMA` with `SWIZZLE_64B`), and `batch/dense.cu::head_sample_nvfp4` (`128x64` BF16 `UTCHMMA` with `SWIZZLE_128B` and exact `decode_e2m1_byte_scaled`). Verified `STACK:0`, `LOCAL:0` in `sm_100a` SASS across all 4 modules and 0 errors under GB10 `compute-sanitizer --tool memcheck`.
  - Added `b200` (`MAX_CTX=1M`, `MAX_BATCH=128`, `BATCH_CTX=32K`, `BATCH_TC_MOE=1`) and `b200-exact` profiles in `scripts/config.sh`, `scripts/serve_b200.sh`, and one-command `scripts/b200_bringup.sh`.
- **`S1.2` (`[DONE]` - Wave 3 `6536cdd`) - High-Concurrency `BatchDecoder` & `BatchDFlash2` Graph Bucketing:**
  - Wave 3B (`GATE/SMS auto`, `+4.3..6.6%` `c=16..32`) and Wave 3C (`BatchDFlash2` graph bucketing: `58%` graph hit rate, `1.8 ms/step` draft, **`4,106 tok/s`** at `c=64` on `1x PRO 6000`) merged.
  - *Next batch polish (`S1.2b`):* Bucketize `BatchDecoder` verify graphs (currently bypassed on `81/115` steps at `c=64` on PRO 6000).
- **Stage 1 Gate (on `1x B200`):**
  - **Goal A ACHIEVED:** `Thinking c=64..128` **`>= 10,000 tok/s` aggregate** (`0` errors, `30/30` guard PASS).
  - `c = 1` (`Gamma = 7`): **`>= 1,800-2,400 tok/s`** (`step <= 1.5 ms`).

---

### Stage 2 - `8x B200` `TP=8` + `NvlsBackend` (`NVLink 5 SHARP`) `[PRE-FLIGHT DONE - Ready for 8x B200]`
*Both `S2.1` and `S2.2` have been implemented and verified on GB10 (`sm_121a` + `sm_100a` PTX build, `compute-sanitizer --tool memcheck` 0 errors) at `$0` B200 rental cost.*

- **`S2.1` (`[PRE-FLIGHT DONE]` - GB10 Verified) - Generalize `TpLayout`, Kernels & Runtime to `TP in {1, 2, 4, 8}`:**
  - Generalized `attn`, `attn_batch`, `prefill/attention`, `prefill/rows`, `prefill/fp8_gemm`, `prefill/gemm`, `batch/dense` (`TunedGemm`), `dense/gemv` (`output_stride`), `moe`, `prefill/wgemm`, `batch/moe`, and `head_reject_merge_tpN` (`TpVocabBounds`) across `hkv in {8, 4, 2, 1}` and expert widths `{1152, 576, 288, 160, 144, 128}` (including TP=8 `L20-23` MXFP8 `160/128` split, NVFP4 `144->160` pad, uneven `200,058` vocab shards, and odd TP=8 projection offsets `SEG_K=819`, `R=1075/1083`).
  - Generalized `TpRuntime`, `Decoder`, `Prefiller`, `BatchDecoder`, `DFlash2`, `BatchDrafter`, CLI apps (`serve`, `bench`, `batch`, `validate`), and `TpControl` TCP fan-out (`1/3/7` workers with handshake and timeout, preserving Dual-Spark `TP=2` stdio compatibility).
- **`S2.2` (`[PRE-FLIGHT DONE]` - GB10 Verified) - `NvlsBackend` + `P2PBackend` + `loopback` behind `tp_comm::CommBackend`:**
  - Implemented CUDA VMM `cuMulticast*` + `multimem.ld_reduce` / `multimem.st` (`NvlsBackend`), `P2PBackend` with Unix-socket `SCM_RIGHTS` bootstrap (stale-socket recovery, coordinated `auto` fallback to P2P, eager kernel preload for `CUDA_MODULE_LOADING=LAZY`), single-GPU multi-rank `loopback`, and optional `libibverbs` build.
  - Verified `test_intra_node_bootstrap` (no `libcuda.so` dependency) and `test_comm_tpN` (`TP in {1, 2, 4, 8}`, eager + 3 CUDA Graph replays, `compute-sanitizer --tool memcheck` 0 errors) on GB10 (`sm_121a` + `sm_100a`).
- **Stage 2 Gate (live `8x B200` bring-up with existing `Gamma = 7` `DFlash2`):**
  - `c = 1` round time **`<= 0.80 ms`**, single-stream Code/Refactor **`>= 6,000-7,000 tok/s`**, `33/33` golden & `30/30` guard PASS.

---

### Stage 3 - Break the `Gamma = 7` Acceptance Ceiling (`ARCH-06b`: Distilled `Gamma = 15` `DFlash2`) `[PILOT MERGED @ 30a662f]`
*Can be trained in parallel during Stage 1-2 on `4x/8x B200` (~1-2 days of distillation).*

- **`S3.1` (`[PILOT DONE]` -> Full Run on `4x/8x B200`) - Distill `Inkling-2-Mini-DFlash2-G15` (`BLOCK = 16`, `Gamma = 15`):**
  - `Looped2LDFlash2` (`BLOCK=16`, `K=3`, `W=4K-8K`, zero-cost context-KV aliasing, `59` pytests PASS) and `tv_accept` pipeline are merged (`30a662f`, `EXP-053`).
  - Full run: scale on-policy rollouts (`10M-50M` tokens, now `2x` faster via Wave 4.5 prefill) at pretraining-scale LR (`2e-4..5e-4`, `10K-30K` steps), isolating `5L BLOCK=16` vs `Looped 2L BLOCK=16 (K=3)`.
  - *Note (`DEAD-07`):* Never widen pretrained `Gamma = 7` weights without retraining (proven `-4% to -11%` regression).
- **`S3.2` (`[DONE]` - Merged @ `efddfd9`, `EXP-058`) - Engine `BLOCK = 16` Support (`Decoder`, `SpecLoop`, `DFlash2`):**
  - Extended solo verify widths with `--spec-widths wide16` (`{2, 4, 6, 8, 12, 16}`, opt-in, `+40 MB` VRAM), `M <= 16` across `attn` (`92.8/95.0 KB <= 101 KB` SMEM), `moe` (128-bit `Mask128`, `10.2/9.7 KB` SMEM), `dense`, `nvfp4_head` (single weight-read 2x8 tiles, `58` regs, `0` spills), `cert_head`, `dflash2_selector` (`240` edges in 1 CTA), dynamic `DFlash2` `block_size=8|16`, and `64 B VerifyProposal` (`TP=2` verified). *(Follow-up polish: fuse `gemv`/`gates` `M=16` to single weight-read pass.)*
- **Stage 3 Gate (offline + live `8x B200`):**
  - Measured `alpha + 1 >= 8.5` on code/math/thinking (vs `4.5-5.5` for `Gamma = 7`).
  - `M = 16` verify overhead on `8x B200` `<= +100 us` vs `M = 8`.

---

### Stage 4 - Persistent Loop-Core Megakernel + Speculative Pipelining -> **`10,000+ tok/s` `c = 1`** `[TODO - 8x B200 Sprint]`
- **`S4.1` - Persistent `sm_100a` Loop-Core Megakernel (`layers 6..17 x 3`):**
  - Keep all `148` B200 SMs resident across the 36 looped visits with inline `multimem` NVLS reductions and software work-queues (eliminating remaining CUDA graph node transition latency: `120 us -> < 40 us`).
- **`S4.2` - Speculative Draft Pipelining (optional final boost):**
  - Overlap `DFlash2` draft for round `t+1` on a secondary SM partition (CUDA Green Contexts on B200) or speculatively from the predicted high-confidence tail token.
- **Final Qualification Gate (Goal B ACHIEVED):**
  - **`c = 1` sustained `>= 10,000 tok/s`** (`<= 100 us/token`) on `8x B200 NVLink 5`, `0` errors, `128K/240K` needles `PASS`, `quality guard 30/30 PASS`, `inkqc >= 285/295`.

---

## 5B. Live Bring-Up Commands (`1x B200` & `8x B200`, Ready Now on `main@9bff272`)

All `$0` code preparation for Stage 1 (`S1.1`) and Stage 2 (`S2.1` + `S2.2`) is merged on `main`. When a live B200/B300 node is provisioned:

```bash
# 1. One-command 1x B200/B300 bring-up: builds sm_100a (or sm_103a), runs CTest parity
#    with INGINE_SM100_TCGEN05=0 and =1, then benchmarks c=1 + batch c=32/64/128 (Goal A)
./scripts/b200_bringup.sh --model-dir models/Inkling-2-Mini --dflash2-dir models/Inkling-2-Mini-DFlash2

# 2. Launch 1x B200 production server (1M solo + 128x32K batch, tcgen05 auto-ON)
./scripts/serve_b200.sh fast     # or: ./scripts/serve_b200.sh exact

# 3. Verify 8x B200 intra-node NVLS / P2P collectives (tp_comm)
cmake -S tp_comm -B tp_comm/build-100a -G Ninja \
  -DINKLING_COMM_CUDA_ARCHITECTURES=100a -DINKLING_COMM_BUILD_TOOLS=ON
cmake --build tp_comm/build-100a -j
ctest --test-dir tp_comm/build-100a --output-on-failure
```

Runtime diagnostic knobs on `sm_100a` / `sm_103a`:
- `INGINE_SM100_TCGEN05=auto|1|0`: toggle `tcgen05` UMMA kernels (`wgemm`, `batch/moe`, `fp8_gemm`, `head_sample_nvfp4`) for clean A/B parity & timing against fallback.
- `INKLING_COMM_BACKEND=auto|nvls|p2p|loopback|roce_uma`: force NVLS (`multimem`), CUDA P2P, or single-GPU loopback for `TP in {1, 2, 4, 8}`.
- `--spec-widths wide16`: opt-in `BLOCK=16` (`Gamma=15`) verify engine (`S3.2`), ready for `S3.1` distilled checkpoints.

---

## 6. Key Risks & Mitigations

| Risk | Impact | Mitigation |
|---|---|---|
| **96 AllReduces dominate `TP=8` even over NVLink 5** | If `NVLS` AR is `4 us` instead of `2.5 us` -> `+144 us` (`0.95 ms` round) | Fuse `NVLS` directly into `Wo`/`MoE W2` epilogues (zero separate comm kernel launch!) + use `FP16/BF16` wire on MoE (`DEAD-02`: keep `Wo` FP32). |
| **`L20-23` MXFP8 `I_local = 144` not divisible by 32 under `TP=8`** | Native MXFP8 32-elem block scale misalignment on 4 coda layers | **RESOLVED in `S2.1` (`9076d61`):** uneven exact `160` (ranks 0..5) / `128` (ranks 6..7) MXFP8 split (`0` wasted bytes) across decode, prefill, and batch MoE (`sm_120a`/`sm_121a` + `sm_100a` `tcgen05`). |
| **Distilled `Gamma=15` `DFlash2` plateaus at `alpha + 1 ≈ 6.5-7.5` on prose** | `c=1` hits `10K+` on code/math/thinking, `~8K` on high-entropy prose | Use 2-pass iterative diffusion refinement on positions `8..15` (`+40 us` draft) + exact Leviathan rejection sampling (Track #4) + `4K-8K` drafter window + opt-in `PromptLookupIndex` (`S0.3c`) for verbatim spans. |
| **MoE `E_uniq(16)` increases DRAM bytes at `M = 16`** | `E_uniq` grows `30.6 -> 45.3` (`+48%` MoE bytes) | At `64 TB/s`, `+48%` of `110 us` is only **`+53 us`** - easily paid for by `+70%` higher `alpha + 1`! |
| **Host/HTTP overhead caps real SSE `c = 1` below engine speed** | Fast engine bottlenecked by JSON/HTTP framing at `10K tok/s` | Emit multi-token SSE chunks per accepted verify block (1 SSE event per round = `~1.2K` events/sec, not `10K`), keeping HTTP overhead `< 20 us`. |
