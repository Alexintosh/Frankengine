# Frankengine - Verified Benchmarks

All benchmarks below were measured end-to-end on live hardware running `thinkingmachines/Inkling-2-Mini` (`30B-A3.6B` Looped MoE) with `incoai/Inkling-2-Mini-DFlash2` (`GAMMA=7`, `PREFILL_CHUNK=8192`, Vision ON unless noted).

> **Last updated:** 2026-12-04 (adds live **`1x NVIDIA B200` (`sm_100a`, 183 GB HBM3e)** qualification: **Goal A `10,654.3 tok/s` aggregate / `11,735 tok/s` pure decode / `13,161 tok/s` steady-state (`c=768`)**, 100% `tcgen05` parity + `330/330` `ingine-validate` PASS, and `SWIZZLE_128B K_STEP=256` MoE speedup)

---

## 0. `1x NVIDIA B200 (183 GB HBM3e, sm_100a)` Live Qualification (`2026-12-04`)

Measured on live `1x NVIDIA B200` (`148 SMs`, `1,965 MHz` SM, `3,996 MHz` HBM3e, `1000 W`, CUDA `13.2.86`, **`6,423 GB/s` decimal / `5,981.9 GiB/s`** 512 MiB D2D copy = `80.3%` of `8.0 TB/s` pin peak) with `INGINE_SM100_TCGEN05=1`, FP8 dense/KV, NVFP4 head, and `BatchDFlash2`/`DFlash2` (`spec=7`, `thr=0.30`):

- **Parity & Accuracy:** All 4 `tcgen05` UMMA kernel suites PASS (`prefill_moe`, `prefill_batch_moe`, `prefill_rows`, `kernels_batch_reject_tp2`, `kernels_pico12`, `kernels_tcgen05_desc`, `kernels_moe`, `kernels_head`, `prefill_attention`). Full **`ingine-validate` (`330` real-weight golden stages): PASS** (`top1 0.9818`, `KL mean 0.006266`, `max 0.1197`).

| Workload (`1x NVIDIA B200`, `sm_100a`, `tcgen05=1`) | Baseline `SWIZZLE_32B` | **`SWIZZLE_128B` (`K_STEP=256`, 3-stage)** | Notes / Speedup |
|---|---:|---:|---|
| **Batch `c = 128` (`256` tok, `NATIVE=1`)** | `4,404.1` agg | **`5,541.7 tok/s` agg** (**`6,958`** dec) | `52.4 ms/step`, `verify 35.89 ms`, `41.5 GB` VRAM |
| **Batch `c = 256` (`256` tok, `TC_MOE=1`)** | `5,883.7` agg | **`7,515.7 tok/s` agg** (**`8,829`** dec) | `83.4 ms/step`, `verify 54.35 ms`, `64.0 GB` VRAM |
| **Batch `c = 512` (`256` tok, `TC_MOE=1`)** | `7,599.0` agg | **`9,527.7 tok/s` agg** (**`10,697`** dec) | `140.6 ms/step`, `verify 81.72 ms`, `108.9 GB` VRAM |
| **Batch `c = 768` (`256` tok, `TC_MOE=1`) - Goal A** | - | **`10,654.3 tok/s` agg** (**`11,735`** dec) | **`13,161 tok/s` steady-state** (`196.3 ms/step`, `153.8 GB` VRAM, `37.0 GB` free) |
| **Prefill (`prefill_model_bench`, `2K` chunk / `16K` avg)** | `22,726 / 20,949 tok/s` | **`26,784 / 24,279 tok/s`** | **`+84.5%`** vs `tcgen05=0` (`14,521` / `13,794 tok/s`) |
| **Solo `c = 1` Pure AR (`M = 1`, `512` tok)** | `377.6 tok/s` (`2.65 ms`) | `377.6 tok/s` (`2.65 ms`) | `nsys`: `4.4-9.5 us/kernel` dual-die launch floor across 48 visits |
| **Solo `c = 1` Lossless (`fine2` / `wide16` adaptive, `512` tok)** | **`726.3` Code / `711.7` Chat** | **`726.3` Code / `711.7` Chat** | `draft 0.53 ms`, `verify 5.15-5.40 ms` (`4.19-4.29 tok/v`, `21.1 GB` VRAM) |

---

## 1. `1× NVIDIA RTX PRO 6000 Blackwell (96 GB, sm_120a)` vs `1× DGX Spark (GB10, sm_121a)`

Same-harness measurement using [`knapcio/inkling-2-mini-spark-bench`](https://github.com/knapcio/inkling-2-mini-spark-bench) (`cmpbench.sh`, `MAX_CTX=262144`, `MAX_BATCH=32`, `BATCH_CTX=32768`, `BATCH_SPEC=7`, Vision ON, `0` failed requests across every step):

### A. Fast FP8 Preset (`--dense-fp8 --kv-fp8 --head-nvfp4 --draft-nvfp4`)

| Metric (`spark-bench`, Vision ON) | `1× DGX Spark` (`231 GB/s`) | **`1× RTX PRO 6000 96 GB` (`1,792 GB/s`)** | Speedup |
|---|---:|---:|---:|
| **Startup (`Vision ON`)** | **`7 s`** | **`3 s`** | **`2.3×`** |
| **VRAM Used (`256K` + `32×32K` batch)** | `~55 GiB` (`60.1 GiB` free) | **`54.6 / 97.9 GiB`** | — |
| **`speedbench full` ALL 73 (`c1`, reasoning on)** | **`89.0 tok/s`** *(geo; med `84.2`, TTFT `49.0 ms`)* | **`398.4 tok/s`** *(geo `410.4`, TTFT `9.7 ms`)* | **`4.61×`** |
| **Prose / Code (`c1`, geomean)** | `78.7 / 99.3 tok/s` *(code med `99.7`)* | **`379.2 / 416.2 tok/s`** | **`4.82× / 4.19×`** |
| **Thinking `c1` (`T=0.8`, high)** | `85.5 tok/s` (`83.0/req`, TTFT `0.16 s`) | **`412.2 tok/s`** (`422.5/req`, TTFT `0.04 s`) | **`4.82×`** |
| **Thinking `c8` (`16×4096`, `T=0.8`)** | `261.0 tok/s` (`40.7/req`, TTFT `0.52 s`) | **`1,020.1 tok/s`** (`152.8/req`, TTFT `0.27 s`) | **`3.91×`** |
| **Thinking `c24` (`48×4096`, `T=0.8`)** | **`539.1 tok/s`** (`26.6/req`, TTFT `1.08 s`) | **`2,339.9 tok/s`** (`119.3/req`, TTFT `0.45 s`) | **`4.34×`** |
| **Decode Table Prose `c8 / c24`** | `195.1 / 376.9 tok/s` | **`750.5 / 1,586.2 tok/s`** | **`3.85× / 4.21×`** |
| **Decode Table Code `c8 / c24`** | `178.5 / 361.6 tok/s` | **`761.5 / 1,501.7 tok/s`** | **`4.27× / 4.15×`** |
| **Cold Prefill `8K / 32K / 128K`** | `4,675 / 4,843 / 3,937 tok/s` | **`25,041 / 24,559 / 18,743 tok/s`** | **`5.36× / 5.07× / 4.76×`** |
| **Warm Decode `@32K / @128K`** | `88.2 / 54.8 tok/s` | **`438.1 / 317.6 tok/s`** | **`4.97× / 5.80×`** |
| **Needle `128K` / `240K`** | `PASS` (`34.6 s` / `75.2 s`) | **`PASS` (`7.0 s` / `16.0 s`)** | **`4.94× / 4.70×`** |
| **Quality Guard `30/30` / `inkqc` (`3×295`)** | `PASS` (`90.4` geo, `2/2` exact) / `285.7 / 295` (`[285, 287, 285]`, `LC 60/60`) | **`PASS`** (`417.6 tok/s`, drift `0.014%`) | ✓ |

### B. 100% Bit-Exact Lossless Preset (`--dense-pico12 --cert-head --draft-nvfp4`, BF16 KV)

| Metric (`spark-bench`, Vision ON) | `1× DGX Spark` (`231 GB/s`) | **`1× RTX PRO 6000 96 GB` (`1,792 GB/s`)** | Speedup |
|---|---:|---:|---:|
| **Startup (`Vision ON`)** | `10 s` | **`4 s`** | **`2.5×`** |
| **VRAM Used (`256K` + `32×32K` batch)** | `~76 GiB` (`34.1 GiB` free) | **`76.2 / 97.9 GiB`** | — |
| **`speedbench full` ALL 73 (`c1`, reasoning on)** | `76.7 tok/s` *(geo `77.1`, TTFT `53.3 ms`)* | **`365.9 tok/s`** *(geo `385.1`, TTFT `10.3 ms`)* | **`4.77×`** |
| **Prose / Code (`c1`)** | `69.7 / 84.8 tok/s` | **`341.8 / 444.9 tok/s`** | **`4.90× / 5.25×`** |
| **Thinking `c1` (`T=0.8`, high)** | `73.2 tok/s` (`71.2/req`, TTFT `0.20 s`) | **`357.6 tok/s`** (`362.1/req`, TTFT `0.04 s`) | **`4.89×`** |
| **Thinking `c8` (`16×4096`, `T=0.8`)** | `218.6 tok/s` (`33.1/req`, TTFT `0.55 s`) | **`809.4 tok/s`** (`113.1/req`, TTFT `0.25 s`) | **`3.70×`** |
| **Thinking `c24` (`48×4096`, `T=0.8`)** | `449.3 tok/s` (`22.9/req`, TTFT `0.76 s`) | **`1,764.0 tok/s`** (`93.1/req`, TTFT `0.48 s`) | **`3.93×`** |
| **Decode Table Prose `c8 / c24`** | `159.3 / 334.9 tok/s` | **`573.2 / 1,257.5 tok/s`** | **`3.60× / 3.75×`** |
| **Decode Table Code `c8 / c24`** | `161.3 / 320.2 tok/s` | **`644.3 / 1,310.0 tok/s`** | **`3.99× / 4.09×`** |
| **Cold Prefill `8K / 32K / 128K`** | `4,442 / 4,295 / 3,146 tok/s` | **`23,033 / 21,573 / 14,512 tok/s`** | **`5.19× / 5.02× / 4.61×`** |
| **Warm Decode `@32K / @128K`** | `70.2 / 42.8 tok/s` | **`397.5 / 241.0 tok/s`** | **`5.66× / 5.63×`** |
| **Needle `128K` / `240K`** | `PASS` (`39.5 s` / `100.4 s`) | **`PASS` (`8.5 s` / `22.5 s`)** | **`4.65× / 4.46×`** |
| **Quality Guard `30/30` / `inkqc` (`3×295`)** | `PASS` / `286.0 / 295` (`[287, 287, 284]`) | **`PASS`** (`379.9 tok/s`, drift `-0.022%`) | ✓ |

### C. `1× RTX PRO 6000` (`sm_120a`) Live API & High-Concurrency Batch Roofline (Wave 1 + Wave 2)

Measured on `main` (`BatchDFlash2` `SHORTLIST=1` + `FUSED_OPS=1`, `INGINE_BATCH_TC_MOE_MIN_T=512`, `DENSE_FP8=1`, `KV_FP8=1`, `KV_RING_FP8=0`, Vision ON, `54.6 / 97.9 GiB`, `3 s` boot):

| Workload (`1× RTX PRO 6000`, `sm_120a`) | Aggregate / Throughput | Per-Stream / TTFT | Notes |
|---|---:|---:|---|
| **Live API Code `c=1` (`temp=0.7`, thinking off)** | **`732.5 tok/s`** | `732.5/str` · `31 ms` | `sparkDash` (`400 tok`) |
| **Live API Code `c=1` (`temp=0.7`, thinking on)** | **`535.8 tok/s`** | `535.8/str` · `39 ms` | `sparkDash` (`400 tok`) |
| **Live API Prose `c=1` (`temp=0.7`, thinking on)** | **`420.0 tok/s`** | `420.0/str` | Best of 3 (`+5.6%` vs `397.7` baseline) |
| **Live API Code `c=24` (`temp=0.7`, off / on)** | **`2,597.5` / `2,523.7 tok/s`** | `166.0` / `133.8/str` | `sparkDash` (`400 tok`) |
| **Live API Code `c=32` (`temp=0.7`, off / on)** | **`3,227.2` / `2,900.7 tok/s`** | `161.3` / `121.5/str` | `sparkDash` (`400 tok`) |
| **Live API Cold Prefill `4K / 8K / 16K`** | **`32,225` / `27,843` / `26,935 tok/s`** | `156` / `324` / `638 ms` | `6/6` faster vs `2026-11-27` (`+3.4%` at `4K`) |
| **Live API Cold Prefill `32K / 64K / 128K`** | **`25,616` / `23,308` / `19,833 tok/s`** | `1.31` / `2.84` / `6.64 s` | `26.7 s` full `4K..128K` sweep |
| **Batch Engine `c=64 × 1024` (`--kv-q4 --kv-ring-fp8`)** | **`3,602.0 tok/s`** agg (**`4,381`** dec) | `37.8 ms/step` | **`28.0 GB` VRAM** (fits `32 GB` RTX 5090, `330/330` validate PASS) |
| **Batch Engine `c=128 × 1024` (`TC_MOE=1`, `TILE=128`)** | **`5,812.1 tok/s`** agg (**`6,913`** dec) | `48.0 ms/step` (`-8.0%`) | `36.3 GB` VRAM (`TC_MOE` crossover at `T>=512`) |

### D. Wave 4 + Wave 4.5 100% Lossless Prefill Acceleration (`main@f8b10a2`, A-B-B-A Verified)

Bit-exact lossless prefill passes merged in Wave 4 (`2caf3f0`) + Wave 4.5 (`f8b10a2`: **4.5A** fused 4-tap `static_conv` in `dense::mix`/`mix_pair`, **4.5B** fused last-CTA NVFP4 act-quant with `__ldcg` + hardware `discard.global.L2` `CCTL.E.RML2`, **4.5C** 1-barrier double-buffered sliding FP8 attention `50,176 B` SMEM, `2 CTAs/SM`, `0` spills, `0` `compute-sanitizer` errors):

| Context (Integrated Avg / Chunk Latency) | `1x GB10` Pre-W4 | `1x GB10` Wave 4 | **`1x GB10` Wave 4.5** | `1x GB10` TensorFold v3 | `1x PRO 6000` Pre-W4 | `1x PRO 6000` Wave 4 | **`1x PRO 6000` Wave 4.5** |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`8K` (`8192@0`)** | `4,804 tok/s` | `5,931 tok/s` | **`6,667 tok/s`** (`1,228.7 ms`, `+3.2%` vs TF v3) | `6,458 tok/s` | `29,540 tok/s` | `34,748 tok/s` | **`37,524 tok/s`** (`218.32 ms`, `+27.0%` vs pre-W4)* |
| **`32K` (`8192@24576`)** | - | - | **`6,206 tok/s`** (`1,411.3 ms`, `+10.3%` vs TF v3) | `5,625 tok/s` | - | `+7.8%` behind W4.5 | **`34,581 tok/s`** (`255.46 ms`, `+24.6%` vs pre-W4) |
| **`64K` (`8192@57344`)** | - | - | **`5,702 tok/s`** (`1,644.5 ms`, `+5.0%` vs TF v3) | `5,433 tok/s` | - | `+7.1%` behind W4.5 | **`31,542 tok/s`** (`301.12 ms`, `+21.3%` vs pre-W4) |
| **`128K` (`8192@122880`)** | - | - | **`4,891 tok/s`** (`2,121.3 ms`, `+6.9%` vs TF v3) | `4,577 tok/s` | - | `+6.0%` behind W4.5 | **`26,786 tok/s`** (`393.33 ms`, `+17.8%` vs pre-W4) |

\* On `1x RTX PRO 6000`, `GROUP_T=16` reaches **`37,726 tok/s` (`217.14 ms`)** at `8K`. Per-pass `8192@0` savings: **4.5A** `-73.2 ms` GB10 / `-5.51 ms` PRO 6000; **4.5B** `-24.3 ms` GB10 (`-7.6 ms` from `CCTL.E.RML2` alone) / `-3.21 ms` PRO 6000; **4.5C** `-48.2..-54.8 ms` GB10 / `-8.72..-10.4 ms` PRO 6000. Parity: `1x GB10` `7/7` CTests PASS (`kvbf16 KL 1.698e-04`, `kvfp8 KL 5.014e-04`, `149861/149861` top-1); `1x PRO 6000` `5/5` kernel CTests + `kvbf16` (`KL 1.205e-03`, `149861/149861`) PASS, `kvfp8` `0.0000` delta vs Wave 4.

### E. Wave 3 Batch Acceleration (`1x RTX PRO 6000`, `sm_120a`, `main@6536cdd`)

Measured via `ingine-batch-bench --dense-fp8 --kv-fp8 --head-nvfp4` (`10/10` CTests PASS, `memcheck` `0` errors; `INGINE_BATCH_MOE_NATIVE=0` default verified optimal at `T <= 384` on GDDR7):

| Concurrency | Wave 3B `spec=0` Before -> After (`GATE/SMS auto`, 127 exact steps) | Wave 3C `BatchDFlash2 spec=7` (`thr=0.30`, `SHORTLIST=1`, `GRAPH=1`) | Wave 3C Throughput / Notes |
|---|---:|---:|---|
| **`c = 8`** | - | `24.6 -> 23.6 ms/step` (`-4.1%`) | Lower ms/step across all `c` |
| **`c = 16`** | `17.8 -> 16.7 ms/step` (**`+6.6%`**) | `28.2 -> 27.9 ms/step` | - |
| **`c = 24`** | `19.3 -> 18.5 ms/step` (**`+4.3%`**) | `30.7 -> 30.3 ms/step` | - |
| **`c = 32`** | `20.9 -> 19.9 ms/step` (**`+4.8%`**, `1,619 tok/s`) | `32.5 -> 32.2 ms/step` | **`2,477 tok/s`** (`dflash2` graph hits `61/105 = 58%`, `1.8 ms/step` = `5.6%`) |
| **`c = 64`** | `25.3 -> 24.8 ms/step` (**`+2.0%`**, `2,601 tok/s`) | `40.0 -> 39.2 ms/step` | **`4,106 tok/s`** (`decoder` bypassed graphs `81/115` steps -> next batch target) |

### F. Step 1 (`S3.2` `BLOCK=16` + `S0.3b` PDL Hoisting + `S0.3c` `PromptLookupIndex`, `main@efddfd9`)

Verified on `1x RTX PRO 6000 Blackwell Server Edition` (`600W` cap, `97,887 MiB`, `sm_120a`) and `1x DGX Spark GB10` (`sm_121a`, `0` `memcheck`/`racecheck` errors on all Step-1 kernels):

| Benchmark (`1x RTX PRO 6000 600W`, FP8 + NVFP4 head/draft) | Baseline | **Step 1 (`efddfd9`)** | Delta / Notes |
|---|---:|---:|---|
| **`INGINE_PDL_HOIST=0 vs 1` Chat (`512` tok, `fine2` A-B-B-A)** | `553.0 tok/s` (`6.879 ms`) | **`555.8 tok/s`** (`6.844 ms`) | **`-35.3 us/verify`** (`0` variance, `392/392` acc) |
| **`INGINE_PDL_HOIST=0 vs 1` Code (`512` tok, `fine2` A-B-B-A)** | `540.1 tok/s` (`6.638 ms`) | **`542.7 tok/s`** (`6.602 ms`) | **`-36.0 us/verify`** (`0` variance, `386/386` acc) |
| **`PromptLookupIndex` Verbatim C++ Copy (`fine2`, `B=8`)** | `679.6 tok/s` (`5.45 tok/v`) | **`692.7 tok/s`** (`5.45 tok/v`) | **`+1.9%`** (`0` regr. on normal code `556.6 vs 556.5`) |
| **`PromptLookupIndex` + `wide16` (`M=16` Live on `Inkling-2-Mini`)** | `5.45 tok/verify` (`B=8`) | **`6.50 tok/verify`** (`654.2 tok/s`) | **`+19.3%` `tok/v`**, `+40 MB` VRAM (`20.84 GB`, `0` spills) |

---

## 2. `1× DGX Spark` (`TP=1`) Public Leaderboard Comparison

Same-harness comparison against public `1× DGX Spark` recipes (`knapcio/inkling-2-mini-spark-bench`):

| Recipe (`1× DGX Spark`) | Lossy? | ALL 73 (`geomean`, `c1`) | Prose (`c1`) | Code (`c1`) | Thinking (`c24`) | Prefill `8K` | Prefill `128K` | Context | Startup | Quality (`/295`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Frankengine TP=1 (FP8, `DRAFT-01..04 + PREFILL-02/05`, Vision ON)** | Yes (`FP8 KV/dense`) | **`89.0 tok/s`** *(med `84.2`)* | `78.7` | `99.3` | **`539`** *(c8 `261`)* | `4,675` | **`3,937`** | `262K` | **`7 s`** | `285.7` |
| `KindlingAI gr8 bit225 fast` (`EXLR8`) | Yes (`2.25 bpw`) | `86.9 tok/s` | **`80.4`** | **`101.3`** | *8 slots* | `3,233` | `2,004` | `147K` | `15 s` | `283.7` |
| **Frankengine TP=1 exact (`PICO12 + CERT_HEAD`, Vision ON)** | **No (bit-exact)** | **`77.1 tok/s`** *(med `76.7`)* | `69.7` | `84.8` | `449` *(c8 `219`)* | `4,442` | `3,146` | `262K` | `10 s` | `286.0` |
| `knapcio v2.9.8` (SGLang + overlays, Vision OFF) | No | `73.5 tok/s` | `65.6` | `82.2` | `538` | **`5,720`** | `3,860` | `262K` | `128 s` | `287.3` |
| `MiaAI-Lab TensorFold` (FP8 KV + attn) | Yes (`FP8 KV+attn`) | `58.6 tok/s` | `54.5` | `66.8` | *8 slots* | `3,915` | `2,941` | `262K` | `66 s` | **`288.7`** |
| `KindlingAI gr8 bit325` (`EXLR8`) | Yes (`3.25 bpw`) | `58.0 tok/s` | `52.3` | `68.1` | *8 slots* | `3,205` | `2,005` | `147K` | `15 s` | `287.0` |

All columns follow `knapcio/inkling-2-mini-spark-bench` `summarize.py` definitions (`geomean_tok_s` for ALL 73 / Prose / Code, `aggregate_tok_s` for Thinking `c=24`, cold single-request prefill, 3-run `inkqc 295` mean). Note: the `4,675 / 3,937 tok/s` prefill numbers in the `spark-bench` row above were captured prior to Wave 4 + Wave 4.5 (`f8b10a2`); standalone lossless Wave 4.5 prefill on `1x DGX Spark` now reaches **`6,667 tok/s` (`8K`) / `4,891 tok/s` (`128K`)** (Section 1D above), beating both `knapcio v2.9.8` (`5,720 / 3,860`) and `TensorFold v3` (`6,458 / 4,577`).

---

## 3. Single-Stream (`c = 1`) & Long-Context Scaling (`1×` vs `2× DGX Spark TP=2`)

Each DGX Spark (`GB10`) has **128 GB LPDDR5X unified memory** (`231.38 GB/s` streaming DRAM bandwidth), linked via dual-rail 200 GbE RoCEv2 (`bf16-moe` wire, `BATCH_SPEC=7`, `BATCH_SPEC_THRESHOLD=0.30`).

| Workload (`256K` Context, `DRAFT_TYPE=hybrid`) | `1× DGX Spark` (`TP=1`) | **`2× DGX Spark` (`TP=2` Live Prod)** | Notes / Speedup |
|---|---:|---:|---|
| **Short Code Greedy (`36t`, `DFlash 2`)** | `155.4 tok/s` (`207 ms`) | **`257.5 tok/s`** warm / **`247.9`** cold (`72 ms`) | **`1.66×`** `TP=2/TP=1` · **`2.21×`** vs TensorFold TP=1 (`116.5`) |
| **File-Edit / Refactor (`1.5K`, `320` out)** | — | **`263.9 tok/s`** (`405 ms` TTFT) | Single-stream peak on live OpenAI API |
| **8-Category Diversity Mean (`256t`, `T=0`)** | — | **`159.6 tok/s`** (`math 204`, `html 200`, `count 218`, `code 174`) | Full `bench_matrix.py` 8-domain average |
| **Short Code Sampled (`T=0.7`, think ON / OFF)** | — | **`163.0 / 170.7 tok/s`** (`94 / 74 ms` TTFT) | Exact TP=2 sampled head (LRU warm peak **`191.9 tok/s`**, `3.3 ms`) |
| **CLI Built-in Chat / Code** (`ingine-bench`) | `86.8 / 95.5 tok/s` | **`148.3 / 184.4 tok/s`** *(peak **`185.3`**)* | `50/50` sharded `DFlash 2` (`-22.9%` draft ms, `-490 MB` VRAM) |
| **Cold Prefill (`2.8K / 4K / 11K / 16K / 32K`)** | `3,619` (`2K` FP8) · `2,770` (`32K`) | **`3,637 / 3,761 / 3,732 / 3,606 / 3,579 tok/s`** | Live HTTP SSE (`4K TTFT 1.08s`, `11K 2.94s`, `32K 9.22s`) |
| **Multi-Turn Coding Agent (`~5.6K`, `T=0.7`)** | — | **`132.8 → 221.6 / 189.8 / 171.6 tok/s`** | Turns 2–4 prefix-cache hit (`80–86 ms` TTFT) |
| **Warm `16K` / `32K` Decode (`T=0` / `T=0.7`)** | `94.7 tok/s` (`32K`) | **`144.7 / 170.2`** (`16K`) · **`136.9 / 143.6`** (`32K`) | `88–99 ms` warm TTFT (`199.9 tok/s` code peak @ `32K`) |
| **Needle-in-a-Haystack (`16K` / `65.5K` / `121.6K`)** | `PASS` (`25.1 / 51.5 s`, `26.1 GiB`) | **`PASS`** (`156.7 / 181.6 / 129.2 tok/s`, `31.3 GiB`) | **100% exact passkey retrieval** across full `256K` window |

---

## 4. Batched Speculative Decoding & Persistent Prefix Cache (`2× DGX Spark TP=2`)

### A0. `spark-bench` Thinking & Decode Table (`2× DGX Spark TP=2`, `fp32` wire, 80 B/row Exact Rejection Sampling)

Measured live on `2× DGX Spark (GB10)` over dual-rail ConnectX-7 RoCEv2 (`8 s` startup, `0` failed requests, `30/30` quality guard `PASS` at `136.4 tok/s`, `30.6 ms` TTFT, drift `-0.06%`):

| Workload (`2× DGX Spark TP=2`, `spark-bench`) | Before (`REJECT=0`) | **After (`Track 4 + 5`, `REJECT=1`)** | Gain |
|---|---:|---:|---:|
| **Thinking `c = 1` (`3×2048`, `T=0.8`, high)** | `137.3 tok/s` (`141.2/req`, TTFT `0.12 s`) | **`142.3 tok/s`** (`142.9/req`, TTFT `0.12 s`) | **`+3.6%`** |
| **Thinking `c = 8` (`16×4096`, `T=0.8`, high)** | `325.1 tok/s` (`47.0/req`, TTFT `0.42 s`) | **`365.1 tok/s`** (`53.6/req`, TTFT `0.41 s`) | **`+12.3%`** (`+14.0%/req`) |
| **Thinking `c = 24` (`48×4096`, `T=0.8`, high)** | `599.2 tok/s` (`31.2/req`, TTFT `0.56 s`) | **`698.8 tok/s`** (`33.9/req`, TTFT `0.64 s`) | **`+16.6%`** |
| **Thinking `c = 32` (`32×2048`, `T=0.8`, high)** | `717.8 tok/s` (`26.4/req`) | **`787.0–798.5 tok/s`** (`29.9/req`) | **`+10–11%`** (`+13.3%/req`) |
| **Decode Table Code `c = 8`** | `274.0 tok/s` (`TTFT 0.566 s`) | **`280.3 tok/s`** (`TTFT 0.247 s`) | **`+2.3%`** (`-56%` TTFT) |

### A. Live OpenAI HTTP/SSE (`--max-batch 32 --batch-ctx 32768 --batch-spec 7 --tp-wire bf16-moe`)

| Live HTTP/SSE Concurrency Workload | Previous (`spec=4`) | **Promoted (`BatchDFlash2` `spec=7`)** | Gain |
|---|---:|---:|---:|
| **Short Prompts (`~40t`, `256` out) `c = 8`** | `200.2 tok/s` wall (`TTFT 0.70s`) | **`246.1` wall / `340.1` sum** (`TTFT 0.34s`) | **`+22.9%` wall · `2.1×` TTFT** |
| **Short Prompts (`~40t`, `256` out) `c = 16`** | `322.1 tok/s` wall (`TTFT 1.36s`) | **`363.2` wall / `508.4` sum** (`TTFT 0.65s`) | **`+12.8%` wall · `2.1×` TTFT** |
| **Short Prompts (`~40t`, `256` out) `c = 32`** | `479.7 tok/s` wall (`TTFT 2.44s`) | **`585.1` wall / `830.2` sum** (`TTFT 1.25s`) | **`+22.0%` wall · `2.0×` TTFT** |
| **Shared-Prefix Code (`3K–4.5K`) `c = 4 / c = 8`** | `132.4 / 178.3 tok/s` sum | **`264.5 / 417.7 tok/s` sum** (`190.6 / 301.5` wall) | **`2.00× / 2.34×`** |
| **Shared-Prefix Code (`3K–4.5K`) `c = 16 / c = 32`** | `195.9 / 293.8 tok/s` sum | **`633.0 / 846.4 tok/s` sum** (`307.7 / 499.8` wall) | **`3.23× / 2.88×`** |
| **Single-Session Fan-Out `32 × 4K`** (`160t`, `T=0.65`) | — | **`378.9` wall / `633.5` sum** (`31/32` cloned, `95.4%` cached) | `5,120` tok in `13.51s` |
| **Single-Session Fan-Out `64 × 2K`** (`512t`, `T=0.65`) | `742.4 tok/s` sum (`64×4K`) | **`994.2 tok/s` sum** (`401.2` wall, `31,367` tok) | **`+33.9%` peak decode** |

### B. Standalone Batched Engine Scaling (`ingine-batch-bench`, `TP=1` vs `TP=2`)

| Concurrency & Mode | `1× Spark` `spec=4` (`DSpark`) | **`1× Spark` `spec=7` (`BatchDFlash2`)** | **`2× Spark` (`TP=2`) `spec=4` Wall / Steady-State** | VRAM / Node (`TP=2`) |
|---|---:|---:|---:|---:|
| **`c = 1`** (`prompts-short`, `1K` ctx) | `55.0 tok/s` (`α+1=2.54`) | **`80.6 tok/s`** (`α+1=4.82`, **`+46.5%`**) | — | — |
| **`c = 8`** (`640`–`1K` ctx) | `156.5 tok/s` | **`198.3 tok/s`** (`thr=0.30`, **`+26.7%`**) | `223.6 / 271.2 tok/s` | `12.4 GB` |
| **`c = 16`** (`640`–`1K` ctx) | `240.8 tok/s` | **`305.0 tok/s`** (`thr=0.20`, **`+26.7%`**) | `359.1 / 424.5 tok/s` | `13.0 GB` |
| **`c = 32`** (`640`–`1K` ctx) | `389.0 tok/s` | **`493.1 tok/s`** (`α+1=3.31`, **`+26.8%`**) | `521.9 / 667.7 tok/s` | `14.2 GB` |
| **`c = 64`** (`640`, `T=0` / `T=1.0`) | `600.8 / 561.8 tok/s` | — | **`820.5 / 755.7`** (`1,131.6` SS) | `16.7 GB` |
| **`c = 128`** (`640` / **`32K` ctx, `4.19M` KV**) | — | — | **`1,187.0 / 1,227.6`** (**`1,614 / 1,504` SS**) | `21.8 / 69.0 GB` |

### C. Persistent Prefix Anchor Cache (`6K` System Prompt, Zero Extra VRAM, `2× Spark TP=2`)

| Cross-Wave Workload (`5,993`-tok system prompt) | Before | **After (Persistent Prefix Cache)** | Speedup |
|---|---:|---:|---:|
| **Wave 2 (`c = 8`, new user suffixes)** | `TTFT 2.035s` · `wall 7.42s` (`103.5 tok/s`) | **`TTFT 0.465s` · `wall 3.61s`** (`8/8` cached `5,968t`, `212.5 tok/s`) | **`4.38×` TTFT · `2.06×` wall** |
| **Wave 3 (`c = 8`, new user suffixes)** | `TTFT 2.028s` · `wall 7.66s` (`100.2 tok/s`) | **`TTFT 0.457s` · `wall 3.24s`** (`8/8` cached `5,968t`, `237.3 tok/s`) | **`4.44×` TTFT · `2.36×` wall** |
| **Solo Follow-Up (`c = 1`, same system prompt)** | `TTFT 1.710s` · `0` cached · `wall 2.50s` | **`TTFT 0.086s` · `5,948` cached (`99.4%`) · `wall 1.23s`** | **`19.9×` TTFT · `2.03×` wall** |

### D. Long-Context `256K` Concurrent Profile (`2× DGX Spark TP=2`, `gb10-tp2`: `4 × 270K`, `PARK_MB=16384`, Full-Context `DFlash2`)

Live `sparkDash` OpenAI SSE benchmark starting at `256K` (`262,171` prompt tokens, Prose, `temp=0.7`, `thinking=on`, `42 / 121 GiB` RAM on rank 0, `39 / 121 GiB` on rank 1):

| Configuration (`256K` context, `T=0.7`, `thinking=on`) | `c = 1` Decode / TTFT | `c = 2` Aggregate / Per-Stream | `c = 2` Client TTFT (Server TTFT) | Notes |
|---|---:|---:|---:|---|
| Previous (`32×32K`, `PARK_MB=2048`, `DFlash2<=6K`) | `67.2 tok/s` · `76 ms` | `9.2 agg` · `66.8/str` | `40.42 s` (`0.02 s` / `80.7 s`) | Stream 2 evicted + serialized (`force_solo`) |
| `4×270K` + Solo-to-Batch cache reuse (`BatchDrafter`) | `66.8 tok/s` · `81 ms` | `48.4 agg` · `24.9/str` | `461 ms` (`172` / `314 ms`) | `100%` KV hit (`262K/262K`), double-copy restore |
| **`4×270K` + Full-Context `DFlash2` + Direct Single-Copy Restore (`gb10-tp2` default)** | **`73.8 tok/s` · `74 ms`** | **`62.4–68.8 agg` · `31.6–35.1/str`** | **`264 ms`** (`21` / `88 ms`) | **`+10%` `c=1`, `6.8×` `c=2` agg, `153×` faster `c=2` TTFT** |
