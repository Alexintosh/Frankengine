<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/frankengine-lockup-dark.png">
    <img src="docs/assets/frankengine-lockup-light.png" alt="Frankengine — Blackwell CUDA Inference" width="460">
  </picture>
</p>

Frankengine is a C++/CUDA inference engine for **`Inkling-2-Mini` (`30B-A3.6B` Looped MoE)** on NVIDIA Blackwell GPUs: **RTX 5090 / RTX PRO 6000 (`sm_120a`)**, **1x and 2x DGX Spark (`sm_121a`, RoCEv2 TP=2)**, and **1x / 8x B200 & B300 (`sm_100a` / `sm_103a`, `tcgen05` UMMA + `TP in {1, 2, 4, 8}` NVLS/P2P)**. It supports both **FP8** and **100% bit-exact lossless (`PICO12 + CERT_HEAD`)** modes, native **Vision ON**, up to **`1M` (`1,048,576`) context**, `BatchDFlash2` (`GAMMA=7`) with AngelSpec `D-cut`, zero-logit-buffer single-pass exact rejection sampling, opt-in `BLOCK=16` (`--spec-widths wide16`) & `--prompt-lookup`, and an OpenAI-compatible HTTP/SSE server.

<p align="center">
  <img src="docs/assets/frankengine_tp1_leaderboard.png" alt="Inkling-2-Mini 1× DGX Spark Public Recipes Leaderboard (Frankengine TP=1 FP8 & Bit-Exact Lossless)" width="880"/>
</p>

<p align="center">
  <img src="docs/assets/frankengine_hardware_scaling.png" alt="Frankengine Blackwell Hardware Scaling (1× & 2× DGX Spark TP=2 RoCEv2, 1× RTX PRO 6000 96 GB)" width="880"/>
</p>

## Highlights

Measured with [`knapcio/inkling-2-mini-spark-bench`](https://github.com/knapcio/inkling-2-mini-spark-bench) (`0` errors, `128K` + `240K` needles `PASS`, `30/30` quality guard `PASS`):

| Hardware & Preset | Lossy? | ALL 73 / Guard (`c1`) | Thinking `c1` | Thinking `c8` | Thinking `c24` | Startup | Quality (`/295`) |
|---|---|---:|---:|---:|---:|---:|---:|
| **1× RTX PRO 6000 96 GB (FP8)** | Yes (`FP8`) | **`410.4 tok/s`** *(med `398.4`)* | **`412.2`** | **`1,020`** | **`2,340`** | **`3 s`** | `30/30 PASS` |
| **1× RTX PRO 6000 96 GB (`PICO12 + CERT`)** | **No (bit-exact)** | **`385.1 tok/s`** *(med `365.9`)* | **`357.6`** | **`809`** | **`1,764`** | **`4 s`** | `30/30 PASS` |
| **2× DGX Spark GB10 (`TP=2` RoCEv2, FP8)** | Yes (`FP8`) | **`136.4 tok/s`** *(guard)* | **`142.3`** | **`365`** | **`699`** *(c32 `799`)* | **`8 s`** | `30/30 PASS` |
| **1× DGX Spark GB10 (FP8, Vision ON)** | Yes (`FP8`) | **`89.0 tok/s`** *(med `84.2`)* | **`85.5`** | **`261`** | **`539`** | **`7 s`** | `285.7` |
| **1× DGX Spark GB10 (`PICO12 + CERT`, Vision ON)** | **No (bit-exact)** | **`77.1 tok/s`** *(med `76.7`)* | **`73.2`** | **`219`** | **`449`** | **`10 s`** | **`286.0`** |

### Latest `1× RTX PRO 6000` (`sm_120a`) Live API & Batch Roofline (`BatchDFlash2` Shortlist + `--kv-ring-fp8`)

Measured on `main` (`256K` solo + `32×32K` batch, Vision ON, `3 s` boot, `54.6 / 97.9 GiB` VRAM, `temp=0.7`):

- **Live OpenAI API Decode (`sparkDash`, `400 tok`, `temp=0.7`):**
  - `1` stream: **`732.5 tok/s`** Code (thinking off) · **`535.8 tok/s`** Code (thinking on) · **`420.0 tok/s`** Prose (thinking on)
  - `24` streams: **`2,598 tok/s`** Code off (`166/str`) · **`2,524 tok/s`** Code on (`134/str`)
  - `32` streams: **`3,227 tok/s`** Code off (`161/str`) · **`2,901 tok/s`** Code on (`122/str`)
- **Live OpenAI API Cold Prefill (`sparkDash`):** **`32,225 tok/s`** (`4K`) · **`27,843`** (`8K`) · **`25,616`** (`32K`) · **`23,308`** (`64K`) · **`19,833 tok/s`** (`128K`)
- **High-Concurrency Batch Roofline (`ingine-batch-bench`, `BatchDFlash2`, `--kv-q4 --kv-ring-fp8`):**
  - `64` streams (`ctx=1024`): **`3,602 tok/s`** agg (**`4,381 tok/s`** pure decode) in **`28.0 GB` VRAM** (fits `32 GB` RTX 5090 with ~4 GB headroom, `330/330` `ingine-validate` PASS)
  - `128` streams (`ctx=1024`, `INGINE_BATCH_TC_MOE=1`): **`5,812 tok/s`** agg (**`6,913 tok/s`** pure decode) in **`36.3 GB` VRAM**

Full tables (including `2× DGX Spark TP=2` RoCEv2, `Decode Table`, `Decode @32K/@128K`, and Persistent Prefix Cache): [**Benchmarks**](docs/BENCHMARKS.md).

## Requirements

- Linux (`x86_64` or `aarch64`) with an NVIDIA Blackwell GPU (`sm_120a`, `sm_121a`, `sm_100a`, or `sm_103a`).
- NVIDIA driver >= 580 and **CUDA Toolkit 13.0+**.
- CMake 3.28+, GCC 12+, Python 3.10+, and `huggingface_hub` (`hf`).

## Quick start

### 1. Clone & download weights (~21.2 GB total)

```bash
git clone https://github.com/Alexintosh/Frankengine.git && cd Frankengine
hf download thinkingmachines/Inkling-2-Mini --local-dir models/Inkling-2-Mini
hf download incoai/Inkling-2-Mini-DFlash2 \
  --revision 4f9088ea66c21f2b99ed657d1941c306b03e84d2 \
  --local-dir models/Inkling-2-Mini-DFlash2
```

### 2. Build

- **Single-GPU (`TP=1`)**: set `ARCH=120a` (RTX 5090 / RTX PRO 6000), `ARCH=121a` (1x DGX Spark GB10), or `ARCH=100a` / `103a` (B200 / B300):

```bash
export ARCH=120a   # or 121a / 100a / 103a
cmake -S engine/native -B "engine/native/build-${ARCH}" \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES="$ARCH" \
  -DINKLING_COMM_SOURCE_DIR="" -DINGINE_BUILD_TESTS=OFF
cmake --build "engine/native/build-${ARCH}" -j "$(nproc)" \
  --target ingine-serve ingine-bench ingine-batch-bench ingine-validate
```

- **Multi-GPU (`TP in {2, 4, 8}`, RoCEv2 / NVLS `multimem` / P2P)**: build with the vendored `tp_comm` transport (libibverbs is optional; omit for intra-node NVLS/P2P on `8x B200`):

```bash
# Dual-Node 2x DGX Spark (TP=2 RoCEv2): ARCH=121a, BUILD_DIR=engine/native/build-gb10-tp
# Intra-Node 8x B200 (TP=4/8 NVLS/P2P): ARCH=100a, BUILD_DIR=engine/native/build-100a
cmake -S engine/native -B engine/native/build-gb10-tp \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=121a \
  -DINKLING_COMM_SOURCE_DIR="$(pwd)/tp_comm" -DINGINE_BUILD_TESTS=OFF
cmake --build engine/native/build-gb10-tp -j "$(nproc)" \
  --target ingine-serve ingine-bench ingine-batch-bench ingine-validate
```

### 3. Launch by hardware

All launcher scripts serve an OpenAI-compatible API on `http://127.0.0.1:8834/v1` and follow the same precedence order: `scripts/config.sh` defaults < hardware profile < `.env` < `scripts/local.sh` < exported environment variables. Preview any resolved command without starting the server using `DRY_RUN=1`, or run `./scripts/test_launchers.sh` to validate all profiles offline.

#### 1× DGX Spark (`GB10`, 128 GB, `sm_121a`, `TP=1`)

```bash
# Flagship FP8 + Vision ON (256K solo + 32x32K BatchDFlash2, PREFILL_CHUNK=8192)
BUILD_DIR="$(pwd)/engine/native/build-121a" ./scripts/serve_tp1.sh

# 100% bit-exact lossless (PICO12 + CERT_HEAD, Vision ON)
BUILD_DIR="$(pwd)/engine/native/build-121a" \
  DENSE_FP8=0 KV_FP8=0 HEAD_NVFP4=0 DENSE_PICO12=1 CERT_HEAD=1 \
  ./scripts/serve_tp1.sh

# Optional: full 1M solo context capacity (1,048,576 tokens, zero speed penalty at 4K-256K)
BUILD_DIR="$(pwd)/engine/native/build-121a" MAX_CTX=1048576 ./scripts/serve_tp1.sh
```

#### 2× DGX Spark (`GB10`, `sm_121a`, `TP=2` RoCEv2)

Copy `scripts/local.sh.example` to `scripts/local.sh` and set `WORKER`, `COMM_RENDEZVOUS_IP`, `HEAD_MODEL_DIR`, and `WORKER_MODEL_DIR` for your two nodes ([TP=2 Architecture](docs/tp2_architecture.md)). `serve_tp2.sh` auto-syncs the binary to the worker, defaults to `TP_WIRE=bf16-moe`, `PREFILL_CHUNK=8192`, L2-aware `INGINE_PREFILL_FUSED_COMBINE=auto` (`+31%..+48%` MoE combine on chunks `<= 2048`), and `INGINE_BATCH_DFLASH2_SHORTLIST=1`, forwarding all knobs to both ranks:

```bash
# Production TP=2 (`gb10-tp2`: 1M solo + 4x270K batch, PARK_MB=16384, full-ctx DFlash2, bf16-moe wire)
./scripts/serve_tp2.sh

# Optional: high-concurrency 32x32K batch profile (overrides 4x270K default)
MAX_BATCH=32 BATCH_CTX=32768 BATCH_DFLASH2_MAX_CTX=32768 PARK_MB=2048 ./scripts/serve_tp2.sh

# Max prefill throughput wire (4,793 tok/s @ 128K, 5,355 tok/s @ 32K)
TP_WIRE=bf16 ./scripts/serve_tp2.sh

# Run CLI benchmark or validation across both ranks
./scripts/run_tp2.sh engine/native/build-gb10-tp/apps/bench/ingine-bench \
  --spec --draft-type hybrid --dflash2-adaptive --dflash2-dir models/Inkling-2-Mini-DFlash2 \
  --dense-fp8 --kv-fp8 --head-nvfp4 --draft-nvfp4 --prefill-chunk 8192 --long-prompt 32768
```

#### 1x NVIDIA B200 / B300 (`192 GB HBM3e`, `sm_100a` / `sm_103a`, `tcgen05` UMMA)

Includes native 5th-gen Tensor Core UMMA kernels (`wgemm`, `batch/moe`, `fp8_gemm`, `head_sample_nvfp4`, toggleable via `INGINE_SM100_TCGEN05=auto|1|0`), `1M` solo context, and `128x32K` batch serving:

```bash
# One-command bring-up: build build-100a (or build-103a), run INGINE_SM100_TCGEN05=0/1 CTest parity,
# and benchmark solo c=1 + batch c=32/64/128
./scripts/b200_bringup.sh --model-dir models/Inkling-2-Mini --dflash2-dir models/Inkling-2-Mini-DFlash2

# Launch 1x B200 server (fast FP8: 1M solo + 128x32K batch, TC_MOE=1; exact: PICO12 + CERT_HEAD, 64x32K)
./scripts/serve_b200.sh fast
./scripts/serve_b200.sh exact
```

#### 1× NVIDIA RTX PRO 6000 Blackwell (`96 GB`, `sm_120a`, `188 SM`)

Uses `engine/native/build-120a`, `256K` solo + `32×32K` batch, Vision ON, `PREFILL_CHUNK=8192`, `INGINE_BATCH_DFLASH2_SHORTLIST=1`, and `INGINE_BATCH_TC_MOE=1` (`fast` preset):

```bash
# Fast FP8 preset (~54.6 GiB / 96 GiB VRAM, 3 s boot)
./scripts/serve_rtx_pro_6000.sh fast

# 100% bit-exact lossless preset (PICO12 + CERT_HEAD, ~76.2 GiB VRAM)
./scripts/serve_rtx_pro_6000.sh exact

# Optional: 64x16K high-concurrency slots with FP8 sliding rings (~56.9 GiB VRAM)
MAX_BATCH=64 BATCH_CTX=16384 KV_RING_FP8=1 ./scripts/serve_rtx_pro_6000.sh fast
```

- **One-command Google Colab G4 (RTX PRO 6000 96 GB) + `sparkDash`:** see [Colab G4 Guide](scripts/colab-g4/README.md).

#### 1× NVIDIA RTX 5090 (`32 GB`, `sm_120a`, `170 SM`)

`serve_rtx_5090.sh` ships four VRAM-budgeted 32 GB profiles (all default to `engine/native/build-120a`, Vision OFF, `INGINE_BATCH_DFLASH2_SHORTLIST=1`):

| Command | Context & Batch | KV / Precision | Target Use Case |
|---|---|---|---|
| `./scripts/serve_rtx_5090.sh mixed` *(default)* | `128K` solo + `16×4K` batch | FP8 KV + `--kv-ring-fp8` | Daily interactive + multi-agent serving |
| `./scripts/serve_rtx_5090.sh solo256k` | `256K` solo (`MAX_BATCH=1`) | FP8 KV + BF16 rings (`26.1 GiB`) | Max single-stream speed & 256K eval |
| `./scripts/serve_rtx_5090.sh batch64` | `128K` solo + `64×1K` batch | `--kv-q4 --kv-ring-fp8` (`28.0 GiB`) | High-concurrency `c=64` batch throughput |
| `./scripts/serve_rtx_5090.sh exact` | `128K` solo (`MAX_BATCH=1`) | `PICO12 + CERT_HEAD` (BF16 KV) | 100% bit-exact lossless in 32 GB |

For full autonomous setup and troubleshooting on 32 GB cards, see [RTX 5090 & Blackwell Runbook](docs/RTX5090_AGENT_RUNBOOK.md).

## Documentation

- **10,000 tok/s Plan:** [**10,000 tok/s Engineering Roadmap (Stages 0-4, 1x/8x B200)**](docs/ROADMAP_10K_TOKS.md), [Living Optimization Roadmap & Experiment Ledger](docs/OPTIMIZATION_ROADMAP.md).
- **Run & Deploy:** [RTX 5090 / Blackwell Runbook](docs/RTX5090_AGENT_RUNBOOK.md), [Google Colab G4 (RTX PRO 6000)](scripts/colab-g4/README.md), [Parallel Coding Fan-Out Extension](.omp/extensions/frankengine-parallel.ts).
- **Benchmarks:** [Full Benchmarks (RTX PRO 6000, 1x & 2x DGX Spark)](docs/BENCHMARKS.md), [`scripts/bench_matrix.py`](scripts/bench_matrix.py).
- **Architecture & Kernels:** [Architecture & Kernel Overview](docs/ARCHITECTURE.md), [TP=2 RoCEv2 Architecture](docs/tp2_architecture.md), [`tp_comm` Multi-Rank Transport (`RoCE`/`NVLS`/`P2P`/`loopback`)](tp_comm/README.md), [Hardware Scaling & Megakernel Audit](docs/hardware_scaling_and_megakernel_audit.md).
- **Qualification Reports:** [TP=2 Unified Qualification](reports/phase_c_tp2_unified_qualification.md), [TP=1 Qualification](reports/track1_tp1_frankengine.md), [Continuous Batching](reports/track2a_continuous_batching.md), [Prefill Roofline Audit](reports/track2c_prefill_accel.md).

## Credits

- **Engine Lineage (Apache-2.0):** forked from [`satellitedown/inkling-2-mini-abliterated-ingine`](https://github.com/satellitedown/inkling-2-mini-abliterated-ingine) (`ingine`, base `556acc7`), building on [`fngine`](https://github.com/satellitedown/fngine), [`cinference`](https://github.com/satellitedown/cinference), and [`Neroued/ninfer`](https://github.com/Neroued/ninfer).
- **Models & Drafters (Apache-2.0):** [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) and [`incoai/Inkling-2-Mini-DFlash2`](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2).
- **Benchmarks & Methodology:** [`knapcio/inkling-2-mini-spark-bench`](https://github.com/knapcio/inkling-2-mini-spark-bench), [`Tencent/AngelSpec`](https://github.com/Tencent/AngelSpec), [`jesdga95/basalt`](https://github.com/jesdga95/basalt), [`tonyd2wild/Inkling-2-Mini-NVFP4-DGX-Spark`](https://github.com/tonyd2wild/Inkling-2-Mini-NVFP4-DGX-Spark), and [`sybil-solutions/inference-optimisation-skill`](https://github.com/sybil-solutions/inference-optimisation-skill).
- **Third-Party Libraries:** all vendored dependencies and notices are listed in [`NOTICE`](NOTICE).

## License

Apache License 2.0 — see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE).

*Unofficial community project; not affiliated with or endorsed by Thinking Machines, Inco AI, or NVIDIA.*
