// Dense (non-expert) GEMMs of the batched decode step (src/model/batch.cpp) and the message-gate epilogue that
// consumes the fused forget|gain GEMM.
#pragma once

#include "kernels/head/nvfp4_head.h"
#include "kernels/prefill/prefill.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <map>
#include <tuple>
#include <vector>

struct cublasLtContext;
typedef struct cublasLtContext* cublasLtHandle_t;

namespace ingine::kernels::pico12 {
struct Layout;
}

namespace ingine::kernels::batch {

// count products at once: product j reads A + j * a, B + j * b and writes C + j * c (elements)
struct Strided {
  int count = 1;
  std::int64_t a = 0, b = 0, c = 0;
};

// Host launch descriptor containing device pointers.
struct RejectSpec {
  static constexpr int kSupport = 16;
  const std::uint8_t* active = nullptr;  // [M]: enable rejection sampling at positive temperature
  const std::int32_t* ids = nullptr;     // [M, kSupport]: distinct global IDs, padded with -1
  const float* probs = nullptr;          // [M, kSupport]: draft probabilities, summing to 1 for each active row
  const std::int32_t* picked = nullptr;  // [M]: index of the drafted token in ids
  float* target_scores = nullptr;       // [M, kSupport]: softcapped, unscaled target scores
  float* partial_lse = nullptr;         // Two floats per partial: (max, relative sum) outside support
};

// One row of a rank's rejection statistics. Support scores outside the rank's vocabulary are -infinity.
struct RejectShardPartial {
  float best_key;
  std::int32_t best_token;
  float outside_max, outside_sum;
  float target_scores[RejectSpec::kSupport];
};
static_assert(sizeof(RejectShardPartial) == 80);

// Each rank contributes M consecutive rows, in rank order.
void head_reject_merge_tp2(const RejectShardPartial* gathered, int v_split, const float* temps,
                           std::uint64_t seed, const std::uint64_t* d_seed, const RejectSpec& reject,
                           int M, std::int32_t* out, cudaStream_t stream);

// The head with kernels::batch::sample's token choice fused (raw logits): L[M, N] = A[M, K] . B[N, K]^T (BF16,
// mma.m16n8k16, FP32 accumulation; CTA tiles of 64 or, up to 32 rows, 32 rows of A x 128 rows of B, K in 64-element
// stages, the first weight stages loaded before the wait for the previous kernel: programmatic dependent launch),
// stored to logits (row stride ldc) unless nullptr; out[r] = argmax over v < N of key_v (ties to the lowest v),
// key_v = s_v = 30 tanh(bf16(L[r, v]) / 30) where temps[r] <= 0, else s_v / temps[r] + G(seed, r, v) as sample
// computes it: the same token as sample over the stored logits. Each CTA writes its rows' best (key, v) to
// partials (head_partials(M, N) elements), a second kernel picks per row. temps: device fp32 [M]; out: device int32
// [M]. With a RejectSpec, active rows sample using the draft proposal and its target residual. On a vocabulary
// shard, provide reject_shard_out [M] in place of out and cand_out to export the row statistics for the merge.
// With packed metadata, B is a PICO12 blob decoded into BF16 tiles. Requires K % 64 == 0, lda and ldb multiples of 8, N (and ldc) even, A, B 16-byte and logits 8-byte aligned.
// With compacted inputs, rng_rows supplies the original sampler row, and original_rows preserves
// the full batch kernel selection (in particular the split-K small NVFP4 head).
std::size_t head_partials(int M, int N);
void head_sample(const __nv_bfloat16* A, int lda, const void* B, int ldb, int M, int N, int K,
                 const float* temps, std::uint64_t seed, float* logits, int ldc, int2* partials, std::int32_t* out,
                 cudaStream_t stream, int v_begin = 0, void* cand_out = nullptr,
                 const std::uint64_t* d_seed = nullptr, const pico12::Layout* packed = nullptr,
                 const RejectSpec* reject = nullptr, RejectShardPartial* reject_shard_out = nullptr,
                 const int* rng_rows = nullptr, int original_rows = 0);

// NVFP4 unembedding head with kernels::batch::sample fused: reads NVFP4 weights (3.56x smaller than BF16) with
// exact nvfp4::decode arithmetic, supporting any M >= 1, greedy or Gumbel-max sampling, and CUDA-graph capture via d_seed.
std::size_t head_partials_nvfp4(int M, int N);
void head_sample_nvfp4(const __nv_bfloat16* A, int lda, kernels::head::Nvfp4Matrix w, int M, const float* temps,
                       std::uint64_t seed, float* logits, int ldc, int2* partials, std::int32_t* out,
                       cudaStream_t stream, void* cand_out = nullptr, const std::uint64_t* d_seed = nullptr,
                       const RejectSpec* reject = nullptr, RejectShardPartial* reject_shard_out = nullptr,
                       const int* rng_rows = nullptr, int original_rows = 0);

// Fused NVFP4 head + exact top-16 candidate selection per row (raw logits before softcap, tie-break by lowest global id).
// Supports arbitrary M >= 1 (K = 2304). ws must hold head_topk16_nvfp4_workspace_bytes(M, w.rows) bytes.
// Writes descending top-16 values to out_vals [M, 16] and global token ids to out_ids [M, 16].
std::size_t head_topk16_nvfp4_workspace_bytes(int M, int rows);
void head_topk16_nvfp4(const __nv_bfloat16* A, int lda, kernels::head::Nvfp4Matrix w, int M, void* ws,
                       float* out_vals, std::int32_t* out_ids, cudaStream_t stream);

// Fused PICO12/BF16 MMA: row-major C[M, N] = A[M, K] . B[row_offset:row_offset+N, K]^T.
// Accumulates in FP32, then adds the original BF16 CSR outliers before BF16 rounding or FP32 storage.
// Requires K % 64 == 0, N even and a 16-byte-aligned device blob. lda and ldc are in elements.
void pico12_gemm(const __nv_bfloat16* A, int lda, const void* B_blob, const pico12::Layout& layout,
                 int row_offset, void* C, int ldc, bool c_fp32, int M, int N, int K, cudaStream_t stream);

// BF16 GEMM, the arithmetic of prefill::Gemm: C[M, N] (row-major, ldc) = A[M, K] (bf16, lda) . B[N, K]^T (bf16,
// ldb), FP32 accumulation, split-K partials reduced in FP32 only; C is bf16 (rounded once) or fp32.
// The algorithm is chosen by measurement in place. Shapes are grouped by bucket(M); a group's candidates are the
// cuBLASLt heuristic's first kCandidates at the bucket's M and configurations of cuBLASLt's configurable kernels
// (see group()). A group that has run in kWarmSteps steps (collect() calls; shapes that come and go, as the
// prefill's, keep the heuristic's first) and has candidates with fewer than kSamples timings runs them in turn
// between CUDA events, and collect() (after the stream synchronised) adds the timings; a candidate slower than
// kDrop times the group's fastest (twice, after a single timing) stops being run. Every other call runs the group's
// fastest candidate (least time measured). Descriptors and validity are cached per exact shape.
class TunedGemm {
 public:
  static constexpr int kCandidates = 6, kSamples = 2, kWarmSteps = 8;
  static constexpr float kDrop = 1.25f;
  static constexpr std::size_t kWorkspaceBytes = std::size_t(32) << 20;

  TunedGemm();
  ~TunedGemm();
  TunedGemm(const TunedGemm&) = delete;
  TunedGemm& operator=(const TunedGemm&) = delete;

  void run(const __nv_bfloat16* A, int lda, const __nv_bfloat16* B, int ldb, void* C, int ldc, bool c_fp32, int M,
           int N, int K, cudaStream_t stream, const Strided& batch = {});
  // Folds in the timings of the calls since the last collect() (waits for their events); ends a step.
  // A queued prompt slice can defer reading events until the next GEMM needs the measured plan.
  void collect(bool wait = true);
  // When true, run() skips event-based candidate timing so calls are CUDA-graph capturable.
  void set_capturing(bool c) noexcept { capturing_ = c; }
  void settle_deferred_timings() {
    if (deferred_timings_) collect_timings();
  }
  int sm_count() const noexcept { return sms_; }
  bool capturing() const noexcept { return capturing_; }

  // the M an algorithm group is measured at (M rounded up: 8, 16, 32, 48, 64, 96, ..., 256, 320, ..., multiples of
  // 64 from 256)
  static int bucket(int M);

 private:
  struct Cand;
  struct Group;
  struct Plan;
  struct Timing {
    Group* group;
    int cand;
    cudaEvent_t start, stop;
  };
  // (M, N, K, lda, ldb, ldc, fp32 C, count, stride a, stride b, stride c, align c)
  using Key =
      std::tuple<int, int, int, int, int, int, bool, int, std::int64_t, std::int64_t, std::int64_t, std::uint32_t>;
  Plan& plan(const Key& key);
  Group* group(const Key& key, const Plan& p, bool allow_empty);
  int configurable(bool c_fp32);

  cublasLtHandle_t handle_ = nullptr;
  void* workspace_ = nullptr;
  void* stage_ = nullptr;
  std::size_t stage_bytes_ = 0;
  int sms_ = 0;
  int configurable_[2] = {-2, -2};  // the configurable algorithm id per C type (-2: not looked up, -1: none)
  std::map<Key, Plan*> plans_;
  std::map<Key, Group*> groups_;  // keyed with bucket(M), ldc and the strides of A and C zeroed (align_c kept)
  void collect_timings();
  bool deferred_timings_ = false;
  std::vector<Group*> used_;  // since the last collect()
  std::vector<Timing> pending_;
  std::vector<cudaEvent_t> events_;  // idle
  bool capturing_ = false;
};

// prefill::gate_apply of G gates at once: fg fp32 [G, T, 2H] (gate g's row t: the forget products, then the gain
// products), norm_w fp32 [G, H]; out bf16 + g * out_stride [T, H] = gate g's rows (rows.h[g], rows.msg[g]).
void gate_apply(const prefill::GateRows& rows, int G, const float* fg, int T, const float* norm_w,
                __nv_bfloat16* out, std::size_t out_stride, cudaStream_t stream);

}  // namespace ingine::kernels::batch
