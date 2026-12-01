// Kernels of batched decoding (src/model/batch.*): n sequences per step, M consecutive rows each (rows b*M ..
// b*M+M-1 belong to sequence b), every sequence in its own request slot.
#pragma once

#include "kernels/batch/dense.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace ingine::kernels::batch {

struct TpVocabBounds {
  std::int32_t begin[8];
  std::int32_t end[8];
};

// One rank-major partial per row. Bounds are embedded in the captured launch.
void head_reject_merge_tpN(const RejectShardPartial* gathered, TpVocabBounds bounds, int tp_size,
                           const float* temps, std::uint64_t seed, const std::uint64_t* d_seed,
                           const RejectSpec& reject, int rows, std::int32_t* out, cudaStream_t stream);

// model.static_conv per sequence, with the arithmetic of prefill::static_conv: sequence b's rows [rows[b],
// rows[b+1]) of x continue slot slots[b]'s conv state (fp32 [3, C] at state + slots[b] * slot_stride, oldest row
// first): out[r, c] = (sum_j w[c, j] * ext[r + j] + x[r, c]) / sqrt(5), ext = [state, the sequence's rows of x];
// then the state holds the last three inputs (write_state; else it stays as it was, for conv_commit). rows: device
// int32 [n + 1]; x bf16 [rows[n], ld], w fp32 [C, 4], out fp32 [rows[n], C].
void conv(const __nv_bfloat16* x, int ld, int n, const std::int32_t* rows, int C, const float* w, float* state,
          std::int64_t slot_stride, const std::int32_t* slots, bool write_state, float* out, cudaStream_t stream);

// One token per row of logits fp32 [n, ld], v < V. raw: head outputs l_v = w_v . x, scored as model.logits
// s_v = 30 tanh(bf16(l_v) / 30); else the rows are model.logits already (the Prefiller's). Row r's temperature
// temps[r] (device fp32 [n]) or `temperature`: <= 0 is the argmax of s (lowest v on ties), else a sample of
// softmax(s / T) by the Gumbel-max trick, the noise a function of (seed, row, v). out int32 [n].
void sample(const float* logits, int ld, int n, int V, bool raw, const float* temps, std::uint64_t seed,
            std::int32_t* out, cudaStream_t stream, const std::uint64_t* d_seed = nullptr, const int* rng_rows = nullptr);
void sample(const float* logits, int ld, int n, int V, bool raw, float temperature, std::uint64_t seed,
            std::int32_t* out, cudaStream_t stream);

// Speculative verify of several rows per sequence (engine._rollback, per slot): the conv states of every visit, slot
// 0's pointers plus slots[b] * stride (elements); fp32 [48, 3, C] per slot, oldest row first.
struct ConvStates {
  float *k, *v;        // C = 1024 (the attention's k/v convs)
  float *attn, *mlp;   // C = H (the post-attention and post-MLP convs)
  std::int64_t kv_stride, h_stride;
};
// The conv inputs of a verify step of T rows: bf16 [48, T, C] per conv (the BF16 values the convs read).
struct ConvHistory {
  __nv_bfloat16 *k, *v, *attn, *mlp;
};

// hist_k / hist_v bf16 [rows, 1024] = columns [k_off, k_off + 1024) / [v_off, ...) of proj bf16 [rows, ld].
void keep_kv(const __nv_bfloat16* proj, int ld, int rows, int k_off, int v_off, __nv_bfloat16* hist_k,
             __nv_bfloat16* hist_v, cudaStream_t stream, int kv_dim = 1024);
// After a verify step of T rows (sequence b's rows [rows[b], rows[b+1])) whose convs left the states as they were:
// sequence b keeps commit[b] of its rows, and slot slots[b]'s states become rows commit[b] .. commit[b] + 2 of [its
// rows 0..2 before the step, its inputs (the history)]. rows, commit: device int32 [n + 1], [n].
void conv_commit(const ConvStates& st, int n, const std::int32_t* slots, const ConvHistory& hist, int T,
                 const std::int32_t* rows, const std::int32_t* commit, cudaStream_t stream, int kv_dim = 1024, int visits = 48);
// Save overwritten positions of a wrapped sliding ring, or restore the rejected rows after verification.
struct RingRows {
  void *k, *v;
  std::int64_t* pos;
  int rows_per_ring;
};
void verify_rings(const RingRows& cache, const RingRows& backup, int rings, int kv_dim, int sequences, int max_m,
                  const std::int32_t* slots, const std::int64_t* pos, const std::int32_t* rows,
                  const std::int32_t* commit, cudaStream_t stream, bool fp8 = false);
// dst row i = src row rows[i], rows of row_elems bf16 (a multiple of 8); rows: device int32 [count].
void gather_rows(const __nv_bfloat16* src, int row_elems, const std::int32_t* rows, int count, __nv_bfloat16* dst,
                 cudaStream_t stream);

}  // namespace ingine::kernels::batch
