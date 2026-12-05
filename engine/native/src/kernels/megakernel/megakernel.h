#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdlib>
#include <cstring>

#include "kernels/head/nvfp4_head.h"
#include "model/tp_layout.h"

namespace ingine::model {
struct Weights;
struct Ablation;
struct State;
struct Buffers;
struct TpLayout;
}  // namespace ingine::model

namespace ingine::kernels::mega {
using Bf = __nv_bfloat16;

inline bool enabled(const char* name) {
  const char* value = std::getenv(name);
  return value && std::strcmp(value, "1") == 0;
}

struct VerifyLayout {
  int kvdim, qdim;
  int rows[2], offsets[model::NUM_SEGS + 1], weight_offsets[model::NUM_SEGS + 1];
  int packed_width[2];  // MXFP8, NVFP4
};

inline constexpr VerifyLayout verify_layout(const model::TpLayout& tp) {
  VerifyLayout a{};
  a.kvdim = tp.kv_dim_local;
  a.qdim = tp.q_dim_local;
  for (int s = 0; s <= model::NUM_SEGS; ++s) {
    a.offsets[s] = tp.activation_offset(s);
    a.weight_offsets[s] = tp.weight_offset(s);
  }
  a.rows[0] = tp.projection_stride(false);
  a.rows[1] = tp.projection_stride(true);
  a.packed_width[0] = tp.expert_slice(false).packed;
  a.packed_width[1] = tp.expert_slice(true).packed;
  return a;
}

struct Visit {
  int layer, pass, kv, conv;
  bool full, messages;
};

__host__ __device__ constexpr Visit visit(int v) {
  const int layer = v < 6 ? v : v < 42 ? 6 + (v - 6) % 12 : v - 24;
  const int pass = v >= 6 && v < 42 ? (v - 6) / 12 : 0;
  const bool full = layer % 6 == 5;
  return {layer, pass, full ? v / 6 : v - v / 6, v, full, pass != 0};
}

// One domain per Decoder, created before capture. Each rank has a local
// unicast mapping and a common multicast mapping of the same VMM allocation.
struct alignas(128) RankControl {
  unsigned long long phase, signature, failed_epoch, completed;
  head::Candidate candidates[16];
};
struct DomainView {
  int ranks = 1, rank = 0;
  float *mc{}, *local{}, *shards[8]{};
  RankControl* control[8]{};
  unsigned long long timeout_ns{};
};
inline constexpr int slot = 16 * 2304;

DomainView domain_view(const void* owner);
bool has_domain(const void* owner);
void create_domain(const void* owner, const model::TpLayout& layout, bool draft = false);
void destroy_domain(const void* owner) noexcept;
void verify(const void* owner, const model::Weights&, const model::Ablation&, model::State&, model::Buffers&,
            const std::int64_t* position, bool history, const model::TpLayout&, bool full_logits,
            cudaStream_t);

struct Matrix {
  const void* weights{};
  const float* scale{};  // FP8 per output row; null for BF16 or NVFP4
  int rows{}, cols{};
  head::Nvfp4Matrix packed{};
  int pitch{};
};

struct DraftConv {
  Matrix weights;
  const Bf* base{};
};
struct DraftLayer {
  const Bf *pre{}, *post{}, *qnorm{}, *knorm{}, *keys{}, *values{};
  DraftConv attention, mlp;
  Matrix q, k, v, o, gate, up, down;
};
struct Draft {
  DomainView comm;
  bool fp32_wire{}, sharded_head{};
  float* partial{};
  int rows{}, start{};
  const int* position{};
  DraftLayer layers[5];
  const Bf* final_norm{};
  Bf *x{}, *norm{}, *conv{}, *coeff{}, *q{}, *k{}, *v{}, *attention{}, *projection{}, *gate{}, *up{};
  head::Nvfp4Matrix head{};
  const int* token_ids{};
  float* logits{};  // [rows - 1, head.rows], anchor excluded
  float* values{};  // top 16, sorted by score then global token ID
  int* ids{};
  bool raw_head{};
};
void draft(const Draft& args, cudaStream_t stream);
}  // namespace ingine::kernels::mega
