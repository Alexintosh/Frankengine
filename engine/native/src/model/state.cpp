// model.State and fast.Buffers allocation.
#include "model/runtime.h"

#include "core/device.h"
#include "kernels/common/kv12.cuh"

#include <algorithm>
#include <stdexcept>

namespace ingine::model {
namespace {

Tensor zeros(std::vector<DeviceBuffer>& storage, DType dt, std::initializer_list<std::int32_t> shape) {
  std::size_t n = 1;
  for (std::int32_t d : shape) n *= std::size_t(d);
  storage.emplace_back(n * dtype_size(dt));
  CUDA_CHECK(cudaMemset(storage.back().p, 0, storage.back().bytes));
  return rm(storage.back().p, dt, shape);
}

}  // namespace

Tensor State::k_ring_at(int ring) const {
  return rm(ptr<char>(k_ring) + std::size_t(ring) * k_ring.nb[3], k_ring.dtype, {ring_rows, k_ring.ne[1], HEAD_DIM});
}
Tensor State::v_ring_at(int ring) const {
  return rm(ptr<char>(v_ring) + std::size_t(ring) * v_ring.nb[3], v_ring.dtype, {ring_rows, v_ring.ne[1], HEAD_DIM});
}
std::int64_t* State::ring_pos_at(int ring) const { return ptr<std::int64_t>(ring_pos) + std::size_t(ring) * ring_rows; }
namespace {
Tensor full_at(const Tensor& cache, int full) {
  return rm(ptr<char>(cache) + std::size_t(full) * cache.nb[3], cache.dtype,
            {cache.ne[2], cache.ne[1], cache.ne[0]});
}
}  // namespace

Tensor State::k_full_at(int full) const { return full_at(k_full, full); }
Tensor State::v_full_at(int full) const { return full_at(v_full, full); }
Tensor State::k_full_scale_at(int full) const { return full_at(k_full_scale, full); }
Tensor State::v_full_scale_at(int full) const { return full_at(v_full_scale, full); }

State make_state(int max_ctx, bool kv_fp8, const TpLayout& layout, bool kv_q4, bool kv_12, LoopCdConfig loopcd, bool kv_ring_fp8) {
  validate_kv_formats(kv_fp8, kv_q4, kv_12);
  // the attention kernel keeps positions in int32 and caps full caches at 2^30 rows
  if (max_ctx < 1 || max_ctx > (1 << 30)) throw std::invalid_argument("max_ctx must be in 1..2^30");
  validate_loopcd_tp(loopcd, layout.tp_size);
  State st;
  st.loopcd = loopcd;
  st.max_ctx = max_ctx;
  st.kv_fp8 = kv_fp8;
  st.kv_ring_fp8 = kv_ring_fp8;
  st.kv_q4 = kv_q4;
  st.kv_12 = kv_12;
  const DType ring = kv_ring_fp8 ? DType::FP8_E4M3FN : DType::BF16;
  const DType full = (kv_q4 || kv_12) ? DType::U8 : kv_fp8 ? DType::FP8_E4M3FN : DType::BF16;
  const int full_dim = kv_12 ? int(sizeof(kernels::kv12::Head)) : kv_q4 ? HEAD_DIM / 2 : HEAD_DIM;
  st.k_ring = zeros(st.storage, ring, {loopcd.ring_visits(), WINDOW, layout.hkv_local, HEAD_DIM});
  st.v_ring = zeros(st.storage, ring, {loopcd.ring_visits(), WINDOW, layout.hkv_local, HEAD_DIM});
  st.ring_pos = zeros(st.storage, DType::I64, {loopcd.ring_visits(), WINDOW});
  CUDA_CHECK(cudaMemset(st.ring_pos.data, 0xff, st.storage.back().bytes));  // -1
  st.k_full = zeros(st.storage, full, {loopcd.full_visits(), max_ctx, layout.hkv_local, full_dim});
  st.v_full = zeros(st.storage, full, {loopcd.full_visits(), max_ctx, layout.hkv_local, full_dim});
  if (kv_q4 || kv_12) {
    const DType side = kv_12 ? DType::U8 : DType::FP16;
    const int side_dim = kv_12 ? int(sizeof(kernels::kv12::Spill)) : 2;
    st.k_full_scale = zeros(st.storage, side, {loopcd.full_visits(), max_ctx, layout.hkv_local, side_dim});
    st.v_full_scale = zeros(st.storage, side, {loopcd.full_visits(), max_ctx, layout.hkv_local, side_dim});
  }
  st.conv_k = zeros(st.storage, DType::FP32, {loopcd.visits(), CONV_K - 1, layout.kv_dim_local});
  st.conv_v = zeros(st.storage, DType::FP32, {loopcd.visits(), CONV_K - 1, layout.kv_dim_local});
  st.conv_attn = zeros(st.storage, DType::FP32, {loopcd.visits(), CONV_K - 1, HIDDEN});
  st.conv_mlp = zeros(st.storage, DType::FP32, {loopcd.visits(), CONV_K - 1, HIDDEN});
  st.length = 0;
  return st;
}

void reset_state(State& st, cudaStream_t stream) {
  CUDA_CHECK(cudaMemsetAsync(st.ring_pos.data, 0xff, st.ring_pos.bytes(), stream));
  for (Tensor* t : {&st.conv_k, &st.conv_v, &st.conv_attn, &st.conv_mlp})
    CUDA_CHECK(cudaMemsetAsync(t->data, 0, t->bytes(), stream));
  st.length = 0;
}

void copy_state_prefix(const State& src, State& dst, int len, cudaStream_t stream) {
  if (len < 0 || len > src.max_ctx || len > dst.max_ctx ||
      src.kv_ring_fp8 != dst.kv_ring_fp8 || src.kv_fp8 != dst.kv_fp8 ||
      src.kv_q4 != dst.kv_q4 || src.kv_12 != dst.kv_12 ||
      src.k_ring.ne[1] != dst.k_ring.ne[1] || src.loopcd.visits() != dst.loopcd.visits())
    throw std::invalid_argument("incompatible state prefix layouts");

  auto copy_rows = [&](const Tensor& from, const Tensor& to, int visits, std::size_t width) {
    if (!width) return;
    const std::size_t src_pitch = from.bytes() / visits, dst_pitch = to.bytes() / visits;
    if (src_pitch == width && dst_pitch == width) {
      CUDA_CHECK(cudaMemcpyAsync(to.data, from.data, from.bytes(), cudaMemcpyDeviceToDevice, stream));
    } else {
      CUDA_CHECK(cudaMemcpy2DAsync(to.data, dst_pitch, from.data, src_pitch, width, visits,
                                   cudaMemcpyDeviceToDevice, stream));
    }
  };
  const int rings = src.loopcd.ring_visits();
  const int rows = std::min(src.ring_rows, dst.ring_rows);
  const auto kv_bytes = std::size_t(rows) * src.k_ring.nb[2];
  copy_rows(src.k_ring, dst.k_ring, rings, kv_bytes);
  copy_rows(src.v_ring, dst.v_ring, rings, kv_bytes);
  copy_rows(src.ring_pos, dst.ring_pos, rings, std::size_t(rows) * sizeof(std::int64_t));
  if (rows < dst.ring_rows) {
    CUDA_CHECK(cudaMemset2DAsync(ptr<std::int64_t>(dst.ring_pos) + rows, dst.ring_pos.nb[1], 0xff,
                                 (dst.ring_rows - rows) * sizeof(std::int64_t), rings, stream));
  }
  for (auto member : {&State::conv_k, &State::conv_v, &State::conv_attn, &State::conv_mlp}) {
    const Tensor& from = src.*member;
    CUDA_CHECK(cudaMemcpyAsync((dst.*member).data, from.data, from.bytes(), cudaMemcpyDeviceToDevice, stream));
  }
  const int full = src.loopcd.full_visits();
  for (auto member : {&State::k_full, &State::v_full, &State::k_full_scale, &State::v_full_scale}) {
    const Tensor& from = src.*member;
    if (from.data) copy_rows(from, dst.*member, full, std::size_t(len) * from.nb[2]);
  }
  dst.length = len;
}

Buffers make_buffers(int m, const TpLayout& tp, bool full_logits, bool mixed, bool cert_head, bool uses_ref_coda) {
  if (m < 1 || m > kMaxDecodeWidth) throw std::invalid_argument("call width must be in 1..16");
  Buffers b;
  b.m = m;
  auto& s = b.storage;
  const int H = HIDDEN;
  b.token = zeros(s, DType::I64, {m});
  b.B0 = zeros(s, DType::FP32, {m, H});
  b.B1 = zeros(s, DType::FP32, {m, H});
  for (int p = 0; p < PASSES; ++p) {
    b.B2[p] = zeros(s, DType::FP32, {m, H});
    b.E[p] = zeros(s, DType::FP32, {m, H});
  }
  b.hid = zeros(s, DType::FP32, {m, H});
  b.part = zeros(s, DType::FP32, {m, H});
  b.y = zeros(s, DType::FP32, {m, H});
  b.y2 = zeros(s, DType::FP32, {m, H});
  b.xin = zeros(s, DType::BF16, {3, m, H});
  b.mixf = zeros(s, DType::FP32, {3, m, H});
  b.msgs = zeros(s, DType::FP32, {4, m, H});
  b.xm = zeros(s, DType::BF16, {1, m, H});
  b.mixm = zeros(s, DType::FP32, {1, m, H});
  b.proj_sliding = zeros(s, DType::FP32, {m, tp.projection_stride(false)});
  b.proj_full = zeros(s, DType::FP32, {m, tp.projection_stride(true)});
  b.attn_out = zeros(s, DType::BF16, {m, tp.q_dim_local});
  b.idx = zeros(s, DType::I32, {m, TOP_K});
  b.wts = zeros(s, DType::FP32, {m, TOP_K});
  const int max_expert_width = std::max(tp.expert_slice(true).packed, tp.expert_slice(false).packed);
  b.act = zeros(s, DType::BF16, {m, TOP_K, max_expert_width});
  b.xf = zeros(s, DType::BF16, {1, m, H});
  if (tp.tp_size == 1 || ((full_logits || mixed) && tp.tp_rank == 0))
    b.logits = zeros(s, DType::FP32, {m, UNPADDED_VOCAB});
  if (cert_head || (tp.tp_size > 1 && (!full_logits || mixed))) b.greedy = zeros(s, DType::I32, {m});
  if (uses_ref_coda) b.ref_logits = zeros(s, DType::FP32, {m, UNPADDED_VOCAB});
  const int visits = NUM_VISITS + (uses_ref_coda ? CODA_VISITS : 0);
  b.taps = zeros(s, DType::BF16, {m, NUM_TAPS, H});
  b.hist_attn = zeros(s, DType::FP32, {visits, m, H});
  b.hist_mlp = zeros(s, DType::FP32, {visits, m, H});
  b.hist_k = zeros(s, DType::FP32, {visits, m, tp.kv_dim_local});
  b.hist_v = zeros(s, DType::FP32, {visits, m, tp.kv_dim_local});
  return b;
}

std::vector<const float*> Buffers::blocks(int l, int p, int coda_pass) const {
  auto f = [](const Tensor& t) { return static_cast<const float*>(t.data); };
  if (l < 1) return {};
  if (l < 7) return {f(B0)};
  if (l < 13) return {f(B0), f(B1)};
  if (l < 19) return {f(B0), f(B1), f(B2[l < LOOP_END ? p : coda_pass])};
  return {f(B0), f(B1), f(B2[coda_pass]), f(E[coda_pass])};
}

}  // namespace ingine::model
