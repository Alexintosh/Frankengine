// Prefill kernels (new for ingine): the pieces of model.Model.prefill for a chunk of T tokens that the decode
// kernels do not cover. Launchers are raw-pointer, run on `stream`, never allocate or synchronise. Shapes are
// row-major (Python order). H = 2304; positions of chunk row t are pos0 + t.
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace ingine::kernels::pico12 {
struct Layout;
}

namespace ingine::kernels::prefill {

inline constexpr int kHidden = 2304;
inline constexpr int kHeads = 24, kKvHeads = 8, kHeadDim = 128, kRel = 16, kRelExtent = 1024;
inline constexpr int kKvDim = kKvHeads * kHeadDim;  // 1024
inline constexpr int kInter = 1152, kExperts = 128, kTopK = 8;
inline constexpr int kAttnKeyTile = 64;    // keys per attention tile (tile bounds granularity)
inline constexpr int kAttnMaxTiles = 144;  // explicit-position key tiles per call (ring + chunk up to 8192)

// ------------------------------------------------------------------------------------------------- GEMM

// cuBLASLt BF16 GEMM: C[M, N] (row-major, ldc) = A[M, K] (bf16, lda) . B[N, K]^T (bf16, ldb), FP32 accumulation
// and FP32 split-K reductions; C is bf16 (rounded once) or fp32.
class Gemm {
 public:
  Gemm();
  ~Gemm();
  Gemm(const Gemm&) = delete;
  Gemm& operator=(const Gemm&) = delete;
  void run(const __nv_bfloat16* A, int lda, const __nv_bfloat16* B, int ldb, void* C, int ldc, bool c_fp32, int M,
           int N, int K, cudaStream_t stream);

 private:
  struct Impl;
  Impl* impl_;
};

// Per-row dynamic FP8 E4M3 quantization (scale[m] = amax / 448) for native Blackwell FP8 dense projections.
void quantize_fp8_rows(const __nv_bfloat16* x, int ldx, int M, int K, uint8_t* q, float* scale, cudaStream_t stream);

// Native Blackwell FP8 GEMM with fused OUTER_VEC_32F per-row scaling:
// C[M, N] (row-major, ldc, bf16 or fp32) = (A_q[M, K] * a_scale[M]) . (B_q[N, K] * b_scale[N])^T.
void fp8_dense_gemm(const uint8_t* A_q, const float* a_scale, int lda,
                    const void* B_q, const float* b_scale, int ldb,
                    void* C, int ldc, bool c_fp32, int M, int N, int K, cudaStream_t stream, int sm_count = 48);

// ------------------------------------------------------------------------------------------- attention

// Keys/values of one sliding visit for the chunk: rows [0, 1024) are the ring before the chunk, rotated so
// row i holds slot (pos0 + i) % 1024 (position order for a filled ring), rows [1024, 1024 + T) the chunk.
// ring_gather fills rows [0, 1024) and the positions of every row (kpos int32 [kpos_rows], -1 = empty, padding
// rows -1). attn_prep writes the chunk rows. out_fp8 packs both transient rows as E4M3. v_fp16 packs only values as FP16.
void ring_gather(const void* k_ring, const void* v_ring, const int64_t* ring_pos, int pos0, int T,
                 void* k_rows, void* v_rows, int* kpos, int kpos_rows, cudaStream_t stream,
                 int hkv = kKvHeads, int ring_rows = 1024, bool v_fp16 = false, bool ring_fp8 = false,
                 bool out_fp8 = false);

// model.prefill's ring update: the last min(T, 1024) chunk rows (rows 1024.. of k_rows/v_rows) into their slots
// (pos % 1024), ring_pos = pos.
void ring_update(const __nv_bfloat16* k_rows, const __nv_bfloat16* v_rows, int pos0, int T, void* k_ring,
                 void* v_ring, int64_t* ring_pos, cudaStream_t stream, int hkv = kKvHeads, bool ring_fp8 = false);

// Per key tile of kAttnKeyTile rows: int4 {min valid position, max valid position, all rows valid, any valid}.
void key_tile_bounds(const int* kpos, int L, int4* bounds, cudaStream_t stream);

struct AttnPrepParams {
  const __nv_bfloat16* proj = nullptr;  // [T, ld] BF16-rounded projections in SEG order (fast.proj_layout)
  int ld = 0;
  int T = 0, pos0 = 0;
  bool full = false;
  int hkv = kKvHeads;
  const float* q_scale = nullptr;  // [local query heads, 128]
  const float* r_scale = nullptr;  // [local query heads, 16]
  const float* k_w = nullptr;      // full: [4, local KV channels] by lag; sliding: [local KV channels, 4] conv1d order
  const float* v_w = nullptr;
  const float* conv_k = nullptr;   // [3, local KV channels] previous conv inputs (read only)
  const float* conv_v = nullptr;
  __nv_bfloat16* q = nullptr;      // out [T, local query heads, 128]
  __nv_bfloat16* rel = nullptr;    // out [T, local query heads, 16]
  void* k_out = nullptr;           // out [T, local KV heads, head elements] in the selected output format
  void* v_out = nullptr;
  bool out_fp8 = false;
  bool out_q4 = false;
  bool out_kv12 = false;
  void* k_scale_out = nullptr;    // Q4 scales or KV12 overflow
  void* v_scale_out = nullptr;
  // Optional sliding ring destination. Snapshot the incoming ring before launching attn_prep.
  // Only the last min(T, 1024) rows are published.
  void* k_ring = nullptr;
  void* v_ring = nullptr;
  int64_t* ring_pos = nullptr;
  bool v_fp16 = false;  // Convert BF16 values to FP16 for the transient sliding v_out.
  bool ring_fp8 = false;  // persistent ring precision, independent of transient storage width
};
// model._qkv per token: q (scale, clip, tau, BF16), rel (scale, clip, tau, BF16), keys/values through the
// static (sliding) or dynamic (full) conv, BF16, key clip / value RMS norm, stored at the cache precision.
void attn_prep(const AttnPrepParams& p, cudaStream_t stream);

// rel_logits[t, h, d] = bf16(sum_j rel[t, h, j] * bf16(rel_proj[j, d])), rel bf16 [T, 24, 16], rel_proj fp32
// [16, 1024], out bf16 [T, 24, 1024].
void rel_logits(const __nv_bfloat16* rel, const float* rel_proj, int T, __nv_bfloat16* out, cudaStream_t stream,
                int heads = kHeads);
// Round and transpose FP32 [16, 1024] weights into BF16 [1024, 16] for tiled relative bias in attention.
void pack_rel_proj(const float* rel_proj, __nv_bfloat16* out, cudaStream_t stream);

struct AttnParams {
  const __nv_bfloat16* q = nullptr;  // [T, 24, 128]
  const void* k = nullptr;           // [L, local KV heads, head elements] in the selected cache format
  const void* v = nullptr;
  bool kv_fp8 = false;
  bool kv_q4 = false;
  bool kv_kv12 = false;
  const void* k_scale = nullptr;    // Q4 scales or KV12 overflow
  const void* v_scale = nullptr;
  const int* kpos = nullptr;         // positions of the L keys (padded to tiles with -1), or null: key j at j
  const int4* bounds = nullptr;      // key_tile_bounds of kpos (with kpos)
  int L = 0;
  int T = 0, pos0 = 0;
  int hkv = kKvHeads;
  int window = 0;                    // 0: causal; else keys with 0 <= qpos - kpos < window
  const __nv_bfloat16* rel = nullptr;  // rel_logits [T, 24, 1024]
  const __nv_bfloat16* proj = nullptr; // [T, ld]: gate (sigmoid input) and sink logits in SEG order
  int ld = 0;
  __nv_bfloat16* out = nullptr;        // [T, 3072] = bf16(bf16(attention * sigmoid(lse - sink)) * sigmoid(gate))
  // When both are provided, sliding attention and full BR64 FP8 attention compute relative bias in shared memory.
  const __nv_bfloat16* rel_query = nullptr;  // [T, local query heads, 16]
  const __nv_bfloat16* rel_proj = nullptr;   // packed by pack_rel_proj
  bool v_fp16 = false;                       // Transient FP16 values for tiled sliding attention.
};
bool full_attn_rel_supported(bool kv_fp8, bool kv_q4, bool kv_kv12);

// flex.attend + the output gate of model._visit: scores (q.k)/sqrt(128) + rel bias (distance < 1024), masked,
// softmax with the per-head sink folded in through the log-sum-exp. Q.K in BF16 MMA with FP32 accumulation
// (exact products), probabilities in FP16 (scaled by 2^15) times FP16 values (exact for BF16/E4M3 values in
// range), FP32 accumulation; FP32 softmax statistics.
void attention(const AttnParams& p, cudaStream_t stream);

// ----------------------------------------------------------------------------------------- convolutions

// model.static_conv on BF16-valued inputs: out[t, c] = (sum_j w[c, j] * ext[t + j] + x[t, c]) / sqrt(5),
// ext = [state (3 rows), x]; x bf16 [T, ld], w fp32 [C, 4], state fp32 [3, C], out fp32 [T, C].
void static_conv(const __nv_bfloat16* x, int ld, int T, int C, const float* w, const float* state, float* out,
                 cudaStream_t stream);
// Same convolution, with the history update fused into the first time tile.
void static_conv_update(const __nv_bfloat16* x, int ld, int T, int C, const float* w, float* state, float* out,
                        cudaStream_t stream);

// state <- the last three rows of [state, x] (x bf16 [T, ld], C channels). Run after every reader of state.
void conv_state_update(float* state, const __nv_bfloat16* x, int ld, int T, int C, cudaStream_t stream);
void kv_conv_state_update(float* state_k, float* state_v, const __nv_bfloat16* x_k, const __nv_bfloat16* x_v,
                          int ld, int T, int C, cudaStream_t stream);

// ---------------------------------------------------------------------------------------- message gates

// gin[g, t] = bf16([rms_norm(h[g, t]), rms_norm(msg[g, t])]) (bf16 [G, T, 2H]); h_g / msg_g fp32 [T, H].
struct GateRows {
  const float* h[3] = {};
  const float* msg[3] = {};
};
struct GateRowsBf16 {
  const __nv_bfloat16* h[3] = {};
  const __nv_bfloat16* msg[3] = {};
};
void gate_inputs(const GateRows& rows, int G, int T, __nv_bfloat16* gin, cudaStream_t stream);
void gate_inputs_bf16(const GateRowsBf16& rows, int G, int T, __nv_bfloat16* gin, cudaStream_t stream);

// Grouped loop gates. Outputs are gate-major [G,T,H], with one scale per FP8 row.
// Request BF16, FP8 + scales, or both. G is 1 (MLP) or 3 (attention).
void gate_fused_bf16(GateRowsBf16 rows, int G, const __nv_bfloat16* w_down, const __nv_bfloat16* w_forget,
                     const __nv_bfloat16* w_gain, const float* norm_w, int T, __nv_bfloat16* out_bf16,
                     uint8_t* out_fp8, float* out_scale, cudaStream_t stream);

// out[t] = bf16(rms_norm((1 - tanh(f)) * h + tanh(g) * msg) * norm_w); f, g fp32 [T, H] (the forget / gain
// products of the BF16 down projection).
void gate_apply(const float* h, const float* msg, const float* f, const float* g, const float* norm_w, int T,
                __nv_bfloat16* out, cudaStream_t stream);
void gate_apply_bf16(const float* h, const float* msg, const __nv_bfloat16* f, const __nv_bfloat16* g,
                     const float* norm_w, int T, __nv_bfloat16* out, cudaStream_t stream);
void gate_fg_apply_bf16(GateRowsBf16 rows, int G, const __nv_bfloat16* g16, const __nv_bfloat16* w_forget,
                        const __nv_bfloat16* w_gain, const float* norm_w, int T, __nv_bfloat16* out,
                        int sm_count, cudaStream_t stream);
// Fused BF16 Tensor Core forget/gain projection + tanh gate + RMSNorm (eliminates fpre/gpre DRAM round-trip):
// g16 [T, 64] bf16, w_forget/w_gain [H, 64] bf16, h/msg [T, H] bf16, norm_w [H] fp32 -> out [T, H] bf16.
void gate_fg_apply_bf16(const __nv_bfloat16* g16, const __nv_bfloat16* w_forget, const __nv_bfloat16* w_gain,
                        const __nv_bfloat16* h, const __nv_bfloat16* msg, const float* norm_w, int T,
                        __nv_bfloat16* out, cudaStream_t stream);


// ------------------------------------------------------------------------------------------------- MoE

struct MoeWork {
  int* counts = nullptr;      // [128] (zeroed by moe_topk's caller)
  int* tiles_n = nullptr;     // [1]
  int4* tiles = nullptr;      // [moe_max_tiles(T)] {expert, first pair, pairs, 0}
  int* pair_token = nullptr;  // [T * 8] token of each expert-sorted pair
  int* pair_dst = nullptr;    // [T * 8] t * 8 + slot of each expert-sorted pair
  // Optional scratch for pre-quantized block-scaled activations (NVFP4 / MXFP8 native MMA).
  // Capacity: codes >= max(T*H, T*8*I_local) bytes, scales >= max(T*(H/16), T*8*(I_local/16)) bytes,
  // factors >= T*8 floats.
  uint8_t* a_codes = nullptr;
  uint8_t* a_scales = nullptr;
  float* a_factors = nullptr;
  int* cursors = nullptr;     // optional [kExperts], parallel routing reservations
  int tile_rows = 0;          // per-call override; zero uses the Prefiller policy
  bool force_native = false;  // BatchDecoder has an independent, opt-in numerical policy
};
void quantize_moe_rows(const __nv_bfloat16* src, int rows, int width, int fmt, const MoeWork& work,
                       cudaStream_t stream);

// Validates the MoE launch settings. Auto enables fused combine on TP=2.
// INGINE_PREFILL_MOE_GROUP_T groups native non-combine row tiles for L2 reuse:
// auto/empty = 8, 0/1 = row-major, 2..64 = explicit group size.
bool moe_fused_combine_enabled(bool tp = true);
// Native prefill tiles default to 128 rows. INGINE_MOE_TILE_ROWS accepts 32, 128 or 256.
int moe_tile_rows(int T);
int moe_tile_rows(int T, int override_rows);
inline int moe_max_tiles(int T, int rows) { return (T * kTopK + rows - 1) / rows + kExperts; }
inline int moe_max_tiles(int T) { return moe_max_tiles(T, moe_tile_rows(T)); }
// tile-list capacity for every chunk size up to max_T
int moe_tiles_capacity(int max_T);

// Router selection on FP32 logits [T, 128] (x . router^T): s = sigmoid, top-8 of s + bias (descending),
// wts = 8 s / (sum s + 1e-20); counts[e] += hits.
void moe_topk(const float* logits, const float* bias, int T, int* idx, float* wts, int* counts, cudaStream_t stream);
// Expert-sorted pair lists and moe_tile_rows(T)-pair tiles from idx and counts.
void moe_route(const int* idx, int T, const MoeWork& w, cudaStream_t stream);

namespace detail {
template <class F>
void expert_width(int width, F launch) {
  switch (width) {
    case 1152: return launch.template operator()<1152>();
    case 576: return launch.template operator()<576>();
    case 288: return launch.template operator()<288>();
    case 160: return launch.template operator()<160>();
    case 144: return launch.template operator()<144>();
    case 128: return launch.template operator()<128>();
    default: throw std::invalid_argument("unsupported expert intermediate width");
  }
}

#ifdef __CUDACC__
// Stage a 16-byte sector, zero-filling its tail. Compact NVFP4 at K=144 has
// 72-byte rows, so use two naturally aligned eight-byte copies in that case.
template <int RowBytes>
__device__ __forceinline__ void stage_sector(void* dst, const uint8_t* row, int offset, bool live) {
  constexpr int size = RowBytes % 16 == 0 ? 16 : 8;
  static_assert(RowBytes % size == 0);
#pragma unroll
  for (int i = 0; i < 16; i += size) {
    const bool valid = live && offset + i < RowBytes;
    const auto addr = unsigned(__cvta_generic_to_shared(static_cast<uint8_t*>(dst) + i));
    const auto* src = row + (valid ? offset + i : 0);
    if constexpr (size == 16)
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(addr), "l"(src), "r"(valid ? 16 : 0));
    else
      asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;" :: "r"(addr), "l"(src), "r"(valid ? 8 : 0));
  }
}

template <int RowBytes, int Bytes = 4>
__device__ __forceinline__ unsigned scale_word(const uint8_t* row, int offset) {
  if constexpr (RowBytes % Bytes == 0 && Bytes == 4) return __ldg(reinterpret_cast<const unsigned*>(row + offset));
  if constexpr (RowBytes % Bytes == 0 && Bytes == 2) return __ldg(reinterpret_cast<const uint16_t*>(row + offset));
  unsigned word = 0;
#pragma unroll
  for (int i = 0; i < Bytes; ++i)
    if (offset + i < RowBytes) word |= unsigned(__ldg(row + offset + i)) << (8 * i);
  return word;
}
#endif
}  // namespace detail

struct MoeExperts {
  int fmt = 0;  // 0 NVFP4, 1 MXFP8 (weights.py layouts)
  const void* w13 = nullptr;
  const void* w13_scale = nullptr;
  const float* w13_factor = nullptr;
  const void* w2 = nullptr;
  const void* w2_scale = nullptr;
  const float* w2_factor = nullptr;
  int inter = kInter;  // physical width of both the checkpoint and activation rows
};
// act[pair] = bf16(softcap(g, 4) * sigmoid(g) * softcap(u, 25)), g/u = bf16(W13_e . x[token]) (experts decoded
// exactly as model.decode_experts). x bf16 [T, H], act bf16 [T * 8, inter] by sorted pair.
void moe_gate_up(const MoeExperts& e, const __nv_bfloat16* x, int T, const MoeWork& w, __nv_bfloat16* act,
                 cudaStream_t stream);
// May pack native MXFP8 or NVFP4 pairs directly into the work buffers. act is required scratch
// and its contents are unspecified when this returns nullptr.
// Returns the BF16 input for down, or nullptr when the work buffer already holds quantized pairs.
const __nv_bfloat16* moe_gate_up_for_down(const MoeExperts& e, const __nv_bfloat16* x, int T, const MoeWork& w,
                                          __nv_bfloat16* act, cudaStream_t stream);
// Down accepts nullptr act only for quantized pairs from moe_gate_up_for_down.
// down[t * 8 + slot] = bf16(W2_e . act[pair]), bf16 [T * 8, H].
void moe_down(const MoeExperts& e, const __nv_bfloat16* act, int T, const MoeWork& w, __nv_bfloat16* down,
              cudaStream_t stream);
// TP=1: zero acc [T,H], scatter-add weighted BF16 down products in FP32, then round into out.
void moe_down_combine(const MoeExperts& e, const __nv_bfloat16* act, int T, const MoeWork& w,
                      const float* weights, float* acc, __nv_bfloat16* out, cudaStream_t stream);
// TP keeps local expert down products in FP32 until their weighted sum.
void moe_down_partial(const MoeExperts& e, const __nv_bfloat16* act, int T, const MoeWork& w,
                       float* down, cudaStream_t stream);
// Sharded fused scatter-add: zero acc [T,H], scatter-add weighted FP32 down products (no intermediate BF16 rounding),
// and optionally round into bf16_out when reducing over a BF16 wire.
void moe_down_partial_combine(const MoeExperts& e, const __nv_bfloat16* act, int T, const MoeWork& w,
                              const float* weights, float* acc, __nv_bfloat16* bf16_out, cudaStream_t stream);
void moe_combine_partial(const float* down, const float* wts, int T, float* fp32, __nv_bfloat16* bf16,
                          cudaStream_t stream);
// out[t] = bf16(sum over slots in order of down[t, slot] * wts[t, slot]), bf16 [T, H].
void moe_combine(const __nv_bfloat16* down, const float* wts, int T, __nv_bfloat16* out, cudaStream_t stream);

// ------------------------------------------------------------------------------------------------ misc

// int32 -> int64 token ids; a negative id (an image token, whose embedding row put_rows replaces) becomes
// `negative_as`, so the embedding lookup stays inside its table.
void widen_ids(const int32_t* in, int T, int64_t* out, int32_t negative_as, cudaStream_t stream);
// dst[r] = float(src[r]) for `count` rows of H: precomputed embedding rows (image tokens) over the rows of
// the embedding block. src bf16 [count, H], dst f32 [count, H].
void put_rows(const __nv_bfloat16* src, int count, float* dst, cudaStream_t stream);
// out[t * out_stride] = bf16(x[t]) per row, x fp32 [T, H] (DSpark taps).
void store_tap(const float* x, int T, __nv_bfloat16* out, int64_t out_stride, cudaStream_t stream);
// model.logits for one row: out[v] = 30 tanh(bf16(w_v . x) / 30), w bf16 [V, H] or FP8 rows dequantized
// as weights.dequant (bf16(fp8 * scale[v])); x bf16 [H].
void head_logits(const __nv_bfloat16* x, const void* w, const float* scale, int V, float* out, cudaStream_t stream,
                  const pico12::Layout* packed = nullptr);

}  // namespace ingine::kernels::prefill
