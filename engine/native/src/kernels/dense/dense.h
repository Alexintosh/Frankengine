// Dense decode kernels (the PyTorch extension's kernels ported to raw-pointer launchers; contracts in
// native/KERNELS.md, area `dense`). Every launcher runs on `stream`, never allocates or synchronises, reads token
// ids, positions and routing from device memory, and is CUDA-graph capturable. pdl = programmatic dependent
// launch: the kernel prefetches weights/constants, then waits for its predecessor before reading activations or
// state.
// M (tokens per call) is 1..16 (fused mix_router: 2..8; mix and embed: any M >= 1, one CTA per row). Shapes are row-major (Python
// order). Invalid arguments throw std::invalid_argument.
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ingine::kernels::pico12 {
struct Layout;
}

namespace ingine::model { enum class LoopCdMode : int; }

namespace ingine::kernels::dense {

// Extrapolate the final-pass stream (base plus an optional pending write) and its depth block.
void loopcd_hidden(const float* base, const float* write, const float* ref_stream, float* out,
                   float* depth, const float* ref_depth, std::size_t elements, float omega, cudaStream_t stream);
// The combination consumes softcapped rows and leaves padding untouched.
void set_loopcd_omega(float* omega_dev, float omega, cudaStream_t stream);
void loopcd_hidden_device(const float* base, const float* write, const float* ref_stream, float* out,
                          float* depth, const float* ref_depth, std::size_t elements,
                          const float* omega_dev, cudaStream_t stream);
void loopcd_hidden_rows(const float* base, const float* write, const float* ref_stream, float* out,
                        float* depth, const float* ref_depth, int rows, int hidden,
                        const float* row_omegas, cudaStream_t stream);
void loopcd_combine_logits(float* main, const float* ref, int rows, int ld, int vocab, model::LoopCdMode mode,
                           float omega, cudaStream_t stream);
void loopcd_softcap_logits(float* logits, int rows, int ld, int vocab, cudaStream_t stream);

// A weight matrix [rows, K]: BF16, float8_e4m3fn with fp32 per-row scales, or a PICO12 device blob.
struct Matrix {
  const void* w = nullptr;
  const float* scale = nullptr;
  int rows = 0;
  int cols = 0;  // 0 uses the entry point's legacy K
  const pico12::Layout* pico12 = nullptr;  // host metadata read during launch, only for packed weights
  bool pico12_exact = false;  // use BF16 accumulation order for packed weights
};

// proj: multi-segment GEMV. xin bf16 [3, M, H]; segments int32 device [nseg, 3] = (row_begin, row_end,
// input index). By default out is compact [M, w.rows]. A TP attention output_stride
// includes alignment padding between the sink and K segments.
void proj(const __nv_bfloat16* xin, int M, Matrix w, const int* segments, int nseg, float* out, bool pdl,
          cudaStream_t stream, int output_stride = 0);

// proj_conv: attention output projection (w [H, 3072]) + post-attention conv with state update.
// x bf16 [M, 3072]; conv_w fp32 [H, 4]; conv_state fp32 [3, H]; out fp32 [M, H]; conv_hist fp32 [M, H]
// (BF16-rounded conv inputs, for speculative rollback) or nullptr.
void proj_conv(const __nv_bfloat16* x, int M, Matrix w, const float* conv_w, float* conv_state, float* out,
               float* conv_hist, bool pdl, cudaStream_t stream);

// Raw wo partials [M, H]. K is w.cols (0 defaults to 3072). At least one output is required.
void proj_raw(const __nv_bfloat16* x, int M, Matrix w, float* out, __nv_bfloat16* out_bf16,
              bool pdl, cudaStream_t stream);

enum class ConvKind { Attention, Mlp };

// Convolve the reduced [M, H]. Supply exactly one input; FP32 is rounded to BF16 before convolution.
// State and optional history are FP32 arrays of BF16-rounded inputs, as in the fused kernels.
// One independent lag state per row, addressed through a device pointer table.
void conv_residual_epilogue_batch(const float* x, const __nv_bfloat16* x_bf16, int batch, ConvKind kind,
                                  const float* conv_w, float* const* states, float* out,
                                  bool pdl, cudaStream_t stream);

void conv_residual_epilogue(const float* x, const __nv_bfloat16* x_bf16, int M, ConvKind kind,
                            const float* conv_w, float* conv_state, float* out, float* conv_hist,
                            bool pdl, cudaStream_t stream);

// head: out[m, v] = 30 tanh(bf16(w_v . x[m]) / 30), x bf16 [M, H], out fp32 [M, V], V = w.rows.
void head(const __nv_bfloat16* x, int M, Matrix w, float* out, bool pdl, cudaStream_t stream);

// Device-selected tiles of the reference head. Tile widths are 8 for M=1 and 16 otherwise.
struct HeadTiles {
  const int* indices;             // [tile_count], or nullptr for consecutive tiles
  const unsigned* count;          // number of selected tiles
  const unsigned* masks;          // [vocabulary rows], token bitsets, or nullptr for all tokens
  const unsigned* fallback;       // token bitset; if nonzero, traverse all tiles
  unsigned long long* best;       // [M], ordered (score, inverse id) keys, initialized by caller
};

void head_tiles(const __nv_bfloat16* x, int M, Matrix w, HeadTiles work, int blocks, cudaStream_t stream);

// gemv: plain GEMV (drafter o_proj / down_proj). x bf16 [M, K] (row stride K), out fp32 [M, R] =
// bf16(w[r] . x[m]), R = w.rows; K = 2304, 3072 or 9216; same PDL contract as proj.
void gemv(const __nv_bfloat16* x, int M, int K, Matrix w, float* out, bool pdl, cudaStream_t stream);

// Eight-row DFlash2 projection with E4M3 weights and BF16 or FP32 output.
void dflash2_fp8(const __nv_bfloat16* x, Matrix w, __nv_bfloat16* out, cudaStream_t stream);
void dflash2_fp8_f32(const __nv_bfloat16* x, Matrix w, float* out, cudaStream_t stream);

// fp8_rows: bf16 [rows, K] -> float8_e4m3fn [rows, K] (q) + fp32 scale [rows] = amax / 448.
void fp8_rows(const __nv_bfloat16* w, int rows, int K, void* q, float* scale, cudaStream_t stream);

// dequant_rows: weights.dequant: out = bf16(float(q) * scale[row]) for FP8 rows [rows, K].
void dequant_rows(const void* q, const float* scale, int rows, int K, __nv_bfloat16* out, cudaStream_t stream);

// Restore BF16 rows from PICO12 for GEMM. Select consecutive rows from first, or rows named by device indices.
void unpack_pico12_rows(Matrix w, int rows, __nv_bfloat16* out, cudaStream_t stream, int first = 0,
                        const std::int32_t* indices = nullptr);

// router: x bf16 [M, H]; w [128, H] fp32 (w_fp32) or bf16 holding BF16 values; bias fp32 [128];
// idx int32 [M, 8] (descending score), wts fp32 [M, 8] = 8 s / (sum s + 1e-20).
void router(const __nv_bfloat16* x, int M, const void* w, bool w_fp32, const float* bias, int* idx, float* wts,
            bool pdl, cudaStream_t stream);

// mix: ablated residual update + attention residual over block states + RMS norm (KERNELS.md).
// Side copies: FP32 rows copied by the same launch (dst + m * dst_stride <- src + m * src_stride, `cols`
// floats; 16-byte aligned), so the decode step needs no separate memcpy node.
struct MixRowCopy {
  const float* src = nullptr;
  long long src_stride = 0;
  float* dst = nullptr;  // null: no copy
  long long dst_stride = 0;
  int cols = 0;
};
struct MixParams {
  const float* const* blocks = nullptr;  // device table of nblocks device pointers, each fp32 [M, H]
  int nblocks = 0;                       // 0..5
  const float* base = nullptr;           // [M, H] or null
  const float* write = nullptr;          // [M, H] or null
  const float* abl_r = nullptr;          // [H] or null (no ablation of `write`)
  const float* abl_d = nullptr;          // [H] detector or null: with it `write` is ablated only where write . abl_d
                                         // exceeds the threshold in abl_w
  const float* abl_w = nullptr;          // [4] (device, 16-byte aligned): weight, offset, floor, detector threshold;
                                         // required with abl_r
  float* partial_out = nullptr;          // [M, H] or null
  const float* queries = nullptr;        // [Q, H]; null only for the layer-0 path (no blocks, Q = 1)
  int Q = 1;                             // 1..4
  const float* norm_w = nullptr;         // [Q, H], required with out_bf16
  __nv_bfloat16* out_bf16 = nullptr;     // [Q, M, H] or null
  float* out_f32 = nullptr;              // [Q, M, H] or null
  __nv_bfloat16* new_bf16 = nullptr;     // bf16(new), row m at new_bf16 + m * new_bf16_stride, or null
  long long new_bf16_stride = 0;
  __nv_bfloat16* out_copy = nullptr;     // Q == 1: copy of out_bf16, row m at out_copy + m * out_copy_stride
  long long out_copy_stride = 0;
  MixRowCopy copies[2];
  int M = 1;
  const __nv_bfloat16* write_conv_x = nullptr;  // [M, H], replaces write with a 4-tap depthwise convolution
  const float* write_conv_w = nullptr;         // [H, 4]
  const float* write_conv_state = nullptr;     // [3, H], history before this chunk (read-only)
};
void mix(const MixParams& p, bool pdl, cudaStream_t stream);
// mix_pair: `p` (1..4 blocks, Q = 1 or 3) and the independent message mix `msg` (one block, Q = 4) of a
// message visit in one launch; same results as two mix calls. Neither may read what the other writes.
void mix_pair(const MixParams& p, const MixParams& msg, bool pdl, cudaStream_t stream);

// message_gates (loop passes 1-2): h, msg fp32 [G, M, H] (G <= 3; h_shared: every gate reads h[0], i.e. h is
// [M, H]); w_down bf16 [G, 64, 2H]; w_forget/w_gain [G, H, 64] fp32 (fg_fp32) or bf16; norm_w fp32 [G, H];
// out_bf16 [G, M, H]; out_f32 [G, M, H] (gated, before the norm) or null.
void message_gates(const float* h, bool h_shared, const float* msg, int G, int M, const __nv_bfloat16* w_down,
                   const void* w_forget, const void* w_gain, bool fg_fp32, const float* norm_w,
                   __nv_bfloat16* out_bf16, float* out_f32, bool pdl, cudaStream_t stream);

// Fused decoder MLP prologue (`mix_router`) for 2..8 tokens and one query (non-gated visits).
// Writes mp.out_bf16 using mp.norm_w and runs the BF16 MMA router in a single cluster launch.
// Default-enabled on devices supporting the 16-CTA cluster (SM >= 96). Does not take out_f32, out_copy or new_bf16.
bool mlp_prologue_default_enabled();
void mix_router(const MixParams& mp, const __nv_bfloat16* router_w, const float* router_bias, int* idx, float* wts,
                bool pdl, cudaStream_t stream);

// embed: out[m] = float(bf16(rms_norm(float(table[token[m]])) * norm_w)), bit-exact with model.Model.embed.
// token int64 [M] (device), table bf16 [V, H], norm_w fp32 [H], out fp32 [M, H].
void batch_embed_block(const int32_t* anchors, int blocks, int mask, const __nv_bfloat16* table,
                       const float* norm_w, __nv_bfloat16* out, cudaStream_t stream);
void embed(const std::int64_t* token, int M, const __nv_bfloat16* table, const float* norm_w, float* out,
           bool pdl, cudaStream_t stream);

}  // namespace ingine::kernels::dense
