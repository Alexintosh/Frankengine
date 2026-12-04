// Expert GEMMs of the batched step over NVFP4 / MXFP8 experts decoded on the fly, and their routing (moe.h).
//
// Design. Few tokens per expert (T = 64: ~4, T = 512: ~32; real routing is skewed, one expert gets most tokens), so
// the weights are the M side of the MMA (mma.m16n8k16, 16 weight rows x 8 tokens): a tile of n <= TT tokens costs
// ceil(n / 8) MMAs per 16 x 16 weights instead of the prefill kernel's ceil(n / 16) per 8 x 16. A work item is ROWS
// weight rows (warps of 16 rows) x one tile's tokens over the whole K, so each weight element is decoded once per
// tile, straight from the staged checkpoint codes into A fragments in registers:
//   NVFP4: bf16((e2m1 * e4m3 block scale) * factor)      (model.decode_experts; e2m1 * scale is exact in FP16)
//   MXFP8: bf16(e4m3 * 2^(e8m0 - 127))                    (model.decode_experts)
// K order. Inside every 64-element step, thread c (lane & 3) of a quad owns the contiguous elements 16c .. 16c + 15,
// and its four k16 MMAs take them four at a time: MMA j's logical k {2c, 2c + 1, 2c + 8, 2c + 9} are physical
// 16c + 4j + {0, 1, 2, 3}, for the weights and the activations alike (a permutation of the k sum). A thread thus
// reads 8 code bytes (NVFP4; 16 MXFP8) and one block scale per weight row and 32 contiguous activation bytes per
// token per 64 k.
// Row order. A rows g and g + 8 of a warp's m16 tile are weight rows 2g and 2g + 1 of its 16: w13's gate and up
// rows of the same i (interleaved 2i / 2i + 1), or adjacent output channels of w2, land in the same thread.
// Work. A CTA per work item: ROWS weight rows (warps of 16 rows) of one tile (item = tile * NE / ROWS + row block,
// tiles in expert order). Each step is one chunk of 128 code bytes per weight row (whole L2 lines: half-line pieces
// cost ~15% of DRAM bandwidth; WK = 256 k NVFP4, 128 k MXFP8) with the activation rows of the item's tokens for the
// same k, in two shared-memory slots: one in use, one in flight. 16-byte cp.async (weights evict-first: read once per
// step), one commit group and one barrier per step; two CTAs per SM, so light (decode-bound) and heavy (MMA-bound)
// items mix. Each thread loads the block scales of its own two rows for the chunk in flight into registers. Inside a
// step, the decoding of 64-k step h + 1 is spread between the MMAs of step h (in-order issue would otherwise keep the
// tensor pipe idle while a warp decodes); tiles of one or two n8 blocks spread their MMAs over 4 or 2 accumulators
// (independent chains, summed at the end). Token rows past n are neither loaded nor stored (an output column depends
// only on its own token column).
// Launch chain: topk_kernel, route_kernel, moe_gate_up, moe_down, each a programmatic dependent of the one before; a
// kernel lets the next one launch once it has passed its own wait.
#include "kernels/batch/moe.h"
#include "kernels/common/tcgen05.cuh"

#include "kernels/common/l2.cuh"
#include "kernels/prefill/common.cuh"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <stdexcept>

namespace ingine::kernels::batch {
namespace {

using prefill::kExperts;
using prefill::kHidden;
using prefill::kInter;
using prefill::kTopK;
using prefill::MoeWork;

enum class Mode { Up, Down };
constexpr int FMT_NVFP4 = 0, FMT_MXFP8 = 1;
constexpr int WB = 128;  // code bytes per weight row per chunk

// ROWS: weight rows per item (warps of 16 rows: 2 ROWS threads); TT: tokens per tile
template <int FMT, int K, int TT, int ROWS_>
struct Cfg {
  static constexpr int ROWS = ROWS_, NT = 2 * ROWS_;
  static constexpr int CODE_ROW = FMT == FMT_NVFP4 ? K / 2 : K;    // checkpoint bytes per weight row
  static constexpr int SCALE_ROW = FMT == FMT_NVFP4 ? K / 16 : (K + 31) / 32;
  static constexpr int WK = FMT == FMT_NVFP4 ? 2 * WB : WB;        // k per chunk (step)
  static constexpr int KC = (K + WK - 1) / WK;                     // chunks (NVFP4 K = 1152: the last one half)
  static constexpr int KTAIL = K % WK;                             // k of a partial last chunk (0: none)
  static constexpr int ACH = WK / 8;                               // 16-byte activation pieces per token row
  static constexpr int AI = TT * ACH / NT;                         // activation pieces per thread
  static constexpr int W_SLOT = ROWS * WB, A_SLOT = TT * WK * 2;
  static constexpr int OFF_A = 2 * W_SLOT;
  static constexpr int SMEM = OFF_A + 2 * A_SLOT;
  static_assert(KTAIL % 16 == 0 && TT * ACH % NT == 0 && SMEM <= 101376);
};

struct Args {
  const uint8_t* codes = nullptr;   // expert codes [128, NE, ..]
  const uint8_t* scales = nullptr;  // block scales [128, NE, ..]
  const float* factors = nullptr;   // NVFP4 per-expert factor
  const uint16_t* a = nullptr;      // activations (bf16): x [T, H] (Up) or act [T * 8, I] by sorted pair (Down)
  MoeWork w;
  uint16_t* out = nullptr;
  float* out_f32 = nullptr;
};

// Byte offset of 16-byte piece `ch` of weight row `row` in a chunk slot (128-byte rows). The piece index is XORed
// so that the reads of one instruction spread over all banks: NVFP4 (8-byte reads, half-warp = rows 0, 2, 4, 6 or
// 1, 3, 5, 7 at the same piece pair) by row bits 1-2; MXFP8 (16-byte reads, quarter-warp = rows 0, 2 or 1, 3 at
// the same 64-byte half) by row bit 1.
template <int FMT>
__device__ __forceinline__ int w_off(int row, int ch) {
  const int x = FMT == FMT_NVFP4 ? ((row >> 1) & 3) << 1 : (row & 2) << 1;
  return row * WB + ((ch ^ x) << 4);
}

// Byte offset of 16-byte piece `ch` of activation row `r` in a step slot (WK * 2-byte rows): odd rows swap the
// pieces of each pair, so the 32-byte reads of tokens 2m and 2m + 1 (one quarter-warp) hit distinct banks.
template <int WK>
__device__ __forceinline__ int a_off(int r, int ch) { return r * (WK * 2) + ((ch ^ (r & 1)) << 4); }

// two E2M1 codes (low byte of w, element 0 in the low nibble) -> packed f16 pair (exact)
__device__ __forceinline__ uint32_t e2m1x2_to_half2(uint32_t w) {
  uint32_t d;
  asm("{ .reg .b8 t; cvt.u8.u32 t, %1; cvt.rn.f16x2.e2m1x2 %0, t; }" : "=r"(d) : "r"(w));
  return d;
}

// two E4M3 codes (low 16 bits of w) -> packed f16 pair (exact)
__device__ __forceinline__ uint32_t e4m3x2_to_half2(uint32_t w) {
  uint32_t d;
  asm("{ .reg .b16 t; cvt.u16.u32 t, %1; cvt.rn.f16x2.e4m3x2 %0, t; }" : "=r"(d) : "r"(w));
  return d;
}

// RN pack of two floats into a bf16 pair (low = lo): one F2FP.PACK_AB (prefill::pack_bf16x2's two separate
// conversions run on the slow F2F path and were the NVFP4 decode's bottleneck)
__device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) {
  const __nv_bfloat162 b = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<const uint32_t*>(&b);
}

// NVFP4 byte -> bf16 pair: bf16((e2m1 * s) * factor); s2 = the block scale in both f16 halves (the f16 product is
// the exact FP32 one: at most 5 significant bits, |p| in [2^-10, 2688])
__device__ __forceinline__ uint32_t dec_nvfp4(uint32_t w, uint32_t s2, float factor) {
  uint32_t h = e2m1x2_to_half2(w);
  const __half2 p = __hmul2(*reinterpret_cast<const __half2*>(&h), *reinterpret_cast<const __half2*>(&s2));
  const float2 f = __half22float2(p);
  return pack_bf16x2(f.x * factor, f.y * factor);
}

// MXFP8 pair (low 16 bits of w) -> bf16 pair: bf16(e4m3 * scale)
__device__ __forceinline__ uint32_t dec_mxfp8(uint32_t w, float s) {
  uint32_t h = e4m3x2_to_half2(w);
  const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&h));
  return pack_bf16x2(f.x * s, f.y * s);
}

__device__ __forceinline__ float softcap(float x, float cap) { return tanhf(x * (1.f / cap)) * cap; }
__device__ __forceinline__ float native_softcap(float x, float cap) {
  return prefill::fast_tanh(x * (1.f / cap)) * cap;
}

// Block scales of one weight row for one chunk, as loaded: NVFP4 16 bytes (64 k each; 8 in a half last chunk),
// MXFP8 4 bytes (32 k each).
template <int FMT>
struct ChunkScales;
template <>
struct ChunkScales<FMT_NVFP4> {
  uint2 lo, hi;
};
template <>
struct ChunkScales<FMT_MXFP8> {
  uint32_t w;
};

// One work item as this thread sees it: tile (expert, first pair, pairs), first weight row, and the activation row
// of each of the thread's cp.async pieces (-1: past the tile's pairs).
template <int AI>
struct Item {
  int e = 0, pb = 0, n = 0, n0 = 0;
  int arow[AI];
};

// Up: A = w13 (NE = 2I), activations x rows of the pairs' tokens (K = H), out act [pairs, I].
// Down: A = w2 (NE = H), activations act rows (K = I), out down [T * 8, H] at pair_dst.
template <int FMT, Mode MODE, int K, int TT, int ROWS_, int I_LOCAL, bool OUT_F32 = false>
__global__ void __launch_bounds__(2 * ROWS_) expert_kernel(const Args g) {
  using C = Cfg<FMT, K, TT, ROWS_>;
  constexpr int KC = C::KC, WK = C::WK, ACH = C::ACH, AI = C::AI, ROWS = C::ROWS, NT = C::NT;
  constexpr int NE = MODE == Mode::Up ? 2 * I_LOCAL : kHidden;
  constexpr int NBLK = (NE + ROWS - 1) / ROWS;
  constexpr int HS = WK / 64;  // 64-k steps per chunk
  static_assert(NE % 2 == 0);
  extern __shared__ __align__(128) unsigned char smem[];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, gq = lane >> 2, c = lane & 3;
  const int row0 = warp * 16 + 2 * gq;  // this thread's weight rows row0 + k2 = A row gq + 8 k2 of the warp's tile

  if constexpr (MODE == Mode::Up) {
    // route_kernel's tiles: wait for it, then let moe_down launch (moe_down reads them before its own wait)
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  }
  // item = tile * NBLK + row block; the grid covers the most tiles T can have, the ones past tiles_n exit
  if (int(blockIdx.x) >= *g.w.tiles_n * NBLK) return;
  Item<AI> it;
  {
    const int4 tile = g.w.tiles[blockIdx.x / NBLK];
    it.e = tile.x, it.pb = tile.y, it.n = tile.z, it.n0 = (blockIdx.x % NBLK) * ROWS;
  }

  const uint64_t pol = l2::policy<l2::Evict::first>();
  ChunkScales<FMT> sc_next[2]{};  // scales of the chunk in flight
  uint32_t sc[2];               // scales of the chunk in use: NVFP4 byte j = this thread's block of 64-k step j

  // chunk q into slot s: codes and this thread's scales (registers)
  auto load_w = [&](int q, int s) {
    const uint8_t* codes = g.codes + (int64_t(it.e) * NE + it.n0) * C::CODE_ROW;
    unsigned char* ws = smem + s * C::W_SLOT;
#pragma unroll
    for (int i = 0; i < ROWS * (WB / 16) / NT; ++i) {
      const int id = tid + i * NT, row = id / (WB / 16), ch = id % (WB / 16);
      const int offset = q * WB + ch * 16;
      const bool live = it.n0 + row < NE;
      if constexpr (NE % ROWS == 0 && K % 64 == 0) {
        if (offset < C::CODE_ROW)
          l2::cp_async16<l2::Evict::first>(ws + w_off<FMT>(row, ch), codes + int64_t(row) * C::CODE_ROW + offset, pol);
      } else {
        prefill::detail::stage_sector<C::CODE_ROW>(ws + w_off<FMT>(row, ch), codes + int64_t(live ? row : 0) * C::CODE_ROW,
                                                  offset, live);
      }
    }
    const uint8_t* srow = g.scales + (int64_t(it.e) * NE + it.n0 + (it.n0 + row0 < NE ? row0 : 0)) * C::SCALE_ROW;
#pragma unroll
    for (int k2 = 0; k2 < 2; ++k2) {
      if constexpr (FMT == FMT_NVFP4) {
        if constexpr (C::SCALE_ROW % 8 == 0) {
          const uint2* p = reinterpret_cast<const uint2*>(srow + k2 * C::SCALE_ROW + q * 16);
          sc_next[k2].lo = __ldg(p);
          if (C::SCALE_ROW % 16 == 0 || q * 16 + 8 < C::SCALE_ROW) sc_next[k2].hi = __ldg(p + 1);
        } else if constexpr (C::SCALE_ROW % 4 == 0) {
          const uint32_t* p = reinterpret_cast<const uint32_t*>(srow + k2 * C::SCALE_ROW + q * 16);
          const int b = q * 16;
          sc_next[k2].lo = make_uint2(__ldg(p), b + 4 < C::SCALE_ROW ? __ldg(p + 1) : 0u);
          if (b + 8 < C::SCALE_ROW)
            sc_next[k2].hi = make_uint2(__ldg(p + 2), b + 12 < C::SCALE_ROW ? __ldg(p + 3) : 0u);
        } else {
          const auto* row = srow + k2 * C::SCALE_ROW;
          const int b = q * 16;
          sc_next[k2].lo = make_uint2(prefill::detail::scale_word<C::SCALE_ROW>(row, b),
                                      prefill::detail::scale_word<C::SCALE_ROW>(row, b + 4));
          sc_next[k2].hi = make_uint2(prefill::detail::scale_word<C::SCALE_ROW>(row, b + 8),
                                      prefill::detail::scale_word<C::SCALE_ROW>(row, b + 12));
        }
      } else {
        if constexpr (C::SCALE_ROW % 4 == 0) {
          sc_next[k2].w = __ldg(reinterpret_cast<const uint32_t*>(srow + k2 * C::SCALE_ROW + q * 4));
        } else {
          const uint8_t* bp = srow + k2 * C::SCALE_ROW + q * 4;
          const int b = q * 4;
          uint32_t w0 = b < C::SCALE_ROW ? uint32_t(__ldg(bp)) : 0u;
          uint32_t w1 = b + 1 < C::SCALE_ROW ? uint32_t(__ldg(bp + 1)) : 0u;
          uint32_t w2 = b + 2 < C::SCALE_ROW ? uint32_t(__ldg(bp + 2)) : 0u;
          uint32_t w3 = b + 3 < C::SCALE_ROW ? uint32_t(__ldg(bp + 3)) : 0u;
          sc_next[k2].w = w0 | (w1 << 8) | (w2 << 16) | (w3 << 24);
        }
      }
    }
  };
  // chunk q's activation rows into slot s
  auto load_a = [&](int q, int s) {
    unsigned char* as = smem + C::OFF_A + s * C::A_SLOT;
#pragma unroll
    for (int i = 0; i < AI; ++i) {
      const int r = (tid + i * NT) / ACH, ch = (tid + i * NT) % ACH;
      const int offset = q * WK + ch * 8;
      const bool live = it.arow[i] >= 0 && offset < K;
      if constexpr (K % 64 == 0) {
        if (live) prefill::cp_async16(as + a_off<WK>(r, ch), g.a + size_t(it.arow[i]) * K + offset);
      } else {
        prefill::cp_async16(as + a_off<WK>(r, ch), live ? g.a + size_t(it.arow[i]) * K + offset : g.a, live ? 16 : 0);
      }
    }
  };
  // the chunk in flight becomes the chunk in use: NVFP4 keeps byte c of each 4-byte group (its 16-k blocks)
  auto take_scales = [&] {
#pragma unroll
    for (int k2 = 0; k2 < 2; ++k2) {
      if constexpr (FMT == FMT_NVFP4) {
        const uint32_t sel = c | (4 + c) << 4;
        sc[k2] = __byte_perm(__byte_perm(sc_next[k2].lo.x, sc_next[k2].lo.y, sel),
                             __byte_perm(sc_next[k2].hi.x, sc_next[k2].hi.y, sel), 0x5410);
      } else {
        sc[k2] = sc_next[k2].w;
      }
    }
  };

  // chunk 0's codes first, ahead of the pair-list reads
  load_w(0, 0);
#pragma unroll
  for (int i = 0; i < AI; ++i) {
    const int r = (tid + i * NT) / ACH;
    if (r >= it.n) it.arow[i] = -1;
    else if constexpr (MODE == Mode::Up) it.arow[i] = g.w.pair_token[it.pb + r];
    else it.arow[i] = it.pb + r;
  }
  if constexpr (MODE == Mode::Down) {
    // act is moe_gate_up's output (a loop ptxas cannot see through keeps the copies above ahead of the wait)
#pragma unroll 1
    for (int i = 0; i <= (it.n >> 30); ++i) asm volatile("griddepcontrol.wait;" ::: "memory");
  }
  load_a(0, 0);
  prefill::cp_commit();
  const float factor = FMT == FMT_NVFP4 ? __ldg(g.factors + it.e) : 1.f;

  auto run = [&]<int NB>() {
    // J accumulators per n8 block (k16 MMA j into j % J): independent MMA chains for small tiles (the fp32 sums
    // are added up at the end, a different order of the k sum)
    constexpr int J = NB == 1 ? 4 : NB == 2 ? 2 : 1;
    float acc[NB][J][4];
#pragma unroll
    for (int nb = 0; nb < NB; ++nb)
#pragma unroll
      for (int jj = 0; jj < J; ++jj) acc[nb][jj][0] = acc[nb][jj][1] = acc[nb][jj][2] = acc[nb][jj][3] = 0.f;

#pragma unroll 1
    for (int q = 0; q < KC; ++q) {
      const int slot = q & 1;
      prefill::cp_wait<0>();
      __syncthreads();
      take_scales();
      if (q + 1 < KC) load_w(q + 1, slot ^ 1), load_a(q + 1, slot ^ 1);
      prefill::cp_commit();
      const unsigned char* W = smem + slot * C::W_SLOT;
      const unsigned char* A = smem + C::OFF_A + slot * C::A_SLOT;
      const int hn = C::KTAIL && q == KC - 1 ? (C::KTAIL + 63) / 64 : HS;  // 64-k steps in this chunk

      // codes (NVFP4 8 bytes, MXFP8 16) and block scale of 64-k step h for this thread's rows
      auto fetch = [&](int h, uint32_t (&rw)[2][4], uint32_t (&sv)[2]) {
#pragma unroll
        for (int k2 = 0; k2 < 2; ++k2) {
          if constexpr (FMT == FMT_NVFP4) {
            const uint2 wd =
                *reinterpret_cast<const uint2*>(W + w_off<FMT>(row0 + k2, h * 2 + (c >> 1)) + (c & 1) * 8);
            rw[k2][0] = wd.x, rw[k2][1] = wd.y;
            sv[k2] = e4m3x2_to_half2(((sc[k2] >> (8 * h)) & 0xffu) * 0x0101u);
          } else {
            const uint4 w4 = *reinterpret_cast<const uint4*>(W + w_off<FMT>(row0 + k2, h * 4 + c));
            rw[k2][0] = w4.x, rw[k2][1] = w4.y, rw[k2][2] = w4.z, rw[k2][3] = w4.w;
            const uint32_t sb = (sc[k2] >> (8 * (h * 2 + (c >> 1)))) & 0xffu;
            sv[k2] = sb ? sb << 23 : 0x00400000u;  // 2^(sb - 127)
          }
        }
      };
      // decode unit u of 16 (NVFP4 a code byte, MXFP8 a code pair) of row row0 + (u >> 3): A register
      // a[b >> 1][2 (b & 1) + k2], b = u & 7
      auto decode = [&](const uint32_t (&rw)[2][4], const uint32_t (&sv)[2], int u, unsigned (&a)[4][4]) {
        const int k2 = u >> 3, b = u & 7;
        if constexpr (FMT == FMT_NVFP4)
          a[b >> 1][2 * (b & 1) + k2] = dec_nvfp4(rw[k2][b >> 2] >> (8 * (b & 3)), sv[k2], factor);
        else
          a[b >> 1][2 * (b & 1) + k2] = dec_mxfp8(rw[k2][b >> 1] >> (16 * (b & 1)), __uint_as_float(sv[k2]));
      };
      // the 4 NB MMAs of 64-k step h, each followed by its share of the 16 decode units of step h + 1 (in-order
      // issue would otherwise leave the tensor pipe idle while a warp decodes)
      unsigned a[2][4][4];
      uint32_t rw[2][2][4], sv[2][2];
      fetch(0, rw[0], sv[0]);
#pragma unroll
      for (int u = 0; u < 16; ++u) decode(rw[0], sv[0], u, a[0]);
#pragma unroll
      for (int h = 0; h < HS; ++h) {
        if (h >= hn) break;  // partial last chunk
        const int cur = h & 1;
        const bool more = h + 1 < hn;
        if (more) fetch(h + 1, rw[cur ^ 1], sv[cur ^ 1]);
        uint4 bq[NB][2];
#pragma unroll
        for (int nb = 0; nb < NB; ++nb) {
          const int r = nb * 8 + gq;
          bq[nb][0] = *reinterpret_cast<const uint4*>(A + a_off<WK>(r, h * 8 + 2 * c));
          bq[nb][1] = *reinterpret_cast<const uint4*>(A + a_off<WK>(r, h * 8 + 2 * c + 1));
        }
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
          for (int nb = 0; nb < NB; ++nb) {
            const uint4& b = bq[nb][j >> 1];
            if (j & 1) prefill::mma_bf16(acc[nb][j % J], a[cur][j], b.z, b.w);
            else prefill::mma_bf16(acc[nb][j % J], a[cur][j], b.x, b.y);
            const int s = j * NB + nb;
#pragma unroll
            for (int u = s * 16 / (4 * NB); u < (s + 1) * 16 / (4 * NB); ++u)
              if (more) decode(rw[cur ^ 1], sv[cur ^ 1], u, a[cur ^ 1]);
          }
      }
    }

#pragma unroll
    for (int nb = 0; nb < NB; ++nb)
#pragma unroll
      for (int p = 0; p < 2; ++p) {
        const int tok = nb * 8 + 2 * c + p;
        if (tok >= it.n) continue;
        auto sum = [&](int r) {  // (a0 + a1) + (a2 + a3)
          if constexpr (J == 4) return (acc[nb][0][r] + acc[nb][1][r]) + (acc[nb][2][r] + acc[nb][3][r]);
          else if constexpr (J == 2) return acc[nb][0][r] + acc[nb][1][r];
          else return acc[nb][0][r];
        };
        const float c0 = sum(p), c1 = sum(2 + p);  // weight rows n0 + row0 and n0 + row0 + 1
        if constexpr (MODE == Mode::Up) {
          const float gt = prefill::round_bf16(c0), u = prefill::round_bf16(c1);
          const float sig = 1.f / (1.f + expf(-gt));
          const float v = __fmul_rn(__fmul_rn(softcap(gt, 4.f), sig), softcap(u, 25.f));
          if (it.n0 + row0 >= NE) continue;
          g.out[size_t(it.pb + tok) * I_LOCAL + (it.n0 + row0) / 2] = prefill::f2bf_bits(v);
        } else if constexpr (OUT_F32) {
          const int dst = g.w.pair_dst[it.pb + tok];
          *reinterpret_cast<float2*>(g.out_f32 + size_t(dst) * kHidden + it.n0 + row0) = make_float2(c0, c1);
        } else {
          const int dst = g.w.pair_dst[it.pb + tok];
          *reinterpret_cast<uint32_t*>(g.out + size_t(dst) * kHidden + it.n0 + row0) = pack_bf16x2(c0, c1);
        }
      }
  };

  // the n8 block count is a template constant: a runtime bound would leave predicated MMAs in the tensor pipe
  switch ((it.n + 7) / 8) {
    case 1: run.template operator()<1>(); break;
    case 2: run.template operator()<2>(); break;
    case 3: if constexpr (TT >= 32) run.template operator()<3>(); break;
    default: if constexpr (TT >= 32) run.template operator()<4>(); break;
  }
  prefill::cp_wait<0>();
}

// Router selection, warp per token (prefill::moe_topk's arithmetic): top-8 of s + bias (descending, lowest expert on
// ties), s = sigmoid; wts = 8 s / (sum s + 1e-20). No counts: route_kernel counts the pairs itself.
__global__ void __launch_bounds__(256) topk_kernel(const float* __restrict__ logits, const float* __restrict__ bias,
                                                   int T, int* __restrict__ idx, float* __restrict__ wts) {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  const int t = blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (t >= T) return;
  float sc[4], key[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int e = lane + 32 * i;
    sc[i] = 1.f / (1.f + expf(-logits[size_t(t) * kExperts + e]));
    key[i] = sc[i] + bias[e];
  }
  int sel_e[kTopK];
  float sel_s[kTopK];
#pragma unroll
  for (int k = 0; k < kTopK; ++k) {
    float best = -INFINITY;
    int be = kExperts;
#pragma unroll
    for (int i = 0; i < 4; ++i)
      if (key[i] > best) best = key[i], be = lane + 32 * i;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float ob = __shfl_xor_sync(0xffffffffu, best, o);
      const int oe = __shfl_xor_sync(0xffffffffu, be, o);
      if (ob > best || (ob == best && oe < be)) best = ob, be = oe;
    }
    sel_e[k] = be;
    float s_be = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i)
      if (lane + 32 * i == be) s_be = sc[i], key[i] = -INFINITY;
    sel_s[k] = __shfl_sync(0xffffffffu, s_be, be & 31);
  }
  if (lane == 0) {
    float sum = sel_s[0];
#pragma unroll
    for (int k = 1; k < kTopK; ++k) sum += sel_s[k];
    const float den = sum + 1e-20f;
#pragma unroll
    for (int k = 0; k < kTopK; ++k) {
      idx[size_t(t) * kTopK + k] = sel_e[k];
      wts[size_t(t) * kTopK + k] = sel_s[k] / den * 8.f;
    }
  }
}

// One CTA, a programmatic dependent of topk_kernel: pair counts, expert offsets, tiles of TR pairs in expert order,
// scatter of the pairs into expert order. Lets moe_gate_up's CTAs launch at once (they wait for this kernel before
// reading anything).
__global__ void __launch_bounds__(1024) route_kernel(const int* __restrict__ idx, int T, int TR, MoeWork w) {
  __shared__ int cnt[kExperts], offs[kExperts], tile0[kExperts], cursor[kExperts];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  if (tid < kExperts) cnt[tid] = 0, cursor[tid] = 0;
  __syncthreads();
  asm volatile("griddepcontrol.wait;" ::: "memory");  // idx
  for (int p = tid; p < T * kTopK; p += blockDim.x) atomicAdd(&cnt[idx[p]], 1);
  __syncthreads();
  // warp 0: exclusive scans of the pair and tile counts over the experts (4 per lane)
  if (warp == 0) {
    int c4[4], pairs = 0, tiles = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      c4[i] = cnt[4 * lane + i];
      pairs += c4[i], tiles += (c4[i] + TR - 1) / TR;
    }
    int p_incl = pairs, t_incl = tiles;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int p = __shfl_up_sync(0xffffffffu, p_incl, o), tt = __shfl_up_sync(0xffffffffu, t_incl, o);
      if (lane >= o) p_incl += p, t_incl += tt;
    }
    int p = p_incl - pairs, tl = t_incl - tiles;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int e = 4 * lane + i;
      offs[e] = p, tile0[e] = tl;
      w.counts[e] = c4[i];
      p += c4[i], tl += (c4[i] + TR - 1) / TR;
    }
    if (lane == 31) *w.tiles_n = t_incl;
  }
  __syncthreads();
  if (tid < kExperts) {
    const int c = cnt[tid];
    for (int i = 0; i * TR < c; ++i) w.tiles[tile0[tid] + i] = make_int4(tid, offs[tid] + i * TR, min(TR, c - i * TR), 0);
  }
  for (int p = tid; p < T * kTopK; p += blockDim.x) {
    const int e = idx[p];
    const int pos = offs[e] + atomicAdd(&cursor[e], 1);
    w.pair_token[pos] = p / kTopK;
    w.pair_dst[pos] = p;
  }
}

cudaLaunchAttribute pdl_attribute() {
  cudaLaunchAttribute pdl{};
  pdl.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  pdl.val.programmaticStreamSerializationAllowed = 1;
  return pdl;
}

// One CTA per possible work item (the ones past the routed tiles exit at once).
template <int FMT, Mode MODE, int K, int TT, int ROWS, int I_LOCAL, bool OUT_F32 = false>
void launch(const Args& g, int T, cudaStream_t stream) {
  using C = Cfg<FMT, K, TT, ROWS>;
  constexpr int NE = MODE == Mode::Up ? 2 * I_LOCAL : kHidden;
  auto* kernel = expert_kernel<FMT, MODE, K, TT, ROWS, I_LOCAL, OUT_F32>;
  static const cudaError_t attr = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM);
  if (attr != cudaSuccess) throw std::runtime_error("batch moe: shared memory attribute failed");
  const int tiles = (T * kTopK + TT - 1) / TT + kExperts;
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(unsigned(tiles * ((NE + ROWS - 1) / ROWS)));
  cfg.blockDim = dim3(C::NT);
  cfg.dynamicSmemBytes = C::SMEM;
  cfg.stream = stream;
  cudaLaunchAttribute pdl = pdl_attribute();  // a dependent of route_kernel (gate/up) or moe_gate_up (down)
  cfg.attrs = &pdl, cfg.numAttrs = 1;
  if (cudaLaunchKernelEx(&cfg, kernel, g) != cudaSuccess) throw std::runtime_error("batch moe: launch failed");
}

// Per tile size, one chunk per step, two CTAs per SM: TT = 16 in 128-row items (48 KB NVFP4, 40 KB MXFP8), TT = 32
// in 64-row items (48 KB, 32 KB).
template <int FMT, Mode MODE, int K, int I_LOCAL, bool OUT_F32 = false>
void dispatch(const Args& g, int T, cudaStream_t stream) {
  if (moe_tile_rows(T) == 16) launch<FMT, MODE, K, 16, 128, I_LOCAL, OUT_F32>(g, T, stream);
  else launch<FMT, MODE, K, 32, 64, I_LOCAL, OUT_F32>(g, T, stream);
}

Args expert_args(const void* codes, const void* scales, const float* factors, const __nv_bfloat16* a, const MoeWork& w,
                 __nv_bfloat16* out) {
  Args g;
  g.codes = static_cast<const uint8_t*>(codes);
  g.scales = static_cast<const uint8_t*>(scales);
  g.factors = factors;
  g.a = reinterpret_cast<const uint16_t*>(a);
  g.w = w;
  g.out = reinterpret_cast<uint16_t*>(out);
  return g;
}

}  // namespace

int moe_tile_rows(int T) {
  static const int forced = [] {
    const char* e = std::getenv("INGINE_BATCH_MOE_TILE");
    const int v = e ? std::atoi(e) : 0;
    return v == 16 || v == 32 ? v : 0;
  }();
  return forced ? forced : T <= 128 ? 16 : 32;
}

int moe_tiles_capacity(int max_T) {
  int cap = 0;
  for (int tr : {16, 32}) cap = std::max(cap, (max_T * kTopK + tr - 1) / tr + kExperts);
  return cap;
}

void moe_select(const float* logits, const float* bias, int T, int* idx, float* wts, const MoeWork& w,
                cudaStream_t stream) {
  topk_kernel<<<(T + 7) / 8, 256, 0, stream>>>(logits, bias, T, idx, wts);
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(1);
  cfg.blockDim = dim3(1024);
  cfg.stream = stream;
  cudaLaunchAttribute pdl = pdl_attribute();
  cfg.attrs = &pdl, cfg.numAttrs = 1;
  if (cudaLaunchKernelEx(&cfg, route_kernel, static_cast<const int*>(idx), T, moe_tile_rows(T), w) != cudaSuccess)
    throw std::runtime_error("batch moe: route launch failed");
}

void moe_gate_up(const prefill::MoeExperts& e, const __nv_bfloat16* x, int T, const MoeWork& w, __nv_bfloat16* act,
                 cudaStream_t stream) {
  const Args g = expert_args(e.w13, e.w13_scale, e.w13_factor, x, w, act);
  prefill::detail::expert_width(e.inter, [&]<int I>() {
    if (e.fmt == FMT_NVFP4) dispatch<FMT_NVFP4, Mode::Up, kHidden, I>(g, T, stream);
    else dispatch<FMT_MXFP8, Mode::Up, kHidden, I>(g, T, stream);
  });
}

void moe_down(const prefill::MoeExperts& e, const __nv_bfloat16* act, int T, const MoeWork& w, __nv_bfloat16* down,
              cudaStream_t stream) {
  const Args g = expert_args(e.w2, e.w2_scale, e.w2_factor, act, w, down);
  prefill::detail::expert_width(e.inter, [&]<int I>() {
    if (e.fmt == FMT_NVFP4) dispatch<FMT_NVFP4, Mode::Down, I, I, false>(g, T, stream);
    else dispatch<FMT_MXFP8, Mode::Down, I, I, false>(g, T, stream);
  });
}

void moe_down_partial(const prefill::MoeExperts& e, const __nv_bfloat16* act, int T, const MoeWork& w,
                      float* down_f32, cudaStream_t stream) {
  Args g = expert_args(e.w2, e.w2_scale, e.w2_factor, act, w, nullptr);
  g.out_f32 = down_f32;
  prefill::detail::expert_width(e.inter, [&]<int I>() {
    if (e.fmt == FMT_NVFP4) dispatch<FMT_NVFP4, Mode::Down, I, I, true>(g, T, stream);
    else dispatch<FMT_MXFP8, Mode::Down, I, I, true>(g, T, stream);
  });
}

namespace {

struct NativeArgs {
  const uint8_t *codes, *scales;
  const float* factors;
  MoeWork input;
  uint8_t *mx_codes, *mx_scales;
  __nv_bfloat16* out;
  float* partial;
};

// Each quad accesses one sector from each physical row; XOR the sector index
// on both the producer and consumer sides to spread the eight quads over banks.
template <bool Weight>
__device__ __forceinline__ int native_offset(int row, int sector) {
  return row * 128 + 16 * (sector ^ ((Weight ? row / 2 : row) & 7));
}

template <int Fmt, bool Up, int I, int TT, int Rows, bool F32>
__global__ void __launch_bounds__(Rows * 2) native_expert_kernel(NativeArgs g) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
  constexpr bool nv = Fmt == FMT_NVFP4;
  constexpr int K = Up ? kHidden : I, N = Up ? 2 * I : kHidden;
  constexpr int NT = 2 * Rows, code_stride = nv ? K / 2 : K;
  constexpr int ws = nv ? K / 16 : (K + 31) / 32, as = nv ? ws : (ws + 3) / 4 * 4;
  constexpr int scale_bytes = nv ? 16 : 4;
  constexpr int slot_bytes = (Rows + TT) * 128 + TT * scale_bytes;
  constexpr int chunks = (code_stride + 127) / 128;
  constexpr int ntiles = (N + Rows - 1) / Rows;
  extern __shared__ __align__(128) uint8_t storage[];
  const int tid = threadIdx.x, lane = tid & 31, c = lane & 3, q = lane / 4;
  const int row = (tid / 32) * 16 + 2 * q;
  asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  const int tile_id = blockIdx.x / ntiles;
  if (tile_id >= *g.input.tiles_n) return;
  const int4 tile = g.input.tiles[tile_id];
  const int base = (blockIdx.x % ntiles) * Rows;
  const size_t first = size_t(tile.x) * N + base;
  auto source_row = [&](int t) { return Up ? g.input.pair_token[tile.y + t] : tile.y + t; };

  auto stage = [&](int chunk) {
    uint8_t* slot = storage + (chunk & 1) * slot_bytes;
    for (int piece = tid; piece < Rows * 8; piece += NT) {
      const int r = piece / 8, sector = piece % 8, offset = chunk * 128 + sector * 16;
      const bool live = base + r < N;
      prefill::detail::stage_sector<code_stride>(slot + native_offset<true>(r, sector),
          g.codes + (first + (live ? r : 0)) * code_stride, offset, live);
    }
    uint8_t* tokens = slot + Rows * 128;
    for (int piece = tid; piece < TT * 8; piece += NT) {
      const int t = piece / 8, sector = piece % 8, offset = chunk * 128 + sector * 16;
      const bool live = t < tile.z;
      const size_t src = live ? size_t(source_row(t)) * code_stride : 0;
      prefill::detail::stage_sector<code_stride>(tokens + native_offset<false>(t, sector), g.input.a_codes + src, offset, live);
    }
    for (int piece = tid; piece < TT * scale_bytes; piece += NT) {
      const int t = piece / scale_bytes, k = chunk * scale_bytes + piece % scale_bytes;
      tokens[TT * 128 + piece] = t < tile.z && k < ws ? g.input.a_scales[size_t(source_row(t)) * as + k] : 0;
    }
    prefill::cp_commit();
  };
  if (tile.z <= 0) return;
  stage(0);
  auto compute = [&]<int NB>() {
    float acc[NB][4]{};
    for (int chunk = 0; chunk < chunks; ++chunk) {
      prefill::cp_wait<0>();
      __syncthreads();
      if (chunk + 1 < chunks) stage(chunk + 1);
      const uint8_t* weights = storage + (chunk & 1) * slot_bytes;
      const uint8_t* tokens = weights + Rows * 128;
#pragma unroll
      for (int h = 0; h < 4; ++h) {
        if (chunk * 128 + h * 32 >= code_stride) break;
        unsigned a[4];
#pragma unroll
        for (int j = 0; j < 4; ++j)
          a[j] = *reinterpret_cast<const unsigned*>(weights + native_offset<true>(row + (j & 1), 2 * h + j / 2) + c * 4);
        unsigned sw = 0, sx = 0;
        if (c < 2 && base + row + c < N) {
          const uint8_t* p = g.scales + (first + row + c) * ws;
          const int off = chunk * scale_bytes + h * (nv ? 4 : 1);
          if constexpr (nv) sw = prefill::detail::scale_word<ws>(p, off);
          else sw = p[off];
        }
        if (c < NB) {
          const uint8_t* p = tokens + TT * 128 + (8 * c + q) * scale_bytes + h * (nv ? 4 : 1);
          if constexpr (nv) sx = *reinterpret_cast<const unsigned*>(p);
          else sx = *p;
        }
        auto mma = [&]<int B>() {
          const int t = B * 8 + q;
          const unsigned b0 = *reinterpret_cast<const unsigned*>(tokens + native_offset<false>(t, 2 * h) + c * 4);
          const unsigned b1 = *reinterpret_cast<const unsigned*>(tokens + native_offset<false>(t, 2 * h + 1) + c * 4);
          if constexpr (nv) prefill::mma_nvfp4<B>(acc[B], a, b0, b1, sw, sx);
          else prefill::mma_mxfp8<0, B>(acc[B], a, b0, b1, sw, sx);
        };
        mma.template operator()<0>();
        if constexpr (NB >= 2) mma.template operator()<1>();
        if constexpr (NB >= 3) mma.template operator()<2>();
        if constexpr (NB >= 4) mma.template operator()<3>();
      }
    }
    // All consumers must finish their last fragment before storage becomes the MX epilogue tile.
    if constexpr (Up && !nv) __syncthreads();
    [[maybe_unused]] auto* activated = reinterpret_cast<uint16_t*>(storage);
#pragma unroll
    for (int b = 0; b < NB; ++b) {
#pragma unroll
      for (int p = 0; p < 2; ++p) {
        const int t = 8 * b + 2 * c + p;
        if (t >= tile.z) continue;
        const float factor = nv ? g.factors[tile.x] * g.input.a_factors[source_row(t)] : 1.f;
        const float lo = acc[b][p] * factor, hi = acc[b][2 + p] * factor;
        [[maybe_unused]] const int pair = tile.y + t;
        if constexpr (Up) {
          const float gate = prefill::round_bf16(lo), up = prefill::round_bf16(hi);
          const float sig = 1.f / (1.f + __expf(-gate));
          const float value = __fmul_rn(__fmul_rn(native_softcap(gate, 4.f), sig), native_softcap(up, 25.f));
          if constexpr (nv) {
            if (base + row < N) g.out[size_t(pair) * I + (base + row) / 2] = __float2bfloat16_rn(value);
          }
          else activated[t * (Rows / 2) + row / 2] = prefill::f2bf_bits(value);
        } else {
          const size_t offset = size_t(g.input.pair_dst[pair]) * kHidden + base + row;
          if constexpr (F32) *reinterpret_cast<float2*>(g.partial + offset) = make_float2(lo, hi);
          else *reinterpret_cast<uint32_t*>(g.out + offset) = pack_bf16x2(lo, hi);
        }
      }
    }
    if constexpr (Up && !nv) {
      __syncthreads();
      constexpr int cols = Rows / 2;
      constexpr int nb = (I + 31) / 32;
      constexpr int scale_stride = ((nb + 3) / 4) * 4;
      for (int i = tid * 4; i < tile.z * cols; i += NT * 4) {
        const uint2 v = *reinterpret_cast<const uint2*>(activated + i);
        const float a = prefill::bf_lo(v.x), b = prefill::bf_hi(v.x), c0 = prefill::bf_lo(v.y), d = prefill::bf_hi(v.y);
        float mx = fmaxf(fmaxf(fabsf(a), fabsf(b)), fmaxf(fabsf(c0), fabsf(d)));
        const unsigned mask = 0xffu << (lane & ~7);
#pragma unroll
        for (int delta = 4; delta; delta /= 2) mx = fmaxf(mx, __shfl_xor_sync(mask, mx, delta, 8));
        const int ex = prefill::mx_exp(mx);
        const float inv = prefill::mx_inv(ex);
        const int pair = tile.y + i / cols, col = base / 2 + i % cols;
        if (col >= I) continue;
        *reinterpret_cast<unsigned*>(g.mx_codes + size_t(pair) * I + col) =
            prefill::cvt_e4m3x4(a * inv, b * inv, c0 * inv, d * inv);
        if ((lane & 7) == 0) {
          uint8_t* sc_row = g.mx_scales + size_t(pair) * scale_stride;
          const int b_idx = col / 32;
          sc_row[b_idx] = uint8_t(ex + 127);
          if constexpr (scale_stride > nb) {
            if (b_idx == nb - 1) {
              for (int p = nb; p < scale_stride; ++p) sc_row[p] = 0;
            }
          }
        }
      }
    }
  };
  switch ((tile.z + 7) / 8) {
    case 1: compute.template operator()<1>(); break;
    case 2: compute.template operator()<2>(); break;
    case 3: if constexpr (TT == 32) compute.template operator()<3>(); break;
    case 4: if constexpr (TT == 32) compute.template operator()<4>(); break;
  }
#endif
}

constexpr int kSm100BatchThreads = 128;

template <int Fmt, int TT>
struct Sm100BatchCfg {
  static constexpr bool NV = (Fmt == FMT_NVFP4);
  static constexpr int ROWS = 128;
  static constexpr int STAGES = 3;
  static constexpr int A_STAGE_BYTES = ROWS * 128;  // 16384 (1024B aligned, SWIZZLE_128B)
  static constexpr int B_STAGE_BYTES = TT * 128;    // 2048 (TT=16) or 4096 (TT=32)
  static constexpr int SF_BYTES = NV ? 2048 : 512;  // 4 x 512B (NVFP4) or 1 x 512B (MXFP8)
  static constexpr int STAGE_BYTES = A_STAGE_BYTES + B_STAGE_BYTES + 2 * SF_BYTES;
  static constexpr int DATA_SMEM = STAGES * STAGE_BYTES;
  static constexpr int SMEM = DATA_SMEM + 128;
  static constexpr uint32_t D_COLS = 32u;
  static constexpr uint32_t SF_COLS_PER_STAGE = NV ? 32u : 8u;
  static constexpr uint32_t TMEM_COLS = NV ? 128u : 64u;
  static constexpr int MIN_CTAS = 3;
  static_assert((STAGE_BYTES % 1024 == 0) && (D_COLS + STAGES * SF_COLS_PER_STAGE <= TMEM_COLS));
};

template <int Fmt, bool Up, int I, int TT, bool F32>
__global__ void __launch_bounds__(kSm100BatchThreads, Sm100BatchCfg<Fmt, TT>::MIN_CTAS)
    native_expert_sm100_kernel(NativeArgs g) {
#if INGINE_ARCH_TCGEN05
  using C = Sm100BatchCfg<Fmt, TT>;
  constexpr bool nv = C::NV;
  constexpr int K = Up ? kHidden : I;
  constexpr int N = Up ? 2 * I : kHidden;
  constexpr int code_stride = nv ? K / 2 : K;
  constexpr int ws = nv ? K / 16 : (K + 31) / 32;
  constexpr int as = nv ? ws : ((ws + 3) / 4 * 4);
  constexpr int step_k = nv ? 256 : 128;
  constexpr int n_steps = (K + step_k - 1) / step_k;
  constexpr int ntiles = (N + C::ROWS - 1) / C::ROWS;

  asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");

  const int tile_id = blockIdx.x / ntiles;
  if (tile_id >= *g.input.tiles_n) return;
  const int4 tile = g.input.tiles[tile_id];
  if (tile.z <= 0) return;

  extern __shared__ __align__(1024) uint8_t storage[];
  auto* mbar = reinterpret_cast<uint64_t*>(storage + C::DATA_SMEM);
  auto* tmem_slot = reinterpret_cast<uint32_t*>(storage + C::DATA_SMEM + 64);

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int base = (blockIdx.x % ntiles) * C::ROWS;
  const size_t first = size_t(tile.x) * N + base;
  auto source_row = [&](int t) { return Up ? g.input.pair_token[tile.y + t] : (tile.y + t); };

  if (tid < C::STAGES) tcgen05::mbar_init(&mbar[tid], 1);
  if (warp == 0) {
    tcgen05::tmem_alloc(tmem_slot, C::TMEM_COLS);
    tcgen05::tmem_relinquish_alloc_permit();
  }
  __syncthreads();
  const uint32_t tmem_base = *tmem_slot;

  uint32_t phase_mask = 0u;
  uint32_t pending_mask = 0u;

  auto stage_step = [&](int step, int s) {
    uint8_t* st = storage + s * C::STAGE_BYTES;
    uint8_t* sa = st;
    uint8_t* sb = sa + C::A_STAGE_BYTES;
    uint8_t* sfa = sb + C::B_STAGE_BYTES;
    uint8_t* sfb = sfa + C::SF_BYTES;

    for (int idx = tid; idx < C::ROWS * 8; idx += kSm100BatchThreads) {
      const int r = idx >> 3, c16 = idx & 7;
      const int byte_off = step * 128 + (c16 << 4);
      const bool live = base + r < N;
      prefill::detail::stage_sector<code_stride>(
          sa + tcgen05::swz128(r, c16), g.codes + (first + (live ? r : 0)) * code_stride, byte_off, live);
    }
    for (int idx = tid; idx < TT * 8; idx += kSm100BatchThreads) {
      const int t = idx >> 3, c16 = idx & 7;
      const int byte_off = step * 128 + (c16 << 4);
      const bool live = t < tile.z;
      const size_t src = live ? size_t(source_row(t)) * code_stride : 0;
      prefill::detail::stage_sector<code_stride>(
          sb + tcgen05::swz128(t, c16), g.input.a_codes + src, byte_off, live);
    }
    {
      const int r = tid;
      const bool w_live_r = base + r < N;
      const bool a_live_r = r < tile.z;
      const uint8_t* wsc_row = w_live_r ? (g.scales + (first + r) * ws) : nullptr;
      const uint8_t* asc_row = a_live_r ? (g.input.a_scales + size_t(source_row(r)) * as) : nullptr;
      constexpr int sf_atoms = nv ? 4 : 1;
      const int sf_step = step * (sf_atoms * 4);
#pragma unroll
      for (int sub = 0; sub < sf_atoms; ++sub) {
        const int sf0 = sf_step + sub * 4;
        uint32_t w_word = 0u;
        if (w_live_r) w_word = prefill::detail::scale_word<ws, 4>(wsc_row, sf0);
        *reinterpret_cast<uint32_t*>(sfa + sub * 512 + tcgen05::sf_smem_byte(r, 0)) = w_word;

        uint32_t a_word = 0u;
        if (a_live_r) {
#pragma unroll
          for (int b = 0; b < 4; ++b) {
            if (sf0 + b < ws) a_word |= uint32_t(__ldg(asc_row + sf0 + b)) << (8 * b);
          }
        }
        *reinterpret_cast<uint32_t*>(sfb + sub * 512 + tcgen05::sf_smem_byte(r, 0)) = a_word;
      }
    }
    prefill::cp_commit();
  };

  constexpr int PRELOAD = (C::STAGES - 1 < n_steps) ? (C::STAGES - 1) : n_steps;
  for (int p = 0; p < PRELOAD; ++p) stage_step(p, p);

  for (int step = 0; step < n_steps; ++step) {
    const int s = step % C::STAGES;
    const int rem = min(PRELOAD, n_steps - step) - 1;
    if (rem == 0) prefill::cp_wait<0>();
    else if (rem == 1) prefill::cp_wait<1>();
    else prefill::cp_wait<2>();
    __syncthreads();
    tcgen05::fence_async_smem();

    if (warp == 0 && tcgen05::elect_one()) {
      uint8_t* st = storage + s * C::STAGE_BYTES;
      uint8_t* sa = st;
      uint8_t* sb = sa + C::A_STAGE_BYTES;
      uint8_t* sfa = sb + C::B_STAGE_BYTES;
      uint8_t* sfb = sfa + C::SF_BYTES;
      const uint32_t sa_u32 = tcgen05::to_smem_u32(sa);
      const uint32_t sb_u32 = tcgen05::to_smem_u32(sb);
      const uint32_t sf_base_col = tmem_base + C::D_COLS + uint32_t(s) * C::SF_COLS_PER_STAGE;
      if constexpr (nv) {
        constexpr uint32_t idesc = tcgen05::make_idesc_nvfp4(C::ROWS, TT);
#pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
          if (step * 256 + sub * 64 >= K) break;
          const uint32_t tmem_sfa = tcgen05::tmem_addr(sf_base_col + uint32_t(sub) * 4u);
          const uint32_t tmem_sfb = tcgen05::tmem_addr(sf_base_col + 16u + uint32_t(sub) * 4u);
          tcgen05::cp_sf_32x128b(tmem_sfa, tcgen05::make_smem_desc_utccp(tcgen05::to_smem_u32(sfa + sub * 512)));
          tcgen05::cp_sf_32x128b(tmem_sfb, tcgen05::make_smem_desc_utccp(tcgen05::to_smem_u32(sfb + sub * 512)));
          const uint64_t da = tcgen05::make_smem_desc_k_sw128(sa_u32 + uint32_t(sub * 32));
          const uint64_t db = tcgen05::make_smem_desc_k_sw128(sb_u32 + uint32_t(sub * 32));
          tcgen05::mma_nvfp4(tmem_base, da, db, idesc, tmem_sfa, tmem_sfb, step > 0 || sub > 0);
        }
      } else {
        const uint32_t tmem_sfa = tcgen05::tmem_addr(sf_base_col);
        const uint32_t tmem_sfb = tcgen05::tmem_addr(sf_base_col + 4u);
        tcgen05::cp_sf_32x128b(tmem_sfa, tcgen05::make_smem_desc_utccp(tcgen05::to_smem_u32(sfa)));
        tcgen05::cp_sf_32x128b(tmem_sfb, tcgen05::make_smem_desc_utccp(tcgen05::to_smem_u32(sfb)));
#pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
          if (step * 128 + sub * 32 >= K) break;
          const uint64_t da = tcgen05::make_smem_desc_k_sw128(sa_u32 + uint32_t(sub * 32));
          const uint64_t db = tcgen05::make_smem_desc_k_sw128(sb_u32 + uint32_t(sub * 32));
          const uint32_t idesc = tcgen05::make_idesc_mxfp8(C::ROWS, TT, uint32_t(sub), uint32_t(sub));
          tcgen05::mma_mxfp8(tmem_base, da, db, idesc, tmem_sfa, tmem_sfb, step > 0 || sub > 0);
        }
      }
      tcgen05::commit(&mbar[s]);
    }
    pending_mask |= (1u << s);

    const int next = step + PRELOAD;
    if (next < n_steps) {
      const int ns = next % C::STAGES;
      const uint32_t nbit = 1u << ns;
      if (pending_mask & nbit) {
        tcgen05::mbar_wait(&mbar[ns], (phase_mask >> ns) & 1u);
        phase_mask ^= nbit;
        pending_mask &= ~nbit;
      }
      stage_step(next, ns);
    }
  }

#pragma unroll
  for (int s = 0; s < C::STAGES; ++s) {
    const uint32_t sbit = 1u << s;
    if (pending_mask & sbit) {
      tcgen05::mbar_wait(&mbar[s], (phase_mask >> s) & 1u);
      phase_mask ^= sbit;
      pending_mask &= ~sbit;
    }
  }
  __syncthreads();
  tcgen05::fence_after_thread_sync();

  [[maybe_unused]] auto* activated = reinterpret_cast<uint16_t*>(storage);
  const int rw = warp * 32 + lane;
  const bool w_live = base + rw < N;
  const float w_fac = nv ? __ldg(g.factors + tile.x) : 1.f;

#pragma unroll
  for (int t0 = 0; t0 < TT; t0 += 8) {
    float v[8];
    tcgen05::ld_32x32b_x8(v, tcgen05::tmem_addr(tmem_base + uint32_t(t0), uint32_t(warp * 32)));
    tcgen05::wait_ld();
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int t = t0 + j;
      if (t >= tile.z) break;
      const float factor = nv ? w_fac * __ldg(g.input.a_factors + source_row(t)) : 1.f;
      const float val = nv ? v[j] * factor : v[j];
      const float partner = __shfl_xor_sync(0xffffffffu, val, 1);
      if ((lane & 1) == 0) {
        const int pair = tile.y + t;
        if constexpr (Up) {
          uint16_t bits = 0u;
          if (w_live) {
            const float gate = prefill::round_bf16(val), up = prefill::round_bf16(partner);
            const float sig = 1.f / (1.f + __expf(-gate));
            const float act = __fmul_rn(__fmul_rn(native_softcap(gate, 4.f), sig), native_softcap(up, 25.f));
            bits = prefill::f2bf_bits(act);
          }
          if constexpr (nv) {
            if (w_live) g.out[size_t(pair) * I + (base + rw) / 2] = __ushort_as_bfloat16(bits);
          } else {
            activated[t * (C::ROWS / 2) + rw / 2] = bits;
          }
        } else if (w_live) {
          const size_t offset = size_t(g.input.pair_dst[pair]) * kHidden + base + rw;
          if constexpr (F32) *reinterpret_cast<float2*>(g.partial + offset) = make_float2(val, partner);
          else *reinterpret_cast<uint32_t*>(g.out + offset) = pack_bf16x2(val, partner);
        }
      }
    }
  }
  tcgen05::fence_before_thread_sync();

  if constexpr (Up && !nv) {
    __syncthreads();
    constexpr int cols = C::ROWS / 2;
    constexpr int nb = (I + 31) / 32;
    constexpr int scale_stride = ((nb + 3) / 4) * 4;
    for (int i = tid * 4; i < tile.z * cols; i += kSm100BatchThreads * 4) {
      const uint2 v2 = *reinterpret_cast<const uint2*>(activated + i);
      const float a = prefill::bf_lo(v2.x), b = prefill::bf_hi(v2.x), c0 = prefill::bf_lo(v2.y), d = prefill::bf_hi(v2.y);
      float mx = fmaxf(fmaxf(fabsf(a), fabsf(b)), fmaxf(fabsf(c0), fabsf(d)));
      const unsigned mask = 0xffu << (lane & ~7);
#pragma unroll
      for (int delta = 4; delta; delta /= 2) mx = fmaxf(mx, __shfl_xor_sync(mask, mx, delta, 8));
      const int ex = prefill::mx_exp(mx);
      const float inv = prefill::mx_inv(ex);
      const int pair = tile.y + i / cols, col = base / 2 + i % cols;
      if (col >= I) continue;
      *reinterpret_cast<unsigned*>(g.mx_codes + size_t(pair) * I + col) =
          prefill::cvt_e4m3x4(a * inv, b * inv, c0 * inv, d * inv);
      if ((lane & 7) == 0) {
        uint8_t* sc_row = g.mx_scales + size_t(pair) * scale_stride;
        const int b_idx = col / 32;
        sc_row[b_idx] = uint8_t(ex + 127);
        if constexpr (scale_stride > nb) {
          if (b_idx == nb - 1) {
            for (int p = nb; p < scale_stride; ++p) sc_row[p] = 0;
          }
        }
      }
    }
  }

  __syncthreads();
  if (warp == 0) tcgen05::tmem_dealloc(tmem_base, C::TMEM_COLS);
#else
  (void)g;
#endif
}

bool sm100_batch_moe_ready() {
  return tcgen05::kernel_ready(native_expert_sm100_kernel<0, true, kInter, 32, false>);
}

template <bool Up, bool F32>
void launch_native_expert(const prefill::MoeExperts& e, int T, int tt, int rows, const NativeArgs& g, cudaStream_t stream) {
  if ((tt != 16 && tt != 32) || (rows != 64 && rows != 128))
    throw std::invalid_argument("unsupported native batch MoE tile or width");
  cudaLaunchAttribute pdl = pdl_attribute();
  cudaLaunchConfig_t config{};
  config.attrs = &pdl;
  config.numAttrs = 1;
  config.stream = stream;
  if (sm100_batch_moe_ready()) {
    constexpr int sm100_rows = 128;
    config.gridDim = dim3(((T * kTopK + tt - 1) / tt + kExperts) * (((Up ? 2 * e.inter : kHidden) + sm100_rows - 1) / sm100_rows));
    config.blockDim = dim3(kSm100BatchThreads);
    auto dispatch_sm100 = [&]<int Fmt, int I>() {
      auto launch = [&]<int TT>() {
        constexpr int smem = Sm100BatchCfg<Fmt, TT>::SMEM;
        if constexpr (smem > 48 * 1024) {
          static std::atomic<uint64_t> smem_ok{0};
          int dev = 0;
          if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64)
            throw std::runtime_error("native batch MoE sm100: invalid device");
          const uint64_t bit = uint64_t(1) << dev;
          if ((smem_ok.load(std::memory_order_acquire) & bit) == 0) {
            if (cudaFuncSetAttribute(native_expert_sm100_kernel<Fmt, Up, I, TT, F32>,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize, smem) != cudaSuccess)
              throw std::runtime_error("native batch MoE sm100: shared memory attribute");
            smem_ok.fetch_or(bit, std::memory_order_release);
          }
        }
        config.dynamicSmemBytes = smem;
        if (cudaLaunchKernelEx(&config, native_expert_sm100_kernel<Fmt, Up, I, TT, F32>, g) != cudaSuccess)
          throw std::runtime_error("native batch MoE sm100 launch failed");
      };
      if (tt == 16) launch.template operator()<16>();
      else launch.template operator()<32>();
    };
    prefill::detail::expert_width(e.inter, [&]<int I>() {
      if (e.fmt == FMT_NVFP4) dispatch_sm100.template operator()<FMT_NVFP4, I>();
      else dispatch_sm100.template operator()<FMT_MXFP8, I>();
    });
    return;
  }
  if (!tcgen05::device_is_sm120_plus())
    throw std::runtime_error("native batch MoE requires sm_100a tcgen05 or sm_120a+ hardware");
  config.gridDim = dim3(((T * kTopK + tt - 1) / tt + kExperts) * (((Up ? 2 * e.inter : kHidden) + rows - 1) / rows));
  config.blockDim = dim3(rows * 2);
  config.dynamicSmemBytes = 2 * ((rows + tt) * 128 + tt * (e.fmt == 0 ? 16 : 4));
  auto dispatch = [&]<int Fmt, int I>() {
    auto launch = [&]<int TT, int Rows>() {
      if (cudaLaunchKernelEx(&config, native_expert_kernel<Fmt, Up, I, TT, Rows, F32>, g) != cudaSuccess)
        throw std::runtime_error("native batch MoE launch failed");
    };
    if (tt == 16 && rows == 64) launch.template operator()<16, 64>();
    else if (tt == 16) launch.template operator()<16, 128>();
    else if (rows == 64) launch.template operator()<32, 64>();
    else launch.template operator()<32, 128>();
  };
  prefill::detail::expert_width(e.inter, [&]<int I>() {
    if (e.fmt == FMT_NVFP4) dispatch.template operator()<FMT_NVFP4, I>();
    else dispatch.template operator()<FMT_MXFP8, I>();
  });
}

}  // namespace

bool native_moe_supported() {
  if (sm100_batch_moe_ready()) return true;
  cudaFuncAttributes attr{};
  int device = 0, major = 0;
  const bool ok = cudaGetDevice(&device) == cudaSuccess &&
                  cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) == cudaSuccess &&
                  major >= 12 &&
                  cudaFuncGetAttributes(&attr, native_expert_kernel<0, true, kInter, 32, 128, false>) == cudaSuccess &&
                  attr.binaryVersion >= 120 && attr.ptxVersion >= 120;
  if (!ok) (void)cudaGetLastError();
  return ok;
}

prefill::MoeWork native_input_work(int fmt, int T, prefill::MoeWork work, __nv_bfloat16* act) {
  if (fmt == FMT_MXFP8) {
    // The caller supplies T * (kHidden + kHidden / 32) bytes of token input scratch.
    work.a_codes = reinterpret_cast<uint8_t*>(act);
    work.a_scales = work.a_codes + size_t(T) * kHidden;
  }
  return work;
}

void native_gate_up(const prefill::MoeExperts& e, int T, int tt, int rows, const MoeWork& input, const MoeWork& work,
                    __nv_bfloat16* act, cudaStream_t stream) {
  NativeArgs g{static_cast<const uint8_t*>(e.w13), static_cast<const uint8_t*>(e.w13_scale), e.w13_factor,
               input, work.a_codes, work.a_scales, act, nullptr};
  launch_native_expert<true, false>(e, T, tt, rows, g, stream);
}

void native_down(const prefill::MoeExperts& e, int T, int tt, int rows, const MoeWork& work, __nv_bfloat16* down,
                 float* partial, cudaStream_t stream) {
  NativeArgs g{static_cast<const uint8_t*>(e.w2), static_cast<const uint8_t*>(e.w2_scale), e.w2_factor,
               work, nullptr, nullptr, down, partial};
  if (partial) launch_native_expert<false, true>(e, T, tt, rows, g, stream);
  else launch_native_expert<false, false>(e, T, tt, rows, g, stream);
}

}  // namespace ingine::kernels::batch
