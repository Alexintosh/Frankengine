// Prefill attention against an FP64 oracle of model.Model._attend (+ flex's sink factor and the output gate):
// full-attention caches (BF16 and FP8 E4M3, keys past the relative extent), sliding rings (partially filled,
// wrapped, a stale slot, chunks longer than the window), ring_gather / key_tile_bounds / ring_update.
#include "common/scoped_env.h"
#include "kernels/common/kv12.cuh"
#include "kernels/prefill/prefill.h"
#include "model/tp_layout.h"
#include "prefill/prefill_test.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <vector>

using namespace ingine::test;
using namespace ingine::test::prefill;
namespace kv12 = ingine::kernels::kv12;
namespace pk = ingine::kernels::prefill;

namespace {

constexpr int HK = 8, D = 128, REL = 1024, W = 1024;
using ingine::model::D_REL;
using ingine::model::TpLayout;

struct Inputs {
  TpLayout tp;
  int T = 0, pos0 = 0;
  std::vector<uint16_t> q, rel, proj;  // query rows, BF16 relative logits, projection rows
};

Inputs make_inputs(Rng& rng, int T, int pos0, int hkv = HK, bool random_logits = true) {
  Inputs in{TpLayout(HK / hkv)};
  const int heads = in.tp.hq_local, ld = in.tp.projection_rows(true);
  const int gate = in.tp.weight_offset(ingine::model::SEG_GATE), sink = in.tp.weight_offset(ingine::model::SEG_SINK);
  in.T = T, in.pos0 = pos0;
  in.q.resize(size_t(T) * heads * D);
  for (auto& x : in.q) x = bf16_bits(float(rng.normal() * 1.2));
  in.rel.resize(size_t(T) * heads * REL);
  if (random_logits) {
    for (auto& x : in.rel) x = bf16_bits(float(rng.normal() * 1.5));
  }
  in.proj.assign(size_t(T) * ld, 0);
  for (int t = 0; t < T; ++t) {
    for (int c = 0; c < heads * D; ++c) in.proj[size_t(t) * ld + gate + c] = bf16_bits(float(rng.normal()));
    for (int h = 0; h < heads; ++h) in.proj[size_t(t) * ld + sink + h] = bf16_bits(float(rng.normal() * 2.0));
  }
  return in;
}

// One key/value row [8, 128]: keys of norm <= ~22, values RMS-normalised per head.
void make_kv_row(Rng& rng, float* k, float* v) {
  for (int h = 0; h < HK; ++h) {
    double ss = 0;
    for (int d = 0; d < D; ++d) {
      k[h * D + d] = rbf(rng.normal() * 1.4);
      const double x = rng.normal();
      v[h * D + d] = float(x);
      ss += x * x;
    }
    const double r = 1.0 / std::sqrt(ss / D + 1e-6);
    for (int d = 0; d < D; ++d) v[h * D + d] = rbf(v[h * D + d] * r);
  }
}

// Reference output (BF16 roundings of model._visit emulated) for rows (t, h) with t % stride == 0.
std::vector<double> oracle(const Inputs& in, const std::vector<float>& K, const std::vector<float>& V,
                           const std::vector<int>& kpos, int window, int stride, std::vector<size_t>& index, int fp8_tile) {
  const int heads = in.tp.hq_local, ld = in.tp.projection_rows(true);
  const int gate_col = in.tp.weight_offset(ingine::model::SEG_GATE), sink_col = in.tp.weight_offset(ingine::model::SEG_SINK);
  std::vector<double> out;
  const int L = int(kpos.size());
  std::vector<double> s(L);
  for (int t = 0; t < in.T; t += stride) {
    const int qp = in.pos0 + t;
    for (int h = 0; h < heads; ++h) {
      const int g = h / 3;
      const uint16_t* q = &in.q[(size_t(t) * heads + h) * D];
      float query[D];
      for (int e = 0; e < D; ++e) query[e] = bf16_val(q[e]);
      if (fp8_tile) {
        float amax = 0.f;
        for (float x : query) amax = std::max(amax, std::abs(x));
        const float inv = amax ? 448.f / amax : 0.f;
        for (float& x : query) x = e4m3_to_float(e4m3_bits(x * inv)) * (amax * (1.f / 448.f));
      }
      double mx = -INFINITY;
      for (int j = 0; j < L; ++j) {
        const int d = qp - kpos[j];
        const bool ok = kpos[j] >= 0 && d >= 0 && (window == 0 || d < window);
        if (!ok) {
          s[j] = -INFINITY;
          continue;
        }
        double dot = 0;
        const float* k = &K[(size_t(j) * in.tp.hkv_local + g) * D];
        for (int e = 0; e < D; ++e) dot += double(query[e]) * k[e];
        s[j] = dot / std::sqrt(128.0) + (d < REL ? double(bf16_val(in.rel[(size_t(t) * heads + h) * REL + d])) : 0.0);
        mx = std::max(mx, s[j]);
      }
      const double sink = bf16_val(in.proj[size_t(t) * ld + sink_col + h]);
      double z = 0;
      std::vector<double> o(D, 0.0);
      double online_max = -INFINITY;
      for (int j = 0; j < L; ++j) {
        if (fp8_tile && j % fp8_tile == 0) {
          const int end = std::min(j + fp8_tile, L);
          online_max = std::max(online_max, *std::max_element(s.begin() + j, s.begin() + end));
        }
        if (s[j] == -INFINITY) continue;
        const double p = std::exp(s[j] - mx);
        z += p;
        // Only the numerator passes through E4M3, using the running maximum of this key tile.
        double pv = p;
        if (fp8_tile) {
          const float scaled = float(448.0 * std::exp(s[j] - online_max));
          pv = e4m3_to_float(e4m3_bits(scaled)) * std::exp(online_max - mx) / 448.0;
        }
        const float* v = &V[(size_t(j) * in.tp.hkv_local + g) * D];
        for (int e = 0; e < D; ++e) o[e] += pv * v[e];
      }
      const double lse = mx + std::log(z);
      const double factor = 1.0 / (1.0 + std::exp(sink - lse));
      for (int e = 0; e < D; ++e) {
        const double a = rbf(o[e] / z * factor);
        const double gate = bf16_val(in.proj[size_t(t) * ld + gate_col + h * D + e]);
        out.push_back(a / (1.0 + std::exp(-gate)));
        index.push_back((size_t(t) * heads + h) * D + e);
      }
    }
  }
  return out;
}

bool check_oracle(const char* name, const Inputs& in, const std::vector<float>& K, const std::vector<float>& V,
                  const std::vector<int>& kpos, int window, int stride, const std::vector<uint16_t>& bits, int fp8_tile) {
  std::vector<size_t> index;
  const auto ref = oracle(in, K, V, kpos, window, stride, index, fp8_tile);
  std::vector<float> got(index.size());
  for (size_t i = 0; i < index.size(); ++i) got[i] = bf16_val(bits[index[i]]);
  return check_close(name, got, ref, fp8_tile ? 2.5e-2 : 1.2e-2, fp8_tile ? 2.0e-3 : 2e-4);
}

bool run_attention(const char* name, const Inputs& in, const void* k_dev, const void* v_dev, bool fp8,
                   const int* kpos_dev, const int4* bounds_dev, int L, int window, const std::vector<float>& K,
                   const std::vector<float>& V, const std::vector<int>& kpos, int stride) {
  DeviceArray<uint16_t> q(in.q), rel(in.rel), proj(in.proj), out(in.q.size());
  pk::AttnParams p;
  p.q = reinterpret_cast<const __nv_bfloat16*>(q.get());
  p.k = k_dev, p.v = v_dev, p.kv_fp8 = fp8;
  p.kpos = kpos_dev, p.bounds = bounds_dev, p.L = L;
  p.T = in.T, p.pos0 = in.pos0, p.window = window, p.hkv = in.tp.hkv_local;
  p.rel = reinterpret_cast<const __nv_bfloat16*>(rel.get());
  p.proj = reinterpret_cast<const __nv_bfloat16*>(proj.get()), p.ld = in.tp.projection_rows(true);
  p.out = reinterpret_cast<__nv_bfloat16*>(out.get());
  pk::attention(p, nullptr);
  INGINE_TEST_CUDA(cudaDeviceSynchronize());
  const auto got_bits = out.download();
  const char* fp8_env = std::getenv("INGINE_PREFILL_FP8_ATTN");
  const int mode = !fp8_env || !*fp8_env ? 2 : std::atoi(fp8_env);
  const int fp8_tile = fp8 && !kpos_dev && mode ? (mode == 2 ? 64 : 128) : 0;
  return check_oracle(name, in, K, V, kpos, window, stride, got_bits, fp8_tile);
}

bool full_case(Rng& rng, bool fp8, int pos0, int T) {
  const int L = pos0 + T, rows = L + 37;  // extra rows past L: never read
  std::vector<float> K(size_t(rows) * HK * D), V(K.size());
  for (int j = 0; j < rows; ++j) make_kv_row(rng, &K[size_t(j) * HK * D], &V[size_t(j) * HK * D]);
  DeviceArray<uint8_t> kd(K.size() * (fp8 ? 1 : 2)), vd(K.size() * (fp8 ? 1 : 2));
  if (fp8) {
    std::vector<uint8_t> kb(K.size()), vb(K.size());
    for (size_t i = 0; i < K.size(); ++i) {
      kb[i] = e4m3_bits(K[i]), vb[i] = e4m3_bits(V[i]);
      K[i] = e4m3_to_float(kb[i]), V[i] = e4m3_to_float(vb[i]);
    }
    kd.upload(kb), vd.upload(vb);
  } else {
    std::vector<uint16_t> kb(K.size()), vb(K.size());
    for (size_t i = 0; i < K.size(); ++i) kb[i] = bf16_bits(K[i]), vb[i] = bf16_bits(V[i]);
    std::vector<uint8_t> kbytes(K.size() * 2), vbytes(K.size() * 2);
    std::memcpy(kbytes.data(), kb.data(), kbytes.size());
    std::memcpy(vbytes.data(), vb.data(), vbytes.size());
    kd.upload(kbytes), vd.upload(vbytes);
  }
  std::vector<int> kpos(L);
  for (int j = 0; j < L; ++j) kpos[j] = j;
  const Inputs in = make_inputs(rng, T, pos0);
  char name[96];
  std::snprintf(name, sizeof name, "full %s pos0=%d T=%d", fp8 ? "fp8" : "bf16", pos0, T);
  return run_attention(name, in, kd.get(), vd.get(), fp8, nullptr, nullptr, L, 0, K, V, kpos, 1);
}

enum class RingPattern { Gathered, Wrapped, Stale, Shuffled, MultiSlab };

// The device sees the same formats and positions as after ring_gather/attn_prep.
// Evaluate sampled rows in FP64. Also check bit parity where a same-precision legacy kernel exists.
template <bool Full, bool Fp8 = Full>
bool tiled_bias_case(Rng& rng, int hkv, int pos0, int T, int stride, RingPattern pattern = RingPattern::Gathered) {
  const bool stale = pattern == RingPattern::Stale;
  const int heads = hkv * 3, L = (Full ? pos0 : W) + T;
  Inputs in = make_inputs(rng, T, pos0, hkv, false);
  std::vector<int> kpos(L);
  for (int j = 0; j < L; ++j) kpos[j] = Full ? j : std::max(-1, pos0 - W + j);
  const char* pattern_name = "";
  if (stale) {
    pattern_name = " stale";
    kpos[5] = pos0 + 5;  // distant valid slot forces multiple bias slabs in one explicit key tile
  } else if (pattern == RingPattern::Wrapped) {
    pattern_name = " wrapped";
    std::rotate(kpos.begin(), kpos.begin() + W - pos0 % W, kpos.begin() + W);
  } else if (pattern == RingPattern::Shuffled) {
    // Preserve min, max and valid count while permuting keys between the two warp loads.
    pattern_name = " shuffled";
    std::swap(kpos[65], kpos[126]);
  } else if (pattern == RingPattern::MultiSlab) {
    // Every key in tile 1 is visible, spanning 253 distances. Tile 2 is prefetched during its refills.
    pattern_name = " multi-slab";
    for (int j = 0; j < 64; ++j) kpos[64 + j] = pos0 - 512 + 4 * j;
    kpos[160] = -1;
    kpos[161] = INT_MAX;
    kpos[162] = 0;
  }

  using Word = std::conditional_t<Fp8, uint8_t, uint16_t>;
  std::vector<float> K(size_t(L) * hkv * D), V(K.size());
  std::vector<Word> kb(K.size()), vb(K.size());
  for (size_t i = 0; i < K.size(); ++i) {
    if constexpr (Fp8) {
      kb[i] = uint8_t((rng.next() & 0x9f) + 0x20);  // finite E4M3 codes, both signs
      vb[i] = uint8_t((rng.next() & 0x9f) + 0x20);
      K[i] = e4m3_to_float(kb[i]);
      V[i] = e4m3_to_float(vb[i]);
    } else {
      kb[i] = bf16_bits(float(rng.uniform(-2, 2)));
      vb[i] = __half_as_ushort(__float2half(float(rng.uniform(-2, 2))));
      K[i] = bf16_val(kb[i]);
      V[i] = __half2float(__ushort_as_half(vb[i]));
    }
  }
  std::vector<uint16_t> relq(size_t(T) * heads * D_REL);
  std::vector<float> weights(D_REL * REL);
  for (auto& x : relq) x = bf16_bits(float(int(rng.next() % 33) - 16) / 16);
  // Pack rounds these FP32 inputs to dyadic weights. Their 16-term dots are exact before the BF16 store.
  for (auto& x : weights) x = float(int(rng.next() % 33) - 16) * (1.001f / 16);

  if constexpr (Full) {
    // Head zero gives key zero a large, observable contribution as its distance passes 1023, 1024 and 1025.
    for (int t = 0; t < T; ++t) {
      auto* q = in.q.data() + size_t(t) * heads * D;
      auto* r = relq.data() + size_t(t) * heads * D_REL;
      std::fill_n(q, D, 0);
      std::fill_n(r, D_REL, 0);
      q[0] = r[0] = bf16_bits(1.f);
    }
    weights[REL - 1] = -4.f;
    for (int j = 0; j < L; ++j) {
      const size_t i = size_t(j) * hkv * D;
      K[i] = j == 0 ? 96.f : 0.f;
      V[i] = j == 0 ? 8.f : 0.f;
      kb[i] = e4m3_bits(K[i]);
      vb[i] = e4m3_bits(V[i]);
    }
  }
  if constexpr (!Full && Fp8) {
    if (stale) {
      for (int t = 0; t < T; ++t) {
        auto* q = in.q.data() + size_t(t) * heads * D;
        std::fill_n(q, D, 0);
        q[0] = bf16_bits(1.f);
      }
      const size_t key = size_t(5) * hkv * D;
      K[key] = 96.f;
      V[key] = 8.f;
      kb[key] = e4m3_bits(K[key]);
      vb[key] = e4m3_bits(V[key]);
    }
  }
  for (int t = 0; t < T; t += stride) {
    for (int h = 0; h < heads; ++h) {
      const size_t row = size_t(t) * heads + h;
      for (int d = 0; d < REL; ++d) {
        double dot = 0;
        for (int j = 0; j < D_REL; ++j)
          dot += double(bf16_val(relq[row * D_REL + j])) * rbf(weights[j * REL + d]);
        in.rel[row * REL + d] = bf16_bits(float(dot));
      }
    }
  }

  DeviceArray<Word> k(kb), v(vb);
  DeviceArray<uint16_t> q(in.q), proj(in.proj), rq(relq), packed(D_REL * REL);
  DeviceArray<float> w(weights);
  DeviceArray<int> positions(kpos);
  DeviceArray<int4> bounds((L + 63) / 64);
  DeviceArray<uint16_t> reference(in.q.size()), out(in.q.size());
  pk::AttnParams p;
  p.hkv = hkv, p.T = T, p.pos0 = pos0, p.L = L, p.window = Full ? 0 : W;
  p.k = k.get(), p.v = v.get(), p.kv_fp8 = Fp8, p.v_fp16 = !Fp8;
  p.q = reinterpret_cast<const __nv_bfloat16*>(q.get());
  p.proj = reinterpret_cast<const __nv_bfloat16*>(proj.get()), p.ld = in.tp.projection_rows(true);
  p.out = reinterpret_cast<__nv_bfloat16*>(reference.get());
  const auto* query = reinterpret_cast<const __nv_bfloat16*>(rq.get());
  auto* packed_weights = reinterpret_cast<__nv_bfloat16*>(packed.get());
  pk::pack_rel_proj(w.get(), packed_weights, nullptr);
  if constexpr (Full) {
    DeviceArray<uint16_t> logits(size_t(T) * heads * REL);
    auto* bias = reinterpret_cast<__nv_bfloat16*>(logits.get());
    pk::rel_logits(query, w.get(), T, bias, nullptr, heads);
    p.rel = bias;
    pk::attention(p, nullptr);
    INGINE_TEST_CUDA(cudaDeviceSynchronize());
    p.rel = nullptr;
  } else {
    p.kpos = positions.get(), p.bounds = bounds.get();
    pk::key_tile_bounds(p.kpos, L, bounds.get(), nullptr);
    if constexpr (Fp8) {
      const auto actual = bounds.download();
      for (int j0 = 0; j0 < L; j0 += pk::kAttnKeyTile) {
        int lo = INT_MAX, hi = INT_MIN, valid = 0;
        bool ordered = true;
        for (int j = j0; j < std::min(L, j0 + pk::kAttnKeyTile); ++j) {
          if (kpos[j] < 0) continue;
          lo = std::min(lo, kpos[j]), hi = std::max(hi, kpos[j]);
          ++valid;
          ordered &= int64_t(kpos[j]) == int64_t(kpos[j0]) + j - j0;
        }
        const int4 b = actual[j0 / pk::kAttnKeyTile];
        INGINE_CHECK(b.x == lo && b.y == hi && b.w == (valid > 0));
        INGINE_CHECK(b.z == (valid == pk::kAttnKeyTile ? (ordered ? 2 : 1) : 0));
      }
    }
    p.rel_query = query, p.rel_proj = packed_weights;
    ScopedEnv legacy(Fp8 ? "INGINE_PREFILL_SLIDING_FP8_OPT" : "INGINE_PREFILL_SLIDING_64", "0");
    pk::attention(p, nullptr);
  }
  p.rel_query = query, p.rel_proj = packed_weights;
  p.out = reinterpret_cast<__nv_bfloat16*>(out.get());
  // Exercise the default dispatch on the empty ring and the explicit override on populated rings.
  ScopedEnv sliding("INGINE_PREFILL_SLIDING_64", pos0 == 0 ? nullptr : "1");
  ScopedEnv optimized("INGINE_PREFILL_SLIDING_FP8_OPT", "1");
  pk::attention(p, nullptr);
  INGINE_TEST_CUDA(cudaDeviceSynchronize());
  const auto bits = out.download();
  char name[120];
  std::snprintf(name, sizeof name, "%s BR64 hkv=%d pos0=%d T=%d%s", Full ? "FP8 full" : (Fp8 ? "FP8 sliding" : "sliding"),
                hkv, pos0, T, pattern_name);
  bool ok = check_oracle(name, in, K, V, kpos, p.window, stride, bits, Fp8 ? 64 : 0);
  const auto ref = reference.download();
  const auto mismatch = std::mismatch(bits.begin(), bits.end(), ref.begin());
  if (mismatch.first != bits.end()) {
    std::printf("FAIL %s parity at %zu: got %04x expected %04x\n", name, size_t(mismatch.first - bits.begin()),
                unsigned(*mismatch.first), unsigned(*mismatch.second));
    ok = false;
  }
  return ok;
}

void kv12_case(Rng& rng, int hkv) {
  using namespace ingine::model;
  const TpLayout tp(HK / hkv);
  constexpr int prefix = 37, T = 71, L = prefix + T;
  const int ld = tp.projection_rows(true), q_dim = tp.q_dim_local, kv_dim = tp.kv_dim_local;
  const int k_base = tp.weight_offset(SEG_K), v_base = tp.weight_offset(SEG_V);
  std::vector<std::uint16_t> input(std::size_t(L) * ld);
  for (int t = 0; t < L; ++t) {
    auto* row = input.data() + std::size_t(t) * ld;
    for (int c = 0; c < 2 * q_dim; ++c) row[c] = bf16_bits(float(rng.uniform(-1.0, 1.0)));
    for (int c = 0; c < kv_dim; ++c) {
      // Alternate heads that can pack inline with heads that must use overflow.
      const float value = t % 2 && c % D < 32 ? 0x1p-30f : 1.f;
      row[k_base + c] = bf16_bits(value);
      row[v_base + c] = bf16_bits(c % 2 ? value : -value);
    }
  }
  DeviceArray<std::uint16_t> proj(input), q(L * q_dim), r(L * tp.hq_local * D_REL);
  DeviceArray<std::uint16_t> rel(T * tp.hq_local * REL), ref(T * q_dim), out(T * q_dim);
  DeviceArray<std::uint16_t> k_bf16(L * kv_dim), v_bf16(L * kv_dim);
  DeviceArray<kv12::Head> k(L * hkv), v(L * hkv);
  DeviceArray<kv12::Spill> ks(L * hkv), vs(L * hkv);
  DeviceArray<float> scale(std::vector<float>(q_dim, 1.f)), weights(4 * kv_dim), state(3 * kv_dim);
  pk::AttnPrepParams p;
  p.full = true, p.hkv = hkv, p.ld = ld;
  p.q_scale = p.r_scale = scale.get();
  p.k_w = p.v_w = weights.get();
  p.conv_k = p.conv_v = state.get();
  for (int start : {0, prefix}) {
    p.T = start == 0 ? prefix : T;
    p.pos0 = start;
    p.proj = reinterpret_cast<const __nv_bfloat16*>(proj.get() + start * ld);
    p.q = reinterpret_cast<__nv_bfloat16*>(q.get() + start * q_dim);
    p.rel = reinterpret_cast<__nv_bfloat16*>(r.get() + start * tp.hq_local * D_REL);
    p.out_kv12 = false;
    p.k_out = k_bf16.get() + start * kv_dim;
    p.v_out = v_bf16.get() + start * kv_dim;
    pk::attn_prep(p, nullptr);
    p.out_kv12 = true;
    p.k_out = k.get() + start * hkv;
    p.v_out = v.get() + start * hkv;
    p.k_scale_out = ks.get() + start * hkv;
    p.v_scale_out = vs.get() + start * hkv;
    pk::attn_prep(p, nullptr);
  }
  pk::AttnParams at;
  at.q = p.q, at.proj = p.proj, at.ld = ld, at.hkv = hkv, at.T = T, at.L = L, at.pos0 = prefix;
  at.rel = reinterpret_cast<const __nv_bfloat16*>(rel.get());
  at.k = k_bf16.get(), at.v = v_bf16.get(), at.out = reinterpret_cast<__nv_bfloat16*>(ref.get());
  pk::attention(at, nullptr);
  at.k = k.get(), at.v = v.get(), at.k_scale = ks.get(), at.v_scale = vs.get(), at.kv_kv12 = true;
  at.out = reinterpret_cast<__nv_bfloat16*>(out.get());
  pk::attention(at, nullptr);
  INGINE_TEST_CUDA(cudaDeviceSynchronize());
  for (bool key : {false, true}) {
    const auto bf16 = key ? k_bf16.download() : v_bf16.download();
    const auto heads = key ? k.download() : v.download();
    const auto spills = key ? ks.download() : vs.download();
    for (std::size_t i = 0; i < heads.size(); ++i) {
      INGINE_CHECK((reinterpret_cast<const uint8_t*>(&heads[i])[207] == 0) == (i / hkv % 2 != 0));
      for (int c = 0; c < D / 8; ++c) {
        std::uint32_t restored[4];
        kv12::unpack8(heads[i], spills[i], c, restored);
        INGINE_CHECK(std::memcmp(restored, bf16.data() + i * D + c * 8, sizeof(restored)) == 0);
      }
    }
  }
  INGINE_CHECK(out.download() == ref.download());
}

// Sliding visit: ring state before the chunk (ring_pos per slot), chunk keys, gathered rows.
bool sliding_case(Rng& rng, int pos0, int T, bool stale, int stride) {
  std::vector<float> ringK(size_t(W) * HK * D), ringV(ringK.size());
  std::vector<int64_t> ring_pos(W, -1);
  for (int s = 0; s < W; ++s) make_kv_row(rng, &ringK[size_t(s) * HK * D], &ringV[size_t(s) * HK * D]);
  for (int p = std::max(0, pos0 - W); p < pos0; ++p) ring_pos[p % W] = p;
  if (stale) ring_pos[(pos0 + 5) % W] = pos0 + 5;  // a slot holding a position at/after the chunk start
  std::vector<uint16_t> rk(ringK.size()), rv(ringK.size());
  for (size_t i = 0; i < rk.size(); ++i) rk[i] = bf16_bits(ringK[i]), rv[i] = bf16_bits(ringV[i]);

  const int L = W + T, kpos_rows = (L + 63) / 64 * 64;
  std::vector<float> K(size_t(L) * HK * D), V(K.size());
  std::vector<int> kpos(L);
  for (int i = 0; i < W; ++i) {
    const int slot = (pos0 + i) % W;
    std::copy_n(&ringK[size_t(slot) * HK * D], HK * D, &K[size_t(i) * HK * D]);
    std::copy_n(&ringV[size_t(slot) * HK * D], HK * D, &V[size_t(i) * HK * D]);
    kpos[i] = int(ring_pos[slot]);
  }
  std::vector<uint16_t> rows_k(size_t(L) * HK * D, 0), rows_v(rows_k.size(), 0);
  for (int t = 0; t < T; ++t) {
    float* k = &K[size_t(W + t) * HK * D];
    float* v = &V[size_t(W + t) * HK * D];
    make_kv_row(rng, k, v);
    for (int c = 0; c < HK * D; ++c)
      rows_k[size_t(W + t) * HK * D + c] = bf16_bits(k[c]), rows_v[size_t(W + t) * HK * D + c] = bf16_bits(v[c]);
    kpos[W + t] = pos0 + t;
  }
  DeviceArray<uint16_t> ring_k(rk), ring_v(rv), kr(rows_k), vr(rows_v);
  DeviceArray<int64_t> rpos(ring_pos);
  DeviceArray<int> kp(kpos_rows);
  DeviceArray<int4> bounds(kpos_rows / 64);
  pk::ring_gather(reinterpret_cast<const __nv_bfloat16*>(ring_k.get()),
                  reinterpret_cast<const __nv_bfloat16*>(ring_v.get()), rpos.get(), pos0, T,
                  reinterpret_cast<__nv_bfloat16*>(kr.get()), reinterpret_cast<__nv_bfloat16*>(vr.get()), kp.get(),
                  kpos_rows, nullptr);
  pk::key_tile_bounds(kp.get(), L, bounds.get(), nullptr);
  INGINE_TEST_CUDA(cudaDeviceSynchronize());
  bool ok = true;
  {
    const auto gk = kp.download();
    const auto gr = kr.download();
    size_t bad = 0;
    for (int i = 0; i < kpos_rows; ++i) bad += gk[i] != (i < L ? kpos[i] : -1);
    for (size_t i = 0; i < size_t(W) * HK * D; ++i) bad += gr[i] != bf16_bits(K[i]);
    std::printf("%s ring_gather rows/positions: %zu mismatches\n", bad ? "FAIL" : "PASS", bad);
    ok &= bad == 0;
  }
  const Inputs in = make_inputs(rng, T, pos0);
  char name[96];
  std::snprintf(name, sizeof name, "sliding pos0=%d T=%d%s", pos0, T, stale ? " stale" : "");
  ok &= run_attention(name, in, kr.get(), vr.get(), false, kp.get(), bounds.get(), L, W, K, V, kpos, stride);

  pk::ring_update(reinterpret_cast<const __nv_bfloat16*>(kr.get()), reinterpret_cast<const __nv_bfloat16*>(vr.get()),
                  pos0, T, reinterpret_cast<__nv_bfloat16*>(ring_k.get()),
                  reinterpret_cast<__nv_bfloat16*>(ring_v.get()), rpos.get(), nullptr);
  INGINE_TEST_CUDA(cudaDeviceSynchronize());
  {
    auto exp_pos = ring_pos;
    auto exp_k = rk;
    const int n = std::min(T, W);
    for (int c = T - n; c < T; ++c) {
      const int slot = (pos0 + c) % W;
      exp_pos[slot] = pos0 + c;
      std::copy_n(&rows_k[size_t(W + c) * HK * D], HK * D, &exp_k[size_t(slot) * HK * D]);
    }
    const auto gp = rpos.download();
    const auto gk = ring_k.download();
    size_t bad = 0;
    for (int s = 0; s < W; ++s) bad += gp[s] != exp_pos[s];
    for (size_t i = 0; i < exp_k.size(); ++i) bad += gk[i] != exp_k[i];
    std::printf("%s ring_update: %zu mismatches\n", bad ? "FAIL" : "PASS", bad);
    ok &= bad == 0;
  }
  return ok;
}

}  // namespace

int main() {
  // Parse through the public dispatcher before CUDA initialization, including on CPU-only build hosts.
  constexpr struct { const char* mode; bool valid; } cases[] = {
      {nullptr, true}, {"", true}, {"auto", true}, {"0", true}, {"1", true}, {"2", false}, {"01", false}, {"yes", false}};
  for (const auto& [mode, valid] : cases) {
    ScopedEnv sliding("INGINE_PREFILL_SLIDING_64", "auto");
    ScopedEnv opt("INGINE_PREFILL_SLIDING_FP8_OPT", mode);
    try {
      pk::attention({}, nullptr);
      INGINE_CHECK(false);
    } catch (const std::invalid_argument& e) {
      const std::string_view message(e.what());
      INGINE_CHECK(valid ? message == "prefill attention: missing argument" :
                           message.starts_with("INGINE_PREFILL_SLIDING_FP8_OPT "));
    }
  }
  for (const char* mode : {"0", "1"}) {
    ScopedEnv fp8("INGINE_PREFILL_FP8_ATTN", mode);
    INGINE_CHECK(!pk::full_attn_rel_supported(true, false, false));
  }
  if (skip_without_gpu()) return kSkip;
  Rng rng(1234);
  bool ok = true;
  ok &= full_case(rng, false, 0, 45);
  ok &= full_case(rng, false, 1200, 77);
  ok &= full_case(rng, true, 1200, 77);
  ok &= full_case(rng, true, 3, 130);
  for (int hkv : {HK, HK / 2}) kv12_case(rng, hkv);
  ok &= sliding_case(rng, 0, 50, false, 1);
  ok &= sliding_case(rng, 700, 300, false, 3);
  ok &= sliding_case(rng, 5000, 1100, true, 7);
  {
    ScopedEnv fp8("INGINE_PREFILL_FP8_ATTN", "2");
    INGINE_CHECK(pk::full_attn_rel_supported(true, false, false));
    INGINE_CHECK(!pk::full_attn_rel_supported(false, false, false));
    INGINE_CHECK(!pk::full_attn_rel_supported(true, true, false));
    INGINE_CHECK(!pk::full_attn_rel_supported(true, false, true));
    Rng sliding_rng(4064), parity_rng(4564);
    for (int hkv : {HK, HK / 2}) {
      ok &= tiled_bias_case<true>(rng, hkv, 0, 71, 1);
      ok &= tiled_bias_case<true>(rng, hkv, 1000, 100, 1);
      ok &= tiled_bias_case<true>(rng, hkv, 2048, 129, 8);
      ok &= tiled_bias_case<false>(rng, hkv, 0, 50, 1);
      ok &= tiled_bias_case<false>(rng, hkv, 700, 73, 3);
      ok &= tiled_bias_case<false>(rng, hkv, 5000, 97, 4);
      ok &= tiled_bias_case<false>(rng, hkv, 5000, 1057, 32, RingPattern::Stale);
      ok &= tiled_bias_case<false, true>(sliding_rng, hkv, 0, 50, 1);
      ok &= tiled_bias_case<false, true>(sliding_rng, hkv, 700, 73, 3);
      ok &= tiled_bias_case<false, true>(sliding_rng, hkv, 5000, 97, 4);
      ok &= tiled_bias_case<false, true>(parity_rng, hkv, 5000, 43, 8, RingPattern::Wrapped);
      ok &= tiled_bias_case<false, true>(parity_rng, hkv, 2048, 512, 32);
      ok &= tiled_bias_case<false, true>(parity_rng, hkv, 2048, 43, 8, RingPattern::Shuffled);
      ok &= tiled_bias_case<false, true>(parity_rng, hkv, 131072, 43, 8, RingPattern::MultiSlab);
      ok &= tiled_bias_case<false, true>(sliding_rng, hkv, 5000, 1057, 32, RingPattern::Stale);
    }
  }
  std::printf("%s\n", ok ? "ALL PASS" : "SOME FAILED");
  return ok ? 0 : 1;
}
