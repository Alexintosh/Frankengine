// Prefill MoE against FP64 oracles: router top-8 and weights, expert-sorted pair lists and tiles, grouped
// gate/up and down GEMMs over NVFP4 and MXFP8 experts (decoded as model.decode_experts), slot-ordered combine.
// Only the first kAlloc experts hold weights; the router bias steers every token to them (several tiles per
// expert, partial tiles).
#include "common/scoped_env.h"
#include "kernels/prefill/prefill.h"
#include "prefill/prefill_test.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <type_traits>
#include <vector>

using namespace ingine::test;
using namespace ingine::test::prefill;
namespace pk = ingine::kernels::prefill;

namespace {

constexpr int H = 2304, I = 1152, E = 128, TOPK = 8;
constexpr int kAlloc = 10;
constexpr float kE2M1[16] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f, -0.f, -.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};

struct Mat {  // one expert-stacked matrix [kAlloc, rows, cols] in checkpoint encoding
  int fmt, rows, cols;
  std::vector<uint8_t> codes, scales;
  std::vector<float> factor;
  std::vector<float> dec;  // decoded BF16 values [kAlloc, rows, cols]
  float value(int e, int r, int k) const { return dec[(size_t(e) * rows + r) * cols + k]; }
  void decode() {
    float e4[256];
    for (int c = 0; c < 256; ++c) e4[c] = e4m3_to_float(uint8_t(c));
    dec.resize(size_t(kAlloc) * rows * cols);
    for (int e = 0; e < kAlloc; ++e)
      for (int r = 0; r < rows; ++r)
        for (int k = 0; k < cols; ++k) {
          float v;
          if (fmt == 0) {
            const uint8_t b = codes[(size_t(e) * rows + r) * (cols / 2) + k / 2];
            const float s = e4[scales[(size_t(e) * rows + r) * (cols / 16) + k / 16]];
            v = rbf((kE2M1[(k & 1) ? b >> 4 : b & 0xf] * s) * factor[e]);
          } else {
            const float c = e4[codes[(size_t(e) * rows + r) * cols + k]];
            const int s = scales[(size_t(e) * rows + r) * (cols / 32) + k / 32];
            v = rbf(c * std::ldexp(1.f, s - 127));
          }
          dec[(size_t(e) * rows + r) * cols + k] = v;
        }
  }
};

Mat make_mat(Rng& rng, int fmt, int rows, int cols) {
  Mat m{fmt, rows, cols, {}, {}, {}, {}};
  if (fmt == 0) {
    m.codes.resize(size_t(kAlloc) * rows * cols / 2);
    for (auto& b : m.codes) b = uint8_t(rng.next());
    m.scales.resize(size_t(kAlloc) * rows * cols / 16);
    for (auto& s : m.scales) s = uint8_t(((5 + rng.next() % 4) << 3) | (rng.next() & 7));  // 2^-2 .. 2^2
    m.factor.resize(E, 0.f);
    for (int e = 0; e < kAlloc; ++e) m.factor[e] = float(rng.uniform(0.01, 0.03));
  } else {
    m.codes.resize(size_t(kAlloc) * rows * cols);
    for (auto& b : m.codes) b = uint8_t((rng.next() & 0x80) | ((1 + rng.next() % 9) << 3) | (rng.next() & 7));
    m.scales.resize(size_t(kAlloc) * rows * cols / 32);
    for (auto& s : m.scales) s = uint8_t(127 - 6 + int(rng.uniform(0, 3)));
  }
  m.decode();
  return m;
}

double act_ref(double g, double u) {
  g = rbf(g), u = rbf(u);
  return std::tanh(g / 4) * 4 * (1 / (1 + std::exp(-g))) * std::tanh(u / 25) * 25;
}

// Compare the scatter against the materialized down and ordered combine from the same backend.
bool check_scatter(const pk::MoeExperts& ex, const __nv_bfloat16* input, int T, const pk::MoeWork& wk,
                   const DeviceArray<float>& weights, const std::vector<float>& wts,
                   const std::vector<uint16_t>& down, DeviceArray<uint16_t>& out) {
  const auto reference = out.download();
  DeviceArray<float> acc(size_t(T) * H);
  INGINE_TEST_CUDA(cudaMemset(acc.get(), 0xff, acc.count * sizeof(float)));
  INGINE_TEST_CUDA(cudaMemset(out.get(), 0xff, out.count * sizeof(uint16_t)));
  pk::moe_down_combine(ex, input, T, wk, weights.get(), acc.get(),
                       reinterpret_cast<__nv_bfloat16*>(out.get()), nullptr);
  const auto combined = out.download();
  const auto sums = acc.download();
  size_t bad = 0;
  for (int t = 0; t < T; ++t) {
    for (int c = 0; c < H; ++c) {
      const size_t i = size_t(t) * H + c;
      double exact = 0, magnitude = 0;
      for (int k = 0; k < TOPK; ++k) {
        const int dst = t * TOPK + k;
        const float product = bf16_val(down[size_t(dst) * H + c]) * wts[dst];
        exact += product;
        magnitude += std::fabs(product);
      }
      // Seven FP32 adds in any order. Near zero cancellation can span several BF16 ULPs.
      const double limit = TOPK * 0.5 * std::numeric_limits<float>::epsilon() * magnitude;
      const float expected = bf16_val(reference[i]);
      const bool adjacent = std::signbit(sums[i]) == std::signbit(expected) &&
                            std::abs(int(combined[i]) - int(reference[i])) <= 1;
      if (!(std::fabs(sums[i] - exact) <= limit) || combined[i] != bf16_bits(sums[i]) ||
          (!adjacent && !(std::fabs(sums[i] - expected) <= 1e-4f))) ++bad;
    }
  }
  std::printf("%s scatter down + combine: %zu / %zu outside tolerance\n",
              bad ? "FAIL" : "PASS", bad, reference.size());
  return bad == 0;
}

// Compare swizzled native tiles against an unswizzled 32-row materialized GEMM.
// Each token visits one expert eight times with positive, unequal routing weights.
// Its terms have the same sign, so cancellation cannot obscure a strict BF16 ULP check.
bool check_grouped_tiles(pk::MoeExperts ex, int T, const __nv_bfloat16* x, pk::MoeWork w,
                         const DeviceArray<float>& weights, const std::vector<float>& wts) {
  const bool partial = ex.inter == I / 2;
  const int candidate_rows = T >= 2048 ? 256 : 128;
  const int pairs = T * TOPK;
  const size_t elems = size_t(pairs) * H;
  std::vector<int> token, dst;
  std::vector<int4> small, large;
  constexpr int lengths[] = {1, 17, 33, 49, 65, 81, 97, 113, 128};
  for (int e = 0; e < 2; ++e) {
    int begin = int(token.size());
    for (int slot = 0; slot < TOPK; ++slot) {
      for (int t = e; t < T; t += 2) {
        token.push_back(t);
        dst.push_back(t * TOPK + slot);
      }
    }
    for (int j = 0; begin < int(token.size()); ++j) {
      const int rows = candidate_rows == 256 ? 256 : lengths[j % std::size(lengths)];
      const int n = std::min(rows, int(token.size()) - begin);
      large.push_back(make_int4(e, begin, n, 0));
      for (int r = 0; r < n; r += 32) small.push_back(make_int4(e, begin + r, std::min(32, n - r), 0));
      begin += n;
    }
  }
  DeviceArray<int> d_token(token), d_dst(dst), nt(1);
  DeviceArray<int4> tiles(small.size());
  w.pair_token = d_token.get();
  w.pair_dst = d_dst.get();
  w.tiles = tiles.get();
  w.tiles_n = nt.get();
  w.force_native = true;
  auto layout = [&](int rows, const std::vector<int4>& list) {
    INGINE_CHECK(int(list.size()) <= pk::moe_max_tiles(T, rows));
    tiles.upload(list);
    nt.upload({int(list.size())});
    w.tile_rows = rows;
  };

  ScopedEnv legacy("INGINE_PREFILL_MOE_GROUP_T", "0");
  layout(32, small);
  auto reference = w;
  // A word-aligned slice selects scalar NVFP4 loads for an independent scale reference.
  if (ex.fmt == 0) reference.a_scales += 4;
  DeviceArray<uint16_t> act(size_t(pairs) * ex.inter), out(size_t(T) * H);
  auto* a = reinterpret_cast<__nv_bfloat16*>(act.get());
  auto* o = reinterpret_cast<__nv_bfloat16*>(out.get());
  pk::moe_gate_up(ex, x, T, reference, a, nullptr);
  const auto reference_act = act.download();
  auto check_groups = [&]<typename D>(DeviceArray<D>& down, const std::vector<D>& expected) {
    layout(candidate_rows, large);
    bool ok = true;
    for (const char* gt : {"0", "1", "3", "8", "auto"}) {
      ScopedEnv group("INGINE_PREFILL_MOE_GROUP_T", gt);
      INGINE_TEST_CUDA(cudaMemset(a, 0xff, act.count * sizeof(uint16_t)));
      INGINE_TEST_CUDA(cudaMemset(down.get(), 0xff, elems * sizeof(D)));
      pk::moe_gate_up(ex, x, T, w, a, nullptr);
      if constexpr (std::is_same_v<D, float>)
        pk::moe_down_partial(ex, a, T, w, down.get(), nullptr);
      else
        pk::moe_down(ex, a, T, w, reinterpret_cast<__nv_bfloat16*>(down.get()), nullptr);
      const bool up_ok = act.download() == reference_act;
      const auto got = down.download();
      const bool down_ok = std::memcmp(got.data(), expected.data(), elems * sizeof(D)) == 0;
      std::printf("%s native swizzle fmt=%d I=%d T=%d TM=%d GROUP_T=%s up=%d down=%d\n",
                  up_ok && down_ok ? "PASS" : "FAIL", ex.fmt, ex.inter, T, candidate_rows, gt, up_ok, down_ok);
      ok &= up_ok && down_ok;
    }
    return ok;
  };
  std::vector<float> terms;
  bool ok;
  if (partial) {
    DeviceArray<float> down(elems);
    pk::moe_down_partial(ex, a, T, reference, down.get(), nullptr);
    pk::moe_combine_partial(down.get(), weights.get(), T, nullptr, o, nullptr);
    terms = down.download();
    ok = check_groups(down, terms);
  } else {
    DeviceArray<uint16_t> down(elems);
    auto* d = reinterpret_cast<__nv_bfloat16*>(down.get());
    pk::moe_down(ex, a, T, reference, d, nullptr);
    pk::moe_combine(d, weights.get(), T, o, nullptr);
    const auto bits = down.download();
    ok = check_groups(down, bits);
    if (candidate_rows == 128) {
      terms.resize(elems);
      std::transform(bits.begin(), bits.end(), terms.begin(), bf16_val);
    }
  }
  // The combine-group sweep uses the variable-length 128-row fixture.
  if (candidate_rows != 128) return ok;
  const auto reference_out = out.download();
  std::vector<double> exact(out.count), magnitude(out.count);
  for (int p = 0; p < pairs; ++p) {
    for (int c = 0; c < H; ++c) {
      const size_t i = size_t(p / TOPK) * H + c;
      const float product = terms[size_t(p) * H + c] * wts[p];
      exact[i] += product;
      magnitude[i] += std::fabs(product);
    }
  }

  DeviceArray<float> acc(out.count);
  for (const char* gn : {"0", "1", "3", "4", "5", "18", "auto"}) {
    ScopedEnv group("INGINE_PREFILL_MOE_COMBINE_GN", gn);
    INGINE_TEST_CUDA(cudaMemset(acc.get(), 0xff, acc.count * sizeof(float)));
    INGINE_TEST_CUDA(cudaMemset(o, 0xff, out.count * sizeof(uint16_t)));
    if (partial) pk::moe_down_partial_combine(ex, a, T, w, weights.get(), acc.get(), o, nullptr);
    else pk::moe_down_combine(ex, a, T, w, weights.get(), acc.get(), o, nullptr);
    const auto sums = acc.download();
    const auto bits = out.download();
    size_t bad = 0;
    for (size_t i = 0; i < sums.size(); ++i) {
      const double bound = TOPK * 0.5 * std::numeric_limits<float>::epsilon() * magnitude[i];
      const auto rank = [](uint16_t b) { return b & 0x8000 ? -int(b & 0x7fff) : int(b); };
      if (!(std::fabs(sums[i] - exact[i]) <= bound) || bits[i] != bf16_bits(sums[i]) ||
          std::abs(rank(bits[i]) - rank(reference_out[i])) > 1) ++bad;
    }
    std::printf("%s grouped combine fmt=%d I=%d T=%d GN=%s: %zu outside tolerance\n",
                bad ? "FAIL" : "PASS", ex.fmt, ex.inter, T, gn, bad);
    ok &= bad == 0;
  }
  return ok;
}

// Each expert has T rows, so T=257 gives every tile size a one-row tail. Two
// nonzero weights per token make the scatter sum bit-exact in either atomic order.
bool check_nvfp4_quant(pk::MoeExperts ex, int T, const std::vector<uint16_t>& x) {
  ScopedEnv master("INGINE_PREFILL_FUSED_ACT_QUANT", "1");
  const size_t pairs = size_t(T) * TOPK;
  const bool partial = ex.inter == I / 2;
  std::vector<int> idx(pairs), counts(E);
  std::vector<float> weights(pairs);
  for (int t = 0; t < T; ++t) {
    for (int k = 0; k < TOPK; ++k) {
      const int expert = (t + k) % TOPK;
      idx[t * TOPK + k] = expert;
      ++counts[expert];
    }
    weights[t * TOPK] = 0.375f;
    weights[t * TOPK + 3] = 0.625f;
  }
  std::vector<uint16_t> tokens(x.begin(), x.begin() + size_t(T) * H);
  if (T > 1) std::fill_n(tokens.begin(), H, 0);  // exercise rfac == 0

  DeviceArray<int> d_idx(idx), d_counts(counts), nt(1), token(pairs), dst(pairs);
  DeviceArray<int4> tiles(pk::moe_max_tiles(T, 32));
  DeviceArray<float> d_weights(weights), acc(size_t(T) * H), factors(pairs);
  DeviceArray<uint8_t> codes(std::max(size_t(T) * H, pairs * ex.inter));
  DeviceArray<uint8_t> scales(std::max(size_t(T) * (H / 16), pairs * (ex.inter / 16)));
  DeviceArray<uint16_t> d_x(tokens), act(pairs * ex.inter + 8), out(size_t(T) * H);
  DeviceArray<uint8_t> down(pairs * H * (partial ? sizeof(float) : sizeof(uint16_t)));
  pk::MoeWork w{d_counts.get(), nt.get(), tiles.get(), token.get(), dst.get(),
                codes.get(), scales.get(), factors.get()};
  w.force_native = true;
  const auto* xb = reinterpret_cast<const __nv_bfloat16*>(d_x.get());
  auto* ob = reinterpret_cast<__nv_bfloat16*>(out.get());
  auto run_down = [&](const __nv_bfloat16* input) {
    if (partial)
      pk::moe_down_partial(ex, input, T, w, reinterpret_cast<float*>(down.get()), nullptr);
    else
      pk::moe_down(ex, input, T, w, reinterpret_cast<__nv_bfloat16*>(down.get()), nullptr);
  };
  auto run_combine = [&](const __nv_bfloat16* input) {
    if (partial)
      pk::moe_down_partial_combine(ex, input, T, w, d_weights.get(), acc.get(), ob, nullptr);
    else
      pk::moe_down_combine(ex, input, T, w, d_weights.get(), acc.get(), ob, nullptr);
  };
  auto* ab = reinterpret_cast<__nv_bfloat16*>(act.get());
  bool ok = true;
  for (int rows : {32, 128, 256}) {
    w.tile_rows = rows;
    pk::moe_route(d_idx.get(), T, w, nullptr);
    ScopedEnv legacy("INGINE_PREFILL_FUSED_NVFP4_QUANT", "0");
    const auto* input = pk::moe_gate_up_for_down(ex, xb, T, w, ab, nullptr);
    if (input != ab) return false;
    run_down(input);
    auto ref_codes = codes.download();
    ref_codes.resize(pairs * (ex.inter / 2));  // upper bytes hold token input and counters when fused
    const auto ref_scales = scales.download();
    const auto ref_factors = factors.download();
    const auto ref_down = down.download();
    run_combine(input);
    const auto ref_out = out.download();
    const auto ref_acc = acc.download();
    for (const char* discard : {"0", "1", "auto"}) {
      // Use the 16-byte-aligned slice to also cover automatic suppression of unaligned discards.
      const bool sliced = std::strcmp(discard, "auto") == 0;
      ScopedEnv fused("INGINE_PREFILL_FUSED_NVFP4_QUANT", sliced ? "auto" : "1");
      ScopedEnv discard_env("INGINE_PREFILL_MOE_DISCARD_L2", discard);
      INGINE_TEST_CUDA(cudaMemset(codes.get(), 0xa5, codes.count));
      INGINE_TEST_CUDA(cudaMemset(scales.get(), 0xa5, scales.count));
      INGINE_TEST_CUDA(cudaMemset(factors.get(), 0xa5, factors.count * sizeof(float)));
      INGINE_TEST_CUDA(cudaMemset(act.get(), 0xa5, act.count * sizeof(uint16_t)));
      input = pk::moe_gate_up_for_down(ex, xb, T, w, ab + (sliced ? 8 : 0), nullptr);
      if (input != nullptr) return false;
      const auto packed = codes.download();
      const auto fac = factors.download();
      const bool quant_ok = std::equal(ref_codes.begin(), ref_codes.end(), packed.begin()) &&
          scales.download() == ref_scales && std::memcmp(fac.data(), ref_factors.data(), pairs * sizeof(float)) == 0;
      INGINE_TEST_CUDA(cudaMemset(down.get(), 0xa5, down.count));
      INGINE_TEST_CUDA(cudaMemset(out.get(), 0xa5, out.count * sizeof(uint16_t)));
      run_down(input);
      run_combine(input);
      const auto sums = acc.download();
      const bool down_ok = down.download() == ref_down;
      const bool combine_ok = out.download() == ref_out &&
          std::memcmp(sums.data(), ref_acc.data(), sums.size() * sizeof(float)) == 0;
      std::printf("%s NVFP4 I=%d T=%d TM=%d discard=%s quant=%d down=%d combine=%d\n",
                  quant_ok && down_ok && combine_ok ? "PASS" : "FAIL", ex.inter, T, rows, discard,
                  quant_ok, down_ok, combine_ok);
      ok &= quant_ok && down_ok && combine_ok;
    }
  }
  return ok;
}

bool run(Rng& rng, int fmt, int T) {
  std::printf("-- %s, T=%d\n", fmt == 0 ? "NVFP4" : "MXFP8", T);
  const Mat w13 = make_mat(rng, fmt, 2 * I, H), w2 = make_mat(rng, fmt, H, I);
  std::vector<float> logits(size_t(T) * E), bias(E);
  for (auto& x : logits) x = float(rng.normal() * 2);
  for (int e = 0; e < E; ++e) bias[e] = e < kAlloc ? float(rng.uniform(-0.1, 0.1)) : -1e30f;
  std::vector<uint16_t> x(size_t(T) * H);
  for (auto& v : x) v = bf16_bits(float(rng.normal()));

  DeviceArray<float> d_logits(logits), d_bias(bias), d_wts(size_t(T) * TOPK);
  DeviceArray<int> d_idx(size_t(T) * TOPK), counts(E), cursors(E), tiles_n(1), pair_token(size_t(T) * TOPK),
      pair_dst(size_t(T) * TOPK);
  DeviceArray<int4> tiles(pk::moe_tiles_capacity(T));
  DeviceArray<uint8_t> c13(w13.codes), s13(w13.scales), c2(w2.codes), s2(w2.scales);
  DeviceArray<float> f13(fmt == 0 ? w13.factor : std::vector<float>(1)), f2(fmt == 0 ? w2.factor : std::vector<float>(1));
  DeviceArray<uint16_t> d_x(x), act(size_t(T) * TOPK * I), down(size_t(T) * TOPK * H), out(size_t(T) * H);
  pk::MoeWork wk{counts.get(), tiles_n.get(), tiles.get(), pair_token.get(), pair_dst.get()};
  wk.cursors = cursors.get();
  pk::MoeExperts ex{fmt, c13.get(), s13.get(), fmt == 0 ? f13.get() : nullptr, c2.get(), s2.get(),
                    fmt == 0 ? f2.get() : nullptr};

  pk::moe_topk(d_logits.get(), d_bias.get(), T, d_idx.get(), d_wts.get(), counts.get(), nullptr);
  pk::moe_route(d_idx.get(), T, wk, nullptr);
  pk::moe_gate_up(ex, reinterpret_cast<const __nv_bfloat16*>(d_x.get()), T, wk,
                  reinterpret_cast<__nv_bfloat16*>(act.get()), nullptr);
  pk::moe_down(ex, reinterpret_cast<const __nv_bfloat16*>(act.get()), T, wk,
               reinterpret_cast<__nv_bfloat16*>(down.get()), nullptr);
  pk::moe_combine(reinterpret_cast<const __nv_bfloat16*>(down.get()), d_wts.get(), T,
                  reinterpret_cast<__nv_bfloat16*>(out.get()), nullptr);
  INGINE_TEST_CUDA(cudaDeviceSynchronize());
  bool ok = true;

  // router
  const auto idx = d_idx.download();
  const auto wts = d_wts.download();
  {
    size_t bad = 0;
    double max_rel = 0;
    for (int t = 0; t < T; ++t) {
      std::vector<int> order(E);
      std::iota(order.begin(), order.end(), 0);
      std::vector<double> s(E);
      for (int e = 0; e < E; ++e) s[e] = 1 / (1 + std::exp(-double(logits[size_t(t) * E + e])));
      std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return s[a] + bias[a] > s[b] + bias[b]; });
      double sum = 0;
      for (int k = 0; k < TOPK; ++k) sum += s[order[k]];
      for (int k = 0; k < TOPK; ++k) {
        bad += idx[size_t(t) * TOPK + k] != order[k];
        const double ref = s[order[k]] / (sum + 1e-20) * 8;
        max_rel = std::max(max_rel, std::fabs(wts[size_t(t) * TOPK + k] - ref) / ref);
      }
    }
    const bool pass = bad == 0 && max_rel < 1e-5;
    std::printf("%s topk: %zu index mismatches, max rel weight error %.2e\n", pass ? "PASS" : "FAIL", bad, max_rel);
    ok &= pass;
  }
  // routing
  const auto ptok = pair_token.download();
  const auto pdst = pair_dst.download();
  {
    const int nt = tiles_n.download()[0];
    const auto tl = tiles.download();
    std::vector<int> seen(size_t(T) * TOPK, 0);
    size_t bad = 0;
    int covered = 0;
    for (int i = 0; i < nt; ++i) {
      const int4 tile = tl[i];
      covered += tile.z;
      bad += tile.z <= 0 || tile.z > pk::moe_tile_rows(T);
      for (int r = 0; r < tile.z; ++r) {
        const int pp = tile.y + r, dst = pdst[pp];
        bad += dst / TOPK != ptok[pp] || idx[dst] != tile.x;
        ++seen[dst];
      }
    }
    for (int v : seen) bad += v != 1;
    bad += covered != T * TOPK;
    std::printf("%s route: %d tiles, %zu inconsistencies\n", bad ? "FAIL" : "PASS", nt, bad);
    ok &= bad == 0;
  }
  // gate/up and down on a subset of tokens; each stage from the GPU's input to it
  const auto act_g = act.download();
  const auto down_g = down.download();
  std::vector<int> pos_of(size_t(T) * TOPK);
  for (int pp = 0; pp < T * TOPK; ++pp) pos_of[pdst[pp]] = pp;
  {
    // allowances: FP32 accumulation (1e-6 of the sum of |terms|) and, for gate/up, a flip of the BF16 rounding of
    // g or u propagated through the activation; then one BF16 rounding of the output (rel 4e-3)
    std::vector<float> got_a, got_d;
    std::vector<double> ref_a, ref_d, abs_a, abs_d;
    auto act_raw = [](double g, double u) {
      return std::tanh(g / 4) * 4 * (1 / (1 + std::exp(-g))) * std::tanh(u / 25) * 25;
    };
    // Bound the CPU dot-product oracle for long chunks and include the last token.
    const int step = T >= 2048 ? 63 : 7;
    for (int sample = 0; sample <= (T - 1 + step - 1) / step; ++sample) {
      const int t = std::min(sample * step, T - 1);
      for (int k = 0; k < TOPK; ++k) {
        const int dst = t * TOPK + k, e = idx[dst], pp = pos_of[dst];
        for (int i = 0; i < I; i += 5) {
          double g = 0, u = 0, sg = 0, su = 0;
          for (int c = 0; c < H; ++c) {
            const double xv = bf16_val(x[size_t(t) * H + c]);
            const double tg = w13.value(e, 2 * i, c) * xv, tu = w13.value(e, 2 * i + 1, c) * xv;
            g += tg, u += tu, sg += std::fabs(tg), su += std::fabs(tu);
          }
          const double a = act_ref(g, u);
          const double gr = rbf(g), ur = rbf(u);
          const double dg = 1e-6 * sg + std::ldexp(std::fabs(gr), -7), du = 1e-6 * su + std::ldexp(std::fabs(ur), -7);
          abs_a.push_back(std::max(std::fabs(act_raw(gr + dg, ur) - a), std::fabs(act_raw(gr - dg, ur) - a)) +
                          std::max(std::fabs(act_raw(gr, ur + du) - a), std::fabs(act_raw(gr, ur - du) - a)) + 1e-30);
          ref_a.push_back(a);
          got_a.push_back(bf16_val(act_g[size_t(pp) * I + i]));
        }
        for (int n = 0; n < H; n += 9) {
          double acc = 0, s = 0;
          for (int c = 0; c < I; ++c) {
            const double term = w2.value(e, n, c) * double(bf16_val(act_g[size_t(pp) * I + c]));
            acc += term, s += std::fabs(term);
          }
          ref_d.push_back(acc);
          abs_d.push_back(1e-6 * s);
          got_d.push_back(bf16_val(down_g[size_t(dst) * H + n]));
        }
      }
    }
    ok &= check_close("gate_up", got_a, ref_a, 4e-3, abs_a);
    ok &= check_close("down", got_d, ref_d, 4e-3, abs_d);
  }
  {
    const auto out_g = out.download();
    std::vector<float> got;
    std::vector<double> ref;
    for (int t = 0; t < T; ++t)
      for (int c = 0; c < H; ++c) {
        float acc = 0.f;
        for (int k = 0; k < TOPK; ++k) {
          const float p = bf16_val(down_g[(size_t(t) * TOPK + k) * H + c]) * wts[size_t(t) * TOPK + k];
          acc = k == 0 ? p : acc + p;
        }
        ref.push_back(rbf(acc));
        got.push_back(bf16_val(out_g[size_t(t) * H + c]));
      }
    ok &= check_close("combine (exact)", got, ref, 0.0, 0.0);
  }
  // Compare against the materialized path on the same device (including native
  // activation quantization), independently of the looser FP64 weight oracle.
  if (fmt == 0 && T == 700) {
    for (int width : {I, I / 2}) {
      auto shard = ex;
      shard.inter = width;
      for (int tokens : {1, 64, 257}) ok &= check_nvfp4_quant(shard, tokens, x);
    }
  }
  if (T >= 700) {
    ok &= check_scatter(ex, reinterpret_cast<const __nv_bfloat16*>(act.get()), T, wk, d_wts, wts, down_g, out);
    const size_t pairs = size_t(T) * TOPK;
    DeviceArray<uint8_t> codes(pairs * I), scales(pairs * (I / 16) + 4);  // room for the word-aligned reference slice
    DeviceArray<float> factors(pairs);
    wk.a_codes = codes.get();
    wk.a_scales = scales.get();
    wk.a_factors = factors.get();
    auto* xbf = reinterpret_cast<__nv_bfloat16*>(d_x.get());
    auto* abf = reinterpret_cast<__nv_bfloat16*>(act.get());
    auto* dbf = reinterpret_cast<__nv_bfloat16*>(down.get());
    auto* obf = reinterpret_cast<__nv_bfloat16*>(out.get());
    for (int width : {I, I / 2}) {
      auto shard = ex;
      shard.inter = width;
      if (T == 700) ok &= check_grouped_tiles(shard, 9, xbf, wk, d_wts, wts);
      ok &= check_grouped_tiles(shard, T, xbf, wk, d_wts, wts);
    }
    pk::moe_gate_up(ex, xbf, T, wk, abf, nullptr);
    pk::moe_down(ex, abf, T, wk, dbf, nullptr);
    pk::moe_combine(dbf, d_wts.get(), T, obf, nullptr);
    const auto materialized = down.download();
    if (T == 2053) {
      // Recompute a second-half row and a partial-tile tail as independent one-token GEMMs.
      // This catches an indexing error shared by the fused and materialized large-tile kernels.
      const auto tile_list = tiles.download();
      const auto end = tile_list.begin() + tiles_n.download()[0];
      const int tm = pk::moe_tile_rows(T);
      const auto full = std::find_if(tile_list.begin(), end, [tm](int4 tile) { return tile.z == tm; });
      const auto tail = std::find_if(tile_list.begin(), end, [tm](int4 tile) { return tile.z < tm; });
      if (full == end || tail == end) return false;
      DeviceArray<int> one_idx(TOPK), one_counts(E), one_nt(1), one_token(TOPK), one_dst(TOPK);
      DeviceArray<int4> one_tiles(pk::moe_tiles_capacity(1));
      DeviceArray<float> one_wts(TOPK);
      DeviceArray<uint16_t> one_act(TOPK * I), one_down(TOPK * H);
      pk::MoeWork one{one_counts.get(), one_nt.get(), one_tiles.get(), one_token.get(), one_dst.get(),
                      wk.a_codes, wk.a_scales, wk.a_factors};
      for (int pair : {full->y + tm / 2, tail->y + tail->z - 1}) {
        const int t = ptok[pair];
        INGINE_TEST_CUDA(cudaMemset(one_counts.get(), 0, E * sizeof(int)));
        pk::moe_topk(d_logits.get() + size_t(t) * E, d_bias.get(), 1, one_idx.get(), one_wts.get(),
                     one_counts.get(), nullptr);
        pk::moe_route(one_idx.get(), 1, one, nullptr);
        auto* a = reinterpret_cast<__nv_bfloat16*>(one_act.get());
        pk::moe_gate_up(ex, xbf + size_t(t) * H, 1, one, a, nullptr);
        pk::moe_down(ex, a, 1, one, reinterpret_cast<__nv_bfloat16*>(one_down.get()), nullptr);
        const auto ids = one_idx.download();
        const auto result = one_down.download();
        const bool match = std::equal(ids.begin(), ids.end(), idx.begin() + size_t(t) * TOPK) &&
            std::equal(result.begin(), result.end(), materialized.begin() + size_t(t) * TOPK * H);
        std::printf("%s one-token reference for routed token %d\n", match ? "PASS" : "FAIL", t);
        ok &= match;
      }
    }
    const auto* input = pk::moe_gate_up_for_down(ex, xbf, T, wk, abf, nullptr);
    ok &= check_scatter(ex, input, T, wk, d_wts, wts, materialized, out);

    // Treat the prefix of the random weight storage as a compact TP shard.
    // Compare FP32 partials before either wire format narrows or reduces them.
    if (fmt == 1 || T >= 2048) {
      ex.inter = I / 2;
      DeviceArray<float> partial_down(pairs * H);
      pk::moe_gate_up(ex, xbf, T, wk, abf, nullptr);
      pk::moe_down_partial(ex, abf, T, wk, partial_down.get(), nullptr);
      const auto expected = partial_down.download();
      const auto expected_codes = codes.download();
      const auto expected_scales = scales.download();
      INGINE_TEST_CUDA(cudaMemset(codes.get(), 0xa5, codes.count));
      INGINE_TEST_CUDA(cudaMemset(scales.get(), 0xa5, scales.count));
      input = pk::moe_gate_up_for_down(ex, xbf, T, wk, abf, nullptr);
      const char* fuse = std::getenv("INGINE_PREFILL_FUSED_ACT_QUANT");
      const char* mma = std::getenv("INGINE_PREFILL_MMA");
      const bool native_mx = !mma || (std::strcmp(mma, "bf16") != 0 && std::strcmp(mma, "nvfp4") != 0);
      const char* nv_fuse = std::getenv("INGINE_PREFILL_FUSED_NVFP4_QUANT");
      const bool native_nv = !mma || (std::strcmp(mma, "bf16") != 0 && std::strcmp(mma, "mxfp8") != 0);
      const bool expect_packed = (!fuse || !*fuse || std::strtol(fuse, nullptr, 10) != 0) &&
          (fmt == 1 ? native_mx : native_nv && (!nv_fuse || std::strcmp(nv_fuse, "0") != 0));
      ok &= (input == nullptr) == expect_packed;
      if (!input && fmt == 1) {
        const auto got_codes = codes.download();
        const auto got_scales = scales.download();
        const int blocks = ex.inter / 32, stride = (blocks + 3) / 4 * 4;
        bool packed = std::equal(expected_codes.begin(), expected_codes.begin() + pairs * ex.inter, got_codes.begin());
        for (size_t row = 0; row < pairs; ++row)
          packed &= std::memcmp(expected_scales.data() + row * stride, got_scales.data() + row * stride, blocks) == 0;
        std::printf("%s TP shard MXFP8 codes and active scales\n", packed ? "PASS" : "FAIL");
        ok &= packed;
      }
      INGINE_TEST_CUDA(cudaMemset(partial_down.get(), 0xff, partial_down.count * sizeof(float)));
      pk::moe_down_partial(ex, input, T, wk, partial_down.get(), nullptr);
      const auto got = partial_down.download();
      const bool exact = std::memcmp(expected.data(), got.data(), expected.size() * sizeof(float)) == 0;
      std::printf("%s TP shard down (all FP32 bits)\n", exact ? "PASS" : "FAIL");
      ok &= exact;

      // Verify TP=2 fused partial combine (both FP32 wire and BF16 wire) against moe_down_partial + moe_combine_partial.
      DeviceArray<float> ref_f32(size_t(T) * H), got_f32(size_t(T) * H);
      DeviceArray<uint16_t> ref_bf16(size_t(T) * H), got_bf16(size_t(T) * H);
      pk::moe_combine_partial(partial_down.get(), d_wts.get(), T, ref_f32.get(), nullptr, nullptr);
      pk::moe_combine_partial(partial_down.get(), d_wts.get(), T, nullptr,
                              reinterpret_cast<__nv_bfloat16*>(ref_bf16.get()), nullptr);
      INGINE_TEST_CUDA(cudaMemset(got_f32.get(), 0xff, got_f32.count * sizeof(float)));
      pk::moe_down_partial_combine(ex, input, T, wk, d_wts.get(), got_f32.get(), nullptr, nullptr);
      const auto rf32 = ref_f32.download();
      const auto gf32 = got_f32.download();
      INGINE_TEST_CUDA(cudaMemset(got_f32.get(), 0xff, got_f32.count * sizeof(float)));
      INGINE_TEST_CUDA(cudaMemset(got_bf16.get(), 0xff, got_bf16.count * sizeof(uint16_t)));
      pk::moe_down_partial_combine(ex, input, T, wk, d_wts.get(), got_f32.get(),
                                   reinterpret_cast<__nv_bfloat16*>(got_bf16.get()), nullptr);
      const auto rbf16 = ref_bf16.download();
      const auto gbf16 = got_bf16.download();
      const auto gf32_b = got_f32.download();
      size_t bad_f32 = 0, bad_bf16 = 0;
      for (int t = 0; t < T; ++t) {
        for (int c = 0; c < H; ++c) {
          const size_t i = size_t(t) * H + c;
          double exact_sum = 0, mag = 0;
          for (int k = 0; k < TOPK; ++k) {
            const int dst = t * TOPK + k;
            const float prod = got[size_t(dst) * H + c] * wts[dst];
            exact_sum += prod;
            mag += std::fabs(prod);
          }
          const double limit = TOPK * 0.5 * std::numeric_limits<float>::epsilon() * mag;
          if (!(std::fabs(gf32[i] - exact_sum) <= limit)) ++bad_f32;
          if (!(std::fabs(gf32_b[i] - exact_sum) <= limit) || gbf16[i] != bf16_bits(gf32_b[i])) ++bad_bf16;
          const float ref_v = bf16_val(rbf16[i]);
          const bool adj = std::signbit(gf32_b[i]) == std::signbit(ref_v) &&
                           std::abs(int(gbf16[i]) - int(rbf16[i])) <= 1;
          if (!adj && !(std::fabs(gf32_b[i] - ref_v) <= 1e-4f)) ++bad_bf16;
        }
      }
      std::printf("%s TP=2 fused partial combine: f32_bad=%zu bf16_bad=%zu / %zu\n",
                  (bad_f32 == 0 && bad_bf16 == 0) ? "PASS" : "FAIL", bad_f32, bad_bf16, rf32.size());
      ok &= (bad_f32 == 0 && bad_bf16 == 0);
    }
  }
  return ok;
}

// Route a partial final CTA with both a hot expert and many small expert runs.
bool check_route(int T) {
  const int pairs = T * TOPK;
  std::vector<int> idx(pairs), counts(E);
  for (int p = 0; p < pairs; ++p) {
    const int slot = p % TOPK;
    const int expert = slot == 0 ? 0 : 1 + ((p / TOPK + slot) % (E - 1));
    idx[p] = expert;
    ++counts[expert];
  }
  DeviceArray<int> d_idx(idx), d_counts(counts), cursors(E), nt(1), tokens(pairs), dst(pairs);
  DeviceArray<int4> tiles(pk::moe_tiles_capacity(T));
  pk::MoeWork w{d_counts.get(), nt.get(), tiles.get(), tokens.get(), dst.get()};
  for (bool parallel : {false, true}) {
    w.cursors = parallel ? cursors.get() : nullptr;
    pk::moe_route(d_idx.get(), T, w, nullptr);
    const auto pt = tokens.download(), pd = dst.download();
    const auto list = tiles.download();
    const int length = nt.download()[0];
    if (length < 1 || size_t(length) > list.size()) return false;
    std::vector<int> hits(pairs);
    for (int j = 0; j < length; ++j) {
      const auto tile = list[j];
      if (tile.z <= 0 || tile.z > pk::moe_tile_rows(T) || tile.y < 0 || tile.y > pairs - tile.z) return false;
      for (int i = tile.y; i < tile.y + tile.z; ++i) {
        const int p = pd[i];
        if (p < 0 || p >= pairs || pt[i] != p / TOPK || idx[p] != tile.x || ++hits[p] != 1) return false;
      }
    }
    if (std::count(hits.begin(), hits.end(), 1) != pairs) return false;
  }
  return true;
}

void check_combine_settings() {
  const char* group = "INGINE_PREFILL_MOE_COMBINE_GN";
  const char* tiles = "INGINE_PREFILL_MOE_GROUP_T";
  const char* fused = "INGINE_PREFILL_FUSED_COMBINE";
  ScopedEnv default_group(group), default_tiles(tiles), default_fused(fused);
  INGINE_CHECK(pk::moe_fused_combine_enabled());
  for (const char* value : {"", "auto", "0", "1"}) {
    ScopedEnv env(fused, value);
    INGINE_CHECK(pk::moe_fused_combine_enabled() == (std::strcmp(value, "0") != 0));
  }
  for (const char* value : {"", "auto", "0", "1", "3", "4", "5", "18"}) {
    ScopedEnv env(group, value);
    INGINE_CHECK(pk::moe_fused_combine_enabled());
  }
  for (const char* value : {"", "auto", "0", "1", "3", "8", "64"}) {
    ScopedEnv env(tiles, value);
    INGINE_CHECK(pk::moe_fused_combine_enabled());
  }
  auto rejects = [](const char* name, const char* value) {
    ScopedEnv env(name, value);
    try {
      pk::moe_fused_combine_enabled();
      return false;
    } catch (const std::invalid_argument&) { return true; }
  };
  for (const char* name : {"INGINE_PREFILL_FUSED_NVFP4_QUANT", "INGINE_PREFILL_MOE_DISCARD_L2"}) {
    for (const char* value : {"", "auto", "0", "1"}) {
      ScopedEnv env(name, value);
      INGINE_CHECK(pk::moe_fused_combine_enabled());
    }
    for (const char* value : {"AUTO", "2", "-1", "1x", " 0"}) INGINE_CHECK(rejects(name, value));
  }
  INGINE_CHECK(rejects(fused, "2"));
  for (const char* value : {"-1", "19", "3x", " 3", "4294967296", "AUTO"})
    INGINE_CHECK(rejects(group, value));
  for (const char* value : {"-1", "65", "3x", " 3", "4294967296", "AUTO"})
    INGINE_CHECK(rejects(tiles, value));
}

bool rejects_null_activation() {
  const pk::MoeWork scratchless{};
  for (int fmt : {0, 1}) {
    pk::MoeExperts ex{};
    ex.fmt = fmt;
    try {
      pk::moe_down(ex, nullptr, 1, scratchless, nullptr, nullptr);
      return false;
    } catch (const std::invalid_argument&) {}
    try {
      pk::moe_down_combine(ex, nullptr, 1, scratchless, nullptr, nullptr, nullptr, nullptr);
      return false;
    } catch (const std::invalid_argument&) {}
    ex.inter = I / 2;
    try {
      pk::moe_down_partial(ex, nullptr, 1, scratchless, nullptr, nullptr);
      return false;
    } catch (const std::invalid_argument&) {}
    try {
      pk::moe_down_partial_combine(ex, nullptr, 1, scratchless, nullptr, nullptr, nullptr, nullptr);
      return false;
    } catch (const std::invalid_argument&) {}
  }
  return true;
}

void bench_tp2() {
  Rng rng(123);
  for (int fmt : {0, 1}) {
    const int Tmax = 8192;
    const Mat w13 = make_mat(rng, fmt, 2 * (I / 2), H), w2 = make_mat(rng, fmt, H, I / 2);
    DeviceArray<uint8_t> c13(w13.codes), s13(w13.scales), c2(w2.codes), s2(w2.scales);
    DeviceArray<float> f13(fmt == 0 ? w13.factor : std::vector<float>(1)),
        f2(fmt == 0 ? w2.factor : std::vector<float>(1));
    std::vector<float> logits(size_t(Tmax) * E), bias(E);
    for (auto& x : logits) x = float(rng.normal() * 2);
    for (int e = 0; e < E; ++e) bias[e] = e < kAlloc ? float(rng.uniform(-0.1, 0.1)) : -1e30f;
    std::vector<uint16_t> x(size_t(Tmax) * H);
    for (auto& v : x) v = bf16_bits(float(rng.normal()));
    DeviceArray<float> d_logits(logits), d_bias(bias), d_wts(size_t(Tmax) * TOPK);
    DeviceArray<int> d_idx(size_t(Tmax) * TOPK), counts(E), cursors(E), tiles_n(1),
        pair_token(size_t(Tmax) * TOPK), pair_dst(size_t(Tmax) * TOPK);
    DeviceArray<int4> tiles(pk::moe_tiles_capacity(Tmax));
    DeviceArray<uint16_t> d_x(x), act(size_t(Tmax) * TOPK * (I / 2)), bf16_out(size_t(Tmax) * H);
    DeviceArray<float> partial_down(size_t(Tmax) * TOPK * H), acc(size_t(Tmax) * H);
    const size_t pairs_max = size_t(Tmax) * TOPK;
    DeviceArray<uint8_t> codes(std::max(size_t(Tmax) * H, pairs_max * (I / 2))),
        scales(std::max(size_t(Tmax) * (H / 16), pairs_max * ((I / 2 / 16 + 3) / 4 * 4)));
    DeviceArray<float> factors(pairs_max);
    pk::MoeWork wk{counts.get(), tiles_n.get(), tiles.get(), pair_token.get(), pair_dst.get(),
                   codes.get(), scales.get(), factors.get(), cursors.get()};
    pk::MoeExperts ex{fmt, c13.get(), s13.get(), fmt == 0 ? f13.get() : nullptr, c2.get(), s2.get(),
                      fmt == 0 ? f2.get() : nullptr, I / 2};
    cudaEvent_t e0, e1;
    INGINE_TEST_CUDA(cudaEventCreate(&e0));
    INGINE_TEST_CUDA(cudaEventCreate(&e1));
    auto time_ms = [&](auto fn) {
      for (int w = 0; w < 3; ++w) fn();
      INGINE_TEST_CUDA(cudaDeviceSynchronize());
      std::vector<float> ms;
      for (int r = 0; r < 11; ++r) {
        INGINE_TEST_CUDA(cudaEventRecord(e0));
        fn();
        INGINE_TEST_CUDA(cudaEventRecord(e1));
        INGINE_TEST_CUDA(cudaEventSynchronize(e1));
        float t = 0;
        INGINE_TEST_CUDA(cudaEventElapsedTime(&t, e0, e1));
        ms.push_back(t);
      }
      std::sort(ms.begin(), ms.end());
      return ms[ms.size() / 2];
    };
    for (int T : {512, 1024, 2048, 3072, 4096, 8192}) {
      INGINE_TEST_CUDA(cudaMemset(counts.get(), 0, E * sizeof(int)));
      pk::moe_topk(d_logits.get(), d_bias.get(), T, d_idx.get(), d_wts.get(), counts.get(), nullptr);
      pk::moe_route(d_idx.get(), T, wk, nullptr);
      const auto* input = pk::moe_gate_up_for_down(ex, reinterpret_cast<const __nv_bfloat16*>(d_x.get()), T, wk,
                                                   reinterpret_cast<__nv_bfloat16*>(act.get()), nullptr);
      INGINE_TEST_CUDA(cudaDeviceSynchronize());
      const float unf_f32 = time_ms([&] {
        pk::moe_down_partial(ex, input, T, wk, partial_down.get(), nullptr);
        pk::moe_combine_partial(partial_down.get(), d_wts.get(), T, acc.get(), nullptr, nullptr);
      });
      const float fus_f32 = time_ms([&] {
        pk::moe_down_partial_combine(ex, input, T, wk, d_wts.get(), acc.get(), nullptr, nullptr);
      });
      const float unf_bf16 = time_ms([&] {
        pk::moe_down_partial(ex, input, T, wk, partial_down.get(), nullptr);
        pk::moe_combine_partial(partial_down.get(), d_wts.get(), T, nullptr,
                                reinterpret_cast<__nv_bfloat16*>(bf16_out.get()), nullptr);
      });
      const float fus_bf16 = time_ms([&] {
        pk::moe_down_partial_combine(ex, input, T, wk, d_wts.get(), acc.get(),
                                     reinterpret_cast<__nv_bfloat16*>(bf16_out.get()), nullptr);
      });
      std::printf("BENCH_TP2 fmt=%s T=%4d | f32: unfused=%.3fms fused=%.3fms (%+.1f%%) | bf16: unfused=%.3fms fused=%.3fms (%+.1f%%)\n",
                  fmt == 0 ? "NVFP4" : "MXFP8", T, unf_f32, fus_f32, 100.f * (unf_f32 - fus_f32) / unf_f32,
                  unf_bf16, fus_bf16, 100.f * (unf_bf16 - fus_bf16) / unf_bf16);
    }
    INGINE_TEST_CUDA(cudaEventDestroy(e0));
    INGINE_TEST_CUDA(cudaEventDestroy(e1));
  }
}

}  // namespace

int main(int argc, char** argv) {
  if (argc > 1 && std::strcmp(argv[1], "--bench-tp2") == 0) {
    if (skip_without_gpu()) return kSkip;
    bench_tp2();
    return 0;
  }
  check_combine_settings();
  INGINE_CHECK(rejects_null_activation());
  std::puts("PASS scratchless down rejects null activations");
  if (skip_without_gpu()) return kSkip;
  Rng rng(77);
  bool ok = check_route(1) && check_route(8191);
  std::printf("%s T=1 and multi-CTA routing\n", ok ? "PASS" : "FAIL");
  ok &= run(rng, 0, 200);
  ok &= run(rng, 1, 200);
  ok &= run(rng, 0, 9);
  ok &= run(rng, 0, 700);  // 128-row tiles (T > 512)
  ok &= run(rng, 1, 700);
  ok &= run(rng, 0, 2053);  // native 256x64 and scratchless BF16 split across grid.y
  ok &= run(rng, 1, 2053);
  std::printf("%s\n", ok ? "ALL PASS" : "SOME FAILED");
  return ok ? 0 : 1;
}
