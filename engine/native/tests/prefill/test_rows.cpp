// Prefill row kernels against FP64 oracles of the model.py operations: attn_prep (sliding static conv,
// full dynamic conv with log scaling, BF16 and FP8 key/value outputs, conv state before the chunk),
// rel_logits, static_conv + conv_state_update (T < 3 and T > 3), message gates, head logits (BF16 and FP8
// rows), the cuBLASLt GEMM wrapper, taps.
#include "kernels/common/pico12.cuh"
#include "kernels/prefill/prefill.h"
#include "prefill/prefill_test.h"
#include "common/scoped_env.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

using namespace ingine::test;
using namespace ingine::test::prefill;
namespace pk = ingine::kernels::prefill;

namespace {

constexpr int H = 2304, HQ = 24, HK = 8, D = 128, KV = 1024;
constexpr int OFF_Q = 0, OFF_REL = 6144, OFF_K = 6552, OFF_V = 7576, OFF_KDYN = 8600, OFF_VDYN = 8632;

std::vector<uint16_t> rand_bf16(Rng& rng, size_t n, double scale) {
  std::vector<uint16_t> v(n);
  for (auto& x : v) x = bf16_bits(float(rng.normal() * scale));
  return v;
}
std::vector<float> rand_f32(Rng& rng, size_t n, double scale, double offset = 0) {
  std::vector<float> v(n);
  for (auto& x : v) x = float(offset + rng.normal() * scale);
  return v;
}

double clipf(double sumsq, double thr) { return std::min(thr / (std::sqrt(sumsq) + 1e-6), 1.0); }

// Use the BF16 sliding prep output as the exact pre-quantization reference for both lifetimes.
void check_fp8_sliding_rows(pk::AttnPrepParams p) {
  constexpr int W = pk::kRelExtent;
  const size_t count = size_t(p.T) * KV;
  DeviceArray<uint16_t> bk(count), bv(count);
  p.out_fp8 = false, p.k_out = bk.get(), p.v_out = bv.get();
  pk::attn_prep(p, nullptr);
  const auto keys = bk.download(), values = bv.download();
  for (bool ring_fp8 : {false, true}) {
    const size_t width = ring_fp8 ? 1 : 2;
    std::vector<uint8_t> expected_k(size_t(W) * KV * width, 0xa5), expected_v = expected_k;
    std::vector<int64_t> expected_pos(W, -1);
    DeviceArray<uint8_t> rk(expected_k), rv(expected_v), k(count), v(count);
    DeviceArray<int64_t> pos(expected_pos);
    p.out_fp8 = true, p.k_out = k.get(), p.v_out = v.get();
    p.ring_fp8 = ring_fp8, p.k_ring = rk.get(), p.v_ring = rv.get(), p.ring_pos = pos.get();
    pk::attn_prep(p, nullptr);
    const auto chunk_k = k.download(), chunk_v = v.download();
    std::vector<uint8_t> ring_codes_k(size_t(W) * KV), ring_codes_v(ring_codes_k.size());
    for (int t = 0; t < p.T; ++t) {
      const int slot = (p.pos0 + t) % W;
      for (int c = 0; c < KV; ++c) {
        const size_t i = size_t(t) * KV + c, j = size_t(slot) * KV + c;
        const auto kc = e4m3_bits(bf16_val(keys[i])), vc = e4m3_bits(bf16_val(values[i]));
        INGINE_CHECK(chunk_k[i] == kc && chunk_v[i] == vc);
        if (t < p.T - W) continue;
        ring_codes_k[j] = kc, ring_codes_v[j] = vc;
        if (ring_fp8) {
          expected_k[j] = kc, expected_v[j] = vc;
        } else {
          std::memcpy(expected_k.data() + j * width, &keys[i], width);
          std::memcpy(expected_v.data() + j * width, &values[i], width);
        }
      }
      if (t >= p.T - W) expected_pos[slot] = p.pos0 + t;
    }
    INGINE_CHECK(pos.download() == expected_pos && rk.download() == expected_k && rv.download() == expected_v);

    // Exercise rotated and short physical rings, empty slots with nonzero payloads, and padded positions.
    for (int ring_rows : {W, 17}) {
      const int next = p.pos0 + p.T, next_T = 3;
      const std::vector<uint8_t> initial(size_t(W + next_T) * KV, 0xcd);
      DeviceArray<uint8_t> gk(initial), gv(initial);
      DeviceArray<int> gp(std::vector<int>(W + 64, -2));
      pk::ring_gather(rk.get(), rv.get(), pos.get(), next, next_T, gk.get(), gv.get(), gp.get(), gp.count,
                      nullptr, HK, ring_rows, false, ring_fp8, true);
      const auto gathered_k = gk.download(), gathered_v = gv.download();
      const auto tags = gp.download();
      for (int r = 0; r < W; ++r) {
        const int slot = ring_rows == W ? (next + r) % W : r;
        INGINE_CHECK(tags[r] == (slot < ring_rows ? expected_pos[slot] : -1));
        for (int c = 0; c < KV; ++c) {
          const size_t i = size_t(r) * KV + c, j = size_t(slot) * KV + c;
          INGINE_CHECK(gathered_k[i] == (slot < ring_rows ? ring_codes_k[j] : 0));
          INGINE_CHECK(gathered_v[i] == (slot < ring_rows ? ring_codes_v[j] : 0));
        }
      }
      const size_t chunk = size_t(W) * KV;
      INGINE_CHECK(std::equal(initial.begin() + chunk, initial.end(), gathered_k.begin() + chunk));
      INGINE_CHECK(std::equal(initial.begin() + chunk, initial.end(), gathered_v.begin() + chunk));
      for (int r = W; r < int(tags.size()); ++r)
        INGINE_CHECK(tags[r] == (r < W + next_T ? next + r - W : -1));
    }
  }
}

bool test_attn_prep(Rng& rng, bool full, bool fp8, int T, int pos0) {
  const int ld = full ? 8664 : 8600;
  const auto proj = rand_bf16(rng, size_t(T) * ld, 1.0);
  const auto q_scale = rand_f32(rng, HQ * D, 0.3, 1.0), r_scale = rand_f32(rng, HQ * 16, 0.3, 1.0);
  const auto kw = rand_f32(rng, 4 * KV, 0.4), vw = rand_f32(rng, 4 * KV, 0.4);
  const auto conv_k = rand_f32(rng, 3 * KV, 1.0), conv_v = rand_f32(rng, 3 * KV, 1.0);
  DeviceArray<uint16_t> d_proj(proj), q(size_t(T) * HQ * D), rel(size_t(T) * HQ * 16);
  DeviceArray<float> d_qs(q_scale), d_rs(r_scale), d_kw(kw), d_vw(vw), d_ck(conv_k), d_cv(conv_v);
  DeviceArray<uint8_t> kout(size_t(T) * KV * 2), vout(size_t(T) * KV * 2);
  pk::AttnPrepParams p;
  p.proj = reinterpret_cast<const __nv_bfloat16*>(d_proj.get()), p.ld = ld, p.T = T, p.pos0 = pos0, p.full = full;
  p.q_scale = d_qs.get(), p.r_scale = d_rs.get(), p.k_w = d_kw.get(), p.v_w = d_vw.get();
  p.conv_k = d_ck.get(), p.conv_v = d_cv.get();
  p.q = reinterpret_cast<__nv_bfloat16*>(q.get()), p.rel = reinterpret_cast<__nv_bfloat16*>(rel.get());
  p.k_out = kout.get(), p.v_out = vout.get(), p.out_fp8 = fp8;
  pk::attn_prep(p, nullptr);
  INGINE_TEST_CUDA(cudaDeviceSynchronize());
  const auto gq = q.download(), grel = rel.download();
  const auto gk = kout.download(), gv = vout.download();
  if (!full && fp8) check_fp8_sliding_rows(p);
  auto P = [&](int t, int c) { return double(bf16_val(proj[size_t(t) * ld + c])); };

  std::vector<float> got_q, got_r, got_k, got_v;
  std::vector<double> ref_q, ref_r, ref_k, ref_v;
  for (int t = 0; t < T; ++t) {
    const int pos = pos0 + t;
    const double tau = 1 + 0.1 * std::log(std::max((pos + 1) / 8192.0, 1.0));
    for (int h = 0; h < HQ; ++h) {
      double x[D], ss = 0;
      for (int d = 0; d < D; ++d) x[d] = P(t, OFF_Q + h * D + d) * q_scale[h * D + d], ss += x[d] * x[d];
      const double f = clipf(ss, 22.627416997969522);
      for (int d = 0; d < D; ++d) {
        double y = rbf(x[d] * f);
        if (full) y = rbf(y * tau);
        ref_q.push_back(y), got_q.push_back(bf16_val(gq[(size_t(t) * HQ + h) * D + d]));
      }
      double r[16], rs = 0;
      for (int j = 0; j < 16; ++j) r[j] = P(t, OFF_REL + h * 16 + j) * r_scale[h * 16 + j], rs += r[j] * r[j];
      const double fr = clipf(rs, 8.0);
      for (int j = 0; j < 16; ++j) {
        double y = rbf(r[j] * fr);
        if (full) y = rbf(y * tau);
        ref_r.push_back(y), got_r.push_back(bf16_val(grel[(size_t(t) * HQ + h) * 16 + j]));
      }
    }
    for (int kv = 0; kv < 2; ++kv) {
      const int off = kv ? OFF_V : OFF_K;
      const auto& st = kv ? conv_v : conv_k;
      const auto& w = kv ? vw : kw;
      auto in = [&](int s, int c) { return s >= 0 ? P(s, off + c) : double(st[(3 + s) * KV + c]); };
      for (int g = 0; g < HK; ++g) {
        double y[D], ss = 0;
        for (int d = 0; d < D; ++d) {
          const int c = g * D + d;
          double acc = 0;
          if (full) {
            for (int lag = 0; lag < 4; ++lag)
              acc += (double(w[lag * KV + c]) + P(t, (kv ? OFF_VDYN : OFF_KDYN) + g * 4 + lag)) * in(t - lag, c);
            y[d] = rbf((acc + in(t, c)) / 3.0);
          } else {
            for (int j = 0; j < 4; ++j) acc += double(w[c * 4 + j]) * in(t - 3 + j, c);
            y[d] = rbf((acc + in(t, c)) / std::sqrt(5.0));
          }
          ss += y[d] * y[d];
        }
        const double f = kv ? 1.0 / std::sqrt(ss / D + 1e-6) : clipf(ss, 22.627416997969522);
        for (int d = 0; d < D; ++d) {
          const size_t i = size_t(t) * KV + g * D + d;
          const double r = rbf(y[d] * f);
          const auto& gout = kv ? gv : gk;
          float got;
          double ref = r;
          if (fp8) {
            got = e4m3_to_float(gout[i]);
            ref = e4m3_to_float(e4m3_bits(float(r)));
          } else {
            got = bf16_val(uint16_t(gout[2 * i] | (gout[2 * i + 1] << 8)));
          }
          (kv ? got_v : got_k).push_back(got), (kv ? ref_v : ref_k).push_back(ref);
        }
      }
    }
  }
  char name[64];
  std::snprintf(name, sizeof name, "attn_prep %s%s T=%d", full ? "full" : "sliding", fp8 ? " fp8" : "", T);
  bool ok = true;
  const double tol = fp8 ? 0.07 : 8e-3;  // one ulp of the output format (a rounding flip)
  std::string n = name;
  ok &= check_close((n + " q").c_str(), got_q, ref_q, 8e-3, 1e-6);
  ok &= check_close((n + " rel").c_str(), got_r, ref_r, 8e-3, 1e-6);
  ok &= check_close((n + " k").c_str(), got_k, ref_k, tol, 1e-3);
  ok &= check_close((n + " v").c_str(), got_v, ref_v, tol, 1e-3);
  return ok;
}

bool test_rel_logits(Rng& rng, int T) {
  const auto rel = rand_bf16(rng, size_t(T) * HQ * 16, 1.0);
  const auto proj = rand_f32(rng, 16 * 1024, 0.5);
  DeviceArray<uint16_t> d_rel(rel), out(size_t(T) * HQ * 1024);
  DeviceArray<float> d_proj(proj);
  pk::rel_logits(reinterpret_cast<const __nv_bfloat16*>(d_rel.get()), d_proj.get(), T,
                 reinterpret_cast<__nv_bfloat16*>(out.get()), nullptr);
  INGINE_TEST_CUDA(cudaDeviceSynchronize());
  const auto g = out.download();
  std::vector<float> got;
  std::vector<double> ref;
  for (int r = 0; r < T * HQ; ++r)
    for (int d = 0; d < 1024; ++d) {
      double acc = 0;
      for (int j = 0; j < 16; ++j) acc += double(bf16_val(rel[size_t(r) * 16 + j])) * rbf(proj[j * 1024 + d]);
      ref.push_back(acc), got.push_back(bf16_val(g[size_t(r) * 1024 + d]));
    }
  return check_close("rel_logits", got, ref, 8e-3, 1e-5);
}

bool test_conv(Rng& rng, int T) {
  const int C = H, ld = H + 64;
  const auto x = rand_bf16(rng, size_t(T) * ld, 1.0);
  const auto w = rand_f32(rng, size_t(C) * 4, 0.5);
  const auto state = rand_f32(rng, 3 * C, 1.0);
  DeviceArray<uint16_t> d_x(x);
  DeviceArray<float> d_w(w), d_state(state), out(size_t(T) * C);
  pk::static_conv(reinterpret_cast<const __nv_bfloat16*>(d_x.get()), ld, T, C, d_w.get(), d_state.get(), out.get(),
                  nullptr);
  pk::conv_state_update(d_state.get(), reinterpret_cast<const __nv_bfloat16*>(d_x.get()), ld, T, C, nullptr);
  INGINE_TEST_CUDA(cudaDeviceSynchronize());
  auto in = [&](int s, int c) { return s >= 0 ? double(bf16_val(x[size_t(s) * ld + c])) : double(state[(3 + s) * C + c]); };
  const auto g = out.download();
  std::vector<float> got(g.begin(), g.end());
  std::vector<double> ref;
  for (int t = 0; t < T; ++t)
    for (int c = 0; c < C; ++c) {
      double acc = 0;
      for (int j = 0; j < 4; ++j) acc += double(w[c * 4 + j]) * in(t - 3 + j, c);
      ref.push_back((acc + in(t, c)) / std::sqrt(5.0));
    }
  char name[48];
  std::snprintf(name, sizeof name, "static_conv T=%d", T);
  bool ok = check_close(name, got, ref, 1e-5, 1e-6);
  const auto gs = d_state.download();
  std::vector<float> got_s(gs.begin(), gs.end());
  std::vector<double> ref_s;
  for (int i = 0; i < 3; ++i)
    for (int c = 0; c < C; ++c) ref_s.push_back(in(T - 3 + i, c));
  std::snprintf(name, sizeof name, "conv_state_update T=%d", T);
  ok &= check_close(name, got_s, ref_s, 0, 0);
  return ok;
}

bool test_gates(Rng& rng, int T) {
  const int G = 3;
  std::vector<std::vector<float>> h(G), m(G);
  for (int g = 0; g < G; ++g) h[g] = rand_f32(rng, size_t(T) * H, 2.0), m[g] = rand_f32(rng, size_t(T) * H, 0.5);
  std::vector<DeviceArray<float>> dh, dm;
  pk::GateRows rows;
  for (int g = 0; g < G; ++g) {
    dh.emplace_back(h[g]), dm.emplace_back(m[g]);
    rows.h[g] = dh.back().get(), rows.msg[g] = dm.back().get();
  }
  DeviceArray<uint16_t> gin(size_t(G) * T * 2 * H);
  pk::gate_inputs(rows, G, T, reinterpret_cast<__nv_bfloat16*>(gin.get()), nullptr);
  const auto f = rand_f32(rng, size_t(T) * H, 1.0), gn = rand_f32(rng, size_t(T) * H, 1.0);
  const auto nw = rand_f32(rng, H, 0.2, 1.0);
  DeviceArray<float> df(f), dg(gn), dnw(nw);
  DeviceArray<uint16_t> out(size_t(T) * H);
  pk::gate_apply(dh[1].get(), dm[1].get(), df.get(), dg.get(), dnw.get(), T, reinterpret_cast<__nv_bfloat16*>(out.get()),
                 nullptr);
  INGINE_TEST_CUDA(cudaDeviceSynchronize());
  const auto gi = gin.download(), go = out.download();
  std::vector<float> got_i, got_o;
  std::vector<double> ref_i, ref_o;
  for (int g = 0; g < G; ++g)
    for (int t = 0; t < T; ++t) {
      double sh = 0, sm = 0;
      for (int c = 0; c < H; ++c) sh += double(h[g][size_t(t) * H + c]) * h[g][size_t(t) * H + c],
                                  sm += double(m[g][size_t(t) * H + c]) * m[g][size_t(t) * H + c];
      const double rh = 1 / std::sqrt(sh / H + 1e-6), rm = 1 / std::sqrt(sm / H + 1e-6);
      for (int c = 0; c < H; ++c) {
        ref_i.push_back(h[g][size_t(t) * H + c] * rh), got_i.push_back(bf16_val(gi[(size_t(g) * T + t) * 2 * H + c]));
        ref_i.push_back(m[g][size_t(t) * H + c] * rm), got_i.push_back(bf16_val(gi[(size_t(g) * T + t) * 2 * H + H + c]));
      }
    }
  for (int t = 0; t < T; ++t) {
    std::vector<double> y(H);
    double ss = 0;
    for (int c = 0; c < H; ++c) {
      const size_t i = size_t(t) * H + c;
      y[c] = (1 - std::tanh(f[i])) * h[1][i] + std::tanh(gn[i]) * m[1][i];
      ss += y[c] * y[c];
    }
    const double r = 1 / std::sqrt(ss / H + 1e-6);
    for (int c = 0; c < H; ++c) ref_o.push_back(y[c] * r * nw[c]), got_o.push_back(bf16_val(go[size_t(t) * H + c]));
  }
  bool ok = check_close("gate_inputs", got_i, ref_i, 4e-3, 1e-6);
  ok &= check_close("gate_apply", got_o, ref_o, 4e-3, 1e-6);
  return ok;
}

// Accumulate both projections and RMS reductions in FP64. Reproduce the specified individually
// rounded FP32 gate operations before rounding y to BF16: even one FP32 bit can break a BF16 tie.
std::vector<uint16_t> gate_oracle(const uint16_t* h, const uint16_t* msg, const uint16_t* down,
                                  const uint16_t* forget, const uint16_t* gain, const float* norm, int T,
                                  std::vector<uint16_t>& upper) {
  std::vector<uint16_t> lower(size_t(T) * H);
  upper.resize(lower.size());
  std::vector<double> hv(H), mv(H), y_lo(H), y_hi(H);
  for (int t = 0; t < T; ++t) {
    double sh = 0, sm = 0;
    for (int c = 0; c < H; ++c) {
      hv[c] = bf16_val(h[size_t(t) * H + c]);
      mv[c] = bf16_val(msg[size_t(t) * H + c]);
      sh += hv[c] * hv[c];
      sm += mv[c] * mv[c];
    }
    const double rh = float(1 / std::sqrt(sh / H + 1e-6)), rm = float(1 / std::sqrt(sm / H + 1e-6));
    double rank[64];
    for (int k = 0; k < 64; ++k) {
      double ah = 0, am = 0;
      const auto* w = down + k * 2 * H;
      for (int c = 0; c < H; ++c) {
        ah += hv[c] * bf16_val(w[c]);
        am += mv[c] * bf16_val(w[H + c]);
      }
      rank[k] = rbf(ah * rh + am * rm);
    }
    double ss = 0;
    for (int c = 0; c < H; ++c) {
      double f = 0, gn = 0;
      for (int k = 0; k < 64; ++k) {
        f += rank[k] * bf16_val(forget[c * 64 + k]);
        gn += rank[k] * bf16_val(gain[c * 64 + k]);
      }
      const double forget_factor = float(1.0 - float(std::tanh(f)));
      const double gain_factor = float(std::tanh(gn));
      const double hidden_term = float(forget_factor * hv[c]), msg_term = float(gain_factor * mv[c]);
      const double v = float(hidden_term + msg_term);
      ss += v * v;
      // libdevice and host libm can land on opposite sides of an intermediate BF16 midpoint.
      // Bound the FP32 tanh/product error before that rounding, keeping an exact BF16
      // reference wherever both endpoints round alike. The legacy parity check uses a single value.
      const double error = 4 * std::numeric_limits<float>::epsilon() *
                           (std::abs(hv[c]) + std::abs(msg_term));
      y_lo[c] = rbf(v - error);
      y_hi[c] = rbf(v + error);
    }
    const double rinv = 1 / std::sqrt(ss / H + 1e-6);
    for (int c = 0; c < H; ++c) {
      const double a = y_lo[c] * rinv * norm[c], b = y_hi[c] * rinv * norm[c];
      lower[size_t(t) * H + c] = bf16_bits(float(std::min(a, b)));
      upper[size_t(t) * H + c] = bf16_bits(float(std::max(a, b)));
    }
  }
  return lower;
}

bool gate_one_ulp(const char* label, const uint16_t* got, const uint16_t* ref, size_t count,
                  const uint16_t* upper = nullptr) {
  if (!upper) upper = ref;
  auto ordered = [](uint16_t b) { return (b & 0x8000) ? -int(b & 0x7fff) : int(b); };
  for (size_t i = 0; i < count; ++i) {
    if (!std::isfinite(bf16_val(got[i])) || !std::isfinite(bf16_val(ref[i])) || !std::isfinite(bf16_val(upper[i])) ||
        ordered(got[i]) < ordered(ref[i]) - 1 || ordered(got[i]) > ordered(upper[i]) + 1) {
      std::printf("FAIL %s[%zu]: got %.8g ref [%.8g, %.8g]\n", label, i, bf16_val(got[i]), bf16_val(ref[i]),
                  bf16_val(upper[i]));
      return false;
    }
  }
  return true;
}

bool test_fused_gates(Rng& rng, int G, int T, bool shared_h, bool cancellation = false) {
  const size_t slab = size_t(T) * H, n = G * slab, weights = size_t(G) * H * 64;
  std::vector<uint16_t> h((shared_h ? 1 : G) * slab), msg(n), down(2 * weights), forget(weights), gain(weights);
  auto norm = rand_f32(rng, G * H, 0.15, 1.0);
  // Signed dyadic inputs give each row a known RMS. The legacy normalized-input rounding then agrees
  // with the commuted projection to BF16 precision, so a true elementwise ULP check is meaningful.
  // Per 16 buckets: three 0s, twelve 1s, one 2. The mean square is exactly one.
  auto magnitude = [](int bucket) { return bucket < 3 ? 0 : bucket == 15 ? 2 : 1; };
  for (int g = 0; g < G; ++g) {
    for (int t = 0; t < T; ++t) {
      const int h_amp = 8 << ((g + t) % 2), m_amp = 8 << ((g + t / 2) % 2);
      for (int c = 0; c < H; ++c) {
        const size_t i = g * slab + size_t(t) * H + c;
        if (!shared_h || g == 0) {
          const int a = h_amp * magnitude((c / 16 + g + t) & 15);
          h[i] = bf16_bits((t == 15 || t == 1) ? 0.f : float((rng.next() & 1) ? a : -a));
        }
        const int b = m_amp * magnitude((c / 8 + 3 * g + t) & 15);
        msg[i] = bf16_bits((t == 15 || t == 2) ? 0.f : float((rng.next() & 1) ? b : -b));
      }
    }
  }
  for (auto& w : down) {
    const int v = int(rng.next() & 7);
    w = bf16_bits(v == 0 ? -1.f / 64 : v == 1 ? 1.f / 64 : 0.f);
  }
  for (auto& w : forget) w = bf16_bits(float(int(rng.next() % 5) - 2) / 64);
  for (auto& w : gain) w = bf16_bits(float(int(rng.next() % 5) - 2) / 64);
  if (cancellation) {
    // The first two normalized channels round to the same BF16. Only the commuted dot retains
    // their difference. Alternate gain signs so the final RMSNorm cannot cancel the effect.
    std::fill(h.begin(), h.end(), bf16_bits(1.25f));
    h[0] = bf16_bits(1.5f);
    h[1] = bf16_bits(1.5078125f);
    std::fill(msg.begin(), msg.end(), bf16_bits(1.f));
    std::fill(down.begin(), down.end(), 0);
    std::fill(forget.begin(), forget.end(), 0);
    std::fill(gain.begin(), gain.end(), 0);
    down[0] = bf16_bits(32.f);
    down[1] = bf16_bits(-32.f);
    for (int c = 0; c < H; ++c) gain[c * 64] = bf16_bits((c & 1) ? -1.f : 1.f);
  }

  DeviceArray<uint16_t> dh(h), dm(msg), dd(down), df(forget), dg(gain);
  DeviceArray<float> dn(norm);
  DeviceArray<uint16_t> out(n), both(n), legacy(n), gin(2 * n), rank(size_t(T) * 64);
  DeviceArray<uint8_t> expected_codes(n);
  DeviceArray<float> expected_scales(G * T);
  auto bf = [](DeviceArray<uint16_t>& a) { return reinterpret_cast<__nv_bfloat16*>(a.get()); };
  pk::GateRowsBf16 rows;
  for (int g = 0; g < G; ++g) {
    rows.h[g] = bf(dh) + (shared_h ? 0 : g) * slab;
    rows.msg[g] = bf(dm) + g * slab;
  }
  auto fused = [&](__nv_bfloat16* dst, uint8_t* codes, float* scales) {
    pk::gate_fused_bf16(rows, G, bf(dd), bf(df), bf(dg), dn.get(), T, dst, codes, scales, nullptr);
  };
  INGINE_TEST_CUDA(cudaMemset(out.get(), 0xff, n * sizeof(uint16_t)));
  INGINE_TEST_CUDA(cudaMemset(both.get(), 0xff, n * sizeof(uint16_t)));
  fused(bf(out), nullptr, nullptr);
  pk::quantize_fp8_rows(bf(out), H, G * T, H, expected_codes.get(), expected_scales.get(), nullptr);
  pk::gate_inputs_bf16(rows, G, T, bf(gin), nullptr);
  pk::Gemm gemm;
  for (int g = 0; g < G; ++g) {
    const size_t w = size_t(g) * H * 64;
    gemm.run(bf(gin) + 2 * g * slab, 2 * H, bf(dd) + 2 * w, 2 * H, bf(rank), 64, false, T, 64, 2 * H, nullptr);
    pk::gate_fg_apply_bf16(bf(rank), bf(df) + w, bf(dg) + w, rows.h[g], rows.msg[g], dn.get() + g * H,
                           T, bf(legacy) + g * slab, nullptr);
  }
  INGINE_TEST_CUDA(cudaDeviceSynchronize());
  const auto got = out.download(), old = legacy.download();
  const auto codes = expected_codes.download();
  const auto scales = expected_scales.download();
  bool ok = true;
  for (bool with_bf16 : {false, true}) {
    DeviceArray<uint8_t> q(n);
    DeviceArray<float> scale(G * T);
    INGINE_TEST_CUDA(cudaMemset(q.get(), 0xff, n));
    INGINE_TEST_CUDA(cudaMemset(scale.get(), 0xff, scale.count * sizeof(float)));
    fused(with_bf16 ? bf(both) : nullptr, q.get(), scale.get());
    INGINE_TEST_CUDA(cudaDeviceSynchronize());
    const auto got_scales = scale.download();
    const bool codes_match = codes == q.download();
    const bool scales_match = std::memcmp(scales.data(), got_scales.data(), scales.size() * sizeof(float)) == 0;
    const bool bf16_matches = !with_bf16 || got == both.download();
    if (!codes_match || !scales_match || !bf16_matches) {
      std::printf("FAIL direct FP8 with_bf16=%d: codes_match=%d scales_match=%d bf16_matches=%d\n",
                  with_bf16, codes_match, scales_match, bf16_matches);
      ok = false;
    }
  }
  for (int g = 0; g < G; ++g) {
    const size_t w = size_t(g) * H * 64;
    std::vector<uint16_t> upper;
    const auto ref = gate_oracle(h.data() + (shared_h ? 0 : g) * slab, msg.data() + g * slab, down.data() + 2 * w,
                                 forget.data() + w, gain.data() + w, norm.data() + g * H, T, upper);
    ok &= gate_one_ulp("gate_fused vs FP64", got.data() + g * slab, ref.data(), slab, upper.data());
    if (!cancellation) ok &= gate_one_ulp("gate_fused vs legacy", got.data() + g * slab, old.data() + g * slab, slab);
    if (T > 15) {
      const size_t row = size_t(g) * T + 15;
      ok &= scales[row] == 1.f;
      for (int c = 0; c < H; ++c) ok &= got[row * H + c] == 0 && codes[row * H + c] == 0;
    }
  }
  if (cancellation) ok &= got != old;
  std::printf("%s fused gates G=%d T=%d shared_h=%d cancellation=%d\n", ok ? "PASS" : "FAIL", G, T, shared_h, cancellation);
  return ok;
}

bool test_head(Rng& rng, bool fp8) {
  const int V = 3001;
  const auto x = rand_bf16(rng, H, 1.0);
  std::vector<double> wv(size_t(V) * H);
  std::vector<uint16_t> wb;
  std::vector<uint8_t> w8;
  std::vector<float> scale;
  if (fp8) {
    w8.resize(wv.size());
    scale.resize(V);
    for (int v = 0; v < V; ++v) {
      scale[v] = float(rng.uniform(0.001, 0.003));
      for (int k = 0; k < H; ++k) {
        w8[size_t(v) * H + k] = e4m3_bits(float(rng.normal() * 20));
        wv[size_t(v) * H + k] = rbf(e4m3_to_float(w8[size_t(v) * H + k]) * scale[v]);
      }
    }
  } else {
    wb = rand_bf16(rng, wv.size(), 0.04);
    for (size_t i = 0; i < wv.size(); ++i) wv[i] = bf16_val(wb[i]);
  }
  DeviceArray<uint16_t> dx(x), dwb(fp8 ? std::vector<uint16_t>(1) : wb);
  DeviceArray<uint8_t> dw8(fp8 ? w8 : std::vector<uint8_t>(1));
  DeviceArray<float> ds(fp8 ? scale : std::vector<float>(1)), out(V);
  pk::head_logits(reinterpret_cast<const __nv_bfloat16*>(dx.get()), fp8 ? (const void*)dw8.get() : (const void*)dwb.get(),
                  fp8 ? ds.get() : nullptr, V, out.get(), nullptr);
  INGINE_TEST_CUDA(cudaDeviceSynchronize());
  const auto g = out.download();
  if (!fp8) {
    auto packed = ingine::kernels::pico12::pack_pico12_host(wb.data(), V, H);
    DeviceArray<uint8_t> blob(packed.bytes);
    INGINE_TEST_CUDA(cudaMemcpy(blob.get(), packed.data.get(), packed.bytes, cudaMemcpyHostToDevice));
    pk::head_logits(reinterpret_cast<const __nv_bfloat16*>(dx.get()), blob.get(), nullptr, V, out.get(), nullptr,
                    &packed.layout);
    INGINE_TEST_CUDA(cudaDeviceSynchronize());
    const auto packed_logits = out.download();
    INGINE_CHECK(std::memcmp(g.data(), packed_logits.data(), g.size() * sizeof(float)) == 0);
  }
  std::vector<float> got(g.begin(), g.end());
  std::vector<double> ref;
  for (int v = 0; v < V; ++v) {
    double acc = 0;
    for (int k = 0; k < H; ++k) acc += wv[size_t(v) * H + k] * bf16_val(x[k]);
    ref.push_back(std::tanh(rbf(acc) / 30) * 30);
  }
  return check_close(fp8 ? "head fp8" : "head bf16", got, ref, 8e-3, 1e-4);
}

bool test_gemm(Rng& rng) {
  const int M = 37, N = 200, K = 2304, lda = K + 8, ldc = N + 24;
  const auto A = rand_bf16(rng, size_t(M) * lda, 1.0), B = rand_bf16(rng, size_t(N) * K, 0.05);
  DeviceArray<uint16_t> dA(A), dB(B), dC(size_t(M) * ldc);
  DeviceArray<float> dF(size_t(M) * N);
  pk::Gemm gemm;
  gemm.run(reinterpret_cast<const __nv_bfloat16*>(dA.get()), lda, reinterpret_cast<const __nv_bfloat16*>(dB.get()), K,
           dC.get(), ldc, false, M, N, K, nullptr);
  gemm.run(reinterpret_cast<const __nv_bfloat16*>(dA.get()), lda, reinterpret_cast<const __nv_bfloat16*>(dB.get()), K,
           dF.get(), N, true, M, N, K, nullptr);
  INGINE_TEST_CUDA(cudaDeviceSynchronize());
  const auto gc = dC.download();
  const auto gf = dF.download();
  std::vector<float> got_b, got_f;
  std::vector<double> ref_b, ref_f;
  for (int m = 0; m < M; ++m)
    for (int n = 0; n < N; ++n) {
      double acc = 0;
      for (int k = 0; k < K; ++k) acc += double(bf16_val(A[size_t(m) * lda + k])) * bf16_val(B[size_t(n) * K + k]);
      ref_b.push_back(acc), got_b.push_back(bf16_val(gc[size_t(m) * ldc + n]));
      ref_f.push_back(acc), got_f.push_back(gf[size_t(m) * N + n]);
    }
  bool ok = check_close("gemm bf16 out", got_b, ref_b, 4e-3, 1e-5);
  ok &= check_close("gemm fp32 out", got_f, ref_f, 1e-5, 1e-5);
  return ok;
}

bool test_taps(Rng& rng) {
  const int T = 5;
  const auto x = rand_f32(rng, size_t(T) * H, 1.0);
  DeviceArray<float> dx(x);
  DeviceArray<uint16_t> taps(size_t(T) * 4 * H);
  pk::store_tap(dx.get(), T, reinterpret_cast<__nv_bfloat16*>(taps.get()) + 2 * H, 4 * H, nullptr);
  INGINE_TEST_CUDA(cudaDeviceSynchronize());
  const auto g = taps.download();
  std::vector<float> got;
  std::vector<double> ref;
  for (int t = 0; t < T; ++t)
    for (int c = 0; c < H; ++c) got.push_back(bf16_val(g[(size_t(t) * 4 + 2) * H + c])), ref.push_back(rbf(x[size_t(t) * H + c]));
  return check_close("store_tap", got, ref, 0, 0);
}

// Image tokens: negative ids are widened to the placeholder id, and put_rows writes BF16 rows as FP32.
bool test_image_rows(Rng& rng) {
  const std::vector<int32_t> ids = {5, -1, 200053, -2147483647 - 1, 0, -77};
  DeviceArray<int32_t> d_ids(ids);
  DeviceArray<int64_t> wide(ids.size());
  pk::widen_ids(d_ids.get(), int(ids.size()), wide.get(), 200054, nullptr);
  const int rows = 3;
  const auto src = rand_bf16(rng, size_t(rows) * H, 1.0);
  DeviceArray<uint16_t> d_src(src);
  DeviceArray<float> dst(size_t(rows + 2) * H);
  dst.upload(std::vector<float>(dst.count, 9.f));
  pk::put_rows(reinterpret_cast<const __nv_bfloat16*>(d_src.get()), rows, dst.get() + H, nullptr);
  pk::put_rows(reinterpret_cast<const __nv_bfloat16*>(d_src.get()), 0, dst.get(), nullptr);  // no rows: no launch
  INGINE_TEST_CUDA(cudaDeviceSynchronize());
  bool ok = wide.download() == std::vector<int64_t>{5, 200054, 200053, 200054, 0, 200054};
  const auto got = dst.download();
  for (size_t i = 0; i < got.size(); ++i) {
    const bool inside = i >= size_t(H) && i < size_t(rows + 1) * H;
    ok &= got[i] == (inside ? bf16_val(src[i - H]) : 9.f);  // exact, and the rows around untouched
  }
  std::printf("%s widen_ids negative ids, put_rows\n", ok ? "PASS" : "FAIL");
  return ok;
}

// Native Blackwell FP8 dense GEMM (quantize_fp8_rows + fp8_dense_gemm) against exact FP64 oracle of
// (A_q * a_scale) . (B_q * b_scale)^T across both 64x64 and 128x128 tiles, BF16 and FP32 outputs.
double decode_e4m3(uint8_t b) {
  const int sign = (b >> 7) & 1, exp = (b >> 3) & 15, man = b & 7;
  double v = (exp == 0) ? std::ldexp(double(man), -9) : std::ldexp(1.0 + double(man) / 8.0, exp - 7);
  return sign ? -v : v;
}

bool test_fp8_dense(Rng& rng) {
  bool ok = true;
  struct Case { int M, N, K; bool f32; };
  const Case cases[] = {{17, 37, 64, true}, {17, 37, 64, false}, {135, 196, 128, true}, {135, 196, 128, false}};
  for (const Case& c : cases) {
    const auto x = rand_bf16(rng, size_t(c.M) * c.K, 1.0);
    std::vector<uint8_t> b(size_t(c.N) * c.K);
    for (auto& v : b) v = e4m3_bits(float(rng.normal() * 2.0));
    const auto sb = rand_f32(rng, c.N, 0.02, 0.05);
    DeviceArray<uint16_t> dx(x);
    DeviceArray<uint8_t> daq(size_t(c.M) * c.K), db(b);
    DeviceArray<float> dsa(c.M), dsb(sb);
    DeviceArray<uint8_t> dc(size_t(c.M) * c.N * (c.f32 ? 4 : 2));
    pk::quantize_fp8_rows(reinterpret_cast<const __nv_bfloat16*>(dx.get()), c.K, c.M, c.K, daq.get(), dsa.get(),
                          nullptr);
    pk::fp8_dense_gemm(daq.get(), dsa.get(), c.K, db.get(), dsb.get(), c.K, dc.get(), c.N, c.f32, c.M, c.N, c.K,
                       nullptr);
    INGINE_TEST_CUDA(cudaDeviceSynchronize());
    const auto haq = daq.download();
    const auto hsa = dsa.download();
    const auto hdc = dc.download();
    std::vector<float> got(size_t(c.M) * c.N);
    if (c.f32) {
      std::memcpy(got.data(), hdc.data(), got.size() * 4);
    } else {
      const auto* p16 = reinterpret_cast<const uint16_t*>(hdc.data());
      for (size_t i = 0; i < got.size(); ++i) got[i] = bf16_val(p16[i]);
    }
    std::vector<double> ref(size_t(c.M) * c.N);
    for (int m = 0; m < c.M; ++m) {
      for (int n = 0; n < c.N; ++n) {
        double acc = 0.0;
        for (int k = 0; k < c.K; ++k)
          acc += double(decode_e4m3(haq[size_t(m) * c.K + k])) * double(decode_e4m3(b[size_t(n) * c.K + k]));
        const double val = acc * double(hsa[m]) * double(sb[n]);
        ref[size_t(m) * c.N + n] = c.f32 ? val : rbf(val);
      }
    }
    const std::string tag = "fp8_dense " + std::to_string(c.M) + "x" + std::to_string(c.N) + "x" +
                            std::to_string(c.K) + (c.f32 ? " f32" : " bf16");
    ok &= check_close(tag.c_str(), got, ref, c.f32 ? 1e-5 : 1e-4, c.f32 ? 1e-5 : 1e-4);
  }
  return ok;
}

void test_grouped_gates(Rng& rng) {
  constexpr int T = 19, rank = 64;
  DeviceArray<uint16_t> hidden(rand_bf16(rng, 3 * T * H, 1)), msg(rand_bf16(rng, 3 * T * H, .6));
  DeviceArray<uint16_t> x(rand_bf16(rng, 3 * T * rank, .4)), forget(rand_bf16(rng, 3 * H * rank, .2)),
                        gain(rand_bf16(rng, 3 * H * rank, .2));
  DeviceArray<float> norm(rand_f32(rng, 3 * H, .2, 1));
  auto bf = [](DeviceArray<uint16_t>& a) { return reinterpret_cast<__nv_bfloat16*>(a.get()); };
  for (int G : {1, 3}) for (bool shared : {false, true}) {
    DeviceArray<uint16_t> ref(G * T * H), out(G * T * H);
    pk::GateRowsBf16 rows{};
    for (int g = 0; g < G; ++g) {
      rows.h[g] = bf(hidden) + (shared ? 0 : g * T * H);
      rows.msg[g] = bf(msg) + g * T * H;
      pk::gate_fg_apply_bf16(bf(x) + g * T * rank, bf(forget) + g * H * rank, bf(gain) + g * H * rank,
                             rows.h[g], rows.msg[g], norm.get() + g * H, T, bf(ref) + g * T * H, nullptr);
    }
    const auto expected = ref.download();
    for (const char* r : {"0", "1", "2", "4", "8", "16"}) {
      ScopedEnv override("INGINE_GATE_BF16_ROWS", r);
      INGINE_TEST_CUDA(cudaMemset(out.get(), 0xff, out.count * 2));
      pk::gate_fg_apply_bf16(rows, G, bf(x), bf(forget), bf(gain), norm.get(), T, bf(out), 188, nullptr);
      const auto got = out.download();
      INGINE_CHECK(std::memcmp(got.data(), expected.data(), expected.size() * 2) == 0);
    }
  }
}

void test_dense_dispatch(Rng& rng) {
  constexpr int K = 128, offset = 8;
  for (auto [M, N] : {std::pair{15, 32}, {17, 81}, {176, 1024}, {340, 2304}, {511, 128}, {512, 128}}) {
    const int ldc = (N + 31) / 16 * 16;
    std::vector<uint8_t> a(M * K), b((offset + N) * K);
    for (auto& v : a) v = e4m3_bits(float(rng.normal()));
    for (auto& v : b) v = e4m3_bits(float(rng.normal()));
    DeviceArray<uint8_t> da(a), db(b);
    DeviceArray<float> sa(rand_f32(rng, M, .1, 1)), sb(rand_f32(rng, offset + N, .1, 1));
    for (bool f32 : {false, true}) {
      int bytes = f32 ? 4 : 2;
      DeviceArray<uint8_t> out(size_t(M) * ldc * bytes);
      auto run = [&](int sms) {
        INGINE_TEST_CUDA(cudaMemset(out.get(), 0xa5, out.count));
        pk::fp8_dense_gemm(da.get(), sa.get(), K, db.get() + offset * K, sb.get() + offset, K,
                           out.get() + offset * bytes, ldc, f32, M, N, K, nullptr, sms);
        return out.download();
      };
      auto ref = run(48), got = run(188);
      INGINE_CHECK(std::memcmp(ref.data(), got.data(), got.size()) == 0);
      for (int m = 0; m < M; ++m) for (int c = 0; c < ldc; ++c)
        if (c < offset || c >= offset + N) for (int i = 0; i < bytes; ++i)
          INGINE_CHECK(got[(size_t(m) * ldc + c) * bytes + i] == 0xa5);
    }
  }
}

}  // namespace

int main() {
  if (skip_without_gpu()) return kSkip;
  ScopedEnv sms("INGINE_FP8_DENSE_SMS"), legacy("INGINE_FP8_GEMM_LEGACY");
  Rng rng(99);
  bool ok = true;
  ok &= test_attn_prep(rng, false, false, 9, 0);
  ok &= test_attn_prep(rng, false, false, 2, 37);
  Rng sliding_rng(4019);
  ok &= test_attn_prep(sliding_rng, false, true, 19, 1017);
  ok &= test_attn_prep(rng, true, false, 7, 9000);
  ok &= test_attn_prep(rng, true, true, 7, 20000);
  ok &= test_rel_logits(rng, 21);
  ok &= test_rel_logits(rng, 300);
  ok &= test_conv(rng, 2);
  ok &= test_conv(rng, 37);
  ok &= test_gates(rng, 5);
  Rng gate_rng(4337);
  for (int T : {1, 17, 64, 129}) {
    ok &= test_fused_gates(gate_rng, 1, T, false);
    ok &= test_fused_gates(gate_rng, 3, T, false);
    ok &= test_fused_gates(gate_rng, 3, T, true);
  }
  ok &= test_fused_gates(gate_rng, 1, 1, false, true);
  ok &= test_head(rng, false);
  ok &= test_head(rng, true);
  ok &= test_gemm(rng);
  test_grouped_gates(rng);
  test_dense_dispatch(rng);
  ok &= test_fp8_dense(rng);
  ok &= test_taps(rng);
  ok &= test_image_rows(rng);
  std::printf("%s\n", ok ? "ALL PASS" : "SOME FAILED");
  return ok ? 0 : 1;
}
