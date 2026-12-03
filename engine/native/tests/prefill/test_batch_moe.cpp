// Native grouped MoE at ragged verification widths. Change the router input in place after capture
// and compare every output element against the materialized activation path with the other tile size.
#include "common/test_util.h"
#include "core/decode_graph.h"
#include "kernels/prefill/prefill.h"
#include "kernels/batch/moe.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <vector>

namespace {
using namespace ingine;
using namespace ingine::test;
namespace pk = kernels::prefill;
namespace kb = kernels::batch;
using Bf = __nv_bfloat16;
constexpr int H = pk::kHidden, E = pk::kExperts, K = pk::kTopK, MaxT = 512;

void run(int fmt, int inter, cudaStream_t s) {
  const std::size_t up = std::size_t(E) * 2 * inter * H, down = up / 2;
  const int bytes_divisor = fmt ? 1 : 2, block = fmt ? 32 : 16;
  DeviceArray<uint8_t> gu(up / bytes_divisor), dn(down / bytes_divisor), gs(up / block), ds(down / block);
  std::vector<float> gu_factor(E), dn_factor(E);
  for (int e = 0; e < E; ++e) {
    gu_factor[e] = (1 + e % 2) / 128.f;
    dn_factor[e] = (1 + e % 3) / 256.f;
  }
  DeviceArray<float> gu_f(gu_factor), dn_f(dn_factor), bias(E), logits(MaxT * E), weights(MaxT * K);
  INGINE_TEST_CUDA(cudaMemsetAsync(gu.get(), fmt ? 0x38 : 0x22, gu.count, s));
  INGINE_TEST_CUDA(cudaMemsetAsync(gs.get(), fmt ? 121 : 0x38, gs.count, s));
  INGINE_TEST_CUDA(cudaMemsetAsync(ds.get(), fmt ? 121 : 0x38, ds.count, s));
  for (int e = 0; e < E; ++e) {
    const int bits = fmt ? 0x28 + (e % 24) : 0x11 * (1 + e % 7);
    INGINE_TEST_CUDA(cudaMemsetAsync(dn.get() + e * (dn.count / E), bits, dn.count / E, s));
  }
  pk::MoeExperts experts{fmt, gu.get(), gs.get(), gu_f.get(), dn.get(), ds.get(), dn_f.get(), inter};
  constexpr int pairs = MaxT * K;
  DeviceArray<int> idx(pairs), counts(E), cursors(E), tiles_n(1), token(pairs), dst(pairs);
  DeviceArray<int4> tiles(kb::moe_tiles_capacity(MaxT));
  DeviceArray<uint8_t> codes(pairs * inter), scales(pairs * ((inter / 16 + 3) / 4 * 4));
  DeviceArray<float> af(pairs);
  pk::MoeWork work{counts.get(), tiles_n.get(), tiles.get(), token.get(), dst.get(), codes.get(),
                   scales.get(), af.get(), cursors.get()};
  work.force_native = true;
  std::vector<Bf> input(MaxT * H);
  Rng rng(2741);
  for (auto& v : input) v = float_to_bf16(float(rng.uniform(-0.25, 0.25)));
  DeviceArray<Bf> x(input), act(pairs * inter), products(inter == pk::kInter ? pairs * H : 1);
  DeviceArray<float> partial(inter == pk::kInter ? 1 : pairs * H), acc(inter == pk::kInter ? MaxT * H : 1);
  DeviceArray<uint32_t> output(MaxT * H);  // FP32 TP=2 wire, packed BF16 TP=1

  for (int T : {1, 63, 64, 65, 127, 128, 129, 186, 256, 384, 512}) {
    auto routes = [&](bool skew) {
      std::vector<float> host(T * E, -10.f);
      for (int t = 0; t < T; ++t)
        for (int k = 0; k < K; ++k)
          host[t * E + ((skew ? (t % 16 ? 0 : 1) : t * K) + k) % E] = 5.f - 0.1f * k;
      logits.upload(host);
    };
    auto body = [&](int tile, bool materialize) {
      work.tile_rows = tile;
      INGINE_TEST_CUDA(cudaMemsetAsync(counts.get(), 0, E * sizeof(int), s));
      pk::moe_topk(logits.get(), bias.get(), T, idx.get(), weights.get(), counts.get(), s);
      pk::moe_route(idx.get(), T, work, s);
      const Bf* a = act.get();
      if (materialize) pk::moe_gate_up(experts, x.get(), T, work, act.get(), s);
      else a = pk::moe_gate_up_for_down(experts, x.get(), T, work, act.get(), s);
      auto* out = reinterpret_cast<Bf*>(output.get());
      if (inter == pk::kInter) {
        pk::moe_down(experts, a, T, work, products.get(), s);
        pk::moe_combine(products.get(), weights.get(), T, out, s);
      } else {
        pk::moe_down_partial(experts, a, T, work, partial.get(), s);
        pk::moe_combine_partial(partial.get(), weights.get(), T, reinterpret_cast<float*>(output.get()), nullptr, s);
      }
    };
    auto result = [&] {
      INGINE_TEST_CUDA(cudaStreamSynchronize(s));
      auto v = output.download();
      v.resize(T * H / (inter == pk::kInter ? 2 : 1));
      return v;
    };
    if (T == 65 || T == 186) {
      const int tt = kb::moe_tile_rows(T);
      auto chain = [&] {
        auto input_work = kb::native_input_work(fmt, T, work, act.get());
        pk::quantize_moe_rows(x.get(), T, H, fmt, input_work, s);
        kb::moe_select(logits.get(), bias.get(), T, idx.get(), weights.get(), work, s);
        kb::native_gate_up(experts, T, tt, 128, input_work, work, act.get(), s);
        if (!fmt) pk::quantize_moe_rows(act.get(), T * K, inter, fmt, work, s);
        if (inter == pk::kInter) {
          kb::native_down(experts, T, tt, 128, work, products.get(), nullptr, s);
          pk::moe_combine(products.get(), weights.get(), T, reinterpret_cast<Bf*>(output.get()), s);
        } else {
          kb::native_down(experts, T, tt, 128, work, nullptr, partial.get(), s);
          pk::moe_combine_partial(partial.get(), weights.get(), T, reinterpret_cast<float*>(output.get()), nullptr, s);
        }
      };
      routes(false);
      chain();
      const auto uniform = result();
      DecodeGraphDefinition graph;
      graph.capture(s, chain);
      DecodeGraphExecutable exec;
      exec.instantiate(graph);
      for (bool skew : {true, false}) {
        routes(skew);
        chain();
        const auto eager = result();
        INGINE_CHECK(skew ? eager != uniform : eager == uniform);
        INGINE_TEST_CUDA(cudaMemsetAsync(output.get(), 0xff, eager.size() * sizeof(uint32_t), s));
        exec.launch(s);
        INGINE_CHECK(result() == eager);
        body(32, true);
        auto prefill = result();
        for (int j = 0; j < T * H; ++j) {
          auto value = [&](const auto& bits) {
            if (inter == pk::kInter) {
              uint16_t u = uint16_t(bits[j / 2] >> (16 * (j % 2)));
              return std::bit_cast<float>(uint32_t(u) << 16);
            }
            return std::bit_cast<float>(bits[j]);
          };
          const float ref = value(prefill);
          INGINE_CHECK(std::fabs(value(eager) - ref) <= .01f * std::fabs(ref) + .001f);
        }
      }
    }
    for (int tile : {32, 128}) {
      routes(false);
      body(tile, false);  // initialize attributes outside capture
      const auto uniform = result();
      DecodeGraphDefinition graph;
      graph.capture(s, [&] { body(tile, false); });
      DecodeGraphExecutable exec;
      exec.instantiate(graph);
      for (bool skew : {true, false}) {
        routes(skew);
        body(tile == 32 ? 128 : 32, true);
        const auto expected = result();
        INGINE_CHECK(skew ? expected != uniform : expected == uniform);
        INGINE_TEST_CUDA(cudaMemsetAsync(output.get(), 0xff, expected.size() * sizeof(uint32_t), s));
        exec.launch(s);
        INGINE_CHECK(result() == expected);
      }
      if (inter == pk::kInter && (T == 1 || T == 128)) {
        routes(true);
        body(tile, true);
        const auto ref = result();
        INGINE_TEST_CUDA(cudaMemsetAsync(output.get(), 0xff, ref.size() * sizeof(uint32_t), s));
        work.tile_rows = tile;
        INGINE_TEST_CUDA(cudaMemsetAsync(counts.get(), 0, E * sizeof(int), s));
        pk::moe_topk(logits.get(), bias.get(), T, idx.get(), weights.get(), counts.get(), s);
        pk::moe_route(idx.get(), T, work, s);
        const Bf* a = pk::moe_gate_up_for_down(experts, x.get(), T, work, act.get(), s);
        pk::moe_down_combine(experts, a, T, work, weights.get(), acc.get(), reinterpret_cast<Bf*>(output.get()), s);
        const auto fused = result();
        INGINE_CHECK(fused.size() == ref.size());
        const auto* rb = reinterpret_cast<const Bf*>(ref.data());
        const auto* fb = reinterpret_cast<const Bf*>(fused.data());
        for (int i = 0; i < T * H; ++i)
          INGINE_CHECK(std::fabs(bf16_to_float(rb[i]) - bf16_to_float(fb[i])) <= 2e-2f);
      }
    }
    std::printf("PASS fmt=%d I=%d T=%d both tiles and routing distributions\n", fmt, inter, T);
  }
}
// Exercise every n8 boundary with nonuniform gate/up rows. Materialize the
// prefill intermediate and quantize it separately to check the fused MX stores.
void gate_up_fragments(int fmt, int inter, cudaStream_t stream) {
  const int wbytes = fmt ? H : H / 2, group = fmt ? 32 : 16;
  Rng rng(1587);
  std::vector<uint8_t> w(2 * inter * wbytes), ws(2 * inter * (H / group));
  for (auto& v : w) {
    auto u = rng.next();
    v = fmt ? uint8_t((u & 0x80) | (0x28 + u % 24)) : uint8_t(u);
  }
  for (size_t j = 0; j < ws.size(); ++j) ws[j] = (fmt ? 122 : 43) + ((j + j / (H / group)) % 6);
  DeviceArray<uint8_t> weights(w), scales(ws);
  DeviceArray<float> factor(std::vector<float>{.375f});
  pk::MoeExperts e{fmt, weights.get(), scales.get(), factor.get(), nullptr, nullptr, nullptr, inter};
  for (int n : {1, 7, 8, 9, 15, 16, 17, 23, 24, 25, 31, 32}) {
    std::vector<Bf> host(n * H, float_to_bf16(0.f));
    std::vector<int> pairs(n);
    for (int t = 0; t < n; ++t) {
      pairs[t] = n - 1 - t;
      if (t % 7 == 2) continue;
      const int terms = t % 2 ? 8 : 1;
      for (int j = 0; j < terms; ++j) {
        const int k = j == 0 && t % 4 == 0 ? H - 1 : (37 * t + 257 * j) % H;
        host[t * H + k] = float_to_bf16(float(1 + t % 8) * (j % 2 ? -.125f : .25f));
      }
    }
    DeviceArray<Bf> x(host), act(n * K * inter), reference(n * inter);
    DeviceArray<uint8_t> codes(n * H), sc(n * H / 16);
    DeviceArray<float> af(n);
    DeviceArray<int> tile_n(1), token(pairs);
    DeviceArray<int4> tiles(2);
    pk::MoeWork work{nullptr, tile_n.get(), tiles.get(), token.get(), nullptr, codes.get(), sc.get(), af.get()};
    work.tile_rows = 32;
    work.force_native = true;
    tile_n.upload({1});
    tiles.upload({make_int4(0, 0, n, 0)});
    pk::moe_gate_up(e, x.get(), n, work, reference.get(), stream);
    if (fmt) pk::quantize_moe_rows(reference.get(), n, inter, fmt, work, stream);
    INGINE_TEST_CUDA(cudaStreamSynchronize(stream));
    const auto expected = reference.download();
    const auto ref_codes = codes.download(), ref_scales = sc.download();
    for (int tt : {16, 32}) {
      std::vector<int4> route;
      for (int i = 0; i < n; i += tt) route.push_back(make_int4(0, i, std::min(tt, n - i), 0));
      tiles.upload(route);
      tile_n.upload({int(route.size())});
      for (int rows : {64, 128}) {
        auto input = kb::native_input_work(fmt, n, work, act.get());
        pk::quantize_moe_rows(x.get(), n, H, fmt, input, stream);
        if (fmt) {
          INGINE_TEST_CUDA(cudaMemsetAsync(codes.get(), 0xff, codes.count, stream));
          INGINE_TEST_CUDA(cudaMemsetAsync(sc.get(), 0xff, sc.count, stream));
        } else {
          INGINE_TEST_CUDA(cudaMemsetAsync(act.get(), 0xff, n * inter * sizeof(Bf), stream));
        }
        kb::native_gate_up(e, n, tt, rows, input, work, act.get(), stream);
        INGINE_TEST_CUDA(cudaStreamSynchronize(stream));
        if (fmt) {
          const auto actual = codes.download(), actual_sc = sc.download();
          INGINE_CHECK(std::equal(actual.begin(), actual.begin() + n * inter, ref_codes.begin()));
          const int stride = (inter / 32 + 3) / 4 * 4;
          for (int t = 0; t < n; ++t)
            INGINE_CHECK(std::memcmp(actual_sc.data() + t * stride, ref_scales.data() + t * stride, inter / 32) == 0);
        } else {
          const auto actual = act.download();
          INGINE_CHECK(std::memcmp(actual.data(), expected.data(), n * inter * sizeof(Bf)) == 0);
        }
      }
    }
  }
}

// Independent encoded-input oracle. Expert 0 is empty; experts 1 and 2 have n
// tokens each, in reverse output order. The padded MX activation scale stride
// deliberately differs from the 18-byte checkpoint stride at K=576.
void encoded_down(int fmt, int inter, cudaStream_t stream) {
  const int block = fmt ? 32 : 16, bytes = fmt ? inter : inter / 2;
  const int ws = inter / block, as = (ws + 3) / 4 * 4;
  Rng rng(9143);
  std::vector<uint8_t> w(3 * H * bytes), scales(3 * H * ws);
  auto random_code = [&]() -> uint8_t {
    const auto u = rng.next();
    return fmt ? uint8_t((u & 0x80) | (0x28 + u % 24)) : uint8_t(u);
  };
  for (auto& v : w) v = random_code();
  for (size_t i = 0; i < scales.size(); ++i) scales[i] = (fmt ? 121 : 49) + ((i + i / ws) % 6);
  std::vector<float> wf{1.f, .25f, .75f};
  DeviceArray<uint8_t> dw(w), ds(scales);
  DeviceArray<float> factors(wf);
  pk::MoeExperts e{fmt, nullptr, nullptr, nullptr, dw.get(), ds.get(), factors.get(), inter};
  auto decode = [&](const uint8_t* row, int k) {
    constexpr float table[]{0, .5f, 1, 1.5f, 2, 3, 4, 6};
    if (fmt) return e4m3_to_float(row[k]);
    const int bits = (row[k / 2] >> (4 * (k % 2))) & 15;
    return (bits & 8 ? -1.f : 1.f) * table[bits & 7];
  };
  auto scale = [&](uint8_t v) { return fmt ? std::ldexp(1.f, int(v) - 127) : e4m3_to_float(v); };
  for (int n : {1, 7, 8, 9, 15, 16, 17, 23, 24, 25, 31, 32}) {
    const int pairs = 2 * n;
    std::vector<int> dst(pairs);
    std::vector<float> af(pairs);
    std::vector<uint8_t> a(pairs * bytes), sc(pairs * as, 0xff);
    for (int i = 0; i < pairs; ++i) {
      dst[i] = pairs - 1 - i;
      af[i] = .25f * (1 + i % 7);
      for (int j = 0; j < ws; ++j) sc[i * as + j] = (fmt ? 124 : 54) + (i + j) % 4;
    }
    DeviceArray<int> d_dst(dst), count(1);
    DeviceArray<int4> tiles(4);
    DeviceArray<float> d_af(af), partial(pairs * H);
    DeviceArray<Bf> down(pairs * H);
    DeviceArray<uint8_t> codes(a), d_sc(sc);
    pk::MoeWork work{nullptr, count.get(), tiles.get(), nullptr, d_dst.get(), codes.get(), d_sc.get(), d_af.get()};
    for (bool sparse : {true, false}) {
      for (int i = 0; i < pairs; ++i) {
        auto* row = a.data() + i * bytes;
        // Include the last instruction of the partial K chunk and both nibble positions.
        if (sparse) {
          const int k = i % 3 == 0 ? inter - 1 : (i * 37 + n) % inter;
          if (i != 1) row[fmt ? k : k / 2] = fmt ? 0x38 : uint8_t(2 << (4 * (k % 2)));
        } else {
          for (int j = 0; j < bytes; ++j) row[j] = i == 1 ? 0 : random_code();
        }
      }
      codes.upload(a);
      for (int tt : {16, 32}) {
        std::vector<int4> route;
        for (int expert = 1; expert <= 2; ++expert)
          for (int i = 0; i < n; i += tt)
            route.push_back(make_int4(expert, (expert - 1) * n + i, std::min(tt, n - i), 0));
        tiles.upload(route);
        count.upload({int(route.size())});
        for (int rows : {64, 128}) {
          INGINE_TEST_CUDA(cudaMemsetAsync(partial.get(), 0xff, partial.count * sizeof(float), stream));
          INGINE_TEST_CUDA(cudaMemsetAsync(down.get(), 0xff, down.count * sizeof(Bf), stream));
          kb::native_down(e, n, tt, rows, work, nullptr, partial.get(), stream);
          kb::native_down(e, n, tt, rows, work, down.get(), nullptr, stream);
          INGINE_TEST_CUDA(cudaStreamSynchronize(stream));
          const auto fp = partial.download();
          const auto bf = down.download();
          for (int pair = 0; pair < pairs; ++pair) {
            const int expert = pair / n + 1;
            for (int c : {0, 1, 15, 16, 63, 127, H - 1}) {
              const int wr = expert * H + c;
              double dot = 0, magnitude = 0;
              for (int k = 0; k < inter; ++k) {
                const float lhs = decode(w.data() + wr * bytes, k) * scale(scales[wr * ws + k / block]);
                const float rhs = decode(a.data() + pair * bytes, k) * scale(sc[pair * as + k / block]);
                dot += double(lhs) * rhs;
                magnitude += std::fabs(double(lhs) * rhs);
              }
              const float outer = fmt ? 1.f : wf[expert] * af[pair];
              const float expected = float(dot) * outer;
              const int out = dst[pair] * H + c;
              if (sparse) INGINE_CHECK(std::bit_cast<uint32_t>(fp[out]) == std::bit_cast<uint32_t>(expected));
              else INGINE_CHECK(std::fabs(fp[out] - expected) <= 2e-5 * magnitude * outer + 1e-8);
              INGINE_CHECK(bf16_to_float(bf[out]) == round_bf16(fp[out]));
            }
          }
        }
      }
    }
  }
}
}  // namespace

int main() {
  if (ingine::test::skip_without_gpu()) return ingine::test::kSkip;
  if (!kb::native_moe_supported()) {
    std::fprintf(stderr, "skip: native_moe_supported() is false on this device/config\n");
    return ingine::test::kSkip;
  }
  cudaStream_t s;
  INGINE_TEST_CUDA(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
  for (int fmt : {0, 1})
    for (int inter : {1152, 576}) {
      gate_up_fragments(fmt, inter, s);
      encoded_down(fmt, inter, s);
      run(fmt, inter, s);
    }
  INGINE_TEST_CUDA(cudaStreamDestroy(s));
}
