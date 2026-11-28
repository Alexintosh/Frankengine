// Native grouped MoE at ragged verification widths. Change the router input in place after capture
// and compare every output element against the materialized activation path with the other tile size.
#include "common/test_util.h"
#include "core/decode_graph.h"
#include "kernels/prefill/prefill.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

namespace {
using namespace ingine;
using namespace ingine::test;
namespace pk = kernels::prefill;
using Bf = __nv_bfloat16;
constexpr int H = pk::kHidden, E = pk::kExperts, K = pk::kTopK, MaxT = 512;

void run(int fmt, int inter, cudaStream_t s) {
  const std::size_t up = std::size_t(E) * 2 * inter * H, down = up / 2;
  const int bytes_divisor = fmt ? 1 : 2, block = fmt ? 32 : 16;
  DeviceArray<uint8_t> gu(up / bytes_divisor), dn(down / bytes_divisor), gs(up / block), ds(down / block);
  DeviceArray<float> factors(std::vector<float>(E, 0.015625f)), bias(E), logits(MaxT * E), weights(MaxT * K);
  INGINE_TEST_CUDA(cudaMemsetAsync(gu.get(), fmt ? 0x38 : 0x22, gu.count, s));
  INGINE_TEST_CUDA(cudaMemsetAsync(gs.get(), fmt ? 121 : 0x38, gs.count, s));
  INGINE_TEST_CUDA(cudaMemsetAsync(ds.get(), fmt ? 121 : 0x38, ds.count, s));
  for (int e = 0; e < E; ++e) {
    const int bits = fmt ? 0x28 + (e % 24) : 0x11 * (1 + e % 7);
    INGINE_TEST_CUDA(cudaMemsetAsync(dn.get() + e * (dn.count / E), bits, dn.count / E, s));
  }
  pk::MoeExperts experts{fmt, gu.get(), gs.get(), factors.get(), dn.get(), ds.get(), factors.get(), inter};
  constexpr int pairs = MaxT * K;
  DeviceArray<int> idx(pairs), counts(E), cursors(E), tiles_n(1), token(pairs), dst(pairs);
  DeviceArray<int4> tiles(pk::moe_max_tiles(MaxT, 32));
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
}  // namespace

int main() {
  if (ingine::test::skip_without_gpu()) return ingine::test::kSkip;
  cudaStream_t s;
  INGINE_TEST_CUDA(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
  for (int fmt : {0, 1})
    for (int inter : {1152, 576}) run(fmt, inter, s);
  INGINE_TEST_CUDA(cudaStreamDestroy(s));
}
