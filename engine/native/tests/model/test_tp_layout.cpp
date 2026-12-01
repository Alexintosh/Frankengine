#include "model/tp_layout.h"

#include <algorithm>
#include <cstdio>
#include <stdexcept>

namespace {

using namespace ingine::model;

void check(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

void check_layout(int size, int sliding_stride, int full_stride) {
  int vocab_end = 0, expert_end[2]{};
  int min_vocab = UNPADDED_VOCAB, max_vocab = 0;
  for (int rank = 0; rank < size; ++rank) {
    const TpLayout tp(size, rank);
    check(tp.tp_size == size && tp.tp_rank == rank, "wrong world size or rank");
    check(tp.hkv_local * size == KV_HEADS && tp.hq_local * size == HEADS, "wrong local head count");
    check(tp.kv_dim_local == tp.hkv_local * HEAD_DIM && tp.q_dim_local == tp.hq_local * HEAD_DIM,
          "wrong local head dimensions");
    check(tp.projection_rows(false) * size == 8600 && tp.projection_rows(true) * size == 8664,
          "wrong packed projection size");
    check(tp.projection_stride(false) == sliding_stride && tp.projection_stride(true) == full_stride,
          "wrong aligned projection stride");
    for (int seg = 0; seg < NUM_SEGS; ++seg) {
      check(tp.weight_offset(seg + 1) - tp.weight_offset(seg) == tp.segment_rows(seg),
            "projection weight segments overlap or leave a gap");
      if (seg != SEG_SINK) check(tp.activation_offset(seg) % 4 == 0, "unaligned vector load offset");
    }

    check(tp.v_begin == vocab_end && tp.v_end == UNPADDED_VOCAB * (rank + 1) / size, "wrong vocab shard bounds");
    const int vocab_width = tp.v_end - tp.v_begin;
    min_vocab = std::min(min_vocab, vocab_width);
    max_vocab = std::max(max_vocab, vocab_width);
    vocab_end = tp.v_end;

    for (const bool nvfp4 : {false, true}) {
      const auto slice = tp.expert_slice(nvfp4);
      check(slice.begin == expert_end[nvfp4] && slice.width > 0, "expert slices overlap or leave a gap");
      expert_end[nvfp4] += slice.width;
      const int width = size == 8 && !nvfp4 ? (rank < 4 ? 160 : 128) : INTER / size;
      const int packed = size == 8 && nvfp4 ? 160 : width;
      check(slice.width == width && slice.packed == packed, "wrong logical or packed expert width");
      check(slice.begin % (nvfp4 ? 16 : 32) == 0, "unaligned checkpoint scale offset");
    }
  }
  check(vocab_end == UNPADDED_VOCAB, "vocab shards do not cover the vocabulary");
  check(max_vocab - min_vocab == (UNPADDED_VOCAB % size != 0), "wrong uneven vocabulary partition");
  check(expert_end[0] == INTER && expert_end[1] == INTER, "expert shards do not cover the checkpoint");
}

}  // namespace

int main() {
  try {
    check_layout(1, 8600, 8664);
    check_layout(2, 4300, 4332);
    check_layout(4, 2152, 2168);
    check_layout(8, 1076, 1084);
  } catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
  }
  return 0;
}
