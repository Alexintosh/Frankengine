#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "kernels/head/nvfp4_head.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>

namespace ingine::kernels::draft { struct RoundInputs; }

namespace ingine::model {

// In-order committed context. Proposal KV is held separately from the ring.
bool dflash2_full_head();
bool dflash2_shard_backbone();
bool dflash2_gqa(int tp_size = 1);
bool dflash2_shard_fp32();

class DFlash2Head;
class TpRuntime;

int batch_dflash2_max_ctx(int fallback, TpRuntime* tp, cudaStream_t stream);

class DFlash2 {
 public:
  static constexpr int block = 8;
  static constexpr int mask_token = 200056;
  DFlash2(const std::filesystem::path& checkpoint, cudaStream_t stream, bool nvfp4,
          TpRuntime* tp = nullptr, int tp_size = 1, int tp_rank = 0);
  ~DFlash2();

  void bind_head(kernels::head::Nvfp4Matrix head, const __nv_bfloat16* embed,
                 const float* embed_norm);
  void bind_sharded_head(DFlash2Head& head, const __nv_bfloat16* embed, const float* embed_norm);
  void bind_backbone_only(const __nv_bfloat16* embed, const float* embed_norm);
  bool is_sharded() const;
  bool persistent_draft_enabled() const;
  int block_size() const;
  int tp_size() const;
  int tp_rank() const;
  void warmup();
  const int* propose(int anchor);
  const int* propose(int anchor, float temperature, std::uint64_t seed);
  const float* confidence() const;
  const std::int32_t* candidate_ids() const;  // top-16 input to the selector, also valid for greedy
  bool cumulative_confidence() const;
  // Device support of the last sampled proposal, owned by rank 0.
  const std::int32_t* support_ids() const;
  const float* support_probs() const;
  const std::int32_t* support_picked() const;
  void reset();
  int length() const;
  // The caller supplies a device buffer of checkpoint_bytes() on this rank.
  std::size_t checkpoint_bytes() const;
  void save_checkpoint(void* dst);
  void adopt_checkpoint(int len);
  void restore_checkpoint(const void* src, int len);
  void commit(const __nv_bfloat16* taps, int n, int start, bool decode = false);
  const __nv_bfloat16* forward(const __nv_bfloat16* embeddings);
  const int* select(const int* candidates, const float* unary, const int* anchor);

  // Device-driven solo speculation. advance commits the latest verify result
  // and returns whether the next proposal was enqueued. advanced updates the
  // host length after the round result is available.
  bool supports_device_loop() const;
  const int* tokens_device() const;
  void bind_round(const kernels::draft::RoundInputs& round);
  bool advance(int position, bool propose_next, float temperature, std::uint64_t seed);
  void advanced(int count);
  void trim_advance(const __nv_bfloat16* taps, int position, int kept, int committed);

  // Single-GPU two-rank simulation helpers for parity verification (rank0 and rank1 constructed with
  // tp == nullptr, tp_size == 2, tp_rank == 0 / 1 on the same stream).
  static const __nv_bfloat16* forward_pair(DFlash2& rank0, DFlash2& rank1,
                                           const __nv_bfloat16* embeddings,
                                           bool fp32_reduce = false);
  static const int* propose_pair(DFlash2& rank0, DFlash2& rank1, int anchor,
                                 bool fp32_reduce = false);

 private:
  const int* propose(int anchor, float temperature, std::uint64_t seed, bool warming_up);
  void launch_proposal(int max_position, bool may_be_short = false);
  void propose_sharded_head(const __nv_bfloat16* hidden, bool replicated);
  struct Impl;
  std::unique_ptr<Impl> impl_;
  int checkpoint_length_ = -1;
};

class DFlash2Head {
 public:
  DFlash2Head(TpRuntime& tp, kernels::head::Nvfp4Matrix matrix, cudaStream_t stream,
              int block_size = DFlash2::block);
  ~DFlash2Head();
  void run(const __nv_bfloat16* hidden = nullptr, bool replicated = false, bool run_merge = true);
  int block_size() const;
  const int* ids() const;
  const float* values() const;

 private:
  friend class DFlash2;
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace ingine::model
