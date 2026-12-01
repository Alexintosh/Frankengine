// Batched DFlash2 drafter: 5-layer block-diffusion drafter (block=8, GAMMA=7, sliding window W=2048)
// supporting c=1..32+ concurrent sequences with per-slot FP8/BF16 KV rings, clone_slot, and TP=2 sharded NVFP4 head.
#pragma once

#include "kernels/head/nvfp4_head.h"
#include "kernels/draft/dflash2_selector.h"
#include "model/model_data.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>

namespace ingine::model { class BatchDFlash2; }

namespace ingine::model::batch_dflash2_detail {
struct ProposeShape {
  int row_capacity, chunk_capacity, live_chunk_keys;
};
ProposeShape propose_shape(int n, int rows, int max_keys, bool bucketed);

// Device spans used by the replay fixture to detect stale reads and unwritten padding.
struct ProposeScratch {
  std::span<int> metadata;
  std::span<float> partial_o, partial_ml;
  std::span<__nv_bfloat16> hidden;
  static ProposeScratch inspect(BatchDFlash2& draft);
};
std::size_t selector_lattice_elements(int total_rows);
void launch_selector(int n, int total_rows, const std::int32_t* ids, const float* unary,
                     const __nv_bfloat16* projected, const __nv_bfloat16* pred, const __nv_bfloat16* succ,
                     const std::int32_t* anchors, const std::int32_t* row_map, const std::int32_t* prop_off,
                     const std::int32_t* prop_cnt, const float* temps, const std::uint64_t* seed, bool cumulative,
                     float* lattice, std::int32_t* tokens, float* confidence, kernels::draft::DFlash2Support support,
                     cudaStream_t stream, const int* live_rows = nullptr);
}  // namespace ingine::model::batch_dflash2_detail

namespace ingine::model {

class TpRuntime;
struct BatchProfile;

class BatchDFlash2Head {
 public:
  static constexpr int GAMMA = 7;

  BatchDFlash2Head(TpRuntime& tp, kernels::head::Nvfp4Matrix matrix, int max_seqs, cudaStream_t stream);
  ~BatchDFlash2Head();
  BatchDFlash2Head(const BatchDFlash2Head&) = delete;
  BatchDFlash2Head& operator=(const BatchDFlash2Head&) = delete;

  // Rank 0 passes `hidden` [n * 7, H]; rank 1 passes nullptr.
  void run(int n, const __nv_bfloat16* hidden = nullptr);
  // Both ranks pass the same compacted row count.
  void run_rows(int total_rows, const __nv_bfloat16* hidden = nullptr);
  const std::int32_t* ids() const;
  const float* values() const;
  std::size_t device_bytes() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

class BatchDFlash2 {
 public:
  static constexpr int BLOCK = 8;
  static constexpr int GAMMA = 7;
  static constexpr int WINDOW = 2048;
  static constexpr int MASK_TOKEN = 200056;
  static constexpr int COMMIT_PIECE = 2048;

  enum class Precision { MXFP8, BF16 };

  // checkpoint: directory containing DFlash2 model.safetensors.
  // w: target model Weights (provides embed, embed_norm, and optionally unembed_nvfp4).
  // head_override: optional full NVFP4 head if w.unembed_nvfp4 is not available (TP=1 without --head-nvfp4).
  // sharded_head: optional TP=2 sharded head (when non-null, takes precedence over w.unembed_nvfp4 / head_override).
  BatchDFlash2(const std::filesystem::path& checkpoint, const Weights& w, int slots, int max_seqs,
               cudaStream_t stream, Precision precision = Precision::MXFP8, bool kv_fp8 = true,
               const kernels::head::Nvfp4Matrix* head_override = nullptr,
               BatchDFlash2Head* sharded_head = nullptr, BatchProfile* profile = nullptr);
  ~BatchDFlash2();
  BatchDFlash2(const BatchDFlash2&) = delete;
  BatchDFlash2& operator=(const BatchDFlash2&) = delete;

  void reset_slot(int slot);
  void clone_slot(int src_slot, int dst_slot, int len);
  void import_solo_checkpoint(int slot, const void* solo_ckpt, std::size_t solo_ckpt_bytes, int len);

  // Target taps [sum count, 4, H] become draft context for each sequence i in 0..n-1.
  // Optional pinned_metadata holds 2*sum(count) ints and must remain untouched until the stream completes.
  void commit(int n, const std::int32_t* slots, const std::int64_t* start, const std::int32_t* count,
              const __nv_bfloat16* taps, std::span<int> pinned_metadata = {});

  struct Drafts {
    const std::int32_t* tokens;          // device int32 [n, 7]
    const float* conf;                  // device fp32 [n, 7]
    const std::int32_t* support_ids;     // device int32 [n, 7, 16], top-16 vocabulary IDs
    const float* support_probs;         // device fp32 [n, 7, 16], temperature-scaled or greedy one-hot
    const std::int32_t* support_picked;  // device int32 [n, 7], index of the draft in its support
  };
  // Optional host budgets are clamped to [1, GAMMA]. Positive host temperatures enable seeded sampling.
  // Unused output entries are zero, with support IDs set to -1.
  Drafts propose(int n, const std::int32_t* slots, const std::int32_t* anchors, const std::int64_t* pos,
                 const std::int32_t* max_drafts = nullptr, const float* temps = nullptr, std::uint64_t seed = 0);

  // Read-only device view [layer, position % WINDOW, channel] for byte-level cache comparisons.
  std::span<const std::byte> slot_ring(int slot, bool keys) const;
  int slots() const;
  int max_seqs() const;
  std::size_t device_bytes() const;

  static Precision default_precision();
  static bool default_kv_fp8();

 private:
  friend struct batch_dflash2_detail::ProposeScratch;
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace ingine::model
