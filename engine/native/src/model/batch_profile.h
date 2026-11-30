#pragma once

#include "core/device.h"

#include <algorithm>
#include <cstddef>
#include <map>
#include <string>
#include <string_view>
#include <vector>

namespace ingine::model {

// One timeline per independently replayable body. Its marker sequence is fixed for the lifetime of
// the owner. The eager warmup creates the events, and capture records external event nodes so graph
// replay produces fresh timestamps. The profiler drains each sample before reusing its markers.
class BatchTimeline {
 public:
  BatchTimeline() = default;
  BatchTimeline(const BatchTimeline&) = delete;
  BatchTimeline& operator=(const BatchTimeline&) = delete;
  ~BatchTimeline() { for (auto event : events_) cudaEventDestroy(event); }

  void begin(cudaStream_t s, const char* stage) {
    stream_ = s;
    used_ = 0;
    mark(s, stage);
  }
  void mark(cudaStream_t s, const char* next_stage) {
    if (used_ == events_.size()) {
      events_.push_back(nullptr);
      CUDA_CHECK(cudaEventCreate(&events_.back()));
      names_.push_back(next_stage);
    }
    names_[used_] = next_stage;
    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    CUDA_CHECK(cudaStreamIsCapturing(s, &capture));
    const unsigned int flags =
        capture == cudaStreamCaptureStatusActive ? cudaEventRecordExternal : cudaEventRecordDefault;
    CUDA_CHECK(cudaEventRecordWithFlags(events_[used_++], s, flags));
  }
  std::size_t marker_count() const { return used_; }
  void resume_after_prefix(std::size_t markers) { used_ = markers; }
  void collect(std::map<std::string, double>& ms, bool skipped_head) const {
    // A cached graph re-records these same external events. Drain this launch before reading them.
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    for (std::size_t i = 1; i < used_; ++i) {
      float elapsed;
      CUDA_CHECK(cudaEventElapsedTime(&elapsed, events_[i - 1], events_[i]));
      const char* stage = names_[i - 1];
      ms[skipped_head && std::string_view(stage) == "head" ? "other" : stage] += elapsed;
    }
  }

 private:
  std::vector<cudaEvent_t> events_;
  std::vector<const char*> names_;
  cudaStream_t stream_ = nullptr;
  std::size_t used_ = 0;
};

struct BatchProfile {
  struct Phase {
    std::map<std::string, std::map<std::string, double>> ms;
    std::map<std::string, int> graph_hits, graph_misses, graph_bypassed;
    struct Call {
      std::string body;
      int n, rows, head_rows, executed_head_rows;
      const char* moe_backend = nullptr;
      int moe_tile = 0, native_weight_rows = 0;
    };
    int propose_captures = 0, propose_first_sightings = 0, propose_cap_bypasses = 0, propose_padded_rows = 0;
    double propose_capture_ms = 0.;
    std::vector<Call> calls;
    struct Step { int n, target_rows, accepted_drafts; };
    std::vector<Step> steps;
    int proposed_drafts = 0, verified_drafts = 0, accepted_drafts = 0;
    struct Range {
      double min = 0, sum = 0, max = 0;
      int count = 0;
      void add(double x) {
        min = count ? std::min(min, x) : x;
        max = count ? std::max(max, x) : x;
        sum += x;
        ++count;
      }
    } active_experts, tile_occupancy;
  };
  std::map<std::string, Phase> phases;
  const char* phase = "cold_admission";
  bool routes = false;
  std::size_t peak_used_bytes = 0;
  BatchTimeline decoder, propose, commit, transfer;

  void sample_memory() {
    std::size_t free, total;
    CUDA_CHECK(cudaMemGetInfo(&free, &total));
    peak_used_bytes = std::max(peak_used_bytes, total - free);
  }
  void collect(const BatchTimeline& timeline, const char* name, bool skipped_head = false) {
    timeline.collect(phases[phase].ms[name], skipped_head);
    sample_memory();
  }
  void body(const BatchTimeline& timeline, const char* name, int n, int rows, int head_rows, bool eligible, bool cache_hit, int executed_head_rows = -1) {
    collect(timeline, name, head_rows == 0);
    auto& p = phases[phase];
    p.calls.push_back({name, n, rows, head_rows, executed_head_rows < 0 ? head_rows : executed_head_rows});
    if (!eligible) ++p.graph_bypassed[name];
    else if (cache_hit) ++p.graph_hits[name];
    else ++p.graph_misses[name];
  }
};

}  // namespace ingine::model
