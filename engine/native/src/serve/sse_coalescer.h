#pragma once

#include <span>
#include <string>
#include <utility>

#include "text/chat.h"

namespace ingine::serve {

// The sink consumes each event synchronously and owns the SSE framing.
class SseCoalescer {
 public:
  explicit SseCoalescer(std::size_t reserve_bytes = 0) {
    pending_.reasoning_content.reserve(reserve_bytes);
    pending_.content.reserve(reserve_bytes);
    argument_buffer_.reserve(reserve_bytes);
  }

  // Ordinary runs borrow the input span. Split malformed multi-channel events
  // into single-channel events for the duration of their callbacks.
  template <class Emit>
  static void for_each_run(std::span<const text::Delta> events, Emit&& emit) {
    while (!events.empty()) {
      const auto& d = events.front();
      const auto kind = channel(d);
      if (kind == Channel::mixed) {
        SseCoalescer split;
        auto single = [&](const text::Delta& part) { emit(std::span(&part, 1)); };
        split.push(d, single);
        split.flush(single);
      } else if (kind != Channel::empty) {
        std::size_t n = 1;
        while (n < events.size() && channel(events[n]) == kind) {
          const auto& next = events[n].tool_call;
          if (next && (next->id || next->index != d.tool_call->index)) break;
          ++n;
        }
        emit(events.first(n));
        events = events.subspan(n);
        continue;
      }
      events = events.subspan(1);
    }
  }

  template <class Emit>
  void flush(Emit&& emit) {
    if (channel(pending_) == Channel::empty) return;
    struct Reset {
      SseCoalescer& owner;
      ~Reset() { owner.clear(); }
    } reset{*this};
    emit(std::as_const(pending_));
  }

  template <class Emit>
  void push(const text::Delta& d, Emit&& emit) {
    if (!d.reasoning_content.empty()) {
      if (!pending_.content.empty() || pending_.tool_call) flush(emit);
      pending_.reasoning_content.append(d.reasoning_content);
    }
    if (!d.content.empty()) {
      if (!pending_.reasoning_content.empty() || pending_.tool_call) flush(emit);
      pending_.content.append(d.content);
    }
    if (d.tool_call) {
      const auto& tool = *d.tool_call;
      if (!pending_.tool_call || tool.id || pending_.tool_call->index != tool.index) {
        flush(emit);
        pending_.tool_call.emplace(text::ToolCallDelta{tool.index, tool.id, tool.name, {}});
        pending_.tool_call->arguments.swap(argument_buffer_);
      }
      pending_.tool_call->arguments.append(tool.arguments);
    }
  }

  template <class Emit>
  void round(std::span<const text::Delta> events, Emit&& emit) {
    for (const auto& d : events) push(d, emit);
    flush(emit);
  }

 private:
  enum class Channel { empty, reasoning, content, tool, mixed };
  static Channel channel(const text::Delta& d) {
    if (!d.reasoning_content.empty())
      return d.content.empty() && !d.tool_call ? Channel::reasoning : Channel::mixed;
    if (!d.content.empty()) return d.tool_call ? Channel::mixed : Channel::content;
    return d.tool_call ? Channel::tool : Channel::empty;
  }

  void clear() noexcept {
    pending_.content.clear();
    pending_.reasoning_content.clear();
    if (pending_.tool_call) {
      pending_.tool_call->arguments.swap(argument_buffer_);
      argument_buffer_.clear();
      pending_.tool_call.reset();
    }
  }

  text::Delta pending_;
  std::string argument_buffer_;
};

}  // namespace ingine::serve
