// What heapfeed_win.cpp (the feed) and heapfeed_diag.cpp (its check, the
// release's `diagnostics` feature) ask of each other. Private to larp_gpu.
#pragma once

#include <functional>
#include <span>
#include <string_view>
#include <utility>

#include "larp/core/log.h"
#include "larp/gpu/heapfeed.h"

namespace larp::gpu::heapfeed::diag {

using Range = std::pair<usize, usize>;

// ---- heapfeed_win.cpp's ----

// What the feed holds, as the check reads it under the feed's lock: the
// heap's title range [start, end), the model (the heap's bytes as the feed
// queued them, from the heap's start), the card's own ranges and the heap's
// named parts.
struct FeedView {
  usize start = 0;
  usize end = 0;
  std::span<const u8> model;
  std::span<const Range> cards_own;
  std::span<const Region> regions;
};
// Runs `f` under the feed's lock on what it holds. False, `f` not run, where
// the card buffer is not made or there is no model.
bool with_model(const std::function<void(const FeedView&)>& f);
// Runs `f` under the feed's lock.
void locked(const std::function<void()>& f);
// Title memory [at, at + n) into `into` as the check reads it: where it is,
// or through the kernel. False: neither could read it.
[[nodiscard]] bool read(usize at, u8* into, usize n);
// The transient pool's title range [from, to) (transient_pool).
[[nodiscard]] Range transient() noexcept;

// ---- heapfeed_diag.cpp's ----

// A line at the Rust's `level`: to the sink if one is set, else the log.
void emit(Level level, std::string_view line);
// An announcement `event` of [from, to) was queued, its bytes now in `model`
// (the heap's from `start`): each followed run whose first byte it covers
// and that nothing stated yet is stated by it. The caller holds the feed's
// lock.
void stated(usize from, usize to, Event event, std::span<const u8> model, usize start);
// The check's counts zeroed and what it follows let go (detail::reset).
void reset();

}  // namespace larp::gpu::heapfeed::diag
