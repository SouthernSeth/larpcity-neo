// resource.rs's diagnostics that need no host (include/larp/gpu/resource.h):
// whether they are kept, where their lines go, brief, the creation's name,
// and a description as the Rust's Debug has it. The census, describe_at and
// the lines themselves are resource_win.cpp's.
#include "larp/gpu/resource.h"

#include <atomic>
#include <cstring>
#include <format>
#include <optional>
#include <string>
#include <string_view>

#include "larp/core/log.h"

namespace larp::gpu::resource {

namespace {

constexpr std::string_view kModule = "larp_gpu::resource";
constexpr auto kRelaxed = std::memory_order_relaxed;

// -1: LARP_DIAGNOSTICS decides; 0, 1: set by the tests.
std::atomic<int> g_forced{-1};
std::atomic<void (*)(std::string_view)> g_sink{nullptr};

}  // namespace

bool diagnostics() noexcept {
  const int forced = g_forced.load(kRelaxed);
#if defined(LARP_DIAGNOSTICS)
  return forced != 0;
#else
  return forced > 0;
#endif
}

Brief brief(const ResourceDesc& desc) noexcept {
  return {desc.width, desc.height, u32{desc.depth_or_array_size}, u32{desc.mip_levels}, desc.format};
}

Brief brief_of(const Words& desc) noexcept {
  ResourceDesc d;
  static_assert(sizeof d == sizeof desc);
  std::memcpy(&d, desc.data(), sizeof d);
  return brief(d);
}

std::string_view name(Creation creation) noexcept {
  switch (creation) {
    case Creation::Address:
      return "the title's object at an address";
    case Creation::Committed:
      return "committed";
    case Creation::Heap:
      return "placed in a heap";
    default:
      return "made for placed views at an object's memory";
  }
}

namespace detail {

void set_diagnostics(std::optional<bool> on) noexcept { g_forced.store(on ? (*on ? 1 : 0) : -1, kRelaxed); }

void set_line_sink(void (*sink)(std::string_view line)) noexcept { g_sink.store(sink, kRelaxed); }

void emit_line(bool warn, std::string_view line) {
  if (const auto sink = g_sink.load(kRelaxed))
    sink(line);
  else
    log_text(warn ? Level::Warn : Level::Debug, kModule, line);
}

std::string debug(const ResourceDesc& d) {
  return std::format(
      "ResourceDesc {{ dimension: {}, alignment: {}, width: {}, height: {}, depth_or_array_size: {}, mip_levels: {}, "
      "format: {}, sample_count: {}, sample_quality: {}, layout: {}, flags: {} }}",
      d.dimension, d.alignment, d.width, d.height, d.depth_or_array_size, d.mip_levels, d.format, d.sample_count,
      d.sample_quality, d.layout, d.flags);
}

}  // namespace detail

}  // namespace larp::gpu::resource
