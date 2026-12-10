// shader_replace.rs's diagnostics (gpu/shader_replace.h): report(), the line the Rust builds with its `diagnostics`
// feature, built always here and said when diagnostics(). It reads the counters the folder (refused_count) and their
// use (counts, without_count) keep.
#include <atomic>
#include <format>

#include "larp/gpu/shader_replace.h"

namespace larp::gpu::shader_replace {

namespace {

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

void report() {
  if (!diagnostics()) return;
  const auto [replaced, refused, untranslated] = counts();
  const u64 without_translation = without_count();
  const std::string line = std::format(
      "shader replacements since the start: programs replaced, of which without a translation (an interface from the "
      "layout), files refused (when the folder was read or at the program's first use), files for programs that do "
      "not translate replaced={} without_translation={} refused={} untranslated={}",
      replaced, without_translation, refused, untranslated);
  if (const auto sink = g_sink.load(kRelaxed)) {
    sink(line);
  } else {
    replace_calls().log_debug(line);
  }
}

namespace detail {

void set_diagnostics(std::optional<bool> on) noexcept { g_forced.store(on ? (*on ? 1 : 0) : -1, kRelaxed); }

void set_line_sink(void (*sink)(std::string_view line)) noexcept { g_sink.store(sink, kRelaxed); }

}  // namespace detail

}  // namespace larp::gpu::shader_replace
