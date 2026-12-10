// texture.rs's diagnostics' own state (gpu/texture.h): whether they are kept, TextureHooks, where used's and
// unfed_line's lines go, and the tests' reset. used, unfed_line, title_written and mapped_bytes over the real modules
// are texture_win.cpp's; alias's parts texture_alias.cpp's.
#include <atomic>
#include <mutex>
#include <optional>
#include <string_view>

#include "larp/core/log.h"
#include "larp/gpu/texture.h"

namespace larp::gpu::texture {

namespace {

constexpr auto kRelaxed = std::memory_order_relaxed;

// -1: LARP_DIAGNOSTICS decides; 0, 1: set by the tests.
std::atomic<int> g_forced{-1};
std::atomic<void (*)(std::string_view)> g_sink{nullptr};
std::atomic<const TextureHooks*> g_hooks{nullptr};

}  // namespace

bool diagnostics() noexcept {
  const int forced = g_forced.load(kRelaxed);
#if defined(LARP_DIAGNOSTICS)
  return forced != 0;
#else
  return forced > 0;
#endif
}

void set_texture_hooks(const TextureHooks& hooks) noexcept {
  // The tables set stay for the process (a few per test run).
  g_hooks.store(new TextureHooks(hooks), std::memory_order_release);
}

const TextureHooks& texture_hooks() noexcept {
  const TextureHooks* h = g_hooks.load(std::memory_order_acquire);
  if (h != nullptr) return *h;
  static const TextureHooks none;
  return none;
}

namespace detail {

void set_diagnostics(std::optional<bool> on) noexcept { g_forced.store(on ? (*on ? 1 : 0) : -1, kRelaxed); }

void set_line_sink(void (*sink)(std::string_view line)) noexcept { g_sink.store(sink, kRelaxed); }

void reset_diagnostics() {
  Held& h = held();
  for (auto& n : h.unfed) n.store(0, kRelaxed);
  const std::lock_guard lock(h.seen_mu);
  h.seen.clear();
}

// A line of used's or unfed_line's: to the sink, else the log at debug.
void emit(std::string_view line) {
  if (const auto sink = g_sink.load(kRelaxed))
    sink(line);
  else
    log_text(Level::Debug, "larp_gpu::texture", line);
}

}  // namespace detail

}  // namespace larp::gpu::texture
