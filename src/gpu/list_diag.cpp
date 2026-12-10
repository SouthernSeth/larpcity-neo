// list.rs's diagnostics (include/larp/gpu/list.h): whether they are kept,
// the DispatchX calls by their flags and the report's line of them, the
// counts of draws and dispatches, and the Rust's text of what the ops lines
// name (floats, the title's box and footprint).
#include "larp/gpu/list.h"

#include <atomic>
#include <format>
#include <map>
#include <mutex>
#include <string>
#include <vector>

#include "larp/core/log.h"
#include "larp/gpu/pipeline_state.h"

namespace larp::gpu::list {

namespace {

constexpr std::string_view kModule = "larp_gpu::list";
constexpr auto kRelaxed = std::memory_order_relaxed;

// -1: LARP_DIAGNOSTICS decides; 0, 1: set by the tests.
std::atomic<int> g_forced{-1};
std::atomic<void (*)(std::string_view)> g_sink{nullptr};

void emit(std::string_view line) {
  if (const auto sink = g_sink.load(kRelaxed))
    sink(line);
  else
    log_text(Level::Debug, kModule, line);
}

// DispatchX calls since the last report line, by the value of their flags.
std::mutex g_dispatch_x_mu;
std::map<u32, u64> g_dispatch_x;
// Of the DispatchX calls with USE_THREAD_DIMENSIONS that reached the host
// since the last report line: the threads they asked for and the groups
// dispatched for them.
std::array<std::atomic<u64>, 2> g_dispatch_x_run{};

// Draws (any kind) and compute dispatches recorded since the last take.
std::atomic<u64> g_draws{0};
std::atomic<u64> g_dispatches{0};

}  // namespace

bool diagnostics() noexcept {
  const int forced = g_forced.load(kRelaxed);
#if defined(LARP_DIAGNOSTICS)
  return forced != 0;
#else
  return forced > 0;
#endif
}

void note_dispatch_x(u64 threads, u64 groups) noexcept {
  g_dispatch_x_run[0].fetch_add(threads, kRelaxed);
  g_dispatch_x_run[1].fetch_add(groups, kRelaxed);
}

void dispatch_x_line(f64 frames) {
  std::map<u32, u64> by;
  {
    const std::lock_guard lock(g_dispatch_x_mu);
    by = std::exchange(g_dispatch_x, {});
  }
  std::string shown;
  for (const auto& [flags, n] : by) {
    if (!shown.empty()) shown += ", ";
    shown += std::format("{:#x}: {:.1f}", flags, static_cast<f64>(n) / frames);
  }
  const f64 threads = static_cast<f64>(g_dispatch_x_run[0].exchange(0, kRelaxed)) / frames;
  const f64 groups = static_cast<f64>(g_dispatch_x_run[1].exchange(0, kRelaxed)) / frames;
  emit(std::format(
      "  DispatchX calls per frame by their flags: [{}]; those with bit 5 (x y z count threads) that ran asked for "
      "{:.1f} threads and {:.1f} groups were dispatched (each count divided by the program's group size, rounded up)",
      shown, threads, groups));
}

std::pair<u64, u64> take_counts() noexcept {
  return {g_draws.exchange(0, kRelaxed), g_dispatches.exchange(0, kRelaxed)};
}

namespace detail {

// (list_win.cpp's count_draw, count_dispatch and dispatch_x.)
void count_draw_diag() noexcept { g_draws.fetch_add(1, kRelaxed); }
void count_dispatch_diag() noexcept { g_dispatches.fetch_add(1, kRelaxed); }
void count_dispatch_x(u32 flags) {
  const std::lock_guard lock(g_dispatch_x_mu);
  ++g_dispatch_x[flags];
}

void set_diagnostics(std::optional<bool> on) noexcept { g_forced.store(on ? (*on ? 1 : 0) : -1, kRelaxed); }

void set_line_sink(void (*sink)(std::string_view line)) noexcept { g_sink.store(sink, kRelaxed); }

std::string display_f32(f32 v) {
  // Display is Debug without its exponent and without the ".0" of a whole
  // number.
  std::string text = pipeline::detail::debug_f32(v);
  const usize e = text.find('e');
  if (e == std::string::npos) {
    if (text.ends_with(".0")) text.resize(text.size() - 2);
    return text;
  }
  const bool negative = text.starts_with('-');
  std::string digits;
  for (const char c : std::string_view(text).substr(negative ? 1 : 0, e - (negative ? 1 : 0)))
    if (c != '.') digits += c;
  const int exponent = std::stoi(text.substr(e + 1));
  std::string out = negative ? "-" : "";
  if (exponent < 0) {
    out += "0.";
    out.append(static_cast<usize>(-exponent - 1), '0');
    out += digits;
    return out;
  }
  const usize whole = static_cast<usize>(exponent) + 1;
  if (digits.size() <= whole) {
    out += digits;
    out.append(whole - digits.size(), '0');
    return out;
  }
  out += digits.substr(0, whole);
  out += '.';
  out += digits.substr(whole);
  return out;
}

std::string debug_f32x4(const std::array<f32, 4>& v) {
  return std::format("[{}, {}, {}, {}]", pipeline::detail::debug_f32(v[0]), pipeline::detail::debug_f32(v[1]),
                     pipeline::detail::debug_f32(v[2]), pipeline::detail::debug_f32(v[3]));
}

std::string debug_box(const std::array<u32, 6>* box) {
  if (box == nullptr) return "None";
  const std::array<u32, 6>& b = *box;
  return std::format("Some(D3D12_BOX {{ left: {}, top: {}, front: {}, right: {}, bottom: {}, back: {} }})", b[0], b[1],
                     b[2], b[3], b[4], b[5]);
}

std::string debug_footprint(bool some, const resource::PlacedFootprint& f) {
  if (!some) return "None";
  return std::format(
      "Some(PlacedFootprint {{ offset: {}, format: {}, width: {}, height: {}, depth: {}, row_pitch: {} }})", f.offset,
      f.format, f.width, f.height, f.depth, f.row_pitch);
}

std::vector<std::pair<u32, u64>> dispatch_x_counts() {
  const std::lock_guard lock(g_dispatch_x_mu);
  return {g_dispatch_x.begin(), g_dispatch_x.end()};
}

void reset_diagnostics() noexcept {
  {
    const std::lock_guard lock(g_dispatch_x_mu);
    g_dispatch_x.clear();
  }
  for (auto& n : g_dispatch_x_run) n.store(0, kRelaxed);
  g_draws.store(0, kRelaxed);
  g_dispatches.store(0, kRelaxed);
}

}  // namespace detail

}  // namespace larp::gpu::list
