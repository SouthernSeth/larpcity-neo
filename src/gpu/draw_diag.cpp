// draw.rs's diagnostics' switch, lines, CELLS_READ, the counts of note_based
// and split_report, Views' reuse and record_check's tag (see
// gpu/draw_diag.h).
#include "larp/gpu/draw_diag.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <format>
#include <map>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include "larp/core/log.h"

namespace larp::gpu::draw {

namespace {

constexpr std::string_view kModule = "larp_gpu::draw";
constexpr auto kRelaxed = std::memory_order_relaxed;

// -1: LARP_DIAGNOSTICS decides; 0, 1: set by the tests.
std::atomic<int> g_forced{-1};
std::atomic<void (*)(std::string_view)> g_sink{nullptr};

void emit(std::string_view line) {
  if (const auto sink = g_sink.load(kRelaxed)) {
    sink(line);
  } else {
    log_text(Level::Debug, kModule, line);
  }
}

// BASED: indirect dispatches of programs with a group base executed as made,
// by indirect::Bound; SPLIT_BY: those split, by program.
std::array<std::atomic<u64>, 4> g_based{};
std::mutex g_split_lock;
std::map<std::string, u64> g_split_by;

}  // namespace

bool diagnostics() noexcept {
  const int forced = g_forced.load(kRelaxed);
#if defined(LARP_DIAGNOSTICS)
  return forced != 0;
#else
  return forced > 0;
#endif
}

void Views::reuse() {
  list = 0;
  reuse_vec(bound);
  indirect = false;
  reuse_vec(keys);
}

namespace detail {

void set_diagnostics(std::optional<bool> on) noexcept { g_forced.store(on ? (*on ? 1 : 0) : -1, kRelaxed); }

void set_line_sink(void (*sink)(std::string_view line)) noexcept { g_sink.store(sink, kRelaxed); }

std::tuple<usize, usize, u64>& cells_read() noexcept {
  thread_local std::tuple<usize, usize, u64> read{0, 0, 0};
  return read;
}

void note_based(std::optional<indirect::Bound> exempt, const std::string* split_hash) {
  if (exempt) g_based[static_cast<usize>(*exempt)].fetch_add(1, kRelaxed);
  if (split_hash != nullptr) {
    const std::lock_guard lock(g_split_lock);
    ++g_split_by[*split_hash];
  }
}

std::optional<u32> hash_tag(std::string_view hash) noexcept {
  // hash.get(..8): eight bytes that end a character.
  if (hash.size() < 8) return std::nullopt;
  if (hash.size() > 8 && (static_cast<u8>(hash[8]) & 0xC0) == 0x80) return std::nullopt;
  std::string_view digits = hash.substr(0, 8);
  // u32::from_str_radix: a leading '+' taken (not alone).
  if (digits.front() == '+') digits.remove_prefix(1);
  u32 value = 0;
  for (const char c : digits) {
    u32 d = 0;
    if (c >= '0' && c <= '9') {
      d = static_cast<u32>(c - '0');
    } else if (c >= 'a' && c <= 'f') {
      d = static_cast<u32>(c - 'a' + 10);
    } else if (c >= 'A' && c <= 'F') {
      d = static_cast<u32>(c - 'A' + 10);
    } else {
      return std::nullopt;
    }
    // (At most eight digits: no overflow.)
    value = value * 16 + d;
  }
  return value;
}

}  // namespace detail

void split_report(f64 frames) {
  std::array<f64, 4> based{};
  for (usize i = 0; i < 4; ++i) based[i] = static_cast<f64>(g_based[i].exchange(0, kRelaxed)) / frames;
  const auto [cpu, writer, screen, unread] = based;
  std::vector<std::pair<std::string, u64>> by;
  {
    const std::lock_guard lock(g_split_lock);
    by.assign(g_split_by.begin(), g_split_by.end());
    g_split_by.clear();
  }
  std::sort(by.begin(), by.end(), [](const auto& a, const auto& b) {
    if (a.second != b.second) return a.second > b.second;
    return a.first < b.first;
  });
  u64 sum = 0;
  for (const auto& [hash, n] : by) sum += n;
  const f64 split = static_cast<f64>(sum) / frames;
  std::string most;
  for (usize i = 0; i < by.size() && i < 16; ++i) {
    if (i > 0) most += ", ";
    most += std::format("{} {:.1f}", by[i].first, static_cast<f64>(by[i].second) / frames);
  }
  emit(std::format(
      "  indirect dispatches of programs that take their first group's number, per frame: {:.1f} executed as the "
      "title made them ({:.1f} bounded by the CPU's caps, {:.1f} by their writer's groups, {:.1f} by the screen's "
      "tiles, {:.1f} with no bound read and nothing read that passes the limit); {:.1f} executed in two parts "
      "through our clamp pass ({} programs), by program, most first: {}",
      cpu + writer + screen + unread, cpu, writer, screen, unread, split, by.size(), most));
  std::array<u64, 3> asked{};
  if (const auto f = draw_hooks().indirect_exempt_asked) {
    if (auto* atomics = f()) {
      for (usize i = 0; i < 3; ++i) asked[i] = (*atomics)[i].exchange(0, kRelaxed);
    }
  }
  const auto [over, largest, tag] = asked;
  emit(std::format(
      "  indirect records executed as made that asked more than 65,535 groups in a dimension (must be 0; a "
      "program that does belongs in indirect.rs OVER): {:.1f} per frame; the most groups in x one asked: {}; a "
      "program one of them was of: {}",
      static_cast<f64>(over) / frames, largest, over == 0 ? std::string("none") : std::format("{:08x}", tag)));
}

}  // namespace larp::gpu::draw
