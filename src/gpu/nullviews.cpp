// larp-gpu nullviews.rs: views draws read as null, counted, and the lines
// (include/larp/gpu/nullviews.h).
#include "larp/gpu/nullviews.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <format>
#include <map>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

#include "larp/core/log.h"

namespace larp::gpu::nullviews {

namespace {

constexpr std::string_view kModule = "larp_gpu::nullviews";
constexpr auto kRelaxed = std::memory_order_relaxed;

// Buffer views' whys from here on.
constexpr u8 kBufFirst = buffer_null::kNoCopy;
constexpr usize kReasons = 21;
constexpr std::array<std::string_view, kReasons> kNames = {
    "",
    "no entry",
    "another description",
    "no memory (address 0)",
    "refused by the host",
    "made, its texture not yet copied",
    "at an object's memory: no resource",
    "at an object's memory: no host texture",
    "at an object's memory: refused by the host",
    "a mip handle's view before its texture (its creation view)",
    "no host copy",
    "not on an element of its copy (a buffer of its own)",
    "not on an element, no buffer on the grid",
    "typeless, channels under 32 bits",
    "no elements",
    "no element inside its copy",
    "raw, refused by the host",
    "refused by the host (format, stride)",
    "unordered, copy not writable",
    "structured, not on 16 bytes (read raw)",
    "root view not on 16 bytes, its program adds no bias",
};

constexpr usize kPaths = 4;
constexpr std::array<std::string_view, kPaths> kPathNames = {
    "title slots as written",
    "title slots made for a draw",
    "views of lists",
    "root views",
};

constexpr usize kHows = 11;
constexpr std::array<std::string_view, kHows> kHowNames = {
    "structured as raw, shift 0",
    "structured as raw, shift 4",
    "structured as raw, shift 8",
    "structured as raw, shift 12",
    "the title's raw, shift 0",
    "the title's raw, shift 4",
    "the title's raw, shift 8",
    "the title's raw, shift 12",
    "structured, not on 16 bytes",
    "structured (stride or size)",
    "typed",
};

using Counts = std::array<u64, kReasons>;

// Buffer views made null since the last line, by path and why.
std::array<std::array<std::atomic<u64>, kReasons>, kPaths> g_made_null{};
std::array<std::atomic<u64>, 3> g_buffer_made{};
std::array<std::array<std::atomic<u64>, kHows>, 2> g_buffer_how{};
// Stage binds counted, for the line's denominator.
std::atomic<u64> g_binds{0};

// A table entry of a stage bind that reads a null placed texture view.
struct Seen {
  u8 why = 0;
  u8 slot = 0;     // root parameter
  u32 offset = 0;  // the entry's dword offset in the table
  descriptor::Placed view;
};

thread_local u8 t_made = 0;                   // why the last view this thread made reads nothing
thread_local std::vector<Seen> t_stage;       // the null entries of the stage bind this thread records
thread_local std::vector<u8> t_buffer_stage;  // its null buffer entries, by why
thread_local u64 t_mismatch_stage = 0;        // its entries read raw through a structured view
thread_local u8 t_path = kPathWritten;        // the path making views on this thread

struct Totals {
  Counts entries{};                                  // entries by why
  Counts binds{};                                    // stage binds with at least one, by why
  std::unordered_map<std::string, Counts> programs;  // since the last line
  u64 logged = 0;                                    // lines logged in full, in all and per program (since the start)
  std::unordered_map<std::string, u64> logged_by;
};

std::mutex g_lock;
Totals g_totals;
Totals g_buffer_totals;
std::unordered_map<std::string, u64> g_mismatch_totals;
std::unordered_map<std::string, Counts> g_root_totals;

std::atomic<void (*)(bool, std::string_view)> g_sink{nullptr};

void emit(bool warn, const std::string& text) {
  if (const auto sink = g_sink.load(kRelaxed))
    sink(warn, text);
  else
    log_text(warn ? Level::Warn : Level::Debug, kModule, text);
}

usize clamp_why(u8 why) noexcept { return std::min<usize>(why, kReasons - 1); }

std::string program_of(std::string_view stage, std::string_view hash) { return std::format("{} {}", stage, hash); }

u64 sum(const Counts& n) {
  u64 s = 0;
  for (const u64 v : n) s += v;
  return s;
}

std::string by_why(const Counts& n, f64 per) {
  std::string out;
  for (usize i = 1; i < kReasons; ++i) {
    if (n[i] == 0) continue;
    if (!out.empty()) out += ", ";
    out += std::format("{} {:.1f}", kNames[i], static_cast<f64>(n[i]) / per);
  }
  return out;
}

// Most first, then by name.
std::vector<std::pair<std::string, Counts>> ordered(std::unordered_map<std::string, Counts>&& programs) {
  std::vector<std::pair<std::string, Counts>> v(std::make_move_iterator(programs.begin()),
                                                std::make_move_iterator(programs.end()));
  std::sort(v.begin(), v.end(), [](const auto& a, const auto& b) {
    const u64 sa = sum(a.second), sb = sum(b.second);
    if (sa != sb) return sa > sb;
    return a.first < b.first;
  });
  return v;
}

std::string top(const std::vector<std::pair<std::string, Counts>>& programs, f64 frames) {
  std::string out;
  for (usize i = 0; i < programs.size() && i < 16; ++i) {
    if (i > 0) out += "; ";
    out += std::format("{}: {}", programs[i].first, by_why(programs[i].second, frames));
  }
  return out;
}

// Rust's {:?} of a slice of u32.
template <usize N>
std::string debug_list(const std::array<u32, N>& words, usize count) {
  std::string out = "[";
  for (usize i = 0; i < count; ++i) {
    if (i > 0) out += ", ";
    out += std::format("{}", words[i]);
  }
  return out + "]";
}

}  // namespace

void made(u8 why) noexcept { t_made = why; }

void made_null(u8 why) noexcept {
  t_made = why;
  const usize p = std::min<usize>(t_path, kPaths - 1);
  g_made_null[p][clamp_why(why)].fetch_add(1, kRelaxed);
}

void path(u8 p) noexcept { t_path = p; }

void clear() noexcept { t_made = 0; }

u8 last() noexcept { return t_made; }

u8 buffer_why(u8 why) noexcept { return why >= kBufFirst ? why : 0; }

std::string_view name(u8 why) noexcept { return why < kReasons ? kNames[why] : "an unknown reason"; }

void begin() {
  t_stage.clear();
  t_buffer_stage.clear();
  t_mismatch_stage = 0;
}

void note(u8 why, u8 slot, u32 offset, const descriptor::View& view) {
  if (why == kMismatch) {
    t_mismatch_stage += 1;
    return;
  }
  if (why >= kBufFirst) {
    t_buffer_stage.push_back(why);
    return;
  }
  const auto* placed = std::get_if<descriptor::Placed>(&view);
  if (why == 0 || placed == nullptr || placed->unordered || placed->resource[0] == 1) return;
  if (t_stage.size() < 64) t_stage.push_back(Seen{why, slot, offset, *placed});
}

void root_made(std::string_view stage, std::string_view hash) {
  const u8 why = t_made;
  if (why < kBufFirst) return;
  const std::lock_guard guard(g_lock);
  g_root_totals[program_of(stage, hash)][clamp_why(why)] += 1;
}

void end(std::string_view stage, std::string_view hash) {
  g_binds.fetch_add(1, kRelaxed);
  const u64 mismatched = std::exchange(t_mismatch_stage, 0);
  if (mismatched > 0) {
    const std::lock_guard guard(g_lock);
    g_mismatch_totals[program_of(stage, hash)] += mismatched;
  }
  const std::vector<u8> buffers = std::exchange(t_buffer_stage, {});
  if (!buffers.empty()) {
    const std::lock_guard guard(g_lock);
    Totals& t = g_buffer_totals;
    Counts& counts = t.programs[program_of(stage, hash)];
    std::array<bool, kReasons> any{};
    for (const u8 w : buffers) {
      const usize why = clamp_why(w);
      counts[why] += 1;
      t.entries[why] += 1;
      any[why] = true;
    }
    for (usize why = 0; why < kReasons; ++why) t.binds[why] += any[why] ? 1 : 0;
  }
  const std::vector<Seen> seen = std::exchange(t_stage, {});
  if (seen.empty()) return;
  constexpr u64 kLogged = 64;
  constexpr u64 kLoggedEach = 3;
  const std::string program = program_of(stage, hash);
  std::vector<std::string> lines;
  {
    const std::lock_guard guard(g_lock);
    Totals& t = g_totals;
    std::array<bool, kReasons> any{};
    Counts& counts = t.programs[program];
    for (const Seen& s : seen) {
      const usize why = clamp_why(s.why);
      counts[why] += 1;
      any[why] = true;
    }
    for (const Seen& s : seen) {
      const usize why = clamp_why(s.why);
      t.entries[why] += 1;
      u64& each = t.logged_by[program];
      if (t.logged < kLogged && each < kLoggedEach) {
        t.logged += 1;
        each += 1;
        const u64 address = u64{s.view.desc[10]} | u64{s.view.desc[11]} << 32;
        lines.push_back(std::format(
            "placed texture view: a draw reads one made null program={} root={} offset={} why={} address={:#x} "
            "view={} resource={}",
            program, s.slot, s.offset, kNames[why], address, debug_list(s.view.desc, 10),
            debug_list(s.view.resource, 14)));
      }
    }
    for (usize why = 0; why < kReasons; ++why) t.binds[why] += any[why] ? 1 : 0;
  }
  for (const std::string& l : lines) emit(true, l);
}

void count_made(usize which) noexcept {
  if (which < g_buffer_made.size()) g_buffer_made[which].fetch_add(1, kRelaxed);
}

void count_how(bool unordered, usize how) noexcept {
  if (how < kHows) g_buffer_how[unordered ? 1 : 0][how].fetch_add(1, kRelaxed);
}

void line(f64 frames) {
  const f64 binds = static_cast<f64>(g_binds.exchange(0, kRelaxed)) / frames;
  Counts entries, stage_binds;
  std::vector<std::pair<std::string, Counts>> programs;
  {
    const std::lock_guard guard(g_lock);
    entries = std::exchange(g_totals.entries, {});
    stage_binds = std::exchange(g_totals.binds, {});
    programs = ordered(std::exchange(g_totals.programs, {}));
  }
  emit(false, std::format("  placed texture views draws read as null, per frame ({:.0f} stage binds): entries by why "
                          "[{}]; stage binds with one, by why [{}]; by program, most first ({} programs) [{}]",
                          binds, by_why(entries, frames), by_why(stage_binds, frames), programs.size(),
                          top(programs, frames)));
  {
    const std::lock_guard guard(g_lock);
    entries = std::exchange(g_buffer_totals.entries, {});
    stage_binds = std::exchange(g_buffer_totals.binds, {});
    programs = ordered(std::exchange(g_buffer_totals.programs, {}));
  }
  std::array<f64, 3> made{};
  for (usize i = 0; i < 3; ++i) made[i] = static_cast<f64>(g_buffer_made[i].exchange(0, kRelaxed)) / frames;
  emit(false,
       std::format("  buffer views stages read as null, per frame: entries by why [{}]; stage binds with one, by "
                   "why [{}]; by program, most first ({} programs) [{}]; typed views not on an element of their "
                   "copy made on a buffer on its grid {:.1f} ({:.1f} of 12-byte elements), typeless typed views "
                   "made as their float format {:.1f}",
                   by_why(entries, frames), by_why(stage_binds, frames), programs.size(), top(programs, frames),
                   made[kMadeOnGrid], made[kMadeOnGrid12], made[kMadeAsFloat]));
  std::vector<std::pair<std::string, u64>> mismatched;
  {
    const std::lock_guard guard(g_lock);
    mismatched.assign(std::make_move_iterator(g_mismatch_totals.begin()),
                      std::make_move_iterator(g_mismatch_totals.end()));
    g_mismatch_totals.clear();
  }
  std::sort(mismatched.begin(), mismatched.end(), [](const auto& a, const auto& b) {
    if (a.second != b.second) return a.second > b.second;
    return a.first < b.first;
  });
  u64 mismatch_entries = 0;
  for (const auto& m : mismatched) mismatch_entries += m.second;
  std::string mismatch_top;
  for (usize i = 0; i < mismatched.size() && i < 16; ++i) {
    if (i > 0) mismatch_top += "; ";
    mismatch_top += std::format("{}: {:.1f}", mismatched[i].first, static_cast<f64>(mismatched[i].second) / frames);
  }
  emit(false, std::format("  buffer views stages read raw through a structured view not on 16 bytes, per frame: "
                          "entries {:.1f}; by program, most first ({} programs) [{}]",
                          static_cast<f64>(mismatch_entries) / frames, mismatched.size(), mismatch_top));
  const auto how = [frames](usize unordered) {
    std::string out;
    for (usize i = 0; i < kHows; ++i) {
      if (i > 0) out += ", ";
      out += std::format("{} {:.1f}", kHowNames[i],
                         static_cast<f64>(g_buffer_how[unordered][i].exchange(0, kRelaxed)) / frames);
    }
    return out;
  };
  const std::string shader = how(0);
  const std::string unordered = how(1);
  std::string nulls;
  for (usize p = 0; p < kPaths; ++p) {
    Counts n{};
    for (usize i = 0; i < kReasons; ++i) n[i] = g_made_null[p][i].exchange(0, kRelaxed);
    if (p > 0) nulls += "; ";
    nulls += std::format("{} [{}]", kPathNames[p], by_why(n, frames));
  }
  std::vector<std::pair<std::string, Counts>> roots;
  {
    const std::lock_guard guard(g_lock);
    roots = ordered(std::exchange(g_root_totals, {}));
  }
  emit(false, std::format("  buffer views made per frame, by how: shader views [{}]; unordered access views [{}]; made "
                          "null, by path and why: {}; root views made null, by program ({} programs) [{}]",
                          shader, unordered, nulls, roots.size(), top(roots, frames)));
}

namespace detail {

void set_line_sink(void (*sink)(bool warn, std::string_view line)) noexcept { g_sink.store(sink, kRelaxed); }

}  // namespace detail

}  // namespace larp::gpu::nullviews
