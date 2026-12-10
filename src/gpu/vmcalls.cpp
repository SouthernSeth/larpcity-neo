// larp-gpu vmcalls.rs: the counts of our memory-map calls by phase and kind,
// and their report (include/larp/gpu/vmcalls.h).
#include "larp/gpu/vmcalls.h"

#include <array>
#include <atomic>
#include <chrono>
#include <format>
#include <string_view>

#include "larp/core/log.h"

namespace larp::gpu::vmcalls {

namespace {

constexpr std::string_view kModule = "larp_gpu::vmcalls";
constexpr auto kRelaxed = std::memory_order_relaxed;

constexpr std::array<std::string_view, kKinds> kKindNames = {
    "write watch",
    "write watch failing",
    "protect",
    "query",
    "read",
    "write",
    "map (runtime)",
    "unmap (runtime)",
    "placeholder split (runtime)",
    "placeholder split failing (runtime)",
    "read in place (no call)",
};

constexpr std::array<std::string_view, kPhases> kPhaseNames = {
    "outside submissions (all threads)",
    "submission: before preparing",
    "submission: one asking",
    "submission: refreshes and other steps",
    "submission: snapshots",
    "submission: card copies sent up",
    "submission: waiting for the card",
    "submission: copying back",
    "the pass over the heap's views (a recording thread)",
    "submission: waiting for the relay to land flights",
    "the relay thread landing flights",
    "submission: refreshes, of one copy before shader-written ranges of it are declared",
    "submission: refreshes, flushes of fewer than four copies",
    "submission: refreshes, flushes spread over threads",
    "submission: steps of ours, title buffer copies and fills on the CPU",
    "submission: shader-written ranges declared",
};

// Per phase and kind: calls, microseconds, calls of a millisecond or more,
// their microseconds.
std::array<std::array<std::array<std::atomic<u64>, 4>, kKinds>, kPhases> g_calls{};
// Per phase: wall microseconds on the submitting thread (exclusive of the
// phases entered inside it).
std::array<std::atomic<u64>, kPhases> g_wall{};
// Per phase: write-watch askings not made because the memory is a known view.
std::array<std::atomic<u64>, kPhases> g_spared{};
// The runtime's reports of views mapped or unmapped: reports, bytes,
// microseconds of our bookkeeping in them.
std::array<std::atomic<u64>, 3> g_remapped{};
// The runtime's scattered mappings: calls, pages, runs; pages mapped where
// they were shown already; splits not made as the range was a known
// placeholder, those mappings failing.
std::array<std::atomic<u64>, 6> g_mappings{};
// Return addresses of the title's direct XMemMapPhysicalPages calls counted
// apart, claimed in turn (0 free); the title's image. Kept for the run.
std::array<std::atomic<uptr>, kCallers> g_callers{};
std::atomic<uptr> g_image{0};
// Changes of mapping by origin: scattered mappings, the title's direct calls
// from each of g_callers, from elsewhere. Each: map calls, pages mapped,
// clear calls, pages cleared.
std::array<std::array<std::atomic<u64>, 4>, kCallers + 2> g_origins{};
// Guarded blocks whose aliases were released, protection changes that gave
// aliases write access back.
std::array<std::atomic<u64>, 2> g_aliases{};
// The longest call since the last report, microseconds, and its kind (the
// kind is kept across reports, as the Rust keeps it).
std::array<std::atomic<u64>, 2> g_longest{};

// The thread's phase and since when (ns of the clock; `has` false: never
// switched).
struct Now {
  u8 phase = 0;
  bool has = false;
  u64 since = 0;
};
thread_local Now t_now;

u64 steady_ns() noexcept {
  return static_cast<u64>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
          .count());
}
std::atomic<detail::Clock> g_clock{&steady_ns};
std::atomic<void (*)(f64)> g_watch_calls_report{nullptr};

// Microseconds whole, as Duration::as_micros truncates.
constexpr u64 micros(u64 ns) noexcept { return ns / 1000; }

// AtomicU64::fetch_max: the value before.
u64 fetch_max(std::atomic<u64>& a, u64 v) noexcept {
  u64 seen = a.load(kRelaxed);
  while (seen < v && !a.compare_exchange_weak(seen, v, kRelaxed, kRelaxed)) {
  }
  return seen;
}

f64 as_f64(u64 v) noexcept { return static_cast<f64>(v); }

}  // namespace

void set_vmcalls_hooks(const VmcallsHooks& hooks) noexcept {
  g_watch_calls_report.store(hooks.watch_calls_report, kRelaxed);
}

Entered::~Entered() {
  if (live_) detail::switch_to(was_);
}

Remapped::~Remapped() {
  if (live_) g_remapped[2].fetch_add(micros(detail::now_ns() - started_), kRelaxed);
}

void report(f64 frames) {
  if constexpr (kCounting) {
    for (const std::string& line : detail::report_lines(frames)) log_text(Level::Debug, kModule, line);
  } else {
    (void)frames;
  }
}

namespace detail {

void set_clock(Clock clock) noexcept { g_clock.store(clock != nullptr ? clock : &steady_ns, kRelaxed); }

u64 now_ns() noexcept { return g_clock.load(kRelaxed)(); }

void count(Vm kind, u64 ns) noexcept {
  const u64 us = micros(ns);
  const usize k = static_cast<usize>(kind);
  auto& c = g_calls[t_now.phase][k];
  c[0].fetch_add(1, kRelaxed);
  c[1].fetch_add(us, kRelaxed);
  if (us >= 1000) {
    c[2].fetch_add(1, kRelaxed);
    c[3].fetch_add(us, kRelaxed);
  }
  if (fetch_max(g_longest[0], us) < us) g_longest[1].store(k, kRelaxed);
}

u8 switch_to(u8 p) noexcept {
  const u64 now = now_ns();
  const u8 was = t_now.phase;
  if (t_now.has && was != 0) g_wall[was].fetch_add(micros(now - t_now.since), kRelaxed);
  t_now = Now{p, true, now};
  return was;
}

void count_spared() noexcept { g_spared[t_now.phase].fetch_add(1, kRelaxed); }

Remapped count_remapped(usize len) noexcept {
  g_remapped[0].fetch_add(1, kRelaxed);
  g_remapped[1].fetch_add(len, kRelaxed);
  return Remapped(now_ns());
}

void count_mapping_note(usize what, u64 n) noexcept {
  if (what < g_mappings.size()) g_mappings[what].fetch_add(n, kRelaxed);
}

void count_mapping_change(MappingOrigin origin, bool map, u64 pages) noexcept {
  usize o = 0;
  if (origin.title) {
    g_image.store(origin.image, kRelaxed);
    // The first kCallers addresses seen keep a slot each.
    usize slot = kCallers;
    if (origin.at != 0) {
      for (usize i = 0; i < kCallers; ++i) {
        uptr held = 0;
        if (g_callers[i].compare_exchange_strong(held, origin.at, kRelaxed, kRelaxed) || held == origin.at) {
          slot = i;
          break;
        }
      }
    }
    o = 1 + slot;
  }
  auto& c = g_origins[o];
  const usize i = map ? 0 : 2;
  c[i].fetch_add(1, kRelaxed);
  c[i + 1].fetch_add(pages, kRelaxed);
}

void count_aliases_released(usize opened) noexcept {
  g_aliases[0].fetch_add(1, kRelaxed);
  g_aliases[1].fetch_add(opened, kRelaxed);
}

std::vector<std::string> report_lines(f64 frames) {
  if (const auto watch = g_watch_calls_report.load(kRelaxed)) watch(frames);
  std::vector<std::string> lines;
  const auto per = [frames](u64 v) { return as_f64(v) / frames; };
  std::array<u64, 4> all{};
  for (usize p = 0; p < kPhases; ++p) {
    const u64 wall = g_wall[p].exchange(0, kRelaxed);
    const u64 spared = g_spared[p].exchange(0, kRelaxed);
    std::string text;
    const auto push = [&text](const std::string& s) {
      if (!text.empty()) text += ", ";
      text += s;
    };
    u64 inside = 0;
    for (usize k = 0; k < kKinds; ++k) {
      std::array<u64, 4> v{};
      for (usize i = 0; i < 4; ++i) v[i] = g_calls[p][k][i].exchange(0, kRelaxed);
      const auto [n, us, slow, slow_us] = v;
      if (n == 0) continue;
      inside += us;
      for (usize i = 0; i < 4; ++i) all[i] += v[i];
      push(std::format("{} {:.0f} calls {:.1f} ms ({:.1f} of a ms or more, {:.1f} ms)", kKindNames[k], per(n),
                       per(us) / 1e3, per(slow), per(slow_us) / 1e3));
    }
    if (spared > 0) push(std::format("write-watch askings spared as known views {:.0f}", per(spared)));
    if (wall == 0 && text.empty()) continue;
    lines.push_back(std::format("  memory-map calls per frame, {}: {} {:.1f} ms in the calls; {}", kPhaseNames[p],
                                p == 0 ? std::string("(no wall time counted),")
                                       : std::format("{:.1f} ms on the submitting thread,", per(wall) / 1e3),
                                per(inside) / 1e3, text.empty() ? std::string("none") : text));
  }
  {
    std::array<u64, 3> v{};
    for (usize i = 0; i < 3; ++i) v[i] = g_remapped[i].exchange(0, kRelaxed);
    const auto [views, bytes, us] = v;
    lines.push_back(std::format(
        "  views mapped or unmapped by the runtime per frame: {:.0f} ({:.1f} MB), our bookkeeping in them {:.1f} ms "
        "(with \"changes of title memory's mapping\": views per change)",
        per(views), per(bytes) / 1e6, per(us) / 1e3));
  }
  {
    std::array<u64, 6> v{};
    for (usize i = 0; i < 6; ++i) v[i] = g_mappings[i].exchange(0, kRelaxed);
    const auto [scatters, pages, runs, same, known, known_failed] = v;
    lines.push_back(std::format(
        "  the runtime's mappings per frame: {:.0f} scattered mappings of {:.0f} pages in {:.0f} runs of addresses "
        "that follow one another (a run goes to the system as one change); {:.0f} pages mapped where they were shown "
        "already (left as they are)",
        per(scatters), per(pages), per(runs), per(same)));
    lines.push_back(std::format(
        "  placeholder splits per frame: {:.0f} not made because the range was known to be exactly one placeholder "
        "(the view mapped with no split: one call, not two); {:.0f} of those mappings failed all the same and were "
        "split and mapped again (a wrong belief; expected near 0); the splits made are \"placeholder split "
        "(runtime)\" above, \"failing\" where the range was one placeholder already or lay over several",
        per(known), per(known_failed)));
  }
  const uptr image = g_image.load(kRelaxed);
  std::array<uptr, kCallers> callers{};
  for (usize i = 0; i < kCallers; ++i) callers[i] = g_callers[i].load(kRelaxed);
  for (usize o = 0; o < g_origins.size(); ++o) {
    std::array<u64, 4> v{};
    for (usize i = 0; i < 4; ++i) v[i] = g_origins[o][i].exchange(0, kRelaxed);
    const auto [maps, mapped, clears, cleared] = v;
    if (maps + clears == 0) continue;
    std::string from;
    if (o == 0) {
      from = "XMemMapPhysicalPages called by XMemMapPhysicalPagesScatter (one call per page)";
    } else if (o - 1 < kCallers) {
      const uptr at = callers[o - 1];
      if (image != 0 && at >= image)
        from = std::format("XMemMapPhysicalPages called by the title, returning to title+{:#x}", at - image);
      else
        from = std::format("XMemMapPhysicalPages called by the title, returning to {:#x}", at);
    } else {
      from = std::format("XMemMapPhysicalPages called by the title from other places (past the first {})", kCallers);
    }
    lines.push_back(std::format(
        "  changes of title memory's mapping per frame, from {}: {:.0f} calls mapping {:.0f} pages, {:.0f} calls "
        "clearing {:.0f} pages",
        from, per(maps), per(mapped), per(clears), per(cleared)));
  }
  {
    const u64 released = g_aliases[0].exchange(0, kRelaxed);
    const u64 opened = g_aliases[1].exchange(0, kRelaxed);
    lines.push_back(std::format(
        "  guards given up because the runtime remapped title memory (title_memory_remapped) per frame: {:.0f} "
        "guarded blocks whose aliases were released (release_aliases), {:.0f} protection changes giving those aliases "
        "write access back",
        per(released), per(opened)));
  }
  const u64 longest = g_longest[0].exchange(0, kRelaxed);
  const u64 kind_at = g_longest[1].load(kRelaxed);
  const std::string_view kind = kind_at < kKinds ? kKindNames[kind_at] : std::string_view("?");
  lines.push_back(std::format(
      "  memory-map calls per frame, all: {:.0f} calls {:.1f} ms, {:.1f} of a ms or more ({:.1f} ms); the longest "
      "{:.1f} ms ({})",
      per(all[0]), per(all[1]) / 1e3, per(all[2]), per(all[3]) / 1e3, as_f64(longest) / 1e3, kind));
  return lines;
}

}  // namespace detail

}  // namespace larp::gpu::vmcalls
