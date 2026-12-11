// copystat.rs (include/larp/gpu/copystat.h): the counters since the last line,
// the ranges copied whole, refreshed and compared, the waits for the card,
// the timing run's commands, the frame account by thread, the title's fence
// events, and the log that says them.
#include "larp/gpu/copystat.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <format>
#include <limits>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <system_error>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include "larp/core/log.h"
#include "larp/core/platform.h"
#include "larp/gpu/pipeline.h"
#include "larp/gpu/regions.h"
#include "larp/gpu/resource.h"
#include "larp/gpu/watch.h"

namespace larp::gpu::copystat {

namespace {

constexpr std::string_view kModule = "larp_gpu::copystat";
constexpr auto kRelaxed = std::memory_order_relaxed;
// host.rs's STAMPS: the timestamps a host list takes in the timing run.
constexpr u32 kStamps = 4096;

// -1: LARP_DIAGNOSTICS decides; 0, 1: set by the tests.
std::atomic<int> g_forced{-1};
std::atomic<void (*)(std::string_view)> g_sink{nullptr};

constexpr CopystatHooks default_hooks() noexcept {
  CopystatHooks h;
  h.regions_refreshed = &regions::refreshed;
  h.regions_compared = &regions::compared;
  h.regions_log = &regions::log;
  h.log_memory = &log_memory;
  h.resource_host_textures = [] {
    return std::array<u64, 2>{resource::g_host_textures[0].load(kRelaxed), resource::g_host_textures[1].load(kRelaxed)};
  };
  h.resource_copies_made = [] { return resource::g_copies_made.load(kRelaxed); };
  h.resource_placed_textures = &resource::placed_textures;
  h.pipeline_kept = &pipeline::kept;
  return h;
}
constinit CopystatHooks g_hooks = default_hooks();

void emit(std::string_view line) {
  if (const auto sink = g_sink.load(kRelaxed))
    sink(line);
  else
    log_text(Level::Debug, kModule, line);
}

template <class... A, class... B>
void call(void (*f)(A...), B&&... b) {
  if (f != nullptr) f(std::forward<B>(b)...);
}

i64 clock_ns() { return g_hooks.now_ns != nullptr ? g_hooks.now_ns() : detail::platform_now_ns(); }
u32 thread_id() { return g_hooks.thread_id != nullptr ? g_hooks.thread_id() : detail::platform_thread_id(); }

// The Rust's `as u64` of a float: saturating, NaN 0.
u64 as_u64(f64 v) {
  if (!(v > 0.0)) return 0;
  if (v >= 18446744073709551616.0) return ~u64{0};
  return static_cast<u64>(v);
}

// The first `n` characters of UTF-8 text `s`.
std::string_view chars(std::string_view s, usize n) {
  usize at = 0;
  for (usize seen = 0; at < s.size(); ++at) {
    if ((static_cast<u8>(s[at]) & 0xc0) == 0x80) continue;
    if (seen == n) break;
    ++seen;
  }
  return s.substr(0, at);
}

// A map that keeps its entries in the order they were first met (the Rust's
// hash maps have an order of their own; the report sorts, ties stay so).
struct PairHash {
  usize operator()(const std::pair<usize, usize>& p) const noexcept {
    return std::hash<usize>{}(p.first) * 31 + std::hash<usize>{}(p.second);
  }
};
template <class K, class V, class H = std::hash<K>>
struct Ordered {
  std::vector<std::pair<K, V>> items;
  std::unordered_map<K, usize, H> index;

  V& entry(const K& k, const V& fresh_value = V{}) {
    const auto [it, fresh] = index.try_emplace(k, items.size());
    if (fresh) items.emplace_back(k, fresh_value);
    return items[it->second].second;
  }
  const V* get(const K& k) const {
    const auto it = index.find(k);
    return it == index.end() ? nullptr : &items[it->second].second;
  }
};

using Range = std::pair<usize, usize>;

std::array<std::atomic<u64>, kCounters> g_count{};

// Per source range (start, length): copies, bytes, microseconds, memory type.
struct RangeRow {
  u64 n = 0;
  u64 bytes = 0;
  u64 us = 0;
  u32 kind = 0;
};
std::mutex g_ranges_lock;
Ordered<Range, RangeRow, PairHash> g_ranges;

// Per range copied whole because its memory is not watched (start, length):
// copies and microseconds.
std::mutex g_whole_lock;
Ordered<Range, std::pair<u64, u64>, PairHash> g_whole;

// The longest wait for the card since the last line: microseconds, and what
// ran (lists and pipelines).
std::mutex g_longest_lock;
std::pair<u64, std::string> g_longest;

// The waits for the card since the last line by what ran (lists and
// pipelines): how many, and their microseconds.
std::mutex g_waits_lock;
Ordered<std::string, std::pair<u64, u64>> g_waits_by_work;

// With LARP_GPU_TIMING: the commands' time on the card since the last line by
// what they ran (a pipeline, or the kind of command): how many, their
// microseconds, and the longest one's.
std::mutex g_commands_lock;
Ordered<std::string, std::array<u64, 3>> g_commands_by_work;

// The timing run's commands by where what they read lives: reading some host
// copy in the PC's memory, the others; then by kPcWords, binding anything in
// the PC's memory read on the common path, and the others; then those
// reading each of kMemWords (a command may count in several): how many,
// microseconds.
std::mutex g_mem_lock;
std::array<std::pair<u64, u64>, 4 + kMemWords.size()> g_mem_timed{};

// The keys (command_key) of the slowest programs of the last report, whose
// commands note what they bind (where_note) until the next one.
std::mutex g_wanted_lock;
std::vector<std::string> g_where_wanted;

// What the commands of g_where_wanted bind, by key: the last command's text,
// and how many commands noted one since the last report.
std::mutex g_seen_lock;
Ordered<std::string, std::pair<std::string, u64>> g_where_seen;

// Per range compared after a submission (start, length): times, and the bytes
// of it written back to the title.
std::mutex g_compared_lock;
Ordered<Range, std::pair<u64, u64>, PairHash> g_compared;

// now_us's epoch (the first call's clock); i64 min: not yet.
constexpr i64 kNoEpoch = std::numeric_limits<i64>::min();
std::atomic<i64> g_epoch{kNoEpoch};

// When the last frame was presented and when the last submission returned
// (now_us), and whether a list call and a submission followed that present
// yet.
std::atomic<u64> g_presented_at{0};
std::atomic<u64> g_submitted_at{0};
std::atomic<bool> g_recorded_since{true};
std::atomic<bool> g_submitted_since{true};

// What a thread that submits did between its submissions and in them
// (microseconds; list calls in nanoseconds).
struct Submitter {
  u64 submissions = 0;
  // From a submission's return to the next one's call: wall time, of it the
  // thread running (user, kernel), and inside our list calls.
  u64 between = 0;
  u64 between_user = 0;
  u64 between_kernel = 0;
  u64 between_ours = 0;
  // Waiting for the submission lock itself; from holding it to the preparing
  // (settles for flights in the air, the sweep: these two were once one
  // figure, "waiting for the submission lock"); running inside submissions;
  // their wall time in all.
  u64 lock = 0;
  u64 before = 0;
  u64 inside_user = 0;
  u64 inside_kernel = 0;
  u64 inside_wall = 0;
};

// By thread: the submitting threads, and list-call time (nanoseconds, calls)
// of every recording thread.
std::mutex g_submitters_lock;
std::vector<std::pair<u32, Submitter>> g_submitters;
std::mutex g_recorders_lock;
std::vector<std::tuple<u32, u64, u64>> g_recorders;

// This thread's last submission: when it returned (now_us) and the thread's
// processor time then (user, kernel).
thread_local std::optional<std::array<u64, 3>> t_left;
// The thread's processor time when its running submission was called, and
// the time then (now_us).
thread_local std::array<u64, 3> t_entered{};
// List-call nanoseconds of this thread since its last submission.
thread_local u64 t_ours = 0;
// List-call time not yet added to g_recorders (nanoseconds, calls).
thread_local std::pair<u64, u64> t_unsent{};
// The thread is one of ours (own_thread).
thread_local bool t_own_thread = false;

// The title's fence events (`fence`): who asked for each that was not set at
// once, and when (now_us).
std::mutex g_fence_asks_lock;
std::vector<std::tuple<usize, u64, u32>> g_fence_asks;
// Since the last report: events set that had waited, their microseconds, the
// longest, those set by a thread of ours (behind flights); frames in which an
// event was set between the present and the first list call, the
// microseconds from that event to the call, those where the call was on the
// thread that had asked for the event.
std::array<std::atomic<u64>, 7> g_fence_stats{};
// By the thread that asked: events, microseconds until they were set.
std::mutex g_fence_askers_lock;
std::vector<std::tuple<u32, u64, u64>> g_fence_askers;
// The last event set that had waited: when, and the thread that asked.
std::mutex g_fence_last_lock;
std::pair<u64, u32> g_fence_last_set{0, 0};

// log's own: the page faults and the process's processor time at the last
// line.
std::atomic<u64> g_faults{0};
std::mutex g_cpu_lock;
std::pair<u64, u64> g_cpu{0, 0};

// Microseconds since the first call.
u64 now_us() {
  const i64 now = clock_ns();
  i64 epoch = g_epoch.load(kRelaxed);
  if (epoch == kNoEpoch) {
    // The first call's clock, unless another thread's came first.
    i64 expected = kNoEpoch;
    epoch = g_epoch.compare_exchange_strong(expected, now, kRelaxed) ? now : expected;
  }
  return now > epoch ? static_cast<u64>(now - epoch) / 1000 : 0;
}

// FILETIME units (100 ns) as microseconds.
u64 micros(u64 filetime) { return filetime / 10; }

// This thread's processor time so far (user, kernel), in microseconds.
std::pair<u64, u64> thread_times() {
  const std::array<u64, 2> t =
      g_hooks.thread_times != nullptr ? g_hooks.thread_times() : detail::platform_thread_times();
  return {micros(t[0]), micros(t[1])};
}

// The process's processor time so far (user, kernel), in microseconds.
std::pair<u64, u64> process_times() {
  const std::array<u64, 2> t =
      g_hooks.process_times != nullptr ? g_hooks.process_times() : detail::platform_process_times();
  return {micros(t[0]), micros(t[1])};
}

u64 page_faults() { return g_hooks.page_faults != nullptr ? g_hooks.page_faults() : detail::platform_page_faults(); }

u32 memory_type(usize at) {
  return g_hooks.memory_type != nullptr ? g_hooks.memory_type(at) : detail::platform_memory_type(at);
}

u64 sat_sub(u64 a, u64 b) { return a > b ? a - b : 0; }

Submitter& submitter(std::vector<std::pair<u32, Submitter>>& all, u32 id) {
  for (auto& s : all)
    if (s.first == id) return s.second;
  all.emplace_back(id, Submitter{});
  return all.back().second;
}

// The first list call after a present began at `began` (now_us).
void first_call_after_present(u64 began) {
  std::pair<u64, u32> last;
  {
    const std::lock_guard guard(g_fence_last_lock);
    last = g_fence_last_set;
  }
  const auto [set, asker] = last;
  if (set > g_presented_at.load(kRelaxed) && set <= began) {
    g_fence_stats[4].fetch_add(1, kRelaxed);
    g_fence_stats[5].fetch_add(began - set, kRelaxed);
    g_fence_stats[6].fetch_add(asker == thread_id() ? 1 : 0, kRelaxed);
  }
}

// The title's fence events, and by the thread that asked for them.
void log_threads(f64 frames) {
  const auto per = [&](u64 us) { return static_cast<f64>(us) / 1e3 / frames; };
  std::array<u64, 7> fence{};
  for (usize i = 0; i < fence.size(); ++i) fence[i] = g_fence_stats[i].exchange(0, kRelaxed);
  std::vector<std::tuple<u32, u64, u64>> askers;
  {
    const std::lock_guard guard(g_fence_askers_lock);
    askers = std::exchange(g_fence_askers, {});
  }
  std::stable_sort(askers.begin(), askers.end(),
                   [](const auto& a, const auto& b) { return std::get<2>(a) > std::get<2>(b); });
  std::string asked;
  for (usize i = 0; i < askers.size() && i < 6; ++i) {
    const auto& [id, n, us] = askers[i];
    if (i > 0) asked += ", ";
    asked += std::format("thread {} {:.1f} events {:.1f} ms", id, static_cast<f64>(n) / frames, per(us));
  }
  emit(std::format(
      "  the title's fence events per frame: {:.1f} asked for a value not reached yet, set {:.1f} ms after the asking "
      "on average ({:.1f} ms in all, the longest since the last line {:.1f} ms), {:.1f} of them by a thread of ours "
      "landing flights (fence signals sent ahead wait for the flights before them); by the thread that asked: {}; an "
      "event was set between a present and the first list call after it in {:.0f}% of frames, the call {:.1f} ms "
      "after it on average, on the thread that had asked for it in {:.0f}% of those",
      static_cast<f64>(fence[0]) / frames,
      static_cast<f64>(fence[1]) / 1e3 / static_cast<f64>(std::max<u64>(fence[0], 1)), per(fence[1]),
      static_cast<f64>(fence[2]) / 1e3, static_cast<f64>(fence[3]) / frames,
      asked.empty() ? std::string("none") : asked, 100.0 * static_cast<f64>(fence[4]) / frames,
      static_cast<f64>(fence[5]) / 1e3 / static_cast<f64>(std::max<u64>(fence[4], 1)),
      100.0 * static_cast<f64>(fence[6]) / static_cast<f64>(std::max<u64>(fence[4], 1))));
}

// ---- The memory line ----

// Our own allocations alive now, by size of block (under 4 KiB, to 64 KiB, to
// 1 MiB, larger): bytes, then blocks (the Rust's OWN). "Our own" is what the
// Counting allocator stands in front of; the memory map's "process heap
// segments" hold the graphics runtime's and the driver's blocks too: this
// says which part is ours.
std::array<std::atomic<u64>, 8> g_own{};

// Our own blocks of kBig bytes and more alive now: where each is (0: none) and
// its bytes (BIG_AT, BIG_BYTES). The memory map lists the process's big
// allocations by size without saying whose they are; the sizes here say which
// of them are ours.
std::array<std::atomic<usize>, 64> g_big_at{};
std::array<std::atomic<u64>, 64> g_big_bytes{};

// log_memory's: the memory lines said, and whether the walk of the address
// space is running on its thread.
std::atomic<u64> g_memory_lines{0};
std::atomic<bool> g_walking{false};

// VirtualQuery's states, types and protection the walk tells apart.
constexpr u32 kMemCommit = 0x1000;
constexpr u32 kMemFree = 0x1'0000;
constexpr u32 kMemMapped = 0x4'0000;
constexpr u32 kMemImage = 0x100'0000;
constexpr u32 kPageWriteCombine = 0x400;

f64 mib(u64 v) { return static_cast<f64>(v) / static_cast<f64>(1 << 20); }

std::array<u64, 2> process_memory() {
  return g_hooks.process_memory != nullptr ? g_hooks.process_memory() : detail::platform_process_memory();
}

std::array<u64, 2> system_memory() {
  return g_hooks.system_memory != nullptr ? g_hooks.system_memory() : detail::platform_system_memory();
}

bool query_region(usize at, MemoryRegion& out) {
  return g_hooks.query_region != nullptr ? g_hooks.query_region(at, out) : detail::platform_query_region(at, out);
}

bool query_working_set(std::span<std::array<usize, 2>> asked) {
  return g_hooks.query_working_set != nullptr ? g_hooks.query_working_set(asked)
                                              : detail::platform_query_working_set(asked);
}

// A figure the memory line reads (null: not there, 0).
template <class T>
T figure(T (*f)()) {
  return f != nullptr ? f() : T{};
}

// Asks which of the pages in `asked` (address, answer) are in physical memory
// and adds the bytes each stands for (kind, bytes) to its kind.
void in_memory(std::vector<std::array<usize, 2>>& asked, std::vector<std::pair<usize, u64>>& stands,
               std::array<u64, 10>& present) {
  if (query_working_set(asked)) {
    for (usize i = 0; i < asked.size() && i < stands.size(); ++i) {
      // Bit 0 of the answer: the page is in the process's memory.
      if ((asked[i][1] & 1) != 0) present[stands[i].first] += stands[i].second;
    }
  }
  asked.clear();
  stands.clear();
}

// Logs what the title textures' host copies are (Census): by where the
// title's object lies, its kind and the host copy's size; the largest; and the
// depth textures' twins, made with their texture, set against those ever
// asked for.
void log_texture_kinds(const Census& c) {
  using Cell = std::array<u64, 2>;
  const auto sum = [](std::span<const Cell> cells) {
    Cell a{};
    for (const Cell& cell : cells) a = {a[0] + cell[0], a[1] + cell[1]};
    return a;
  };
  const auto place = [&](const std::array<std::array<Cell, kSizes.size()>, kKinds.size()>& by) {
    std::vector<Cell> each;
    for (const auto& k : by) each.push_back(sum(k));
    const Cell all = sum(each);
    std::string kinds;
    for (usize i = 0; i < kKinds.size(); ++i) {
      const auto& k = by[i];
      if (std::none_of(k.begin(), k.end(), [](const Cell& cell) { return cell[0] > 0; })) continue;
      const auto [n, bytes] = sum(k);
      std::string sizes;
      for (usize s = 0; s < kSizes.size(); ++s) {
        if (k[s][0] == 0) continue;
        if (!sizes.empty()) sizes += ", ";
        sizes += std::format("{} {} {:.1f} MiB", kSizes[s], k[s][0], mib(k[s][1]));
      }
      if (!kinds.empty()) kinds += ", ";
      kinds += std::format("{} {} {:.1f} MiB ({})", kKinds[i], n, mib(bytes), sizes);
    }
    return std::format("{} {:.1f} MiB: {}", all[0], mib(all[1]), kinds.empty() ? std::string("none") : kinds);
  };
  emit(std::format(
      "memory of textures, host copies by place, kind and size: in the alias pool {}; outside the alias pool {}; no "
      "host copy yet: in the alias pool {} ({:.1f} MiB of title memory), outside it {} ({:.1f} MiB)",
      place(c.by[0]), place(c.by[1]), c.unmade[0][0], mib(c.unmade[0][1]), c.unmade[1][0], mib(c.unmade[1][1])));
  std::string largest;
  for (usize i = 0; i < c.largest.size(); ++i) {
    if (i > 0) largest += "; ";
    largest += c.largest[i].second;
  }
  emit(std::format("memory of textures, the {} largest host copies: {}", c.largest.size(), largest));
  const auto& t = c.twins;
  emit(std::format(
      "memory of textures, depth twins: {} colour twins {:.1f} MiB, {} depth plane twins {:.1f} MiB, {} through "
      "buffers {:.1f} MiB; asked for an unordered access view or barrier since made: {} colour twins {:.1f} MiB, {} "
      "depth plane twins {:.1f} MiB; depth textures none of whose twins was ever asked for: {}, their twins and "
      "through buffers {:.1f} MiB",
      t[0], mib(t[1]), t[2], mib(t[3]), t[4], mib(t[5]), t[6], mib(t[7]), t[8], mib(t[9]), t[10], mib(t[11])));
}

}  // namespace

bool diagnostics() noexcept {
  const int forced = g_forced.load(kRelaxed);
#if defined(LARP_DIAGNOSTICS)
  return forced != 0;
#else
  return forced > 0;
#endif
}

void add(C c, u64 n) noexcept {
  if (!diagnostics()) return;
  g_count[static_cast<usize>(c)].fetch_add(n, kRelaxed);
}

u64 count(C c) noexcept { return g_count[static_cast<usize>(c)].load(kRelaxed); }

void whole(usize src, usize len, u64 us) {
  if (!diagnostics()) return;
  add(C::WholeUs, us);
  const std::lock_guard guard(g_whole_lock);
  auto& e = g_whole.entry({src, len});
  e.first += 1;
  e.second += us;
}

std::optional<std::string> where_wanted(std::string_view op) {
  if (!diagnostics()) return std::nullopt;
  const std::lock_guard guard(g_wanted_lock);
  if (g_where_wanted.empty()) return std::nullopt;
  std::string key = detail::command_key(op);
  if (std::find(g_where_wanted.begin(), g_where_wanted.end(), key) == g_where_wanted.end()) return std::nullopt;
  return key;
}

void where_note(std::string key, std::string text) {
  if (!diagnostics()) return;
  const std::lock_guard guard(g_seen_lock);
  auto& e = g_where_seen.entry(key);
  e.first = std::move(text);
  e.second += 1;
}

void command_took(std::string_view op, f64 ms) {
  if (!diagnostics()) return;
  const u64 us = as_u64(ms * 1e3);
  // By where what it reads lives (`State::placements`, the note's `{mem ...}`).
  if (const usize at = op.rfind("{mem "); at != std::string_view::npos) {
    std::string_view list = op.substr(at + 5);
    list = list.substr(0, list.find('}'));
    const auto has = [&](std::string_view w) {
      std::string_view rest = list;
      for (;;) {
        const usize comma = rest.find(',');
        if (rest.substr(0, comma) == w) return true;
        if (comma == std::string_view::npos) return false;
        rest = rest.substr(comma + 1);
      }
    };
    const bool pc = has("pcw") || has("pcb");
    const bool any_pc = std::any_of(kPcWords.begin(), kPcWords.end(), has);
    const std::lock_guard guard(g_mem_lock);
    const auto add_to = [&](usize i) {
      g_mem_timed[i].first += 1;
      g_mem_timed[i].second += us;
    };
    add_to(pc ? 0 : 1);
    add_to(any_pc ? 2 : 3);
    for (usize i = 0; i < kMemWords.size(); ++i)
      if (has(kMemWords[i])) add_to(4 + i);
  }
  const std::lock_guard guard(g_commands_lock);
  auto& e = g_commands_by_work.entry(detail::command_key(op));
  e[0] += 1;
  e[1] += us;
  e[2] = std::max(e[2], us);
}

void card_waited(u64 us, const std::function<std::string()>& what) {
  if (!diagnostics()) return;
  const auto [n, t] = us < 2'000    ? std::pair{C::CardUnder2, C::CardUnder2Us}
                      : us < 8'000  ? std::pair{C::Card2To8, C::Card2To8Us}
                      : us < 32'000 ? std::pair{C::Card8To32, C::Card8To32Us}
                                    : std::pair{C::CardOver32, C::CardOver32Us};
  add(n, 1);
  add(t, us);
  // Every submission is named (some forty a frame): the same lists run every
  // frame, and the eight longest waits of a line were one list eight times.
  std::string text = what();
  {
    const std::lock_guard guard(g_waits_lock);
    auto& e = g_waits_by_work.entry(text);
    e.first += 1;
    e.second += us;
  }
  const std::lock_guard guard(g_longest_lock);
  if (us > g_longest.first) g_longest = {us, std::move(text)};
}

void compared(usize src, usize len, usize written) {
  if (!diagnostics()) return;
  call(g_hooks.regions_compared, src, len, written);
  const std::lock_guard guard(g_compared_lock);
  auto& e = g_compared.entry({src, len});
  e.first += 1;
  e.second += written;
}

void range(usize src, usize len, u64 us, u32 kind) {
  if (!diagnostics()) return;
  call(g_hooks.regions_refreshed, src, len, us);
  const std::lock_guard guard(g_ranges_lock);
  auto& e = g_ranges.entry({src, len}, RangeRow{0, 0, 0, kind});
  e.n += 1;
  e.bytes += len;
  e.us += us;
}

void recorded(std::chrono::steady_clock::time_point started) {
  if (!diagnostics()) return;
  const i64 from = std::chrono::duration_cast<std::chrono::nanoseconds>(started.time_since_epoch()).count();
  const i64 now = clock_ns();
  const u64 ns = now > from ? static_cast<u64>(now - from) : 0;
  add(C::RecordCalls, 1);
  add(C::RecordNs, ns);
  if (!g_recorded_since.load(kRelaxed) && !g_recorded_since.exchange(true, kRelaxed)) {
    const u64 began = sat_sub(now_us(), ns / 1000);
    add(C::UntilRecordUs, sat_sub(began, g_presented_at.load(kRelaxed)));
    first_call_after_present(began);
  }
  t_ours += ns;
  const u64 unsent = t_unsent.first + ns;
  const u64 calls = t_unsent.second + 1;
  // By thread, a couple of milliseconds at a time.
  if (unsent < 2'000'000) {
    t_unsent = {unsent, calls};
    return;
  }
  t_unsent = {0, 0};
  const u32 id = thread_id();
  const std::lock_guard guard(g_recorders_lock);
  for (auto& [who, ns_sum, calls_sum] : g_recorders)
    if (who == id) {
      ns_sum += unsent;
      calls_sum += calls;
      return;
    }
  g_recorders.emplace_back(id, unsent, calls);
}

void submission_begins() {
  if (!diagnostics()) return;
  const u64 now = now_us();
  if (!g_submitted_since.load(kRelaxed) && !g_submitted_since.exchange(true, kRelaxed))
    add(C::UntilSubmitUs, sat_sub(now, g_presented_at.load(kRelaxed)));
  const auto [user, kernel] = thread_times();
  t_entered = {user, kernel, now};
  const u64 ours = std::exchange(t_ours, 0);
  if (t_left) {
    const auto [left, u, k] = *t_left;
    const std::lock_guard guard(g_submitters_lock);
    Submitter& s = submitter(g_submitters, thread_id());
    s.between += sat_sub(now, left);
    s.between_user += sat_sub(user, u);
    s.between_kernel += sat_sub(kernel, k);
    s.between_ours += ours;
  }
}

void submission_ends(u64 lock, u64 before) {
  if (!diagnostics()) return;
  const u64 now = now_us();
  g_submitted_at.store(now, kRelaxed);
  const auto [user, kernel] = thread_times();
  const auto [u, k, called] = t_entered;
  t_left = std::array<u64, 3>{now, user, kernel};
  t_ours = 0;
  const std::lock_guard guard(g_submitters_lock);
  Submitter& s = submitter(g_submitters, thread_id());
  s.submissions += 1;
  s.lock += lock;
  s.before += before;
  s.inside_user += sat_sub(user, u);
  s.inside_kernel += sat_sub(kernel, k);
  s.inside_wall += sat_sub(now, called);
}

void present_begins() {
  if (!diagnostics()) return;
  add(C::TailUs, sat_sub(now_us(), g_submitted_at.load(kRelaxed)));
}

void presented() {
  if (!diagnostics()) return;
  add(C::Frames, 1);
  g_presented_at.store(now_us(), kRelaxed);
  g_recorded_since.store(false, kRelaxed);
  g_submitted_since.store(false, kRelaxed);
}

void own_thread() {
  if (!diagnostics()) return;
  t_own_thread = true;
}

void fence_asked(usize event) {
  if (!diagnostics()) return;
  const std::lock_guard guard(g_fence_asks_lock);
  std::erase_if(g_fence_asks, [&](const auto& a) { return std::get<0>(a) == event; });
  g_fence_asks.emplace_back(event, now_us(), thread_id());
}

void fence_set(usize event) {
  if (!diagnostics()) return;
  const u64 now = now_us();
  std::optional<std::tuple<usize, u64, u32>> ask;
  {
    const std::lock_guard guard(g_fence_asks_lock);
    const auto it =
        std::find_if(g_fence_asks.begin(), g_fence_asks.end(), [&](const auto& a) { return std::get<0>(a) == event; });
    if (it != g_fence_asks.end()) {
      // Vec::swap_remove: the last takes its place.
      ask = *it;
      *it = g_fence_asks.back();
      g_fence_asks.pop_back();
    }
  }
  if (!ask) return;
  const auto [_, asked, asker] = *ask;
  const u64 waited = sat_sub(now, asked);
  g_fence_stats[0].fetch_add(1, kRelaxed);
  g_fence_stats[1].fetch_add(waited, kRelaxed);
  u64 longest = g_fence_stats[2].load(kRelaxed);
  while (longest < waited && !g_fence_stats[2].compare_exchange_weak(longest, waited, kRelaxed)) {
  }
  if (t_own_thread) g_fence_stats[3].fetch_add(1, kRelaxed);
  {
    const std::lock_guard guard(g_fence_askers_lock);
    auto a = std::find_if(g_fence_askers.begin(), g_fence_askers.end(),
                          [&](const auto& x) { return std::get<0>(x) == asker; });
    if (a != g_fence_askers.end()) {
      std::get<1>(*a) += 1;
      std::get<2>(*a) += waited;
    } else {
      g_fence_askers.emplace_back(asker, 1, waited);
    }
  }
  const std::lock_guard guard(g_fence_last_lock);
  g_fence_last_set = {now, asker};
}

void log(f64 frames) {
  if (!diagnostics()) return;
  const u64 counted = g_count[static_cast<usize>(C::Frames)].exchange(0, kRelaxed);
  if (counted > 0) frames = static_cast<f64>(counted);
  u64 faults = page_faults();
  faults = faults - std::min(g_faults.exchange(faults, kRelaxed), faults);
  std::array<f64, kCounters> c{};
  for (usize i = 0; i < kCounters; ++i) c[i] = static_cast<f64>(g_count[i].exchange(0, kRelaxed)) / frames;
  const auto at = [&](C which) { return c[static_cast<usize>(which)]; };
  const auto mb = [](f64 v) { return v / 1e6; };
  const auto ms = [](f64 v) { return v / 1e3; };
  emit(std::format(
      "copies per frame: {:.1f} submissions; {:.0f} title copies {:.1f} MB; {:.0f} refreshes {:.1f} MB, {:.0f} skipped "
      "{:.1f} MB; {:.0f} runs {:.1f} ms; {:.0f} queries {:.2f} ms, moves {:.2f} ms, {:.2f} MB unmapped; {:.0f} page "
      "faults; {:.0f} watches {:.2f} ms, {:.1f} MB checked, {:.1f} MB unchanged; {:.1f} fallbacks; {:.0f} guard faults",
      at(C::Submissions), at(C::Copies), mb(at(C::CopyBytes)), at(C::Refreshes), mb(at(C::RefreshBytes)),
      at(C::Skipped), mb(at(C::SkippedBytes)), at(C::Runs), ms(at(C::RunUs)), at(C::Queries), ms(at(C::QueryUs)),
      ms(at(C::MoveUs)), mb(at(C::Unmapped)), static_cast<f64>(faults) / frames, at(C::Watches), ms(at(C::WatchUs)),
      mb(at(C::Checked)), mb(at(C::Unchanged)), at(C::Fallbacks), at(C::GuardFaults)));
  emit(std::format(
      "recording per frame ({:.0f} frames): {:.0f} list calls {:.1f} ms (all recording threads); {:.1f} ms waiting for "
      "pipelines; dynamic slots: {:.0f} runs asked, {:.0f} refused, {:.1f} ms searching; notes {:.1f} ms; "
      "shader-written ranges: {:.0f} steps in {:.1f} submissions, snapshots {:.1f} ms, {:.1f} MB compared back; sparse "
      "reads {:.1f} ms; guards {:.1f} ms; {:.1f} MB copied whole (memory not watched); {:.1f} frame waits sleeping "
      "{:.1f} ms (all threads); ranges of shaders that cannot store to buffers: {:.0f} steps {:.1f} MB left out",
      frames, at(C::RecordCalls), at(C::RecordNs) / 1e6, ms(at(C::PipelineWaitUs)), at(C::DynamicAsked),
      at(C::DynamicRefused), at(C::DynamicNs) / 1e6, at(C::NoteNs) / 1e6, at(C::GpuWrites), at(C::BackSubmissions),
      ms(at(C::SnapshotUs)), mb(at(C::BackCompared)), ms(at(C::SparseUs)), ms(at(C::GuardUs)), mb(at(C::WholeBytes)),
      at(C::PaceWaits), ms(at(C::PaceUs)), at(C::GpuWritesLeftOut), mb(at(C::GpuWritesLeftOutBytes))));
  emit(std::format(
      "other views of guarded blocks, since the start: {} blocks guarded with other views of their bytes, {} noted "
      "written because a view of their bytes was mapped, {} pages of more than {} views guarded at one address",
      watch::g_aliases[0].load(kRelaxed), watch::g_aliases[1].load(kRelaxed), watch::g_aliases[2].load(kRelaxed),
      watch::kManyViews));
  // Where the wall clock of a frame goes: the phases of a frame, the processor
  // time of the whole process, and what each submitting and recording thread
  // did.
  f64 user = 0;
  f64 kernel = 0;
  {
    const auto [u, k] = process_times();
    const std::lock_guard guard(g_cpu_lock);
    const u64 spent_user = sat_sub(u, g_cpu.first);
    const u64 spent_kernel = sat_sub(k, g_cpu.second);
    g_cpu = {u, k};
    user = static_cast<f64>(spent_user) / 1e3 / frames;
    kernel = static_cast<f64>(spent_kernel) / 1e3 / frames;
  }
  emit(std::format(
      "frame account per frame: after a present {:.1f} ms until the first list call and {:.1f} ms until the first "
      "submission; {:.1f} ms from the last submission to the present call; lists reset in {:.1f} ms; the process ran "
      "{:.0f} ms user + {:.0f} ms kernel on all threads; what shaders wrote: {:.1f} ms finding {:.0f} pieces that "
      "differ, {:.1f} ms putting them back; {:.1f} held submissions run at the present with their waits not met; waits "
      "for memory values: {:.0f} looks {:.1f} ms; {:.0f} host lists made {:.1f} ms, {:.0f} dropped at their landing as "
      "not run by their submission and {:.0f} as over the idle pool's bounds; {:.0f} parts of held submissions ran "
      "alone that the next part could have run with",
      ms(at(C::UntilRecordUs)), ms(at(C::UntilSubmitUs)), ms(at(C::TailUs)), at(C::ResetNs) / 1e6, user, kernel,
      ms(at(C::BackScanUs)), at(C::BackDiffer), ms(at(C::BackSyncUs)), at(C::Forced), at(C::WaitChecks),
      at(C::WaitCheckNs) / 1e6, at(C::HostLists), at(C::HostListNs) / 1e6, at(C::HostListsNotRun), at(C::HostListsOver),
      at(C::PartsTogether)));
  // What is copied whole, largest first: memory nobody tells us about.
  std::vector<std::pair<Range, std::pair<u64, u64>>> whole;
  {
    const std::lock_guard guard(g_whole_lock);
    whole = std::exchange(g_whole, {}).items;
  }
  const auto copied = [](const Range& r, u64 n) { return static_cast<u64>(r.second) * n; };
  std::stable_sort(whole.begin(), whole.end(), [&](const auto& a, const auto& b) {
    return copied(a.first, a.second.first) > copied(b.first, b.second.first);
  });
  emit(std::format("  copied whole (memory not watched): {:.1f} ms per frame in {} ranges; the largest follow",
                   ms(at(C::WholeUs)), whole.size()));
  for (usize i = 0; i < whole.size() && i < 6; ++i) {
    const auto& [r, v] = whole[i];
    emit(std::format("  copied whole from {:#x}+{:#x}: {:.1f}x/frame, {:.2f} MB/frame, {:.2f} ms/frame", r.first,
                     r.second, static_cast<f64>(v.first) / frames, static_cast<f64>(copied(r, v.first)) / 1e6 / frames,
                     static_cast<f64>(v.second) / 1e3 / frames));
  }
  // The waiting for the card: many short waits or a few long ones, how much of
  // it is for submissions the title gets nothing back from, and the longest
  // one.
  std::pair<u64, std::string> longest;
  {
    const std::lock_guard guard(g_longest_lock);
    longest = std::exchange(g_longest, {});
  }
  emit(std::format(
      "  waiting for the card per frame: {:.1f} submissions under 2 ms ({:.1f} ms), {:.1f} of 2-8 ms ({:.1f} ms), "
      "{:.1f} of 8-32 ms ({:.1f} ms), {:.1f} longer ({:.1f} ms); {:.1f} submissions hand nothing back to the title "
      "({:.1f} ms of the waiting); the longest since the last line: {:.1f} ms, {}",
      at(C::CardUnder2), ms(at(C::CardUnder2Us)), at(C::Card2To8), ms(at(C::Card2To8Us)), at(C::Card8To32),
      ms(at(C::Card8To32Us)), at(C::CardOver32), ms(at(C::CardOver32Us)), at(C::NothingBack), ms(at(C::NothingBackUs)),
      static_cast<f64>(longest.first) / 1e3, longest.second));
  {
    std::vector<std::pair<std::string, std::pair<u64, u64>>> by;
    {
      const std::lock_guard guard(g_waits_lock);
      by = std::exchange(g_waits_by_work, {}).items;
    }
    std::stable_sort(by.begin(), by.end(),
                     [](const auto& a, const auto& b) { return a.second.second > b.second.second; });
    for (usize i = 0; i < by.size() && i < 12; ++i) {
      const auto& [what, v] = by[i];
      emit(std::format("  the card's time by what ran: {:.1f} ms a frame in {:.1f} submissions a frame: {}",
                       static_cast<f64>(v.second) / 1e3 / frames, static_cast<f64>(v.first) / frames,
                       chars(what, 700)));
    }
  }
  std::vector<CommandTimes> by;
  {
    const std::lock_guard guard(g_commands_lock);
    by = std::exchange(g_commands_by_work, {}).items;
  }
  std::stable_sort(by.begin(), by.end(), [](const auto& a, const auto& b) { return a.second[1] > b.second[1]; });
  // All of them together, and by their first word: the forty lines below are
  // the heaviest only (100 of 226 ms waited in one run), and what the commands
  // do not account for is the layer's own lists (the card copies' passes,
  // preludes) and the waits themselves.
  if (!by.empty()) {
    std::vector<std::tuple<std::string, u64, u64>> kinds;
    for (const auto& [what, v] : by) {
      std::string word(std::string_view(what).substr(0, what.find(' ')));
      auto k = std::find_if(kinds.begin(), kinds.end(), [&](const auto& x) { return std::get<0>(x) == word; });
      if (k != kinds.end()) {
        std::get<1>(*k) += v[0];
        std::get<2>(*k) += v[1];
      } else {
        kinds.emplace_back(std::move(word), v[0], v[1]);
      }
    }
    std::stable_sort(kinds.begin(), kinds.end(),
                     [](const auto& a, const auto& b) { return std::get<2>(a) > std::get<2>(b); });
    u64 all = 0;
    std::string text;
    for (const auto& [word, n, us] : kinds) {
      all += us;
      if (!text.empty()) text += ", ";
      text += std::format("{} {:.1f} ms in {:.0f}", word, static_cast<f64>(us) / 1e3 / frames,
                          static_cast<f64>(n) / frames);
    }
    emit(std::format(
        "  the card's time by command (timing run), all {} kinds together: {:.1f} ms a frame; by first word: {}",
        by.size(), static_cast<f64>(all) / 1e3 / frames, text));
  }
  if (!by.empty()) {
    call(g_hooks.bvh_timing_line, std::span<const CommandTimes>(by), frames);
    std::array<std::pair<u64, u64>, 4 + kMemWords.size()> mem{};
    {
      const std::lock_guard guard(g_mem_lock);
      mem = std::exchange(g_mem_timed, {});
    }
    const auto part = [&](std::pair<u64, u64> v) {
      return std::format("{:.1f} ms in {:.0f}", static_cast<f64>(v.second) / 1e3 / frames,
                         static_cast<f64>(v.first) / frames);
    };
    std::string words;
    for (usize i = 0; i < kMemWords.size(); ++i) {
      if (i > 0) words += ", ";
      words += std::format("{} {}", kMemWords[i], part(mem[4 + i]));
    }
    emit(std::format(
        "  the card's time by where commands' buffers live (timing run): reading host copies in the PC's memory {}, "
        "the rest {}; binding anything in the PC's memory that they read on every access (a copy, our directory of "
        "title memory by address or our stride table there) {}, binding none {}; by what they read (a command counts "
        "under each): {} (pcw: windows in the PC's memory, pcb: title buffers' copies there, mapped: windows mapped "
        "in the card's memory, card: copies in the card's memory, up: constant buffers filled in scratch memory, "
        "dir-pc/dir-card: our directory of title memory by address, read before every access by address, faults-pc: "
        "our fault notes, written only where an access finds no copy, strides-pc: our element strides by heap slot, "
        "read before every access through a view picked from the heap; views picked from the heap by index are not "
        "looked at)",
        part(mem[0]), part(mem[1]), part(mem[2]), part(mem[3]), words));
  }
  // The slowest programs' bindings, noted by their commands since the last
  // report; and those whose commands note them until the next.
  std::vector<std::string> wanted;
  for (usize i = 0; i < by.size() && i < kWhereCount; ++i) wanted.push_back(by[i].first);
  Ordered<std::string, std::pair<std::string, u64>> seen;
  {
    const std::lock_guard guard(g_seen_lock);
    seen = std::exchange(g_where_seen, {});
  }
  for (usize rank = 0; rank < by.size() && rank < kWhereCount; ++rank) {
    const auto& [what, v] = by[rank];
    if (const auto* s = seen.get(what))
      emit(std::format(
          "  where the slowest programs' memory is (timing run) #{}: {}: {:.2f} ms a frame in {:.1f} commands a frame "
          "({} noted since the last report; the last one): {}",
          rank + 1, what, static_cast<f64>(v[1]) / 1e3 / frames, static_cast<f64>(v[0]) / frames, s->second, s->first));
  }
  {
    const std::lock_guard guard(g_wanted_lock);
    g_where_wanted = std::move(wanted);
  }
  for (usize i = 0; i < by.size() && i < 40; ++i) {
    const auto& [what, v] = by[i];
    emit(std::format(
        "  the card's time by command (timing run): {:.2f} ms a frame in {:.1f} commands a frame, the longest {:.2f} "
        "ms: {}",
        static_cast<f64>(v[1]) / 1e3 / frames, static_cast<f64>(v[0]) / frames, static_cast<f64>(v[2]) / 1e3, what));
  }
  emit(std::format(
      "  waits for every earlier shader write, per frame: {:.0f} for the title's barrier groups, {:.0f} for its "
      "barriers on buffers; {:.0f} indirect commands bounded (a dispatch of ours between two such waits each)",
      at(C::WaitsForGroups), at(C::WaitsForBuffers), at(C::IndirectBounded)));
  if (at(C::TimedGroups) > 0.0)
    emit(std::format(
        "  the timing run's waits past the timed commands, per frame: {:.1f} lists waited for on their own; {:.1f} ms "
        "in the first list of each submission (with the card copies' list sent ahead of it), {:.1f} ms in the others "
        "(submission and wake-up, each list's start); {:.0f} commands past a list's {} timestamps, not timed",
        at(C::TimedGroups), ms(at(C::TimedOutsideFirstUs)), ms(at(C::TimedOutsideUs)), at(C::UntimedCommands),
        kStamps));
  const CopystatHooks& h = g_hooks;
  call(h.draw_window_report, frames);
  call(h.barriers_stats_report, frames);
  call(h.passes_report, frames);
  call(h.rootsize_report, frames);
  call(h.pipeline_blobs_report);
  call(h.pipeline_live_quads_report);
  call(h.draw_input_report, frames);
  call(h.shadow_kept_report, frames);
  call(h.heapfeed_report, frames);
  call(h.pipeline_lane_reads_report);
  call(h.pipeline_lds_meetings_report);
  call(h.shader_replace_report);
  call(h.writers_report);
  call(h.vmcalls_report, frames);
  call(h.pieces_report, frames);
  call(h.bvh_report, frames);
  call(h.dlss_report, frames);
  call(h.sharpen_report, frames);
  call(h.dlssfg_report, frames);
  call(h.slfg_line, frames);
  call(h.rt_report, frames);
  call(h.loopreport_report);
  call(h.query_report, frames);
  call(h.texevents_report, frames);
  call(h.formatviews_report, frames);
  call(h.halves_report, frames);
  call(h.copyback_report, frames);
  // What is compared after submissions, largest first, and how much of it
  // shaders had written.
  {
    std::vector<std::pair<Range, std::pair<u64, u64>>> compared;
    {
      const std::lock_guard guard(g_compared_lock);
      compared = std::exchange(g_compared, {}).items;
    }
    std::stable_sort(compared.begin(), compared.end(), [&](const auto& a, const auto& b) {
      return copied(a.first, a.second.first) > copied(b.first, b.second.first);
    });
    emit(std::format("  compared after submissions: {} ranges; the largest follow", compared.size()));
    for (usize i = 0; i < compared.size() && i < 8; ++i) {
      const auto& [r, v] = compared[i];
      emit(std::format("  compared {:#x}+{:#x}: {:.1f}x/frame, {:.2f} MB/frame, {:.3f} MB/frame of it written back",
                       r.first, r.second, static_cast<f64>(v.first) / frames,
                       static_cast<f64>(copied(r, v.first)) / 1e6 / frames, static_cast<f64>(v.second) / 1e6 / frames));
    }
  }
  {
    std::vector<std::pair<u32, Submitter>> submitters;
    {
      const std::lock_guard guard(g_submitters_lock);
      submitters = std::exchange(g_submitters, {});
    }
    std::stable_sort(submitters.begin(), submitters.end(),
                     [](const auto& a, const auto& b) { return a.second.submissions > b.second.submissions; });
    const auto per = [&](u64 v) { return static_cast<f64>(v) / 1e3 / frames; };
    for (usize i = 0; i < submitters.size() && i < 4; ++i) {
      const auto& [id, s] = submitters[i];
      emit(std::format(
          "  thread {} submitted {:.1f}x/frame: between its submissions {:.1f} ms (running {:.1f} ms user + {:.1f} ms "
          "kernel; {:.1f} ms in list calls), in them {:.1f} ms (running {:.1f} ms user + {:.1f} ms kernel; {:.1f} ms "
          "waiting for the submission lock itself, {:.1f} ms from holding it to the preparing: settles for flights in "
          "the air and the sweep)",
          id, static_cast<f64>(s.submissions) / frames, per(s.between), per(s.between_user), per(s.between_kernel),
          static_cast<f64>(s.between_ours) / 1e6 / frames, per(s.inside_wall), per(s.inside_user), per(s.inside_kernel),
          per(s.lock), per(s.before)));
    }
  }
  {
    std::vector<std::tuple<u32, u64, u64>> recorders;
    {
      const std::lock_guard guard(g_recorders_lock);
      recorders = std::exchange(g_recorders, {});
    }
    std::stable_sort(recorders.begin(), recorders.end(),
                     [](const auto& a, const auto& b) { return std::get<1>(a) > std::get<1>(b); });
    std::string busiest;
    for (usize i = 0; i < recorders.size() && i < 6; ++i) {
      const auto& [id, ns, calls] = recorders[i];
      if (i > 0) busiest += ", ";
      busiest += std::format("thread {} {:.0f} ms in {:.0f} calls", id, static_cast<f64>(ns) / 1e6 / frames,
                             static_cast<f64>(calls) / frames);
    }
    emit(std::format("  list calls by thread: {} threads; {}", recorders.size(), busiest));
  }
  log_threads(frames);
  call(h.log_memory);
  std::vector<std::pair<Range, RangeRow>> ranges;
  {
    const std::lock_guard guard(g_ranges_lock);
    ranges = std::exchange(g_ranges, {}).items;
  }
  // The same ranges by their time: what a refresh costs is mostly its askings
  // of the write watch and the guards, not its bytes.
  {
    u64 n = 0;
    u64 us = 0;
    for (const auto& [_, row] : ranges) {
      n += row.n;
      us += row.us;
    }
    std::vector<std::pair<Range, RangeRow>> by_time = ranges;
    std::stable_sort(by_time.begin(), by_time.end(),
                     [](const auto& a, const auto& b) { return a.second.us > b.second.us; });
    u64 top = 0;
    for (usize i = 0; i < by_time.size() && i < 10; ++i) top += by_time[i].second.us;
    u64 quick_us = 0;
    u64 quick_n = 0;
    for (const auto& [_, row] : by_time)
      if (row.us < 1000 * std::max<u64>(row.n, 1)) {
        quick_us += row.us;
        quick_n += row.n;
      }
    emit(std::format(
        "  refreshed ranges: {} distinct, {:.0f} refreshes {:.1f} ms a frame; the ten slowest {:.1f} ms of it; under 1 "
        "ms a refresh: {:.1f} ms in {:.0f}",
        by_time.size(), static_cast<f64>(n) / frames, static_cast<f64>(us) / 1e3 / frames,
        static_cast<f64>(top) / 1e3 / frames, static_cast<f64>(quick_us) / 1e3 / frames,
        static_cast<f64>(quick_n) / frames));
    for (usize i = 0; i < by_time.size() && i < 10; ++i) {
      const auto& [r, row] = by_time[i];
      emit(std::format("  slow refresh of {:#x}+{:#x}: {:.1f}x/frame, {:.2f} MB/frame asked, {:.2f} ms/frame", r.first,
                       r.second, static_cast<f64>(row.n) / frames, static_cast<f64>(row.bytes) / 1e6 / frames,
                       static_cast<f64>(row.us) / 1e3 / frames));
    }
  }
  std::stable_sort(ranges.begin(), ranges.end(),
                   [](const auto& a, const auto& b) { return a.second.bytes > b.second.bytes; });
  for (usize i = 0; i < ranges.size() && i < 10; ++i) {
    const auto& [r, row] = ranges[i];
    emit(std::format("  copied from {:#x}+{:#x} (memory {:#x}): {:.1f}x/frame, {:.2f} MB/frame, {:.2f} ms/frame",
                     r.first, r.second, memory_type(r.first), static_cast<f64>(row.n) / frames,
                     static_cast<f64>(row.bytes) / 1e6 / frames, static_cast<f64>(row.us) / 1e3 / frames));
  }
  call(h.regions_log, frames);
  call(h.finals_report, frames);
  call(h.shadow_padded_report, frames);
  call(h.askwhy_report, frames);
}

void log_memory() {
  if (!diagnostics()) return;
  const CopystatHooks& h = g_hooks;
  const auto mb = [](u64 v) { return static_cast<f64>(v) / static_cast<f64>(1 << 20); };
  const auto [working, private_bytes] = process_memory();
  const auto [free_bytes, left] = system_memory();
  const std::array<u64, 6> copies = figure(h.shadow_memory);
  const std::array<u64, 2> textures = figure(h.resource_host_textures);
  const std::array<u64, 6> made = figure(h.host_made);
  const std::array<u64, 3> windows = figure(h.shadow_windows);
  const Census textures_now = figure(h.resource_census);
  const std::array<u64, 10>& census = textures_now.counts;
  const u64 copies_made = figure(h.resource_copies_made);
  const std::array<u64, 4> card = figure(h.host_video_memory);
  // Everything the system says of the two memory groups, beside the budget
  // and use the lines below print.
  call(h.host_log_video_memory, std::string_view("with the memory line"));
  // What else holds memory: the map, on a thread of its own, with every sixth
  // line; and what the shader table keeps.
  if (g_memory_lines.fetch_add(1, kRelaxed) % 6 == 5 && !g_walking.exchange(true, kRelaxed)) {
    try {
      std::thread([] {
        thread::set_name("larp-memory-map");
        detail::log_memory_map();
        g_walking.store(false, std::memory_order_release);
      }).detach();
    } catch (const std::system_error&) {
      g_walking.store(false, kRelaxed);
    }
  }
  const std::array<u64, 4> kept = figure(h.pipeline_kept);
  emit(std::format("memory kept beside the lines below: {} shader containers {:.0f} MB, {} translations {:.0f} MB",
                   kept[0], mb(kept[1]), kept[2], mb(kept[3])));
  emit(std::format(
      "memory of textures: {} title textures have no host copy yet ({:.0f} MB of title memory); host copies the host "
      "renders to or writes: {} alive {:.0f} MB; host copies the title fills: {} alive {:.0f} MB ({} of them placed); "
      "{} host copies made in all; the card: {:.0f} MB in use of a budget of {:.0f} MB, {:.0f} MB of the PC's memory "
      "shared with it in use",
      census[2], mb(census[3]), census[0], mb(census[1]), census[4], mb(census[5]), census[6], copies_made, mb(card[1]),
      mb(card[0]), mb(card[3])));
  log_texture_kinds(textures_now);
  call(h.regions_log_pool, std::span<const std::tuple<usize, usize, u64>>(textures_now.in_pool),
       std::span<const std::tuple<usize, usize, u64, usize>>(textures_now.pool_all));
  call(h.poolheap_report);
  emit(std::format(
      "memory let go since the start: {} windows outside buffers {:.0f} MB; of the windows alive, {:.0f} MB lie "
      "between the lowest and highest address asked for in each",
      windows[0], mb(windows[1]), mb(windows[2])));
  emit(std::format(
      "memory: {:.0f} MB private ({:.0f} MB of it in memory; the PC has {:.0f} MB free and {:.0f} MB left to commit); "
      "host copies of title memory: {} alive {:.0f} MB, of them {} windows outside buffers {:.0f} MB; snapshot "
      "buffers kept: {} reserving {:.0f} MB; host textures: {} alive {:.0f} MB, {} placed in title memory; made so "
      "far: {} upload buffers {:.0f} MB, {} shared buffers {:.0f} MB, {} card buffers {:.0f} MB",
      mb(private_bytes), mb(working), mb(free_bytes), mb(left), copies[0], mb(copies[1]), copies[2], mb(copies[3]),
      copies[4], mb(copies[5]), textures[0], mb(textures[1]), figure(h.resource_placed_textures), made[0], mb(made[1]),
      made[2], mb(made[3]), made[4], mb(made[5])));
  emit(std::format(
      "memory, placed textures: {} of them were asked for again with other filler words in their description (one "
      "resource and host copy each since the filler left the key)",
      figure(h.resource_placed_filler_twins)));
  // What the line above leaves open: what is alive of the buffers "made so
  // far", what the windows hold and what holds them, and what our own code has
  // allocated.
  const std::array<u64, 8> alive = figure(h.host_alive);
  const std::array<u64, 7> window = figure(h.shadow_window_use);
  const std::array<u64, 8> views = figure(h.descriptor_views_kept);
  const std::array<u64, 8> own = detail::own_counts();
  emit(std::format(
      "memory, what holds it: {} host lists alive; their scratch memory: {} chunks {:.0f} MB, of them {} chunks "
      "{:.0f} MB spare ({} taken from the spare ones so far); their other upload buffers: {} alive {:.0f} MB; windows "
      "outside buffers: {:.0f} MB of their pages ever copied, {} shown by descriptor slots {:.0f} MB, {} held by "
      "lists or the pass over the heap {:.0f} MB, {} asked for without a length {:.0f} MB; buffer views of the heap "
      "whose slot showed another copy than the one brought up to date: {}; distinct views kept: {} ({} free) {:.0f} "
      "MB; our own allocations: {:.0f} MB in {} blocks (under 4 KiB {:.0f} MB in {}, to 64 KiB {:.0f} MB in {}, to 1 "
      "MiB {:.0f} MB in {}, larger {:.0f} MB in {})",
      alive[0], alive[1], mb(alive[2]), alive[3], mb(alive[4]), alive[5], alive[6], mb(alive[7]), mb(window[0]),
      window[1], mb(window[2]), window[3], mb(window[4]), window[5], mb(window[6]), figure(h.draw_heap_views_elsewhere),
      views[0], views[1], mb(views[2]), mb(own[0] + own[1] + own[2] + own[3]), own[4] + own[5] + own[6] + own[7],
      mb(own[0]), own[4], mb(own[1]), own[5], mb(own[2]), own[6], mb(own[3]), own[7]));
  // Round 2: what the view table still holds and what goes around it, what
  // host lists cost, the card's share that is the layer's own or the title's
  // no more, and which big blocks are ours.
  const std::array<u64, 4> lists = figure(h.host_lists);
  emit(std::format(
      "memory, more: views named whole in their records since the start: {} constant buffer views, {} views of "
      "placed memory; of the view table's entries {} are constant buffer views and {} views of placed memory; shapes "
      "of placed views kept: {}; host lists: {} made by the host, {} preludes made for them, private bytes grew "
      "{:.0f} MB while lists were made; twins of depth textures: {:.0f} MB; host copies of placed textures whose "
      "title memory is not mapped any more (estimate): {:.0f} MB, of them still shown by a descriptor slot {:.0f} "
      "MB; our own blocks of 32 MB and more, in MB: {}",
      views[6], views[7], views[3], views[4], views[5], lists[0], lists[1],
      static_cast<f64>(static_cast<i64>(lists[2])) / static_cast<f64>(1 << 20), mb(census[7]), mb(census[8]),
      mb(census[9]), detail::big_blocks()));
  // Round 3: whether windows hold the same memory more than once (they can,
  // once they are cut finer than 4 MiB), and how many host lists the title
  // made and never used.
  emit(std::format(
      "memory, windows: the {:.0f} MB of windows lie over {:.0f} MB of title memory (the rest is memory that is in "
      "more than one window, and is copied once for each); host lists never reset since they were made: {}",
      mb(copies[3]), mb(figure(h.shadow_window_cover)), lists[3]));
}

void set_copystat_hooks(const CopystatHooks& hooks) noexcept { g_hooks = hooks; }
CopystatHooks copystat_hooks() noexcept { return g_hooks; }

namespace detail {

std::string command_key(std::string_view op) {
  const std::string_view head = op.substr(0, op.find(" | "));
  const std::string_view word = head.substr(0, head.find(' '));
  const usize a = head.find('[');
  const usize b = head.find(']');
  if (a != std::string_view::npos && b != std::string_view::npos && a < b)
    return std::format("{} {}", word, head.substr(a, b - a + 1));
  const usize space = head.find(' ');
  if (space == std::string_view::npos) return std::string(head);
  const std::string_view rest = head.substr(space + 1);
  return std::format("{} {}", head.substr(0, space), rest.substr(0, rest.find(' ')));
}

usize block_class(usize size) noexcept {
  if (size < 0x1000) return 0;
  if (size < 0x1'0000) return 1;
  if (size < 0x10'0000) return 2;
  return 3;
}

void own(usize size, bool made) noexcept {
  const usize c = block_class(size);
  if (made) {
    g_own[c].fetch_add(size, kRelaxed);
    g_own[4 + c].fetch_add(1, kRelaxed);
  } else {
    g_own[c].fetch_sub(size, kRelaxed);
    g_own[4 + c].fetch_sub(1, kRelaxed);
  }
}

void big(const void* at, usize size, bool made) noexcept {
  if (size < kBig) return;
  const auto where = reinterpret_cast<usize>(at);
  for (usize i = 0; i < g_big_at.size(); ++i) {
    if (made) {
      usize empty = 0;
      if (g_big_at[i].compare_exchange_strong(empty, where, kRelaxed, kRelaxed)) {
        g_big_bytes[i].store(size, kRelaxed);
        return;
      }
    } else if (g_big_at[i].load(kRelaxed) == where) {
      g_big_bytes[i].store(0, kRelaxed);
      g_big_at[i].store(0, kRelaxed);
      return;
    }
  }
}

std::array<u64, 8> own_counts() noexcept {
  std::array<u64, 8> out{};
  for (usize i = 0; i < out.size(); ++i) out[i] = g_own[i].load(kRelaxed);
  return out;
}

std::vector<u64> big_at(const void* at) {
  std::vector<u64> out;
  for (usize i = 0; i < g_big_at.size(); ++i)
    if (g_big_at[i].load(kRelaxed) == reinterpret_cast<usize>(at)) out.push_back(g_big_bytes[i].load(kRelaxed));
  return out;
}

void clear_big(std::span<const usize> at) noexcept {
  for (usize i = 0; i < g_big_at.size(); ++i) {
    if (std::find(at.begin(), at.end(), g_big_at[i].load(kRelaxed)) != at.end()) {
      g_big_bytes[i].store(0, kRelaxed);
      g_big_at[i].store(0, kRelaxed);
    }
  }
}

std::string big_blocks() {
  std::vector<u64> sizes;
  for (const auto& b : g_big_bytes)
    if (const u64 v = b.load(kRelaxed); v != 0) sizes.push_back(v);
  std::sort(sizes.begin(), sizes.end(), std::greater<>());
  std::string text;
  for (usize i = 0; i < sizes.size(); ++i) {
    if (i > 0) text += ", ";
    text += std::format("{:.2f}", mib(sizes[i]));
  }
  return text.empty() ? std::string("none") : text;
}

// The walk of the address space (the Rust's log_memory_map): what the process
// has committed by kind, and how much of each kind is in physical memory (one
// page in sixteen is asked about). The kinds tell the title's own memory from
// ours: the title's heaps and page views lie at console addresses (below 1
// TiB), everything the host allocates lies far above. The walk takes about
// 0.6 s, so log_memory runs it on a thread of its own with every sixth line.
void log_memory_map() {
  static constexpr std::array<std::string_view, 10> kMapKinds = {
      "the title's heaps (private, console addresses)",      "views of the title's pages (mapped, console addresses)",
      "the title's page pool (mapped, 1 GB and more)",       "process heap segments (private, 15.8 MB each)",
      "windows of title memory and other 4 MiB allocations", "write-combined (buffers shared with the card)",
      "other private allocations of 1 MB and more",          "other private allocations under 1 MB",
      "files and other mappings at host addresses",          "programs and libraries",
  };
  // Console addresses lie below this.
  constexpr usize kHost = usize{1} << 40;
  // One page asked about stands for this much.
  constexpr usize kStep = usize{64} << 10;
  const i64 started = clock_ns();
  std::vector<MemoryRegion> regions;
  usize at = 0;
  for (;;) {
    MemoryRegion m{};
    if (!query_region(at, m)) break;
    if (m.state != kMemFree) regions.push_back(m);
    const usize next = m.size > ~usize{0} - m.base ? ~usize{0} : m.base + m.size;
    if (next <= at) break;
    at = next;
  }
  // Each allocation's whole size, reserved parts included.
  std::unordered_map<usize, usize> whole;
  for (const auto& r : regions) whole[r.allocation_base] += r.size;
  const auto whole_of = [&](usize base) {
    const auto it = whole.find(base);
    return it == whole.end() ? usize{0} : it->second;
  };
  const auto kind = [&](const MemoryRegion& r) -> usize {
    const usize size = whole_of(r.allocation_base);
    const bool console = r.allocation_base < kHost;
    if (r.type == kMemImage) return 9;
    if (r.type == kMemMapped) {
      if (!console) return 8;
      return size >= usize{1} << 30 ? 2 : 1;
    }
    if (console) return 0;
    if (size == 0xfd'0000) return 3;
    if (size == usize{4} << 20) return 4;
    if ((r.protect & kPageWriteCombine) != 0) return 5;
    if (size >= usize{1} << 20) return 6;
    return 7;
  };
  std::array<u64, 10> committed{};
  std::array<u64, 10> present{};
  std::vector<std::array<usize, 2>> asked;
  std::vector<std::pair<usize, u64>> stands;
  asked.reserve(4096);
  stands.reserve(4096);
  for (const auto& r : regions) {
    if (r.state != kMemCommit) continue;
    const usize k = kind(r);
    committed[k] += r.size;
    for (usize offset = 0; offset < r.size; offset += kStep) {
      asked.push_back({r.base + offset, 0});
      stands.emplace_back(k, std::min(kStep, r.size - offset));
      if (asked.size() == 4096) in_memory(asked, stands, present);
    }
  }
  if (!asked.empty()) in_memory(asked, stands, present);
  std::string text;
  for (usize k = 0; k < kMapKinds.size(); ++k) {
    if (committed[k] == 0) continue;
    if (!text.empty()) text += "; ";
    text += std::format("{} {} MB ({} MB in memory)", kMapKinds[k], committed[k] >> 20, present[k] >> 20);
  }
  const i64 ended = clock_ns();
  emit(std::format("memory map ({} regions, {} ms): {}", regions.size(),
                   ended > started ? static_cast<u64>(ended - started) / 1'000'000 : 0, text));
  // The private allocations the kinds above leave as "other" (and the
  // write-combined ones), grouped by their size: the sizes name their owners.
  // Committed bytes by allocation first, then allocations by (kind, whole
  // size); in the order first met, as the report's ties stay.
  Ordered<usize, std::pair<usize, u64>> by_allocation;
  for (const auto& r : regions) {
    if (r.state != kMemCommit) continue;
    const usize k = kind(r);
    if (k == 5 || k == 6) by_allocation.entry(r.allocation_base, {k, 0}).second += r.size;
  }
  Ordered<Range, std::pair<u64, u64>, PairHash> grouped;
  for (const auto& [base, row] : by_allocation.items) {
    auto& group = grouped.entry({row.first, whole_of(base)});
    group.first += 1;
    group.second += row.second;
  }
  std::vector<std::pair<Range, std::pair<u64, u64>>> groups = std::move(grouped.items);
  std::stable_sort(groups.begin(), groups.end(),
                   [](const auto& a, const auto& b) { return a.second.second > b.second.second; });
  std::string biggest;
  usize shown = 0;
  for (; shown < groups.size() && shown < 20; ++shown) {
    const auto& [key, row] = groups[shown];
    if (shown > 0) biggest += "; ";
    biggest += std::format("{} of {:.2f} MB{}: {} MB", row.first, mib(key.second),
                           key.first == 5 ? " write-combined" : "", row.second >> 20);
  }
  emit(std::format("memory map, other private allocations by size, the {} biggest groups of {} (committed): {}", shown,
                   groups.size(), biggest));
}

bool memory_map_walking() noexcept { return g_walking.load(std::memory_order_acquire); }

void set_diagnostics(std::optional<bool> on) noexcept { g_forced.store(on ? (*on ? 1 : 0) : -1, kRelaxed); }

void set_line_sink(void (*sink)(std::string_view line)) noexcept { g_sink.store(sink, kRelaxed); }

void reset_diagnostics() {
  for (auto& v : g_count) v.store(0, kRelaxed);
  {
    const std::lock_guard guard(g_ranges_lock);
    g_ranges = {};
  }
  {
    const std::lock_guard guard(g_whole_lock);
    g_whole = {};
  }
  {
    const std::lock_guard guard(g_longest_lock);
    g_longest = {};
  }
  {
    const std::lock_guard guard(g_waits_lock);
    g_waits_by_work = {};
  }
  {
    const std::lock_guard guard(g_commands_lock);
    g_commands_by_work = {};
  }
  {
    const std::lock_guard guard(g_mem_lock);
    g_mem_timed = {};
  }
  {
    const std::lock_guard guard(g_wanted_lock);
    g_where_wanted.clear();
  }
  {
    const std::lock_guard guard(g_seen_lock);
    g_where_seen = {};
  }
  {
    const std::lock_guard guard(g_compared_lock);
    g_compared = {};
  }
  g_epoch.store(kNoEpoch, kRelaxed);
  g_presented_at.store(0, kRelaxed);
  g_submitted_at.store(0, kRelaxed);
  g_recorded_since.store(true, kRelaxed);
  g_submitted_since.store(true, kRelaxed);
  {
    const std::lock_guard guard(g_submitters_lock);
    g_submitters.clear();
  }
  {
    const std::lock_guard guard(g_recorders_lock);
    g_recorders.clear();
  }
  t_left.reset();
  t_entered = {};
  t_ours = 0;
  t_unsent = {};
  t_own_thread = false;
  {
    const std::lock_guard guard(g_fence_asks_lock);
    g_fence_asks.clear();
  }
  for (auto& v : g_fence_stats) v.store(0, kRelaxed);
  {
    const std::lock_guard guard(g_fence_askers_lock);
    g_fence_askers.clear();
  }
  {
    const std::lock_guard guard(g_fence_last_lock);
    g_fence_last_set = {0, 0};
  }
  while (g_walking.load(std::memory_order_acquire)) std::this_thread::yield();
  g_memory_lines.store(0, kRelaxed);
  g_faults.store(0, kRelaxed);
  const std::lock_guard guard(g_cpu_lock);
  g_cpu = {0, 0};
}

}  // namespace detail

}  // namespace larp::gpu::copystat
