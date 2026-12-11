// `refdiff gpu-copystat-memory-diag <n>` (refdiff-rs gpu_copystat_memory_diag:
// copystat.rs's memory line and allocation counting, its hash maps
// insertion-ordered there as the memory map's ties are here, its clock and its
// Windows calls stand-ins the driver sets; its src/driver.rs draws the same):
// blocks made, released and reallocated through the counting allocator (fake
// allocators that hand out made-up addresses), the figures the memory line
// reads, an address space and working set of the driver's (the process's and
// the PC's memory too), the walk of the address space on the driver's thread,
// and the memory line (with every sixth one the walk on its own thread, whose
// lines are printed once it has ended). regions::log_pool and poolheap::report
// are printed where the memory line calls them.
#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

#include "larp/gpu/copystat.h"

using namespace larp;

namespace {

namespace cs = gpu::copystat;

struct Mix {
  u64 s;
  u64 next() {
    u64 z = (s += 0x9e37'79b9'7f4a'7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58'476d'1ce4'e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d0'49bb'1331'11ebull;
    return z ^ (z >> 31);
  }
  u32 below(u32 n) { return static_cast<u32>(next() % n); }
};

// splitmix64's last steps: the working set's answers.
u64 hash(u64 z) {
  z = (z ^ (z >> 30)) * 0xbf58'476d'1ce4'e5b9ull;
  z = (z ^ (z >> 27)) * 0x94d0'49bb'1331'11ebull;
  return z ^ (z >> 31);
}

constexpr std::array<u64, 10> kValues = {
    0, 1, 7, 1000, 123'457, u64{1} << 20, (u64{5} << 20) + 12'345, u64{3} << 30, 0x10'0000'0000, ~u64{0}};
constexpr std::array<u64, 5> kSmall = {0, 1, 2, 17, 1000};
constexpr std::array<usize, 5> kAddrs = {0, 0x1000, 0x8'0000'0000, 0x8'0010'0000, 0x40'0000'0000};
constexpr std::array<std::string_view, 4> kTexts = {"1920x1080 R8G8B8A8 7.9 MiB", "", "depth 4096x4096 64.0 MiB",
                                                    "\xc3\xa9t\xc3\xa9 2.0 MiB"};
constexpr std::array<usize, 14> kBlocks = {0,
                                           1,
                                           0xfff,
                                           0x1000,
                                           0xffff,
                                           0x1'0000,
                                           0xf'ffff,
                                           0x10'0000,
                                           0x1ff'ffff,
                                           usize{32} << 20,
                                           (usize{32} << 20) + 1,
                                           usize{48} << 20,
                                           usize{128} << 20,
                                           usize{1} << 30};
constexpr std::array<u64, 4> kQueryNs = {0, 1000, 250'000, 3'000'000};

constexpr u32 kMemCommit = 0x1000;
constexpr u32 kMemReserve = 0x2000;
constexpr u32 kMemFree = 0x1'0000;
constexpr u32 kMemPrivate = 0x2'0000;
constexpr u32 kMemMapped = 0x4'0000;
constexpr u32 kMemImage = 0x100'0000;
constexpr std::array<u32, 5> kTypes = {kMemPrivate, kMemPrivate, kMemPrivate, kMemMapped, kMemImage};
constexpr std::array<u32, 4> kProtects = {0x04, 0x404, 0x02, 0x40};
constexpr std::array<usize, 5> kConsoleTotals = {0x1'0000, 0x20'0000, 0x4000'0000, 0x1'2000'0000, 0x80'0000};
constexpr std::array<usize, 5> kHostTotals = {0xfd'0000, 0x40'0000, 0x10'0000, 0x8'0000, 0x1'0000};
constexpr std::array<usize, 3> kGaps = {0, 0x1'0000, 0x100'0000};

// The clock (nanoseconds), the address space VirtualQuery answers from, the
// clock's step for each answer, and the working set's seed and whether some of
// its calls fail.
std::atomic<u64> g_now{0};
std::vector<cs::MemoryRegion> g_space;
std::atomic<u64> g_step_ns{0};
u64 g_seed = 0;
bool g_fails = false;

bool query(usize at, cs::MemoryRegion& out) {
  for (const auto& r : g_space) {
    if (at >= r.base && at - r.base < r.size) {
      g_now.fetch_add(g_step_ns.load());
      out = r;
      return true;
    }
  }
  return false;
}

bool working_set(std::span<std::array<usize, 2>> entries) {
  if (g_fails && hash(static_cast<u64>(entries[0][0]) ^ g_seed) % 4 == 0) return false;
  for (auto& e : entries) e[1] = static_cast<usize>(hash(static_cast<u64>(e[0]) ^ g_seed) & 3);
  return true;
}

void push(std::vector<cs::MemoryRegion>& out, usize allocation, usize base, usize size, u32 state, u32 type,
          u32 protect) {
  out.push_back(cs::MemoryRegion{allocation, base, size, state, type, protect});
}

// An allocation of `total` bytes at `cursor` in one to three regions, and a
// gap after it; where the next one starts.
usize allocation(Mix& m, std::vector<cs::MemoryRegion>& out, usize cursor, usize total) {
  const u32 kind = kTypes[m.below(5)];
  const usize parts = 1 + m.below(3);
  const usize each = total / parts / 0x1'0000 * 0x1'0000;
  usize at = cursor;
  for (usize p = 0; p < parts; ++p) {
    const usize size = p + 1 == parts ? total - each * (parts - 1) : each;
    const bool committed = m.below(3) != 0;
    const u32 protect = kProtects[m.below(4)];
    push(out, cursor, at, size, committed ? kMemCommit : kMemReserve, kind, protect);
    at += size;
  }
  const usize gap = kGaps[m.below(3)];
  if (gap > 0) push(out, 0, at, gap, kMemFree, 0, 0x01);
  return at + gap;
}

std::vector<cs::MemoryRegion> space(Mix& m) {
  std::vector<cs::MemoryRegion> out;
  push(out, 0, 0, 0x1'0000, kMemFree, 0, 0x01);
  usize cursor = 0x1'0000;
  const u32 console = m.below(5);
  for (u32 i = 0; i < console; ++i) {
    const usize total = kConsoleTotals[m.below(5)];
    cursor = allocation(m, out, cursor, total);
  }
  const usize up = m.below(4);
  const usize host_base = (usize{1} << 40) + 0x10'0000 * up;
  push(out, 0, cursor, host_base - cursor, kMemFree, 0, 0x01);
  cursor = host_base;
  const u32 host = m.below(60);
  for (u32 i = 0; i < host; ++i) {
    const bool variable = m.below(3) != 0;
    usize total = 0;
    if (variable) {
      const usize mib = 1 + m.below(48);
      const usize pages = m.below(4);
      total = (mib << 20) + pages * 0x1'0000;
    } else {
      total = kHostTotals[m.below(5)];
    }
    cursor = allocation(m, out, cursor, total);
  }
  const u32 end = m.below(3);
  if (end == 1) {
    push(out, 0, cursor, usize{0} - cursor, kMemFree, 0, 0x01);
  } else if (end == 2) {
    push(out, cursor, cursor, usize{0} - cursor, kMemReserve, kMemPrivate, 0);
  }
  return out;
}

u64 value(Mix& m) { return kValues[m.below(10)]; }

template <usize N>
void fill(Mix& m, std::array<u64, N>& v) {
  for (auto& x : v) x = value(m);
}

cs::Census census(Mix& m) {
  cs::Census c;
  fill(m, c.counts);
  for (auto& place : c.by) {
    for (auto& kind : place) {
      for (auto& cell : kind) {
        const bool on = m.below(3) == 0;
        if (on) {
          const u64 n = kSmall[m.below(5)];
          const u64 bytes = value(m);
          cell = {n, bytes};
        }
      }
    }
  }
  for (auto& u : c.unmade) fill(m, u);
  const u32 largest = m.below(4);
  for (u32 i = 0; i < largest; ++i) {
    const u64 bytes = value(m);
    const std::string_view text = kTexts[m.below(4)];
    c.largest.emplace_back(bytes, std::string(text));
  }
  fill(m, c.twins);
  const u32 in_pool = m.below(3);
  for (u32 i = 0; i < in_pool; ++i) {
    const usize start = kAddrs[m.below(5)];
    const usize end = kAddrs[m.below(5)];
    const u64 bytes = value(m);
    c.in_pool.emplace_back(start, end, bytes);
  }
  const u32 all = m.below(3);
  for (u32 i = 0; i < all; ++i) {
    const usize start = kAddrs[m.below(5)];
    const usize end = kAddrs[m.below(5)];
    const u64 bytes = value(m);
    const usize kind = m.below(4);
    c.pool_all.emplace_back(start, end, bytes, kind);
  }
  return c;
}

// The figures the memory line reads, as the driver sets them.
struct Figures {
  std::array<u64, 6> shadow_memory{};
  std::array<u64, 3> shadow_windows{};
  std::array<u64, 7> shadow_window_use{};
  u64 shadow_window_cover = 0;
  std::array<u64, 2> host_textures{};
  u64 copies_made = 0;
  u64 placed_textures = 0;
  u64 placed_filler_twins = 0;
  std::array<u64, 6> host_made{};
  std::array<u64, 8> host_alive{};
  std::array<u64, 4> host_lists{};
  // 0: no host; 1: a host whose video memory is not said; 2: said.
  u32 host = 0;
  std::array<u64, 4> video_memory{};
  std::array<u64, 4> kept{};
  std::array<u64, 8> views_kept{};
  u64 heap_views_elsewhere = 0;
  cs::Census census;
};
Figures g_f;
std::array<u64, 2> g_process{};
std::array<u64, 2> g_system{};

// A fake allocator: hands out `v` (0: null) for every allocation.
struct At {
  usize v;
  void* alloc(cs::Layout) { return reinterpret_cast<void*>(v); }
  void* alloc_zeroed(cs::Layout) { return reinterpret_cast<void*>(v); }
  void dealloc(void*, cs::Layout) {}
  void* realloc(void*, cs::Layout, usize) { return reinterpret_cast<void*>(v); }
};

cs::Layout layout(usize size) { return cs::Layout{size, 8}; }

// The lines: the driver's thread's printed, the walk's thread's kept for the
// driver to print once it has ended.
std::thread::id g_main;
std::mutex g_walk_lock;
std::vector<std::string> g_walk;

void say(std::string_view text) { std::printf("%.*s\n", static_cast<int>(text.size()), text.data()); }

void line(std::string_view text) {
  if (std::this_thread::get_id() == g_main) {
    say(text);
  } else {
    const std::lock_guard guard(g_walk_lock);
    g_walk.emplace_back(text);
  }
}

cs::CopystatHooks hooks(bool absent) {
  cs::CopystatHooks h;
  h.now_ns = [] { return static_cast<i64>(g_now.load()); };
  h.process_memory = [] { return g_process; };
  h.system_memory = [] { return g_system; };
  h.query_region = &query;
  h.query_working_set = &working_set;
  if (g_f.host != 0) {
    h.host_video_memory = [] { return g_f.host == 2 ? g_f.video_memory : std::array<u64, 4>{}; };
    h.host_log_video_memory = [](std::string_view when) { say(std::format("<- host::log_video_memory {}", when)); };
  }
  h.regions_log_pool = [](std::span<const std::tuple<usize, usize, u64>> textures,
                          std::span<const std::tuple<usize, usize, u64, usize>> all) {
    say(std::format("<- regions::log_pool {} {}", textures.size(), all.size()));
    for (const auto& [start, end, bytes] : textures) say(std::format("<-   texture {:#x} {:#x} {}", start, end, bytes));
    for (const auto& [start, end, bytes, kind] : all)
      say(std::format("<-   all {:#x} {:#x} {} {}", start, end, bytes, kind));
  };
  h.poolheap_report = [] { say("<- poolheap::report"); };
  if (!absent) {
    h.shadow_memory = [] { return g_f.shadow_memory; };
    h.shadow_windows = [] { return g_f.shadow_windows; };
    h.shadow_window_use = [] { return g_f.shadow_window_use; };
    h.shadow_window_cover = [] { return g_f.shadow_window_cover; };
    h.resource_host_textures = [] { return g_f.host_textures; };
    h.resource_copies_made = [] { return g_f.copies_made; };
    h.resource_placed_textures = [] { return g_f.placed_textures; };
    h.resource_census = [] { return g_f.census; };
    h.resource_placed_filler_twins = [] { return g_f.placed_filler_twins; };
    h.host_made = [] { return g_f.host_made; };
    h.host_alive = [] { return g_f.host_alive; };
    h.host_lists = [] { return g_f.host_lists; };
    h.pipeline_kept = [] { return g_f.kept; };
    h.descriptor_views_kept = [] { return g_f.views_kept; };
    h.draw_heap_views_elsewhere = [] { return g_f.heap_views_elsewhere; };
  }
  return h;
}

int cases(u64 n) {
  g_main = std::this_thread::get_id();
  cs::detail::reset_diagnostics();
  cs::detail::set_diagnostics(true);
  cs::detail::set_line_sink(&line);
  Mix m{0x0c09'57a7'3e30'0001ull};
  std::vector<std::pair<usize, usize>> live;
  usize next_at = 0x7100'0000'0000;
  for (u64 c = 0; c < n; ++c) {
    g_now.store(c * 7'000'000'000ull);
    // The figures.
    const bool absent = m.below(8) == 0;
    g_f = Figures{};
    g_f.host = std::min<u32>(m.below(4), 2);
    if (g_f.host == 2) fill(m, g_f.video_memory);
    if (!absent) {
      fill(m, g_f.shadow_memory);
      fill(m, g_f.shadow_windows);
      fill(m, g_f.shadow_window_use);
      g_f.shadow_window_cover = value(m);
      fill(m, g_f.host_textures);
      g_f.copies_made = value(m);
      g_f.placed_textures = value(m);
      g_f.placed_filler_twins = value(m);
      fill(m, g_f.host_made);
      fill(m, g_f.host_alive);
      fill(m, g_f.host_lists);
      fill(m, g_f.kept);
      fill(m, g_f.views_kept);
      g_f.heap_views_elsewhere = value(m);
      g_f.census = census(m);
    }
    cs::set_copystat_hooks(hooks(absent));
    const u64 working = value(m);
    const u64 priv = value(m);
    g_process = {working, priv};
    const u64 free_bytes = value(m);
    const u64 left = value(m);
    g_system = {free_bytes, left};
    // The address space and the working set.
    g_space = space(m);
    const u64 step = kQueryNs[m.below(4)];
    g_step_ns.store(step);
    g_seed = m.next();
    g_fails = m.below(3) == 0;
    // Blocks made, released and reallocated (none in the first case: our big
    // blocks are none there).
    const u32 ops = c == 0 ? 0 : m.below(13);
    for (u32 i = 0; i < ops; ++i) {
      const u32 op = m.below(8);
      if (op == 0 || op == 1 || op == 6 || op == 7) {
        const usize size = kBlocks[m.below(14)];
        const bool null = m.below(10) == 0;
        usize at = 0;
        if (!null) {
          next_at += 0x10'0000;
          at = next_at;
        }
        if (op == 0 || op == 6)
          (void)cs::Counting<At>{At{at}}.alloc(layout(size));
        else
          (void)cs::Counting<At>{At{at}}.alloc_zeroed(layout(size));
        if (!null) live.emplace_back(at, size);
      } else if (op == 2) {
        if (!live.empty()) {
          const usize k = m.below(static_cast<u32>(live.size()));
          const auto [at, size] = live[k];
          live.erase(live.begin() + static_cast<std::ptrdiff_t>(k));
          cs::Counting<At>{At{0}}.dealloc(reinterpret_cast<void*>(at), layout(size));
        }
      } else if (!live.empty()) {
        const usize k = m.below(static_cast<u32>(live.size()));
        const usize size = kBlocks[m.below(14)];
        const auto [at, old] = live[k];
        if (op == 3) {
          next_at += 0x10'0000;
          (void)cs::Counting<At>{At{next_at}}.realloc(reinterpret_cast<void*>(at), layout(old), size);
          live[k] = {next_at, size};
        } else if (op == 4) {
          (void)cs::Counting<At>{At{at}}.realloc(reinterpret_cast<void*>(at), layout(old), size);
          live[k] = {at, size};
        } else {
          (void)cs::Counting<At>{At{0}}.realloc(reinterpret_cast<void*>(at), layout(old), size);
        }
      }
    }
    say(std::format("case {}: {} blocks asked, {} alive", c, ops, live.size()));
    cs::detail::log_memory_map();
    say("memory line");
    cs::log_memory();
    if (c % 6 == 5) {
      while (cs::detail::memory_map_walking()) std::this_thread::yield();
      say("the walk's thread:");
      const std::lock_guard guard(g_walk_lock);
      for (const auto& l : g_walk) say(l);
      g_walk.clear();
    }
  }
  cs::detail::set_line_sink(nullptr);
  cs::detail::set_diagnostics(std::nullopt);
  return 0;
}

}  // namespace

int gpu_copystat_memory_diag_run(int argc, char** argv) {
  if (argc >= 3 && std::strcmp(argv[1], "gpu-copystat-memory-diag") == 0)
    return cases(std::strtoull(argv[2], nullptr, 10));
  return -1;
}
