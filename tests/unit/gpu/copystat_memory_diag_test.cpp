// copystat.rs's memory line: what refdiff_gpu_copystat_memory_diag does not
// reach. Off (a release build's default) the memory line says nothing and
// starts no walk; the default table's entries; the figures not there (0s, no
// host line, no pool line); the walk on its own thread with every sixth line;
// the classes of blocks at their bounds; the Rust's two tests of the counting
// allocator (a realloc that moves a big block keeps the entry of a block made
// at the old address meanwhile; one that fails keeps the old entry); the big
// blocks' 64 entries; the real platform calls and a walk of this process. The
// rest against the Rust is the refdiff's.
#include <array>
#include <mutex>
#include <span>
#include <string>
#include <thread>
#include <vector>

#include "check.h"
#include "larp/gpu/copystat.h"

using namespace larp;
namespace cs = larp::gpu::copystat;

namespace {

std::mutex g_lines_lock;
std::vector<std::string> g_lines;
void sink(std::string_view line) {
  const std::lock_guard guard(g_lines_lock);
  g_lines.emplace_back(line);
}

bool said(std::string_view part) {
  const std::lock_guard guard(g_lines_lock);
  for (const auto& l : g_lines)
    if (l.find(part) != std::string::npos) return true;
  return false;
}

usize lines() {
  const std::lock_guard guard(g_lines_lock);
  return g_lines.size();
}

// A space of two allocations: a title heap (committed) and a 4 MiB window at
// host addresses, half committed; free memory around them, and nothing past
// the window (the query fails there); every page asked about is in memory.
bool fake_region(usize at, cs::MemoryRegion& out) {
  constexpr std::array<cs::MemoryRegion, 5> kSpace = {{
      {0, 0, 0x1'0000, 0x1'0000, 0, 1},
      {0x1'0000, 0x1'0000, 0x20'0000, 0x1000, 0x2'0000, 4},
      {0, 0x21'0000, 0x100'0000'0000 - 0x21'0000, 0x1'0000, 0, 1},
      {0x100'0000'0000, 0x100'0000'0000, 0x20'0000, 0x1000, 0x2'0000, 4},
      {0x100'0000'0000, 0x100'0020'0000, 0x20'0000, 0x2000, 0x2'0000, 4},
  }};
  for (const auto& r : kSpace) {
    if (at >= r.base && at - r.base < r.size) {
      out = r;
      return true;
    }
  }
  return false;
}

bool all_in(std::span<std::array<usize, 2>> asked) {
  for (auto& a : asked) a[1] = 1;
  return true;
}

// Diagnostics on or off, the platform's memory and the address space of the
// test's, no other module there.
struct Setup {
  cs::CopystatHooks saved = cs::copystat_hooks();
  explicit Setup(bool on) {
    cs::CopystatHooks h;
    h.now_ns = [] { return i64{0}; };
    h.process_memory = [] { return std::array<u64, 2>{u64{3} << 20, u64{5} << 20}; };
    h.system_memory = [] { return std::array<u64, 2>{u64{7} << 20, u64{9} << 20}; };
    h.query_region = &fake_region;
    h.query_working_set = &all_in;
    cs::set_copystat_hooks(h);
    cs::detail::reset_diagnostics();
    cs::detail::set_diagnostics(on);
    cs::detail::set_line_sink(&sink);
    const std::lock_guard guard(g_lines_lock);
    g_lines.clear();
  }
  ~Setup() {
    cs::detail::reset_diagnostics();
    cs::detail::set_line_sink(nullptr);
    cs::detail::set_diagnostics(std::nullopt);
    cs::set_copystat_hooks(saved);
  }
  Setup(const Setup&) = delete;
  Setup& operator=(const Setup&) = delete;
};

constexpr usize kMb = usize{1} << 20;
// Addresses the fake allocators hand out; never dereferenced. Each test has
// its own, so that the big blocks' entries of one never meet another's.
constexpr usize kOld = 0x7100'0000'0000;
constexpr usize kNew = 0x7200'0000'0000;
constexpr usize kFiller = 0x7300'0000'0000;
constexpr usize kFailOld = 0x7400'0000'0000;
constexpr usize kFailNew = 0x7500'0000'0000;
constexpr usize kOwn = 0x7600'0000'0000;
constexpr usize kMany = 0x7700'0000'0000;

void* at(usize v) { return reinterpret_cast<void*>(v); }

// Empties, when it goes (so also when a check fails), every entry at the
// addresses a test made up; entries elsewhere are left alone.
struct Clears {
  std::vector<usize> at;
  ~Clears() { cs::detail::clear_big(at); }
};

// Hands out `v` for every allocation.
struct At {
  usize v;
  void* alloc(cs::Layout) { return at(v); }
  void dealloc(void*, cs::Layout) {}
  void* realloc(void*, cs::Layout, usize) { return at(v); }
};

// Moves every block it reallocates to kNew, and before returning lets another
// allocation (as another thread's would) take the address it just freed: 48
// MiB at kOld.
struct MovesAndReuses {
  void dealloc(void*, cs::Layout) {}
  void* realloc(void*, cs::Layout, usize) {
    (void)cs::Counting<At>{At{kOld}}.alloc(cs::Layout{48 * kMb, 8});
    return at(kNew);
  }
};

// A realloc that fails: null, the block left where it is.
struct Fails {
  void* realloc(void*, cs::Layout, usize) { return nullptr; }
};

}  // namespace

TEST(copystat_memory_line_off_says_nothing) {
  const Setup s(false);
  for (int i = 0; i < 6; ++i) cs::log_memory();
  CHECK(!cs::detail::memory_map_walking());
  CHECK(lines() == 0);
  // On again: the line count starts where it was (no line was counted).
  cs::detail::set_diagnostics(true);
  for (int i = 0; i < 5; ++i) cs::log_memory();
  CHECK(!cs::detail::memory_map_walking());
  CHECK(!said("memory map ("));
}

TEST(copystat_memory_default_hooks) {
  const cs::CopystatHooks h = cs::copystat_hooks();
  CHECK(h.log_memory == &cs::log_memory);
  CHECK(h.resource_host_textures != nullptr);
  CHECK(h.resource_copies_made != nullptr);
  CHECK(h.resource_placed_textures != nullptr);
  CHECK(h.pipeline_kept != nullptr);
  // Not ported, or ported without these: not there.
  CHECK(h.resource_census == nullptr);
  CHECK(h.resource_placed_filler_twins == nullptr);
  CHECK(h.shadow_memory == nullptr);
  CHECK(h.host_video_memory == nullptr);
  CHECK(h.regions_log_pool == nullptr);
  CHECK(h.poolheap_report == nullptr);
  // The platform's: the real ones.
  CHECK(h.process_memory == nullptr);
  CHECK(h.query_region == nullptr);
}

TEST(copystat_memory_line_figures_not_there) {
  const Setup s(true);
  cs::log_memory();
  CHECK(!said("video memory"));
  CHECK(said("memory kept beside the lines below: 0 shader containers 0 MB, 0 translations 0 MB"));
  CHECK(said("the card: 0 MB in use of a budget of 0 MB, 0 MB of the PC's memory shared with it in use"));
  CHECK(
      said("memory of textures, host copies by place, kind and size: in the alias pool 0 0.0 MiB: none; outside the "
           "alias pool 0 0.0 MiB: none; no host copy yet: in the alias pool 0 (0.0 MiB of title memory), outside it "
           "0 (0.0 MiB)"));
  CHECK(said("memory of textures, the 0 largest host copies: "));
  CHECK(
      said("memory: 5 MB private (3 MB of it in memory; the PC has 7 MB free and 9 MB left to commit); host copies "
           "of title memory: 0 alive 0 MB"));
  CHECK(said("memory, placed textures: 0 of them"));
  CHECK(said("memory, windows: the 0 MB of windows lie over 0 MB of title memory"));
  CHECK(lines() == 11);
}

TEST(copystat_memory_map_walks_with_every_sixth_line) {
  const Setup s(true);
  for (int i = 0; i < 5; ++i) cs::log_memory();
  CHECK(!cs::detail::memory_map_walking());
  CHECK(!said("memory map ("));
  cs::log_memory();
  while (cs::detail::memory_map_walking()) std::this_thread::yield();
  CHECK(
      said("memory map (3 regions, 0 ms): the title's heaps (private, console addresses) 2 MB (2 MB in memory); "
           "windows of title memory and other 4 MiB allocations 2 MB (2 MB in memory)"));
  CHECK(said("memory map, other private allocations by size, the 0 biggest groups of 0 (committed): "));
  CHECK(lines() == 6 * 11 + 2);
}

TEST(copystat_block_classes) {
  CHECK(cs::detail::block_class(0) == 0);
  CHECK(cs::detail::block_class(0xfff) == 0);
  CHECK(cs::detail::block_class(0x1000) == 1);
  CHECK(cs::detail::block_class(0xffff) == 1);
  CHECK(cs::detail::block_class(0x1'0000) == 2);
  CHECK(cs::detail::block_class(0xf'ffff) == 2);
  CHECK(cs::detail::block_class(0x10'0000) == 3);
}

TEST(copystat_counting_counts_by_class) {
  const Clears clears{{kOwn}};
  const auto before = cs::detail::own_counts();
  void* block = cs::Counting<At>{At{kOwn}}.alloc(cs::Layout{0x800, 8});
  auto now = cs::detail::own_counts();
  CHECK(now[0] - before[0] == 0x800);
  CHECK(now[4] - before[4] == 1);
  // Grown in place into the next class.
  (void)cs::Counting<At>{At{kOwn}}.realloc(block, cs::Layout{0x800, 8}, 0x2000);
  now = cs::detail::own_counts();
  CHECK(now[0] == before[0]);
  CHECK(now[4] == before[4]);
  CHECK(now[1] - before[1] == 0x2000);
  CHECK(now[5] - before[5] == 1);
  // A null from the inner allocator is not counted.
  CHECK(cs::Counting<At>{At{0}}.alloc(cs::Layout{0x800, 8}) == nullptr);
  cs::Counting<At>{At{kOwn}}.dealloc(block, cs::Layout{0x2000, 8});
  CHECK(cs::detail::own_counts() == before);
}

// A realloc that moves a big block keeps the entry of a block made at the old
// address after the inner allocator freed it, wherever in the table that entry
// lands.
TEST(copystat_realloc_moving_keeps_a_reused_address) {
  const Clears clears{{kOld, kNew, kFiller}};
  const cs::Layout filler{32 * kMb, 8};
  const cs::Layout old{64 * kMb, 8};
  // A free slot before the moved block's, for the reuse to take.
  (void)cs::Counting<At>{At{kFiller}}.alloc(filler);
  void* block = cs::Counting<At>{At{kOld}}.alloc(old);
  cs::Counting<At>{At{kFiller}}.dealloc(at(kFiller), filler);
  (void)cs::Counting<MovesAndReuses>{}.realloc(block, old, 128 * kMb);
  CHECK(cs::detail::big_at(at(kNew)) == std::vector<u64>{128 * kMb});
  CHECK(cs::detail::big_at(at(kOld)) == std::vector<u64>{48 * kMb});
}

// A realloc whose inner allocator returns null leaves the block alive at its
// old address, so its entry stays, size and address unchanged, and nothing is
// recorded for a new block.
TEST(copystat_realloc_that_fails_keeps_the_old_entry) {
  const Clears clears{{kFailOld, kFailNew}};
  const cs::Layout old{64 * kMb, 8};
  void* block = cs::Counting<At>{At{kFailOld}}.alloc(old);
  void* failed = cs::Counting<Fails>{}.realloc(block, old, 128 * kMb);
  CHECK(failed == nullptr);
  CHECK(cs::detail::big_at(at(kFailOld)) == std::vector<u64>{64 * kMb});
  CHECK(cs::detail::big_at(at(kFailNew)).empty());
}

// The big blocks' table holds 64: a block that finds none free is not said,
// until one is let go.
TEST(copystat_big_blocks_fill_the_table) {
  Clears clears;
  for (usize i = 0; i < 70; ++i) clears.at.push_back(kMany + i * 0x1000'0000);
  for (const usize a : clears.at) (void)cs::Counting<At>{At{a}}.alloc(cs::Layout{cs::kBig, 8});
  CHECK(cs::detail::big_at(at(clears.at.front())).size() == 1);
  CHECK(cs::detail::big_at(at(clears.at.back())).empty());
  CHECK(cs::detail::big_blocks().find("32.00") != std::string::npos);
  cs::Counting<At>{At{0}}.dealloc(at(clears.at.front()), cs::Layout{cs::kBig, 8});
  CHECK(cs::detail::big_at(at(clears.at.front())).empty());
  (void)cs::Counting<At>{At{clears.at.back()}}.alloc(cs::Layout{cs::kBig, 8});
  CHECK(cs::detail::big_at(at(clears.at.back())).size() == 1);
  // Under 32 MB: not said.
  (void)cs::Counting<At>{At{clears.at[1]}}.realloc(at(clears.at[1]), cs::Layout{cs::kBig, 8}, cs::kBig - 1);
  CHECK(cs::detail::big_at(at(clears.at[1])).empty());
}

TEST(copystat_memory_platform_calls) {
  const auto p = cs::detail::platform_process_memory();
  CHECK(p[0] > 0);
  CHECK(p[1] > 0);
  const auto m = cs::detail::platform_system_memory();
  CHECK(m[0] > 0);
  CHECK(m[1] > 0);
  int local = 0;
  cs::MemoryRegion r;
  CHECK(cs::detail::platform_query_region(reinterpret_cast<usize>(&local), r));
  // MEM_COMMIT, MEM_PRIVATE: the stack.
  CHECK(r.state == 0x1000);
  CHECK(r.type == 0x2'0000);
  CHECK(r.base <= reinterpret_cast<usize>(&local) && reinterpret_cast<usize>(&local) - r.base < r.size);
  std::array<std::array<usize, 2>, 1> asked = {{{reinterpret_cast<usize>(&local), 0}}};
  CHECK(cs::detail::platform_query_working_set(asked));
  CHECK((asked[0][1] & 1) == 1);
  // A walk of this process, on this thread.
  cs::CopystatHooks saved = cs::copystat_hooks();
  cs::set_copystat_hooks(cs::CopystatHooks{});
  cs::detail::set_diagnostics(true);
  cs::detail::set_line_sink(&sink);
  {
    const std::lock_guard guard(g_lines_lock);
    g_lines.clear();
  }
  cs::detail::log_memory_map();
  cs::detail::set_line_sink(nullptr);
  cs::detail::set_diagnostics(std::nullopt);
  cs::set_copystat_hooks(saved);
  CHECK(said("programs and libraries "));
  CHECK(said("memory map, other private allocations by size, the "));
  CHECK(lines() == 2);
}
