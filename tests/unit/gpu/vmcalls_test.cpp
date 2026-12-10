// vmcalls.rs: our memory-map calls counted by phase and kind. The report's
// text against the Rust is refdiff_gpu_vmcalls; here: what a release build
// does (the call alone), the phases' nesting and wall time, the callers'
// slots, and lib.rs's mapping_call wrappers.
#include "larp/gpu/vmcalls.h"

#include <string>
#include <vector>

#include "check.h"

using namespace larp;
namespace vm = larp::gpu::vmcalls;

namespace {

u64 g_ns = 0;
u64 test_clock() noexcept { return g_ns; }

// The report's lines; the counts since the last report are taken.
std::vector<std::string> drain() { return vm::detail::report_lines(1.0); }

bool has(const std::vector<std::string>& lines, const std::string& part) {
  for (const auto& l : lines)
    if (l.find(part) != std::string::npos) return true;
  return false;
}

const std::string* line_of(const std::vector<std::string>& lines, const std::string& part) {
  for (const auto& l : lines)
    if (l.find(part) != std::string::npos) return &l;
  return nullptr;
}

struct ClockScope {
  ClockScope() {
    vm::detail::set_clock(&test_clock);
    (void)drain();
  }
  ~ClockScope() {
    (void)drain();
    vm::detail::set_clock(nullptr);
  }
};

f64 g_hook_frames = -1.0;
void hook(f64 frames) { g_hook_frames = frames; }

}  // namespace

// The public calls: in a release build the call alone, nothing counted; in a
// diagnostics build what `detail` counts.
TEST(vmcalls_public_calls_count_only_in_diagnostics_builds) {
  ClockScope clock;
  const int r = vm::timed(
      [] {
        g_ns += 2'000'000;
        return 7;
      },
      [](const int& v) { return v == 7 ? vm::Vm::Protect : vm::Vm::Query; });
  CHECK(r == 7);
  int ran = 0;
  vm::timed([&] { ++ran; }, [] { return vm::Vm::Query; });
  CHECK(ran == 1);
  vm::spared();
  {
    const vm::Entered e = vm::enter(vm::Phase::Card);
    vm::set(vm::Phase::Back);
    const vm::Remapped g = vm::remapped(0x10000);
  }
  vm::mapping_note(0, 3);
  vm::mapping_change(vm::MappingOrigin::scatter(), true, 5);
  vm::aliases_released(2);
  const auto lines = drain();
  if constexpr (vm::kCounting) {
    CHECK(has(lines,
              "outside submissions (all threads): (no wall time counted), 2.0 ms in the calls; protect 1 calls "
              "2.0 ms (1.0 of a ms or more, 2.0 ms), query 1 calls 0.0 ms"));
    CHECK(has(lines, "the runtime's mappings per frame: 3 scattered mappings"));
    CHECK(has(lines,
              "from XMemMapPhysicalPages called by XMemMapPhysicalPagesScatter (one call per page): 1 calls "
              "mapping 5 pages"));
    CHECK(has(lines, "per frame: 1 guarded blocks whose aliases were released (release_aliases), 2 protection"));
  } else {
    CHECK(!has(lines, "memory-map calls per frame, outside"));
    CHECK(has(lines, "the runtime's mappings per frame: 0 scattered mappings of 0 pages"));
    CHECK(has(lines, "memory-map calls per frame, all: 0 calls 0.0 ms, 0.0 of a ms or more (0.0 ms)"));
    CHECK(!has(lines, "changes of title memory's mapping per frame"));
  }
}

// Wall time goes to the phase the thread is in, exclusive of the phases
// entered inside it; Outside gets none; leaving a phase puts the one before
// back, and `set` replaces the phase without changing what leaving restores.
TEST(vmcalls_phases_nest_and_count_wall_time_exclusively) {
  ClockScope clock;
  g_ns += 5'000'000;  // outside: no wall time
  {
    const vm::Entered begin = vm::detail::enter(vm::Phase::Begin);
    g_ns += 1'000'000;
    {
      const vm::Entered card = vm::detail::enter(vm::Phase::Card);
      g_ns += 3'000'000;
      vm::detail::count_spared();  // in Card
      vm::detail::set(vm::Phase::Back);
      g_ns += 2'000'000;
    }
    g_ns += 4'000'000;  // Begin again
    vm::detail::count_spared();
  }
  g_ns += 9'000'000;
  vm::detail::count_spared();  // outside
  const auto lines = drain();
  const std::string* begin = line_of(lines, "submission: before preparing:");
  REQUIRE(begin != nullptr);
  CHECK(begin->find(
            "5.0 ms on the submitting thread, 0.0 ms in the calls; write-watch askings spared as known views 1") !=
        std::string::npos);
  const std::string* card = line_of(lines, "submission: waiting for the card:");
  REQUIRE(card != nullptr);
  CHECK(card->find("3.0 ms on the submitting thread") != std::string::npos);
  const std::string* back = line_of(lines, "submission: copying back:");
  REQUIRE(back != nullptr);
  CHECK(back->find("2.0 ms on the submitting thread, 0.0 ms in the calls; none") != std::string::npos);
  const std::string* outside = line_of(lines, "outside submissions");
  REQUIRE(outside != nullptr);
  CHECK(outside->find("(no wall time counted), 0.0 ms in the calls; write-watch askings spared as known views 1") !=
        std::string::npos);
}

// A call's time is whole microseconds of the nanoseconds it took, a call of a
// millisecond or more is counted apart, and the longest names its kind.
TEST(vmcalls_calls_by_kind_and_the_longest) {
  ClockScope clock;
  const vm::Entered e = vm::detail::enter(vm::Phase::Steps);
  vm::detail::timed([] { g_ns += 999'999; }, [] { return vm::Vm::Watch; });
  vm::detail::timed([] { g_ns += 1'000'000; }, [] { return vm::Vm::WatchFailed; });
  vm::detail::timed([] { g_ns += 1'500; }, [] { return vm::Vm::WatchFailed; });
  const auto lines = drain();
  const std::string* steps = line_of(lines, "submission: steps of ours");
  REQUIRE(steps != nullptr);
  CHECK(steps->find("2.0 ms in the calls; write watch 1 calls 1.0 ms (0.0 of a ms or more, 0.0 ms), write watch "
                    "failing 2 calls 1.0 ms (1.0 of a ms or more, 1.0 ms)") != std::string::npos);
  CHECK(has(lines, "all: 3 calls 2.0 ms, 1.0 of a ms or more (1.0 ms); the longest 1.0 ms (write watch failing)"));
}

// The first four return addresses seen keep a slot each; the rest, and calls
// with no address, are counted together; addresses at or above a known image
// are named by their offset in it. The hook goes first.
TEST(vmcalls_mapping_changes_by_caller) {
  ClockScope clock;
  vm::set_vmcalls_hooks({.watch_calls_report = &hook});
  constexpr uptr kImage = 0x1'4000'0000;
  for (uptr i = 1; i <= 6; ++i)
    vm::detail::count_mapping_change(vm::MappingOrigin::from_title(kImage + i * 0x100, kImage), true, i);
  vm::detail::count_mapping_change(vm::MappingOrigin::from_title(kImage + 0x100, kImage), false, 4);
  vm::detail::count_mapping_change(vm::MappingOrigin::from_title(0, kImage), false, 9);
  g_hook_frames = -1.0;
  const auto lines = vm::detail::report_lines(2.0);
  CHECK(g_hook_frames == 2.0);
  vm::set_vmcalls_hooks({});
  CHECK(has(lines, "returning to title+0x100: 0 calls mapping 0 pages, 0 calls clearing 2 pages"));
  CHECK(has(lines, "returning to title+0x400: 0 calls mapping 2 pages, 0 calls clearing 0 pages"));
  CHECK(!has(lines, "title+0x500"));
  // 5 and 6 and the call with no address: 3 calls, 2 of them maps (11 pages), 1 clear (9 pages), per 2 frames.
  CHECK(has(lines, "from other places (past the first 4): 1 calls mapping 6 pages, 0 calls clearing 4 pages"));
  // Out of range: not counted.
  vm::detail::count_mapping_note(6, 100);
  CHECK(has(drain(), "per frame: 0 scattered mappings of 0 pages in 0 runs"));
}

// lib.rs's mapping_call and mapping_call_of(Split): the kinds they count.
TEST(vmcalls_mapping_call_kinds) {
  ClockScope clock;
  const auto kinds = [] {
    const auto lines = drain();
    return lines.empty() ? std::string() : lines.front();
  };
  const int v = vm::mapping_call(false, [] { return 3; });
  CHECK(v == 3);
  vm::mapping_call(true, [] {});
  const bool ok = vm::mapping_call_split([] { return false; }, [](const bool& r) { return r; });
  CHECK(!ok);
  (void)vm::mapping_call_split([] { return true; }, [](const bool& r) { return r; });
  const std::string first = kinds();
  if constexpr (vm::kCounting) {
    CHECK(first.find("map (runtime) 1 calls") != std::string::npos);
    CHECK(first.find("unmap (runtime) 1 calls") != std::string::npos);
    CHECK(first.find("placeholder split (runtime) 1 calls") != std::string::npos);
    CHECK(first.find("placeholder split failing (runtime) 1 calls") != std::string::npos);
  } else {
    CHECK(first.find("memory-map calls per frame, outside") == std::string::npos);
  }
}
