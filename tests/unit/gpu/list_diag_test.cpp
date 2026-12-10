// list.rs's diagnostics (gpu/list.h) where refdiff_gpu_list_diag does not
// reach: nothing kept or told with them off; the host lists recycle does not
// keep, counted; host_parts; the time with_state tells; the report's line;
// the Rust's text of floats, boxes and footprints.
#include <windows.h>

#include <d3d12.h>

#include <array>
#include <chrono>
#include <cmath>
#include <limits>
#include <string>
#include <vector>

#include "check.h"
#include "larp/gpu/device.h"
#include "larp/gpu/list.h"
#include "larp/gpu/perf_flags.h"

using namespace larp;
namespace ob = larp::gpu::object;
namespace li = larp::gpu::list;
namespace ld = larp::gpu::list::detail;
namespace qu = larp::gpu::queue;

namespace {

using Release = u32 (*)(ob::This);
using Counts = std::pair<u64, u64>;
using Stats = std::vector<li::CopyStat>;

template <class F>
F at(ob::This o, usize slot) {
  return reinterpret_cast<F>(o->table()[slot]);
}

// A command list whose every method does nothing.
ULONG __stdcall nothing(void*) { return 0; }
std::array<const void*, 256> nothings() {
  std::array<const void*, 256> v;
  v.fill(reinterpret_cast<const void*>(&nothing));
  return v;
}
const std::array<const void*, 256> kNothings = nothings();
const void* const* g_commands = kNothings.data();
ID3D12GraphicsCommandList* commands() {
  return reinterpret_cast<ID3D12GraphicsCommandList*>(const_cast<const void* const**>(&g_commands));
}

struct Host {
  int id;
};
struct Seen {
  int told = 0;  // diagnostics hooks called
  std::vector<li::CopyStat> stats;
  std::vector<std::chrono::steady_clock::time_point> recorded;
  u64 scratch = 0;
  std::vector<std::string> lines;
};
Seen g;
int g_state = 0;

li::ListHooks standin() {
  li::ListHooks h;
  h.host = [] { return true; };
  h.host_new_list = [](std::string*) { return reinterpret_cast<li::HostList*>(new Host{}); };
  h.host_new_closed_list = [] { return reinterpret_cast<li::HostList*>(new Host{}); };
  h.host_list_drop = [](li::HostList* l) { delete reinterpret_cast<Host*>(l); };
  h.host_list_commands = [](const li::HostList*) { return commands(); };
  h.host_list_scratch_kept = [](const li::HostList*) { return g.scratch; };
  h.draw_state_new = [] { return reinterpret_cast<li::RecordState*>(&g_state); };
  h.copystat_add = [](li::CopyStat c, u64) {
    ++g.told;
    g.stats.push_back(c);
  };
  h.copystat_recorded = [](std::chrono::steady_clock::time_point t) {
    ++g.told;
    g.recorded.push_back(t);
  };
  h.host_list_note_op = [](const li::HostList*, const std::function<std::string()>&) { ++g.told; };
  h.capture_op = [](usize, const std::function<std::string()>&) { ++g.told; };
  h.barriers_sync_seen = [](const li::HostList*, bool, u32, u32, std::string_view) { ++g.told; };
  h.barriers_title_ordered_indirect = [](const li::HostList*) { ++g.told; };
  return h;
}

ob::This make_list() {
  ob::This a = nullptr, l = nullptr;
  li::create_allocator(nullptr, 0, &li::kAllocatorIids[0], &a);
  li::create_list(nullptr, 1, 0, a, nullptr, &li::kListIids[6], &l);
  return l;
}

// The title's calls whose diagnostics tell a hook or count: DispatchX, a
// draw, a dispatch, a value wait and write, both syncs, root views.
void calls(ob::This l) {
  at<void (*)(ob::This, u32, u32, u32, u32)>(l, 78)(l, 4, 1, 1, 0x20);
  at<void (*)(ob::This, u32, u32, u32, u32)>(l, 12)(l, 3, 1, 0, 0);
  at<void (*)(ob::This, u32, u32, u32)>(l, 14)(l, 2, 1, 1);
  at<void (*)(ob::This, u64, u32, u32, u32, u32)>(l, 71)(l, 0, 3, 1, 0xff, 0);
  at<void (*)(ob::This, u64, u32, u32, u32)>(l, 69)(l, 0x10, 7, 0, 0);
  at<void (*)(ob::This, u32, u32, u64, u64)>(l, 129)(l, 1, 2, 0, 0);
  at<void (*)(ob::This, u32, u32, u64, u64)>(l, 130)(l, 1, 2, 0, 0);
  at<void (*)(ob::This, u32, u64)>(l, 41)(l, 0, 0x100);
  at<void (*)(ob::This, u32, u64)>(l, 43)(l, 0, 0x100);
}

void sink(std::string_view line) { g.lines.emplace_back(line); }

}  // namespace

TEST(gpu_list_diag_off_keeps_nothing) {
  gpu::device::detail::reset_newer();
  li::detail::reset();
  g = {};
  li::set_list_hooks(standin());
  ld::set_diagnostics(false);
  CHECK(!li::diagnostics());
  const ob::This l = make_list();
  REQUIRE(l != nullptr && li::host_list(l) != nullptr);
  calls(l);
  CHECK(g.told == 0 && g.stats.empty() && g.recorded.empty());
  CHECK((li::take_counts() == Counts(0, 0) && ld::dispatch_x_counts().empty()));
  CHECK(li::host_parts(l).empty());

  // On: the same calls are counted and told.
  ld::set_diagnostics(true);
  CHECK(li::diagnostics());
  calls(l);
  CHECK(g.told > 0 && !g.recorded.empty());
  CHECK((li::take_counts() == Counts(1, 2) && li::take_counts() == Counts(0, 0)));
  CHECK((ld::dispatch_x_counts() == std::vector<std::pair<u32, u64>>{{0x20, 1}}));
  // The time with_state tells is when the call began.
  const auto now = std::chrono::steady_clock::now();
  for (const auto t : g.recorded) CHECK(t <= now);
  // host_parts: the command lists of the host lists the list was recorded
  // into (cut at its waits after work), each part's.
  const std::vector<usize> parts = li::host_parts(l);
  CHECK(parts.size() == li::host_lists_of(l).size() && parts.size() >= 2);
  for (const usize p : parts) CHECK(p == reinterpret_cast<usize>(commands()));
  CHECK(li::host_parts(nullptr).empty());
  // reset forgets the counts.
  li::note_dispatch_x(5, 1);
  at<void (*)(ob::This, u32, u32, u32, u32)>(l, 78)(l, 4, 1, 1, 0);
  li::detail::reset();
  CHECK((ld::dispatch_x_counts().empty() && li::take_counts() == Counts(0, 0)));
  at<Release>(l, 2);
  ld::set_diagnostics(std::nullopt);
  li::set_list_hooks({});
}

TEST(gpu_list_diag_dispatch_x_line) {
  gpu::device::detail::reset_newer();
  li::detail::reset();
  g = {};
  ld::set_line_sink(&sink);
  ld::set_diagnostics(true);
  li::set_list_hooks(standin());
  const ob::This l = make_list();
  REQUIRE(l != nullptr);
  for (const u32 flags : {0x8020u, 0x20u, 0x20u, 0u})
    at<void (*)(ob::This, u32, u32, u32, u32)>(l, 78)(l, 1, 1, 1, flags);
  li::note_dispatch_x(64, 1);
  li::note_dispatch_x(6, 1);
  li::dispatch_x_line(4.0);
  li::dispatch_x_line(1.0);
  REQUIRE(g.lines.size() == 2);
  // By flags in order, per frame; then all back to zero.
  CHECK(g.lines[0] ==
        "  DispatchX calls per frame by their flags: [0x0: 0.2, 0x20: 0.5, 0x8020: 0.2]; those with bit 5 (x y z count "
        "threads) that ran asked for 17.5 threads and 0.5 groups were dispatched (each count divided by the program's "
        "group size, rounded up)");
  CHECK(
      g.lines[1].starts_with("  DispatchX calls per frame by their flags: []; those with bit 5 (x y z count threads) "
                             "that ran asked for 0.0 threads and 0.0 groups"));
  at<Release>(l, 2);
  ld::set_line_sink(nullptr);
  ld::set_diagnostics(std::nullopt);
  li::set_list_hooks({});
}

TEST(gpu_list_diag_recycle_counts) {
  gpu::device::detail::reset_newer();
  li::detail::reset();
  g = {};
  li::set_list_hooks(standin());
  const ob::This lists[2] = {make_list(), make_list()};
  REQUIRE(lists[0] != nullptr && lists[1] != nullptr);
  // Off: nothing counted.
  ld::set_diagnostics(false);
  {
    qu::Taken taken = li::detach(lists);
    li::recycle(qu::Taken(taken.release(), {1}, nullptr));
  }
  CHECK(g.stats.empty());
  // On: the list the submission did not run is not kept, and one whose
  // scratch memory is over what the idle lists may keep; with the fast path
  // (LARP_OPT_LIST_REUSE) and without.
  ld::set_diagnostics(true);
  for (const bool reuse : {true, false}) {
    gpu::perf_flags::detail::force(gpu::perf_flags::Flag::OptListReuse, reuse);
    li::detail::reset();
    g.stats.clear();
    g.scratch = 0;
    {
      qu::Taken taken = li::detach(lists);
      li::recycle(qu::Taken(taken.release(), {1}, nullptr));
    }
    CHECK((g.stats == Stats{li::CopyStat::HostListsNotRun}));
    g.stats.clear();
    g.scratch = li::detail::kIdleMostBytes + 1;
    {
      qu::Taken taken = li::detach(std::span(lists, 1));
      li::recycle(std::move(taken));
    }
    CHECK((g.stats == Stats{li::CopyStat::HostListsOver}));
  }
  gpu::perf_flags::detail::force(gpu::perf_flags::Flag::OptListReuse, std::nullopt);
  for (const ob::This l : lists) at<Release>(l, 2);
  li::detail::reset();
  ld::set_diagnostics(std::nullopt);
  li::set_list_hooks({});
}

TEST(gpu_list_diag_rust_text) {
  constexpr f32 inf = std::numeric_limits<f32>::infinity();
  // Display: no exponent, no ".0" on a whole number.
  CHECK(ld::display_f32(1.0f) == "1" && ld::display_f32(-0.0f) == "-0" && ld::display_f32(0.5f) == "0.5");
  CHECK(ld::display_f32(1e-7f) == "0.0000001" && ld::display_f32(1e16f) == "10000000000000000");
  CHECK(ld::display_f32(3.4028235e38f) == "340282350000000000000000000000000000000");
  CHECK(ld::display_f32(1e-45f) == "0.000000000000000000000000000000000000000000001");
  CHECK(ld::display_f32(std::nanf("")) == "NaN" && ld::display_f32(-inf) == "-inf" && ld::display_f32(0.1f) == "0.1");
  // Debug: ".0" on whole numbers, an exponent outside 1e-4 to 1e16.
  CHECK(ld::debug_f32x4({0.0f, 1e-7f, -inf, 1e16f}) == "[0.0, 1e-7, -inf, 1e16]");
  CHECK(ld::debug_f32x4({1e-4f, 123456.79f, -0.0f, 0.1f}) == "[0.0001, 123456.79, -0.0, 0.1]");
  const std::array<u32, 6> box = {1, 2, 3, 4, 5, 6};
  CHECK(ld::debug_box(nullptr) == "None");
  CHECK(ld::debug_box(&box) == "Some(D3D12_BOX { left: 1, top: 2, front: 3, right: 4, bottom: 5, back: 6 })");
  const gpu::resource::PlacedFootprint f{512, 28, 4, 2, 1, 256};
  CHECK(ld::debug_footprint(false, f) == "None");
  CHECK(ld::debug_footprint(true, f) ==
        "Some(PlacedFootprint { offset: 512, format: 28, width: 4, height: 2, depth: 1, row_pitch: 256 })");
}
