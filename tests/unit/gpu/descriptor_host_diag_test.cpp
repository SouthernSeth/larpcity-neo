// descriptor/host.rs's diagnostics (descriptor_host.h): kept only when
// diagnostics_kept(), and what the refdiff cannot reach: the host heap's own
// reads (its made records, the resources its slots hold, null reasons, the
// device writes) through the host's d3d12.dll, the hooks the heap tells,
// drawstat's join of a thread's counts, and the notes said once.
#include <windows.h>
#include <d3d12.h>

#include <array>
#include <cstdio>
#include <cstring>
#include <format>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "check.h"
// (Conditions with commas of their own.)
#define CK(...) CHECK((__VA_ARGS__))
#define RQ(...) REQUIRE((__VA_ARGS__))
#include "larp/gpu/descriptor.h"
#include "larp/gpu/descriptor_host.h"
#include "larp/gpu/device.h"

using namespace larp;
namespace ob = larp::gpu::object;
namespace ds = larp::gpu::descriptor;
namespace dh = larp::gpu::descriptor::host;
namespace dw = larp::gpu::descriptor::host::drawstat;

namespace {
template <class F>
F at(ob::This o, usize slot) {
  return reinterpret_cast<F>(o->table()[slot]);
}
ID3D12Device* g_host = nullptr;

// The host's device, if this machine has one.
bool host_device() {
  if (g_host != nullptr) return true;
  const HMODULE module = LoadLibraryExW(L"d3d12.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
  if (module == nullptr) return false;
  using Create = HRESULT(WINAPI*)(IUnknown*, D3D_FEATURE_LEVEL, REFIID, void**);
  const auto create = reinterpret_cast<Create>(reinterpret_cast<void*>(GetProcAddress(module, "D3D12CreateDevice")));
  if (create == nullptr) return false;
  return SUCCEEDED(
             create(nullptr, D3D_FEATURE_LEVEL_11_0, __uuidof(ID3D12Device), reinterpret_cast<void**>(&g_host))) &&
         g_host != nullptr;
}
// A host heap needs a device and the memory for a million views or two.
bool can_make_heaps() {
  if (!host_device()) {
    std::printf("  (no host D3D12 device: host view heaps not tested)\n");
    return false;
  }
  MEMORYSTATUSEX memory{};
  memory.dwLength = sizeof memory;
  if (!GlobalMemoryStatusEx(&memory) || memory.ullAvailPhys < (u64{3} << 30)) {
    std::printf("  (under 3 GiB of free memory: host view heaps not tested)\n");
    return false;
  }
  return true;
}
ob::This title_heap(u32 kind, u32 count) {
  const ob::This dev = gpu::device::device();
  const ds::HeapDesc d{kind, count, 0, 0};
  ob::This heap = nullptr;
  using Create = ob::Hresult (*)(ob::This, const ds::HeapDesc*, const ob::Iid*, ob::This*);
  if (at<Create>(dev, 14)(dev, &d, &ds::kHeapIids[0], &heap) != ob::kOk) return nullptr;
  return heap;
}
u32 drop_ref(ob::This o) { return at<u32 (*)(ob::This)>(o, 2)(o); }

std::vector<std::string> g_lines;
void keep_line(std::string_view line) { g_lines.emplace_back(line); }

// What the hooks were told.
struct Told {
  std::vector<std::array<u32, 3>> heaps;
  u32 loop_shows = 0;
  std::array<u64, 3> copystat{};
  std::vector<u8> made_null, paths;
  u32 clears = 0;
  u8 last = 0;
  std::vector<std::string> shown;
} g_told;

dh::HostHooks diag_hooks(bool loop_report) {
  dh::HostHooks h;
  h.device = [] { return g_host; };
  h.retire = [](ID3D12Resource* object) { object->Release(); };
  h.shows_heap = [](usize, u32, std::array<u32, 3> ends) { g_told.heaps.push_back(ends); };
  h.loopreport_show = [](dh::HostHeap&, u32) { ++g_told.loop_shows; };
  h.emit_loop_report = loop_report ? +[] { return true; } : +[] { return false; };
  h.copystat_add = [](dh::CopyCount c, u64 n) {
    g_told.copystat[static_cast<usize>(c)] += c == dh::CopyCount::DynamicNs ? 1 : n;
  };
  h.nullviews_made_null = [](u8 why) { g_told.made_null.push_back(why); };
  h.nullviews_path = [](u8 path) { g_told.paths.push_back(path); };
  h.nullviews_clear = [] { ++g_told.clears; };
  h.nullviews_last = [] { return g_told.last; };
  h.shown_after_let_go = [](ID3D12Resource*, u32, std::string_view by) { g_told.shown.emplace_back(by); };
  return h;
}

void start(bool diagnostics, bool loop_report) {
  ds::detail::reset();
  dh::detail::reset();
  ds::set_host_side({});
  ds::set_descriptor_hooks({});
  dh::detail::set_diagnostics(diagnostics);
  dh::detail::reset_diagnostics();
  dh::detail::set_line_sink(&keep_line);
  g_lines.clear();
  g_told = {};
  dh::set_host_hooks(diag_hooks(loop_report));
}
void finish() {
  dh::detail::set_line_sink(nullptr);
  dh::detail::set_diagnostics(std::nullopt);
  dh::detail::reset_diagnostics();
  dh::detail::reset();
  dh::set_host_hooks({});
}
}  // namespace

TEST(gpu_descriptor_host_diag_off_keeps_nothing) {
  start(false, true);
  CK(!dh::diagnostics_kept());
  dh::detail::left_null(15, false, 0x1000, 16, 4, 0);
  dh::detail::null_buffer(10);
  dh::detail::made_how(false, 0, 0, 1, 16, false, std::nullopt, 4);
  dh::detail::depth_stencil_view(0x1000, 20, std::nullopt);
  CK(g_lines.empty() && g_told.made_null.empty());
  if (can_make_heaps()) {
    const u32 limit_before = ds::view_heap_limit(), title_before = ds::view_title_limit();
    auto heap = dh::HostHeap::make(false, 64);
    RQ(heap != nullptr);
    // No loop report slot, no shows or loopreport told, no null reasons, nothing counted.
    const u32 base = heap->title_null() + 1;
    CK(heap->dynamic(1) == base + 1);
    CK(g_told.heaps.empty() && g_told.loop_shows == 0 && g_told.copystat == (std::array<u64, 3>{}));
    heap->set_null_why(3, 7);
    CK(heap->null_why(3) == 0);
    const ob::This title = title_heap(ds::kViews, 64);
    RQ(title != nullptr);
    const u64 at0 = ds::start_of(ds::heap_of(title));
    const ob::This dev = gpu::device::device();
    const std::array<u32, 4> constants = {0x4000, 0, 256, 0};
    at<void (*)(ob::This, const std::array<u32, 4>*, u64)>(dev, 17)(dev, &constants, at0);
    (void)heap->mirror_by(0, at0, dh::By::Write);
    (void)heap->mirror_by(0, at0, dh::By::Draw);
    CK(dh::g_device_writes[0].load() == 0 && g_told.clears == 0 && g_told.paths.empty() && g_told.shown.empty());
    CK(dh::detail::drawstat_totals() == (std::array<u64, dw::kN>{}));
    CK(drop_ref(title) == 0);
    heap.reset();
    ds::set_view_heap_limit(limit_before);
    ds::set_view_title_limit(title_before);
  }
  finish();
}

TEST(gpu_descriptor_host_diag_a_heap_tells_and_keeps_its_slots) {
  if (!can_make_heaps()) return;
  start(true, true);
  const u32 limit_before = ds::view_heap_limit(), title_before = ds::view_title_limit();
  auto heap = dh::HostHeap::make(false, 64);
  RQ(heap != nullptr);
  const u32 base = heap->title_null() + 1;
  // shows and loopreport learn the heap; the loop report's slot is never handed out.
  RQ(g_told.heaps.size() == 1);
  CK(g_told.heaps[0] == (std::array<u32, 3>{base, base + dh::kSingles, base + dh::kSingles + dh::kStaged}));
  CK(g_told.loop_shows == 1);
  CK(heap->dynamic(1) == base + 2 && !heap->dynamic(dh::kSingles));
  CK(g_told.copystat[0] == 2 && g_told.copystat[1] == 1 && g_told.copystat[2] == 2);

  // A constant view with no host copy: written, it waits (made from nothing); read by a draw, made from it.
  const ob::This title = title_heap(ds::kViews, 64);
  RQ(title != nullptr);
  const u64 at0 = ds::start_of(ds::heap_of(title));
  const ob::This dev = gpu::device::device();
  using Cbv = void (*)(ob::This, const std::array<u32, 4>*, u64);
  const std::array<u32, 4> constants = {0x4000, 0, 256, 0};
  at<Cbv>(dev, 17)(dev, &constants, at0);
  g_told.last = 0;
  (void)heap->mirror_by(0, at0, dh::By::Write);
  CK(dh::g_device_writes[0].load() == 1 && dh::g_device_writes[1].load() == 0);
  CK(heap->describe_slot(0) == std::optional<std::string>("null"));
  CK(g_told.paths == std::vector<u8>{dh::nullviews_ids::kPathWritten} && g_told.clears == 1);
  (void)heap->mirror_by(0, at0, dh::By::Draw);
  CK(g_told.paths.back() == dh::nullviews_ids::kPathDraw);
  CK(heap->describe_slot(0) == std::optional<std::string>("Constant(16384, 256)"));
  CK(heap->describe_pick(0, at0) ==
     "NULL (holds no resource: reads zeros); made from Constant(16384, 256); the title's slot holds that view");
  const dh::HostHeap::PickKey key = heap->pick_key(0, at0);
  CK(key.made != 0 && key.kept == 0 && key.title == key.made && key.ready == 0);
  CK(heap->pick_key(64, at0) == (dh::HostHeap::PickKey{0, 0, 0, 4}) && !heap->describe_slot(64));
  CK(heap->describe_pick(64, at0).starts_with("past the title's 64 slots"));
  // The title writes another view there: the host slot shows the one it was made from.
  const std::array<u32, 4> other = {0x8000, 0, 512, 0};
  at<Cbv>(dev, 17)(dev, &other, at0);
  CK(heap->describe_pick(0, at0).ends_with("; the title's slot holds ANOTHER view: Constant(32768, 512)"));
  // A write past the title's slots is counted as one.
  (void)heap->mirror_by(70, at0, dh::By::Write);
  CK(dh::g_device_writes[0].load() == 71 && dh::g_device_writes[1].load() == 1);
  // The draw counted the slot looked at and made, and its lock taken free.
  for (int k = 0; k < 256; ++k) const dw::Span span(dw::kTables, dw::kTablesT);
  const auto totals = dh::detail::drawstat_totals();
  CK(totals[dw::kLooked] == 1 && totals[dw::kMade] == 1 && totals[dw::kLockWaits] == 0 && totals[dw::kTables] == 256);

  // A placed buffer view with no host copy: made null for a draw, why told and kept.
  std::array<u32, 14> placed_buffer{};
  placed_buffer[0] = 1;
  placed_buffer[4] = 0x1000;
  std::array<u32, 16> placed_view{};
  placed_view[1] = 1;
  placed_view[2] = 0x1688;
  placed_view[6] = 4;
  placed_view[7] = 16;
  placed_view[10] = 0x10000;
  using PlacedFn = void (*)(ob::This, const std::array<u32, 14>*, const std::array<u32, 16>*, u64);
  at<PlacedFn>(dev, 70)(dev, &placed_buffer, &placed_view, at0 + 32);
  g_told.last = dh::buffer_null::kNoCopy;
  (void)heap->mirror_by(1, at0 + 32, dh::By::Draw);
  CK(g_told.made_null == std::vector<u8>{dh::buffer_null::kNoCopy} && heap->null_why(1) == dh::buffer_null::kNoCopy);
  CK(heap->describe_pick(1, at0 + 32).ends_with("; reads nothing: "));
  // A texture not filled yet is not kept as a reason.
  g_told.last = dh::nullviews_ids::kNotFilled;
  (void)heap->remake(1, at0 + 32, dh::By::Draw);
  CK(heap->null_why(1) == 0);
  CK(heap->buffer_slots_from(0, 8) == std::vector<u32>{1} && heap->buffer_slot_count() == 1 && heap->buffer_changed(1));
  CK(!heap->shows(1, nullptr) && !heap->shows(1 << 30, nullptr));
  // make_null forgets the reason; a list's slot keeps the last told.
  heap->set_null_why(1, 4);
  heap->make_null(1);
  CK(heap->null_why(1) == 0);
  const auto single = heap->dynamic(1);
  RQ(single.has_value());
  g_told.last = 9;
  (void)heap->make_held(*single, ds::View(ds::Placed{false, placed_buffer, placed_view}));
  CK(heap->null_why(*single) == 9 && g_told.paths.back() == dh::nullviews_ids::kPathList);

  // The record goes: the slot is made null (slotfree::nulled told, nothing let go).
  std::memset(reinterpret_cast<void*>(at0), 0, 32);
  CK(!heap->mirror_by(0, at0, dh::By::Write) && heap->describe_slot(0) == std::optional<std::string>("null"));

  // The report: the device writes' line ends it.
  g_lines.clear();
  dw::line(1.0);
  RQ(g_lines.size() == 8);
  CK(g_lines[2].ends_with("since the last report the fewest free were " + std::to_string(dh::kSingles - 4)));
  CK(g_lines[7] == std::format("  title slots device calls wrote, since the start: the highest 70 (the host's title "
                               "slots end at {}), 1 writes at or past that end",
                               ds::view_title_limit()));
  CK(drop_ref(title) == 0);
  heap.reset();
  ds::set_view_heap_limit(limit_before);
  ds::set_view_title_limit(title_before);
  finish();
}

TEST(gpu_descriptor_host_diag_notes_said_once_and_a_span_joins_at_256) {
  start(true, false);
  dh::detail::depth_stencil_view(0x1000, 20, std::nullopt);
  dh::detail::depth_stencil_view(0x2000, 20, std::nullopt);  // the same texture format and view: said once
  dh::detail::depth_stencil_view(0x1000, 28, std::nullopt);  // no stencil plane
  RQ(g_lines.size() == 1);
  CK(g_lines[0] == "shader view: of a depth-stencil texture resource=0x1000 texture_format=20 view=None");
  // A thread's counts join the totals at the 256th bind of a stage's tables.
  dw::add(dw::kLooked, 5);
  for (int k = 0; k < 255; ++k) const dw::Span span(dw::kTables, dw::kTablesT);
  CK(dh::detail::drawstat_totals()[dw::kLooked] == 0);
  {
    const dw::Span span(dw::kTables, dw::kTablesT);
  }
  CK(dh::detail::drawstat_totals()[dw::kLooked] == 5 && dh::detail::drawstat_totals()[dw::kTables] == 256);
  // A view of an object, as make_from tells slotfree what a nulled slot showed (no such view here).
  CK(dh::detail::nulled_what(~u32{0}) == "a record that named another texture since");
  CK(dh::detail::nulled_how(0, dh::By::Drain, true, false, 4) ==
     "by Drain (made again), made from a view that has ended; a host resource kept false; its null reason before 4");
  finish();
}
