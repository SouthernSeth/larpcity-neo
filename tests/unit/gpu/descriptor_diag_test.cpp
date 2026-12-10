// descriptor.rs's, descriptor/stage.rs's and descriptor/host.rs's
// diagnostics: what refdiff_gpu_descriptor_diag does not reach. Off (a
// release build's default) nothing is counted; on, the shapes numbered by
// where their number was had, the views named whole, the makings since the
// start and the per-frame lines that take their counts; a read of a record
// whose stripe a write holds reads again; and with the host's d3d12.dll a
// host heap's making of a shader view placed at an object's memory at its
// write, a slot made again, and a write that waited for a making. The rest
// against the Rust is the refdiff's.
#include <windows.h>

#include <d3d12.h>

#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include "check.h"
#include "larp/gpu/descriptor.h"
#include "larp/gpu/descriptor_host.h"
#include "larp/gpu/descriptor_stage.h"

using namespace larp;
namespace ob = larp::gpu::object;
namespace ds = larp::gpu::descriptor;
namespace dd = larp::gpu::descriptor::detail;
namespace dh = larp::gpu::descriptor::host;
namespace st = larp::gpu::descriptor::stage;

#define CK(...) CHECK((__VA_ARGS__))
#define RQ(...) REQUIRE((__VA_ARGS__))

namespace {

std::vector<std::string> g_lines;
void sink(std::string_view line) { g_lines.emplace_back(line); }

// A placed buffer view at `address` (whole in its record below 2^40).
void placed_buffer(u64 address, u32 width, u64 handle) {
  std::array<u32, 14> resource{};
  resource[0] = 1;
  resource[4] = width;
  std::array<u32, 16> desc{};
  desc[1] = 1;
  desc[2] = 0x1688;
  desc[6] = width / 16;
  desc[7] = 16;
  desc[10] = static_cast<u32>(address);
  desc[11] = static_cast<u32>(address >> 32);
  ds::create_placed_srv(nullptr, &resource, &desc, handle);
}

// 32-byte slots of ours, 64-byte aligned.
struct Slots {
  alignas(64) std::array<u32, 8 * 16> words{};
  u64 at(usize i) const { return reinterpret_cast<u64>(&words[i * 8]); }
};

ID3D12Device* g_device = nullptr;
bool host_device() {
  if (g_device != nullptr) return true;
  const HMODULE module = LoadLibraryExW(L"d3d12.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
  if (module == nullptr) return false;
  using Create = HRESULT(WINAPI*)(IUnknown*, D3D_FEATURE_LEVEL, REFIID, void**);
  const auto create = reinterpret_cast<Create>(reinterpret_cast<void*>(GetProcAddress(module, "D3D12CreateDevice")));
  if (create == nullptr) return false;
  return SUCCEEDED(
             create(nullptr, D3D_FEATURE_LEVEL_11_0, __uuidof(ID3D12Device), reinterpret_cast<void**>(&g_device))) &&
         g_device != nullptr;
}

}  // namespace

TEST(gpu_descriptor_diagnostics_off_keep_nothing) {
  dd::reset();
  dd::reset_diagnostics();
  dd::set_diagnostics(false);
  dd::set_line_sink(&sink);
  Slots slots;
  const std::array<u32, 4> constants = {0x1000, 0, 256, 0};
  ds::create_cbv(nullptr, &constants, slots.at(0));
  placed_buffer(0x10'0000, 0x1000, slots.at(1));
  placed_buffer(0x10'0040, 0x1000, slots.at(2));
  ds::makings::add(ds::makings::kPlacedAtWrite);
  ds::records::add(ds::records::kRemade);
  std::vector<u32> card(dh::kSlotStridesCount);
  const dh::Shifts shifts(card.data());
  dh::write_shift(&shifts, 3, 4);
  CK(dd::shapes_numbered() == (std::array<u64, 3>{}) && dd::makings_now() == (std::array<u64, ds::makings::kN>{}));
  CK(dd::records_now() == (std::array<u64, ds::records::kN>{}) && dh::detail::shifts_set() == (std::array<u64, 2>{}));
  const auto kept = ds::views_kept();
  CK(kept[6] == 0 && kept[7] == 0 && kept[0] == 0);
  // The lines say zeros.
  g_lines.clear();
  ds::shapes_line(1.0);
  ds::records::line(1.0);
  ds::makings::line();
  RQ(g_lines.size() == 3);
  CK(g_lines[0] ==
     "  placed views' shapes numbered per frame: 0 from the thread's own list, 0 from the index, 0.0 under "
     "the views' lock");
  CK(g_lines[1].starts_with("  view records per frame: 0.00 reads read again") &&
     g_lines[2].starts_with("texture views made at the title's statements since the start: 0 slots made"));
  dd::set_diagnostics(std::nullopt);
  dd::set_line_sink(nullptr);
}

TEST(gpu_descriptor_diagnostics_counts_and_their_lines) {
  dd::reset();
  dd::reset_diagnostics();
  dd::set_diagnostics(true);
  dd::set_line_sink(&sink);
  Slots slots;
  // Constant buffer views: one whole in its record, one a table entry.
  const std::array<u32, 4> whole = {0x1000, 0, 256, 0}, entry = {0x1000, 0, (1u << 14) + 1, 0};
  ds::create_cbv(nullptr, &whole, slots.at(0));
  ds::create_cbv(nullptr, &entry, slots.at(1));
  // A placed view of a shape the layer has not seen, under the lock; the same
  // shape again from the thread's own list; on another thread, from the index.
  // One past 40 bits is a table entry (no shape number asked for).
  const u32 width = 0x1234'0;  // a shape of this test's own
  placed_buffer(0x10'0000, width, slots.at(2));
  placed_buffer(0x10'0040, width, slots.at(3));
  std::thread([&] { placed_buffer(0x10'0080, width, slots.at(4)); }).join();
  placed_buffer(u64{1} << 41, width, slots.at(5));
  const auto numbered = dd::shapes_numbered();
  CK(numbered[0] == 1 && numbered[1] == 1 && numbered[2] == 1);
  const auto kept = ds::views_kept();
  CK(kept[0] == 2 && kept[1] == 0 && kept[3] == 1 && kept[4] == 1 && kept[6] == 1 && kept[7] == 3);
  CK(kept[5] >= 1 && kept[2] > 0);
  // The lines take the per-frame counts; the makings stay since the start.
  g_lines.clear();
  ds::shapes_line(1.0);
  ds::shapes_line(1.0);
  RQ(g_lines.size() == 2);
  CK(g_lines[0] ==
     "  placed views' shapes numbered per frame: 1 from the thread's own list, 1 from the index, 1.0 under "
     "the views' lock");
  CK(g_lines[1].starts_with("  placed views' shapes numbered per frame: 0 from"));
  ds::makings::add(ds::makings::kCopyAtStatement);
  ds::makings::add(ds::makings::kN);  // none such: nothing
  ds::records::add(ds::records::kLingerRefused);
  ds::records::add(ds::records::kLingerRefused);
  ds::records::add(ds::records::kN);
  g_lines.clear();
  ds::makings::line();
  ds::makings::line();
  ds::records::line(4.0);
  ds::records::line(4.0);
  RQ(g_lines.size() == 4);
  CK(g_lines[0] == g_lines[1] && g_lines[0].ends_with("1 at the statement for slots that waited"));
  CK(g_lines[2].find("; 0.50 ends of a linger refused") != std::string::npos);
  CK(g_lines[3].find("; 0.00 ends of a linger refused") != std::string::npos);
  // Shifts: stored, and left as the slot had it.
  std::vector<u32> card(dh::kSlotStridesCount);
  const dh::Shifts shifts(card.data());
  dh::write_shift(&shifts, 3, 4);
  dh::write_shift(&shifts, 3, 4);
  dh::write_shift(&shifts, dh::kSlotStridesCount, 4);  // past the table: not counted
  CK(dh::detail::shifts_set() == (std::array<u64, 2>{1, 1}));
  // The stage's lines, the shifts', shapes' and records' first.
  g_lines.clear();
  st::line(1.0);
  RQ(g_lines.size() == 9);
  CK(g_lines[0] == "  raw view shifts per frame: 1 stored to the heap's table, 1 left as the slot's shift was already");
  CK(g_lines[1].starts_with("  placed views' shapes") && g_lines[2].starts_with("  view records per frame"));
  CK(g_lines[3].starts_with("  entries of views of placed memory") &&
     g_lines[4].starts_with("  views kept by address"));
  CK(g_lines[5].starts_with("  staged views per frame") && g_lines[6].starts_with("  views of per-frame memory"));
  CK(g_lines[7].starts_with("  the order of lists") && g_lines[8].starts_with("  placed buffer views at the title's"));
  CK(g_lines[7].ends_with("the oldest none"));
  CK(dh::detail::shifts_set() == (std::array<u64, 2>{}));
  // A list live: the oldest is said.
  {
    st::Live live;
    (void)live.begin();
    g_lines.clear();
    st::line(1.0);
    RQ(g_lines.size() == 9);
    CK(g_lines[7].ends_with("1 lists are live, the oldest made live 0 lists ago"));
  }
  dd::reset_diagnostics();
  dd::set_diagnostics(std::nullopt);
  dd::set_line_sink(nullptr);
}

TEST(gpu_descriptor_diagnostics_a_read_that_met_a_write_reads_again) {
  dd::reset_diagnostics();
  dd::set_diagnostics(true);
  Slots slots;
  slots.words[0] = ds::kViewTag;
  std::atomic<bool> started{false};
  std::array<u32, 3> read{};
  {
    std::optional<ds::Writing> writing(std::in_place, slots.at(0));
    std::thread reader([&] {
      started.store(true);
      ds::read_record(slots.at(0), read);
    });
    while (!started.load()) std::this_thread::yield();
    // (Time for the reader to meet the write under way.)
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    writing.reset();
    reader.join();
  }
  CK(read[0] == ds::kViewTag && dd::records_now()[ds::records::kReadsRetried] == 1);
  // A read that meets no write reads once.
  ds::read_record(slots.at(0), read);
  CK(dd::records_now()[ds::records::kReadsRetried] == 1);
  dd::reset_diagnostics();
  dd::set_diagnostics(std::nullopt);
}

TEST(gpu_descriptor_diagnostics_on_a_host_heap) {
  if (!host_device()) {
    std::printf("  (no host D3D12 device: a host heap's counts not tested)\n");
    return;
  }
  MEMORYSTATUSEX memory{};
  memory.dwLength = sizeof memory;
  if (!GlobalMemoryStatusEx(&memory) || memory.ullAvailPhys < (u64{3} << 30)) {
    std::printf("  (under 3 GiB of free memory: a host heap's counts not tested)\n");
    return;
  }
  ds::detail::reset();
  dh::detail::reset();
  ds::set_host_side({});
  ds::set_descriptor_hooks({});
  dh::HostHooks hooks;
  hooks.device = [] { return g_device; };
  hooks.retire = [](ID3D12Resource* object) { object->Release(); };
  dh::set_host_hooks(hooks);
  const u32 limit_before = ds::view_heap_limit(), title_before = ds::view_title_limit();
  auto heap = dh::HostHeap::make(false, 64);
  RQ(heap != nullptr);
  dd::reset_diagnostics();
  dd::set_diagnostics(true);
  Slots slots;
  // A shader view of a texture the title placed, made at its write: no texture
  // is there, so the host made no view.
  std::array<u32, 14> texture{};
  texture[0] = 3;
  texture[4] = 64;
  std::array<u32, 16> view{};
  view[0] = 28;
  view[1] = 4;
  view[2] = 0x1688;
  view[10] = 0x10000;
  ds::create_placed_srv(nullptr, &texture, &view, slots.at(0));
  (void)heap->mirror_by(0, slots.at(0), dh::By::Write);
  (void)heap->mirror_by(0, slots.at(0), dh::By::Draw);  // not at a write: not counted
  auto made = dd::makings_now();
  CK(made[ds::makings::kPlacedAtWrite] == 1 && made[ds::makings::kPlacedAtWriteNull] == 1);
  // Made again, whatever its record.
  heap->remake(0, slots.at(0), dh::By::Write);
  CK(dd::records_now()[ds::records::kRemade] == 1);
  // A write of a record that waits for a making of its slot.
  struct Held {
    std::atomic<bool> in{false}, other{false};
  } held;
  std::thread holder([&] {
    heap->apart(
        1,
        [](void* context) {
          auto* const h = static_cast<Held*>(context);
          h->in.store(true);
          while (!h->other.load()) std::this_thread::yield();
          std::this_thread::sleep_for(std::chrono::milliseconds(100));
        },
        &held);
  });
  while (!held.in.load()) std::this_thread::yield();
  held.other.store(true);
  int ran = 0;
  heap->apart(1, [](void* context) { ++*static_cast<int*>(context); }, &ran);
  holder.join();
  CK(ran == 1 && dd::records_now()[ds::records::kEventWritesWaited] == 1);
  heap->apart(1, [](void* context) { ++*static_cast<int*>(context); }, &ran);
  CK(ran == 2 && dd::records_now()[ds::records::kEventWritesWaited] == 1);
  heap.reset();
  dd::reset_diagnostics();
  dd::set_diagnostics(std::nullopt);
  ds::set_view_heap_limit(limit_before);
  ds::set_view_title_limit(title_before);
  dh::detail::reset();
  dh::set_host_hooks({});
}
