// resource.rs's diagnostics: off they keep nothing; the 40-bit address
// warning once for a texture and once for a buffer, by backing; the filler
// words' twins; the names, briefs and descriptions lines give; and, on a WARP
// device, the census, describe_at, the list write notes, the twins asked for
// and the line of a texture released while its host copy is held. (The rest
// on a device is refdiff gpu-resource-diag's.)
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_4.h>

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

#include "check.h"
#include "larp/gpu/regions.h"
#include "larp/gpu/resource.h"

using namespace larp;
namespace ob = larp::gpu::object;
namespace rs = larp::gpu::resource;
namespace fm = larp::gpu::formats;

#define CK(...) CHECK((__VA_ARGS__))

namespace {

std::vector<std::string> g_lines;
void sink(std::string_view line) { g_lines.emplace_back(line); }

void start(bool on) {
  rs::set_resource_hooks({});
  rs::detail::reset_diagnostics();
  rs::detail::set_diagnostics(on);
  rs::detail::set_line_sink(&sink);
  g_lines.clear();
}

void stop() {
  rs::set_resource_hooks({});
  rs::detail::reset_diagnostics();
  rs::detail::set_diagnostics(std::nullopt);
  rs::detail::set_line_sink(nullptr);
}

const ob::This kDevice = reinterpret_cast<ob::This>(uptr{0x10});
constexpr rs::HeapProperties kDefault = {1, 0, 0, 1, 1};

rs::ResourceDesc buffer(u64 width) {
  rs::ResourceDesc d{};
  d.dimension = fm::kBuffer;
  d.width = width;
  d.height = 1;
  d.depth_or_array_size = 1;
  d.mip_levels = 1;
  d.sample_count = 1;
  d.layout = 1;
  return d;
}
rs::ResourceDesc tex2d(u64 width, u32 height, u32 format, u16 mips, u32 flags = 0) {
  rs::ResourceDesc d{};
  d.dimension = fm::kTexture2d;
  d.width = width;
  d.height = height;
  d.depth_or_array_size = 1;
  d.mip_levels = mips;
  d.format = format;
  d.sample_count = 1;
  d.flags = flags;
  return d;
}
rs::Words words(const rs::ResourceDesc& d, u32 filler = 0) {
  rs::Words w;
  std::memcpy(w.data(), &d, sizeof d);
  w[1] = filler;
  w[13] = filler;
  return w;
}
ob::This at(u64 address, const rs::ResourceDesc& d) {
  const rs::ResourceDesc1 d1 = rs::ResourceDesc1::from_desc(d);
  ob::This out = nullptr;
  (void)rs::create_at_address(kDevice, address, &d1, 0, nullptr, &rs::kResourceIids[0], &out);
  return out;
}
ob::This committed(const rs::ResourceDesc& d, u32 state = 0) {
  ob::This out = nullptr;
  (void)rs::create_committed(kDevice, &kDefault, 0, &d, state, nullptr, &rs::kResourceIids[0], &out);
  return out;
}
u32 drop(ob::This o) { return reinterpret_cast<u32 (*)(ob::This)>(o->table()[2])(o); }
u64 address_of(ob::This o) { return reinterpret_cast<u64 (*)(ob::This)>(o->table()[11])(o); }

bool contains(const std::string& s, std::string_view part) { return s.find(part) != std::string::npos; }

// A WARP device of the host's (none: the tests that need one say so and stop).
ID3D12Device* g_device = nullptr;
ID3D12Device10* g_device10 = nullptr;
bool warp_device() {
  if (g_device10 != nullptr) return true;
  const HMODULE dxgi = LoadLibraryExW(L"dxgi.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
  const HMODULE d3d12 = LoadLibraryExW(L"d3d12.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
  if (dxgi == nullptr || d3d12 == nullptr) return false;
  using MakeFactory = HRESULT(WINAPI*)(REFIID, void**);
  using Create = HRESULT(WINAPI*)(IUnknown*, D3D_FEATURE_LEVEL, REFIID, void**);
  const auto make_factory =
      reinterpret_cast<MakeFactory>(reinterpret_cast<void*>(GetProcAddress(dxgi, "CreateDXGIFactory1")));
  const auto create = reinterpret_cast<Create>(reinterpret_cast<void*>(GetProcAddress(d3d12, "D3D12CreateDevice")));
  if (make_factory == nullptr || create == nullptr) return false;
  IDXGIFactory4* factory = nullptr;
  if (FAILED(make_factory(__uuidof(IDXGIFactory4), reinterpret_cast<void**>(&factory)))) return false;
  IDXGIAdapter* warp = nullptr;
  const HRESULT found = factory->EnumWarpAdapter(__uuidof(IDXGIAdapter), reinterpret_cast<void**>(&warp));
  factory->Release();
  if (FAILED(found)) return false;
  const HRESULT made =
      create(warp, D3D_FEATURE_LEVEL_11_0, __uuidof(ID3D12Device), reinterpret_cast<void**>(&g_device));
  warp->Release();
  if (FAILED(made) || g_device == nullptr) return false;
  D3D12_FEATURE_DATA_D3D12_OPTIONS12 options{};
  if (FAILED(g_device->QueryInterface(__uuidof(ID3D12Device10), reinterpret_cast<void**>(&g_device10))) ||
      FAILED(g_device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS12, &options, sizeof options)) ||
      !options.EnhancedBarriersSupported) {
    if (g_device10 != nullptr) g_device10->Release();
    g_device->Release();
    g_device = nullptr;
    g_device10 = nullptr;
    return false;
  }
  return true;
}

ID3D12Resource* committed_of(const D3D12_RESOURCE_DESC& d) {
  D3D12_HEAP_PROPERTIES heap{};
  heap.Type = D3D12_HEAP_TYPE_DEFAULT;
  ID3D12Resource* made = nullptr;
  if (FAILED(g_device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &d, D3D12_RESOURCE_STATE_COMMON, nullptr,
                                               __uuidof(ID3D12Resource), reinterpret_cast<void**>(&made))))
    return nullptr;
  return made;
}

std::vector<usize> g_host_wrote;

rs::ResourceHooks on_warp() {
  rs::ResourceHooks h;
  h.host_device = [] { return g_device; };
  h.host_device10 = [] { return g_device10; };
  h.host_uav_buffer = [](u64 bytes) {
    D3D12_RESOURCE_DESC d{};
    d.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    d.Width = bytes == 0 ? 1 : bytes;
    d.Height = 1;
    d.DepthOrArraySize = 1;
    d.MipLevels = 1;
    d.SampleDesc.Count = 1;
    d.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    d.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    return committed_of(d);
  };
  h.texevents_object_made = [](ob::This, const std::shared_ptr<rs::HostTexture>& host) { host->feed(); };
  h.texevents_seen = [](ob::This) { return std::string("seen it"); };
  h.texture_host_wrote = [](usize r) { return std::ranges::find(g_host_wrote, r) != g_host_wrote.end(); };
  h.mips_object_asked = [](u64, const rs::Words&, u32) {
    D3D12_RESOURCE_DESC d{};
    d.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    d.Width = 16;
    d.Height = 16;
    d.DepthOrArraySize = 1;
    d.MipLevels = 1;
    d.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    d.SampleDesc.Count = 1;
    return rs::AtHandle{rs::AtHandle::Loaded, committed_of(d), 0};
  };
  return h;
}

// Addresses of this file's own (texture_at keeps what it makes for the run).
constexpr u64 kHigh = 0x7a0'0000'0000;
constexpr u64 kLow = 0x7a'0000'0000;
constexpr u64 kPlacedAt = 0x7b'0000'0000;

}  // namespace

TEST(gpu_resource_diag_off_keeps_nothing) {
  start(false);
  CK(!rs::diagnostics());
  const ob::This high = at(kHigh, tex2d(64, 64, 28, 1));
  const ob::This high_buffer = at(kHigh + 0x10'0000, buffer(0x1'0000));
  REQUIRE(high != nullptr && high_buffer != nullptr);
  CK(address_of(high) == kHigh && address_of(high_buffer) == kHigh + 0x10'0000);
  const rs::ResourceDesc placed = tex2d(32, 32, 28, 1);
  CK(rs::texture_at(kPlacedAt, words(placed, 7)) != nullptr);
  CK(rs::texture_at(kPlacedAt, words(placed, 9)) != nullptr);
  CK(rs::placed_filler_twins() == 0);
  CK(g_lines.empty());
  // Turned on, it finds nothing kept from before: the warning was not said,
  // the fillers were not seen.
  rs::detail::set_diagnostics(true);
  CK(address_of(high) == kHigh && g_lines.size() == 1);
  CK(rs::texture_at(kPlacedAt, words(placed, 7)) != nullptr && rs::placed_filler_twins() == 0);
  CK(drop(high) == 0 && drop(high_buffer) == 0);
  stop();
}

TEST(gpu_resource_diag_address_warning_once_each_kind) {
  start(true);
  const ob::This low = at(kLow, tex2d(64, 64, 28, 1));
  const ob::This high = at(kHigh, tex2d(64, 64, 28, 1));
  const ob::This again = at(kHigh + 0x20'0000, tex2d(128, 128, 28, 1));
  const ob::This high_buffer = at(kHigh + 0x10'0000, buffer(0x1'0000));
  REQUIRE(low != nullptr && high != nullptr && again != nullptr && high_buffer != nullptr);
  CK(address_of(low) == kLow && g_lines.empty());
  CK(address_of(high) == kHigh && g_lines.size() == 1);
  CK(address_of(again) == kHigh + 0x20'0000 && g_lines.size() == 1);        // once for a texture
  CK(address_of(high_buffer) == kHigh + 0x10'0000 && g_lines.size() == 2);  // and once for a buffer
  CK(address_of(high_buffer) == kHigh + 0x10'0000 && g_lines.size() == 2);
  REQUIRE(g_lines.size() == 2);
  CK(g_lines[0] ==
     "a GPU address above 40 bits address=0x7a000000000 backing=at a title address desc=ResourceDesc { dimension: 3, "
     "alignment: 0, width: 64, height: 64, depth_or_array_size: 1, mip_levels: 1, format: 28, sample_count: 1, "
     "sample_quality: 0, layout: 0, flags: 0 }");
  CK(contains(g_lines[1], "backing=at a title address desc=ResourceDesc { dimension: 1,"));
  // A committed texture in our own memory (no title allocator: no
  // attributes) and one placed in a heap: said where that memory lies above
  // 40 bits.
  rs::detail::reset_allocator();
  for (const bool in_heap : {false, true}) {
    rs::detail::reset_diagnostics();
    g_lines.clear();
    ob::This heap = nullptr;
    ob::This t = nullptr;
    const rs::ResourceDesc d = tex2d(64, 64, 28, 1);
    if (in_heap) {
      const rs::HeapDesc hd{u64{4} << 20, kDefault, 0, 0};
      REQUIRE(rs::create_heap(kDevice, &hd, &rs::kHeapIids[0], &heap) == ob::kOk);
      REQUIRE(rs::create_placed(kDevice, heap, 0x2'0000, &d, 0, nullptr, &rs::kResourceIids[0], &t) == ob::kOk);
    } else {
      t = committed(d);
    }
    REQUIRE(t != nullptr);
    const u64 address = address_of(t);
    if ((address >> 40) == 0) {
      CK(g_lines.empty());
    } else {
      REQUIRE(g_lines.size() == 1);
      CK(contains(g_lines[0],
                  in_heap ? "backing=placed in a heap at 0x20000 desc=" : "backing=committed, attributes None"));
    }
    CK(drop(t) == 0);
    if (heap != nullptr) CK(drop(heap) == 0);
  }
  CK(drop(low) == 0 && drop(high) == 0 && drop(again) == 0 && drop(high_buffer) == 0);
  stop();
}

TEST(gpu_resource_diag_filler_twins) {
  start(true);
  const u64 address = kPlacedAt + 0x100'0000;
  const rs::ResourceDesc a = tex2d(64, 64, 28, 1);
  const rs::ResourceDesc b = tex2d(64, 64, 28, 2);
  const ob::This first = rs::texture_at(address, words(a, 0));  // no filler: not seen
  REQUIRE(first != nullptr);
  CK(rs::texture_at(address, words(a, 7)) == first && rs::placed_filler_twins() == 0);
  CK(rs::texture_at(address, words(a, 7)) == first && rs::placed_filler_twins() == 0);  // seen before
  CK(rs::texture_at(address, words(a, 0x55)) == first && rs::placed_filler_twins() == 1);
  CK(rs::texture_at(address, words(b, 7)) != first && rs::placed_filler_twins() == 1);  // its own key
  CK(rs::texture_at(address, words(a, 9)) == first && rs::placed_filler_twins() == 2);
  CK(rs::texture_at(address + 0x1'0000, words(a, 9)) != first && rs::placed_filler_twins() == 2);
  // A buffer's description is seen before it is refused.
  CK(rs::texture_at(address, words(buffer(0x1'0000), 3)) == nullptr);
  CK(rs::texture_at(address, words(buffer(0x1'0000), 4)) == nullptr && rs::placed_filler_twins() == 3);
  rs::detail::reset_diagnostics();
  CK(rs::placed_filler_twins() == 0);
  stop();
}

TEST(gpu_resource_diag_names_briefs_and_descriptions) {
  CK(rs::name(rs::Creation::Address) == "the title's object at an address");
  CK(rs::name(rs::Creation::Committed) == "committed");
  CK(rs::name(rs::Creation::Heap) == "placed in a heap");
  CK(rs::name(rs::Creation::PlacedView) == "made for placed views at an object's memory");
  rs::ResourceDesc d = tex2d(0x1'0000'0040, 32, 71, 6);
  d.dimension = fm::kTexture3d;
  d.depth_or_array_size = 9;
  CK(rs::brief(d) == rs::Brief{0x1'0000'0040, 32, 9, 6, 71});
  CK(rs::brief_of(words(d, 0x77)) == rs::brief(d));
  d.alignment = 0x1'0000;
  d.sample_count = 4;
  d.sample_quality = 1;
  d.layout = 0x102;
  d.flags = 6;
  CK(rs::detail::debug(d) ==
     "ResourceDesc { dimension: 4, alignment: 65536, width: 4294967360, height: 32, depth_or_array_size: 9, "
     "mip_levels: 6, format: 71, sample_count: 4, sample_quality: 1, layout: 258, flags: 6 }");
  CK(rs::kKinds.size() == 4 && rs::kSizes.size() == 5 && rs::kSizes[4] == "64 MiB and over");
  CK(rs::host_made(nullptr) == nullptr && !rs::host_copy_fed(nullptr));
}

TEST(gpu_resource_diag_on_a_warp_device) {
  if (!warp_device()) {
    std::printf("  (no WARP device with enhanced barriers: the diagnostics on a device not tested)\n");
    return;
  }
  start(true);
  rs::set_resource_hooks(on_warp());
  gpu::regions::detail::reset();
  constexpr u64 kPool = 0x7c'0000'0000;
  gpu::regions::reserved(kPool, 0x1000'0000, 0x2040'2000, 0x23, 0x2404, false);

  const rs::Census empty = rs::census();
  // A texture the title fills, committed: unmade, then made (fed: it is the
  // title's events'), the census's filled copies.
  const ob::This fill = committed(tex2d(64, 64, 28, 1));
  REQUIRE(fill != nullptr);
  CK(rs::census().counts[2] == empty.counts[2] + 1 && rs::host_made(fill) == nullptr && !rs::host_copy_fed(fill));
  auto host = rs::host_copy(fill);
  REQUIRE(host != nullptr);
  const rs::Census made = rs::census();
  CK(made.counts[2] == empty.counts[2] && made.counts[4] == empty.counts[4] + 1);
  CK(made.counts[5] == empty.counts[5] + host->bytes() && made.by[1][3][0][0] == empty.by[1][3][0][0] + 1);
  CK(rs::host_made(fill) == host->texture && rs::host_copy_fed(fill) == true && host->title_written());
  // The list write notes.
  CK(!host->take_list_write());
  host->note_list_write();
  CK(host->take_list_write() && !host->take_list_write());

  // A depth texture shaders also write, in the alias pool: its colour twin,
  // not asked for until twin_resource hands it out.
  const ob::This depth = at(kPool + 0x10'0000, tex2d(64, 64, 40, 1, 6));
  REQUIRE(depth != nullptr);
  const rs::Made side = rs::host_side(depth);
  REQUIRE(side && side.twin != nullptr);
  CK(!side.host->title_written() && rs::host_copy_fed(depth) == false);
  rs::Census twins = rs::census();
  CK(twins.twins[0] == made.twins[0] + 1 && twins.twins[6] == made.twins[6] && twins.twins[10] == made.twins[10] + 1);
  CK(twins.by[0][0][0][0] == made.by[0][0][0][0] + 1);
  CK(std::ranges::count_if(twins.in_pool, [&](const auto& p) { return std::get<0>(p) == kPool + 0x10'0000; }) == 1);
  CK(std::ranges::count_if(twins.pool_all, [&](const auto& p) {
       return std::get<0>(p) == kPool + 0x10'0000 && std::get<3>(p) == 0;
     }) == 1);
  // (Among the ten largest unless other tests left ten larger.)
  CK(twins.largest.size() == 10 || std::ranges::any_of(twins.largest, [](const auto& l) {
       return contains(l.second, "64x64x1 1 mips f40 flags 0x6, ") && contains(l.second, " and twins ") &&
              contains(l.second, "the title's object at an address, in the alias pool at 0x7c00100000");
     }));
  CK(rs::twin_resource(depth) == side.twin->colour->texture && rs::twin_plane_resource(depth) == nullptr);
  twins = rs::census();
  CK(twins.twins[6] == made.twins[6] + 1 && twins.twins[10] == made.twins[10]);

  // describe_at: the host writes the depth texture's memory; the slot's
  // view names the texture the title fills.
  g_host_wrote = {reinterpret_cast<usize>(depth)};
  const std::string said = rs::describe_at(kPool + 0x10'0000, fill);
  CK(said.starts_with("a texture the host writes lies there; the slot's view names 0x"));
  CK(contains(said,
              " 64x64x1 format 28 levels 1 flags 0x0 (committed; the title fills it), contents from the title's "
              "events, host copy fed, the host wrote it false, seen it; object 0x"));
  CK(contains(said,
              " 64x64x1 format 40 levels 1 flags 0x6 (the title's object at an address; the host writes it), "
              "contents not from the title's events, host copy not fed, the host wrote it true, seen it"));
  CK(rs::describe_at(kPool + 0x10'0000, depth).find("; object ") == std::string::npos);
  CK(rs::describe_at(kPool + 0x20'0000, std::nullopt) == "no texture object lies there");
  g_host_wrote.clear();

  // Released while something holds the host copy: a line at the 1st, 2nd,
  // 4th...; the handle's object and one let go are not counted.
  const ob::This handle = at((u64{1} << 62) | 0x55, tex2d(16, 16, 28, 1));
  REQUIRE(handle != nullptr);
  CK(address_of(handle) == ((u64{1} << 62) | 0x55) && g_lines.empty());
  CK(drop(handle) == 0 && g_lines.empty());
  CK(drop(fill) == 0 && g_lines.size() == 1);
  CK(g_lines[0] ==
     "a title texture was released while a list not yet reset, or a staged view not yet let go, holds its host copy "
     "n=1 desc=ResourceDesc { dimension: 3, alignment: 0, width: 64, height: 64, depth_or_array_size: 1, "
     "mip_levels: 1, format: 28, sample_count: 1, sample_quality: 0, layout: 0, flags: 0 }");
  host.reset();
  for (u32 i = 0; i < 2; ++i) {
    const ob::This t = committed(tex2d(32, 32, 28, 1));
    REQUIRE(t != nullptr);
    host = rs::host_copy(t);
    CK(drop(t) == 0);
    host.reset();
  }
  CK(g_lines.size() == 2 && contains(g_lines[1], "holds its host copy n=2 desc="));  // n=3: no line
  // Off: the twin handed out is not marked, nothing is said.
  rs::detail::set_diagnostics(false);
  const ob::This quiet = at(kPool + 0x30'0000, tex2d(64, 64, 40, 1, 6));
  REQUIRE(quiet != nullptr);
  host = rs::host_copy(quiet);
  REQUIRE(host != nullptr);
  const rs::Census before = rs::census();
  CK(rs::twin_resource(quiet) != nullptr && rs::census().twins[6] == before.twins[6]);
  host->note_list_write();
  CK(!host->take_list_write());
  CK(drop(quiet) == 0 && g_lines.size() == 2);
  host.reset();
  CK(drop(depth) == 0);
  gpu::regions::detail::reset();
  stop();
}
