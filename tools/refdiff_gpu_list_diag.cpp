// `refdiff gpu-list-diag <n>` (refdiff-rs gpu_list_diag: the items of the
// release's list.rs its diagnostics live in, copied as they are and built
// with its diagnostics feature, on stand-ins of what they call; its
// src/driver.rs draws the same): two title lists with stand-in host lists,
// four title textures at loaded handles (whose host textures are stand-ins
// that tell their description; two written by the title), two title buffers
// (the second in memory the GPU owns), four signatures and host copies of
// title memory; then the title's DispatchX calls, draws, dispatches, the
// report's DispatchX line and the counts, value waits and writes, pipeline
// syncs, legacy barriers and barrier groups, indirect executions, memory
// copies, root views, resource, texture and block copies, resolves and
// clears, through the lists' tables. What they tell the hooks is printed, as
// the stand-ins print it there. Title objects and the bytes of title buffers
// are named on both sides (T0.., B0.., B0data+offset); only the report's
// DispatchX line of the log is compared.
#include <windows.h>

#include <d3d12.h>

#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <limits>
#include <memory>
#include <span>
#include <string>
#include <tuple>
#include <vector>

#include "larp/gpu/device.h"
#include "larp/gpu/list.h"
#include "larp/gpu/resource.h"
#include "larp/gpu/signature.h"

using namespace larp;

namespace {

namespace ob = gpu::object;
namespace li = gpu::list;
namespace rs = gpu::resource;
namespace sg = gpu::signature;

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

constexpr uptr kArena = 0x7'0000'0000;
constexpr u64 kOwned = 0x5'0000'0000;
constexpr u64 kBufobj = 0x5'1000'0000;
constexpr std::array<u32, 5> kFlags = {0, 0x20, 0x8000, 0x8020, 0x1};
constexpr std::array<f64, 4> kFrames = {1.0, 2.0, 4.0, 0.5};
constexpr std::array<u32, 3> kMasks = {0xffff'ffff, 0xff, 0};
constexpr std::array<u64, 3> kWrites = {0, 0x5'2000'0000, 0x5'2000'0040};
constexpr std::array<u32, 3> kSyncFlags = {0, 0x1, 0x8000'0000};
constexpr std::array<u64, 6> kMems = {kOwned + 0x100,  kOwned + 0x7'fff0, kOwned + 0x8'0100,
                                      kBufobj + 0x200, 0x5'3000'0000,     kOwned + 0x10'0000};
constexpr std::array<u64, 4> kLens = {0, 0x10, 0x40, 0x100};
constexpr std::array<u64, 4> kViews = {0, 0x9000'0100, 0x9000'0200, 0x9000'0350};
constexpr std::array<u32, 4> kFormats = {28, 2, 71, 0};
constexpr std::array<u32, 3> kPitches = {256, 512, 64};
const std::array<f32, 14> kFloats = {0.0f,
                                     1.0f,
                                     0.5f,
                                     -0.0f,
                                     1e-7f,
                                     3.4028235e38f,
                                     std::numeric_limits<f32>::quiet_NaN(),
                                     std::numeric_limits<f32>::infinity(),
                                     -std::numeric_limits<f32>::infinity(),
                                     0.1f,
                                     1e16f,
                                     1e-4f,
                                     1e-45f,
                                     123456.79f};
// The textures: width, height, format, mips; whether the title wrote it.
constexpr std::array<std::tuple<u64, u32, u32, u16, bool>, 4> kTextures = {{
    {1920, 1080, 28, 1, true},
    {64, 64, 10, 7, false},
    {256, 1, 41, 1, true},
    {4, 4, 71, 3, false},
}};
const std::array<std::array<u32, 4>, 1> kSig0 = {{{0, 0, 0, 0}}};
const std::array<std::array<u32, 4>, 1> kSig1 = {{{105, 0, 0, 0}}};
const std::array<std::array<u32, 4>, 2> kSig2 = {{{1, 2, 3, 4}, {3, 0, 0, 0}}};
const std::array<std::array<u32, 4>, 2> kSig3 = {{{4, 1, 2, 3}, {5, 0, 0, 0}}};

// ---- Names: the same on both sides ----

struct Named {
  uptr base;
  usize len;
  std::string name;
};
std::vector<Named> g_names;

void name(uptr base, usize len, std::string n) { g_names.push_back({base, len, std::move(n)}); }

std::string normalize(std::string_view text) {
  std::string out;
  usize i = 0;
  const auto hex = [](char c) { return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F'); };
  while (i < text.size()) {
    if (text[i] == '0' && i + 1 < text.size() && text[i + 1] == 'x') {
      usize end = i + 2;
      while (end < text.size() && hex(text[end])) ++end;
      if (end > i + 2) {
        const u64 v = std::strtoull(std::string(text.substr(i + 2, end - i - 2)).c_str(), nullptr, 16);
        const Named* found = nullptr;
        for (const Named& n : g_names)
          if (v >= n.base && v - n.base < n.len) {
            found = &n;
            break;
          }
        if (found != nullptr) {
          out += v == found->base ? found->name : std::format("{}+{:#x}", found->name, v - found->base);
          i = end;
          continue;
        }
      }
      out.append(text.substr(i, end - i));
      i = end;
      continue;
    }
    out += text[i];
    ++i;
  }
  return out;
}

void line(std::string_view text) { std::printf("%s\n", normalize(text).c_str()); }

// ---- Stand-in COM objects ----

ULONG __stdcall nothing(void*) { return 0; }
HRESULT __stdcall no_interface(void*, const IID*, void** out) {
  if (out != nullptr) *out = nullptr;
  return E_NOINTERFACE;
}
struct FakeResource {
  const void* const* vtable;
  D3D12_RESOURCE_DESC desc;
  u64 va;
};
D3D12_RESOURCE_DESC* __stdcall get_desc(void* self, D3D12_RESOURCE_DESC* out) {
  *out = static_cast<FakeResource*>(self)->desc;
  return out;
}
u64 __stdcall get_va(void* self) { return static_cast<FakeResource*>(self)->va; }

std::array<const void*, 256> vtable(bool resource) {
  std::array<const void*, 256> v;
  v.fill(reinterpret_cast<const void*>(&nothing));
  v[0] = reinterpret_cast<const void*>(&no_interface);
  if (resource) {
    v[10] = reinterpret_cast<const void*>(&get_desc);
    v[11] = reinterpret_cast<const void*>(&get_va);
  }
  return v;
}
const std::array<const void*, 256> kResourceTable = vtable(true);
const std::array<const void*, 256> kListTable = vtable(false);

ID3D12Resource* fake_resource(const D3D12_RESOURCE_DESC& desc, u64 va) {
  return reinterpret_cast<ID3D12Resource*>(new FakeResource{kResourceTable.data(), desc, va});
}
const void* const* g_fake_list = kListTable.data();
ID3D12GraphicsCommandList* fake_list() {
  return reinterpret_cast<ID3D12GraphicsCommandList*>(const_cast<const void* const**>(&g_fake_list));
}

u64 g_next_va = 0x1'0000'0000;
ID3D12Resource* host_buffer(std::string_view kind, u64 bytes) {
  const u64 va = g_next_va;
  g_next_va += 0x10'0000;
  line(std::format("  host buffer {} {:#x} at {:#x}", kind, bytes, va));
  return fake_resource({}, va);
}
u64 va_of(ID3D12Resource* r) { return r->GetGPUVirtualAddress(); }

// ---- What the hooks answer from ----

struct Texture {
  ob::This object;
  ID3D12Resource* host;
  bool written;
};
std::vector<Texture> g_textures;
struct ShadowRec {
  u64 start;
  u64 size;
  ID3D12Resource* buffer;
};
std::vector<std::shared_ptr<ShadowRec>> g_shadows;
std::vector<std::pair<uptr, usize>> g_owned, g_bufobj;
// Drawn as refdiff-rs draws it: there it answers rootsize::is_hooked, which
// only the root views' call to writers.rs reads (not compared).
bool g_hooked = false;
u8* g_staging = nullptr;

struct FakeHost {
  int id;
};
int g_state_token = 0;

const char* step_name(li::StepFrom s) {
  switch (s) {
    case li::StepFrom::CopyRegion:
      return "CopyRegion";
    case li::StepFrom::CopyResource:
      return "CopyResource";
    case li::StepFrom::FillTable:
      return "FillTable";
    case li::StepFrom::FillRoot:
      return "FillRoot";
    case li::StepFrom::FillUpload:
      return "FillUpload";
    case li::StepFrom::FillFootprint:
      return "FillFootprint";
  }
  return "?";
}
const char* wait_name(li::Wait w) {
  switch (w) {
    case li::Wait::ClampAfter:
      return "ClampAfter";
    case li::Wait::CopyBefore:
      return "CopyBefore";
    case li::Wait::CopyBetween:
      return "CopyBetween";
    case li::Wait::CopyAfter:
      return "CopyAfter";
  }
  return "?";
}
const char* refused_name(li::Refused r) {
  switch (r) {
    case li::Refused::Copy:
      return "Copy";
    case li::Refused::CopyPart:
      return "CopyPart";
    case li::Refused::ReadBack:
      return "ReadBack";
    case li::Refused::Write:
      return "Write";
    default:
      return "?";
  }
}
const char* stat_name(li::CopyStat c) {
  switch (c) {
    case li::CopyStat::HostListsNotRun:
      return "HostListsNotRun";
    case li::CopyStat::HostListsOver:
      return "HostListsOver";
    case li::CopyStat::WaitsForBuffers:
      return "WaitsForBuffers";
    case li::CopyStat::WaitsForGroups:
      return "WaitsForGroups";
  }
  return "?";
}
bool in(const std::vector<std::pair<uptr, usize>>& ranges, uptr at) {
  for (const auto& [s, n] : ranges)
    if (at >= s && at - s < n) return true;
  return false;
}
const ShadowRec* shadow(const void* s) { return static_cast<const ShadowRec*>(s); }

bool record(u64 handle, ob::This* resource) {
  if (handle >= g_textures.size()) return false;
  *resource = g_textures[static_cast<usize>(handle)].object;
  return true;
}

void set_hooks() {
  li::ListHooks h{};
  h.host = [] { return true; };
  h.host_new_list = [](std::string*) { return reinterpret_cast<li::HostList*>(new FakeHost{}); };
  h.host_new_closed_list = [] { return reinterpret_cast<li::HostList*>(new FakeHost{}); };
  h.host_list_drop = [](li::HostList* l) { delete reinterpret_cast<FakeHost*>(l); };
  h.host_uav_buffer = [](u64 bytes) { return host_buffer("uav", bytes); };
  h.host_read_back_buffer = [](u64 bytes) { return host_buffer("read back", bytes); };
  h.host_rtv = [](u32, ID3D12Resource*, const D3D12_RENDER_TARGET_VIEW_DESC*) { return usize{0}; };
  h.host_dsv = [](ID3D12Resource*, const D3D12_DEPTH_STENCIL_VIEW_DESC*) { return usize{0}; };
  h.host_list_commands = [](const li::HostList*) { return fake_list(); };
  h.host_list_noted_barrier = [](const li::HostList*) { line("  noted barrier"); };
  h.host_list_keep = [](const li::HostList*, ID3D12Resource* r) { line(std::format("  keep {:#x}", va_of(r))); };
  h.host_list_defer_copy = [](const li::HostList*, u8* dst, const u8* src, usize len, li::StepFrom s) {
    line(std::format("  defer copy {:#x} <- {:#x} {:#x} {}", reinterpret_cast<uptr>(dst), reinterpret_cast<uptr>(src),
                     len, step_name(s)));
  };
  h.host_list_defer_fill = [](const li::HostList*, u8*, const u8* src, usize len, li::StepFrom s) {
    line(std::format("  defer fill {:#x} {:#x} {}", reinterpret_cast<uptr>(src), len, step_name(s)));
  };
  h.host_list_defer_read_back = [](const li::HostList*, ID3D12Resource* buffer, u8* dst, std::array<usize, 3> rows) {
    line(std::format("  defer read back {:#x} into {:#x} rows {} {} {}", va_of(buffer), reinterpret_cast<uptr>(dst),
                     rows[0], rows[1], rows[2]));
  };
  h.host_list_defer_write = [](const li::HostList*, u8* dst, gpu::queue::Written, usize bytes) {
    line(std::format("  defer write {:#x} {}", reinterpret_cast<uptr>(dst), bytes));
  };
  h.host_list_defer = [](const li::HostList*, std::function<void()>) { line("  defer work"); };
  h.host_list_upload = [](const li::HostList*, u64 size, ID3D12Resource** buffer, u8** data) {
    *buffer = host_buffer("upload", size);
    *data = g_staging;
    return true;
  };
  h.draw_state_new = [] { return reinterpret_cast<li::RecordState*>(&g_state_token); };
  h.draw_draw = [](li::RecordState*, const li::HostList*, u32 v, u32 i, u32 f, u32 fi) {
    line(std::format("  state draw {} {} {} {}", v, i, f, fi));
  };
  h.draw_dispatch = [](li::RecordState*, const li::HostList*, u32 x, u32 y, u32 z, bool threads) {
    line(std::format("  state dispatch {} {} {} {}", x, y, z, threads));
  };
  h.draw_execute_indirect = [](li::RecordState*, const li::HostList*, u32 kind, u32 stride, u32 max, u64 address,
                               std::optional<u64> count) {
    const std::string counted = count ? std::format("{:#x}", *count) : std::string("none");
    line(std::format("  state indirect {} {} {} {:#x} {}", kind, stride, max, address, counted));
    return (max & 1) == 1;
  };
  h.draw_queried = [](li::RecordState*, const li::HostList*, bool ran) {
    line(std::format("  state queried {}", ran));
  };
  h.draw_set_view = [](li::RecordState*, bool compute, u32 slot, u64 address, u64 size) {
    line(std::format("  state view {} {} {:#x} {:#x}", compute, slot, address, size));
  };
  h.barriers_wait = [](const li::HostList*, li::Wait w) { line(std::format("  barriers wait {}", wait_name(w))); };
  h.barriers_sync_wait = [](const li::HostList*) { line("  barriers sync wait"); };
  h.barriers_title_groups = [](const li::HostList*, u32 count, const u8*) {
    line(std::format("  barriers title groups {}", count));
    return count == 2;
  };
  h.descriptor_rtv_record = [](u64 handle, ob::This* resource, D3D12_RENDER_TARGET_VIEW_DESC*, bool* has_desc) {
    *has_desc = false;
    return record(handle, resource);
  };
  h.descriptor_dsv_record = [](u64 handle, ob::This* resource, D3D12_DEPTH_STENCIL_VIEW_DESC*, bool* has_desc) {
    *has_desc = false;
    return record(handle, resource);
  };
  h.shadow_find = [](u64 address, u64) -> li::Shadow {
    for (const auto& s : g_shadows)
      if (address >= s->start && address - s->start < s->size) return s;
    return nullptr;
  };
  h.shadow_left = [](const void* s, u64 address) { return shadow(s)->start + shadow(s)->size - address; };
  h.shadow_offset = [](const void* s, u64 address) { return address - shadow(s)->start; };
  h.shadow_buffer = [](const void* s) { return shadow(s)->buffer; };
  h.shadow_refresh = [](const li::Shadow&, const li::HostList*, u64 address, u64 len, li::Who who) {
    line(std::format("  refresh {:#x} {:#x} {}", address, len, who == li::Who::CopySource ? "CopySource" : "CopyDest"));
  };
  h.shadow_gpu_writes = [](const li::Shadow&, const li::HostList*, u64 address, u64 len) {
    line(std::format("  gpu writes {:#x} {:#x}", address, len));
  };
  h.regions_owned = [](usize at, usize) { return in(g_owned, at); };
  h.regions_refused = [](li::Refused kind, usize at, usize len) {
    line(std::format("  refused {} {:#x} {:#x}", refused_name(kind), at, len));
  };
  h.bufobj_in_one = [](usize at, usize) { return in(g_bufobj, at); };
  h.rootsize_bound = [](bool, bool, u32, u64 address) -> std::optional<u64> {
    if ((address & 0x100) != 0) return address & 0xff0;
    return std::nullopt;
  };
  // The diagnostics'.
  h.copystat_add = [](li::CopyStat c, u64 n) { line(std::format("  copystat {} {}", stat_name(c), n)); };
  h.copystat_recorded = [](std::chrono::steady_clock::time_point) { line("  copystat recorded"); };
  h.host_list_note_op = [](const li::HostList*, const std::function<std::string()>& op) { line("  op: " + op()); };
  h.host_list_note_read = [](const li::HostList*, const std::function<std::string()>& op, std::pair<u64, u64> range) {
    line(std::format("  read {:#x} {:#x}: {}", range.first, range.second, op()));
  };
  h.capture_op = [](usize, const std::function<std::string()>& op) { line("  capture: " + op()); };
  h.passrec_clear = [](const li::HostList*, usize resource, const std::function<std::string()>& what) {
    line(std::format("  passrec clear {:#x}: {}", resource, what()));
  };
  h.regions_on_card = [](usize dst, usize src, usize len) {
    line(std::format("  on card {:#x} {:#x} {:#x}", dst, src, len));
  };
  h.texture_title_written = [](ID3D12Resource* texture) {
    for (const Texture& t : g_textures)
      if (t.host == texture) return t.written;
    return false;
  };
  h.texture_used = [](ob::This resource) {
    line(std::format("  texture used {:#x}", reinterpret_cast<uptr>(resource)));
  };
  h.barriers_other_barrier = [](const li::HostList*) { line("  barriers other barrier"); };
  h.barriers_sync_seen = [](const li::HostList*, bool cache, u32 flags, u32 control, std::string_view recorded) {
    line(std::format("  barriers sync seen {} {:#x} {:#x}: {}", cache, flags, control, recorded));
  };
  h.barriers_title_ordered_indirect = [](const li::HostList*) { line("  barriers title ordered indirect"); };
  h.pipeline_note_why = [](std::string why) { line("  note why: " + why); };
  li::set_list_hooks(h);
}

// ---- The lists' methods, by their slot in newer titles' lists ----

template <class F>
F at(ob::This o, usize slot) {
  return reinterpret_cast<F>(o->table()[slot >= 59 ? slot + 2 : slot]);
}
template <class F>
F at_newer(ob::This o, usize slot) {
  return reinterpret_cast<F>(o->table()[slot]);
}

int cases(u64 n) {
  void* const arena = VirtualAlloc(reinterpret_cast<void*>(kArena), 0x10000, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
  if (reinterpret_cast<uptr>(arena) != kArena) return 1;
  for (u64 k = 0; k < 64; ++k) reinterpret_cast<u64*>(kArena)[k] = k * 3;
  g_staging = static_cast<u8*>(std::calloc(1, 1 << 20));
  li::detail::set_diagnostics(true);
  li::detail::set_line_sink(&line);

  // A device made as ID3D12Device11: the newer lists' layout.
  u32 version = gpu::device::kCheckedVersion;
  ob::This device = nullptr;
  if (gpu::device::create(nullptr, &version, &gpu::device::kLevelIids[8], &device) != ob::kOk) return 1;
  device = gpu::device::device();

  // Title textures at loaded handles, whose host textures are stand-ins.
  for (const auto& [width, height, format, mips, written] : kTextures) {
    D3D12_RESOURCE_DESC desc{};
    desc.Width = width;
    desc.Height = height;
    desc.Format = static_cast<DXGI_FORMAT>(format);
    desc.MipLevels = mips;
    desc.DepthOrArraySize = 1;
    g_textures.push_back({nullptr, fake_resource(desc, 0), written});
  }
  rs::ResourceHooks rh = rs::resource_hooks();
  rh.mips_object_asked = [](u64 handle, const rs::Words&, u32) {
    rs::AtHandle a;
    a.kind = rs::AtHandle::Loaded;
    a.texture = g_textures[static_cast<usize>((handle & 0xffff'ffff) >> 16) - 1].host;
    return a;
  };
  rs::set_resource_hooks(rh);
  for (usize i = 0; i < g_textures.size(); ++i) {
    const auto& [width, height, format, mips, written] = kTextures[i];
    rs::ResourceDesc1 d{};
    d.dimension = 3;
    d.width = width;
    d.height = height;
    d.depth_or_array_size = 1;
    d.mip_levels = mips;
    d.format = format;
    d.sample_count = 1;
    ob::This t = nullptr;
    if (rs::create_at_address(device, rs::kHandleBit | (u64{i + 1} << 16), &d, 0, nullptr, &rs::kResourceIids[0], &t) !=
            ob::kOk ||
        t == nullptr)
      return 1;
    g_textures[i].object = t;
    name(reinterpret_cast<uptr>(t), 1, std::format("T{}", i));
  }
  std::vector<ob::This> buffers;
  for (usize i = 0; i < 2; ++i) {
    constexpr rs::HeapProperties kUpload = {2, 0, 0, 1, 1};
    rs::ResourceDesc d{};
    d.dimension = gpu::formats::kBuffer;
    d.width = 0x10000;
    d.height = 1;
    d.depth_or_array_size = 1;
    d.mip_levels = 1;
    d.sample_count = 1;
    d.layout = 1;
    ob::This b = nullptr;
    if (rs::create_committed(device, &kUpload, 0, &d, 0, nullptr, &rs::kResourceIids[0], &b) != ob::kOk) return 1;
    const auto bytes = rs::buffer_bytes(b);
    if (!bytes) return 1;
    name(reinterpret_cast<uptr>(b), 1, std::format("B{}", i));
    name(reinterpret_cast<uptr>(bytes->first), 0x10000, std::format("B{}data", i));
    buffers.push_back(b);
  }
  std::vector<ob::This> signatures;
  const std::array<std::pair<u32, std::span<const std::array<u32, 4>>>, 4> sigs = {{
      {16, kSig0},
      {12, kSig1},
      {20, kSig2},
      {12, kSig3},
  }};
  for (usize i = 0; i < sigs.size(); ++i) {
    const sg::Desc desc{sigs[i].first, static_cast<u32>(sigs[i].second.size()), sigs[i].second.data(), 0};
    ob::This s = nullptr;
    if (sg::create(device, &desc, nullptr, &sg::kSignatureIids[0], &s) != ob::kOk) return 1;
    name(reinterpret_cast<uptr>(s), 1, std::format("S{}", i));
    signatures.push_back(s);
  }
  const u64 b1 = reinterpret_cast<u64>(rs::buffer_bytes(buffers[1])->first);
  for (const auto& [start, size] : std::array<std::pair<u64, u64>, 4>{
           {{kOwned, 0x8'0000}, {kOwned + 0x8'0000, 0x8'0000}, {kBufobj, 0x1'0000}, {b1, 0x1'0000}}}) {
    const u64 va = 0x2'0000'0000 + g_shadows.size() * 0x10'0000;
    g_shadows.push_back(std::make_shared<ShadowRec>(ShadowRec{start, size, fake_resource({}, va)}));
  }
  g_owned = {{static_cast<uptr>(kOwned), 0x10'0000}, {static_cast<uptr>(b1), 0x1'0000}};
  g_bufobj = {{static_cast<uptr>(kBufobj), 0x1'0000}};
  ID3D12Resource* const block = fake_resource({}, 0x2'1000'0000);
  set_hooks();
  ob::This allocator = nullptr;
  if (li::create_allocator(device, 0, &li::kAllocatorIids[0], &allocator) != ob::kOk) return 1;
  std::array<ob::This, 2> lists{};
  for (ob::This& l : lists)
    if (li::create_list(device, 1, 0, allocator, nullptr, &li::kListIids[6], &l) != ob::kOk || l == nullptr) return 1;
  std::vector<ob::This> objects;
  for (const Texture& t : g_textures) objects.push_back(t.object);
  for (ob::This b : buffers) objects.push_back(b);
  const std::array<li::Rect, 4> rects{};
  const std::array<u8, 64> groups{};

  const auto footprint = [](Mix& m) {
    rs::PlacedFootprint f{};
    f.offset = u64{m.below(4)} * 0x200;
    f.format = kFormats[m.below(4)];
    f.width = 1 + m.below(64);
    f.height = 1 + m.below(8);
    f.depth = 1;
    f.row_pitch = kPitches[m.below(3)];
    return f;
  };

  Mix m{9601};
  for (u64 c = 0; c < n; ++c) {
    std::printf("case %llu\n", static_cast<unsigned long long>(c));
    const u32 ops = 3 + m.below(8);
    for (u32 op = 0; op < ops; ++op) {
      const u32 l = m.below(2);
      const ob::This self = lists[l];
      const u32 what = m.below(20);
      std::printf(" L%u op %u\n", l, what);
      switch (what) {
        case 0: {
          const u32 x = m.below(64);
          const u32 y = 1 + m.below(4);
          const u32 z = 1 + m.below(2);
          const u32 flags = kFlags[m.below(5)];
          at<void (*)(ob::This, u32, u32, u32, u32)>(self, 78)(self, x, y, z, flags);
          break;
        }
        case 1: {
          const u32 v = m.below(100);
          at<void (*)(ob::This, u32, u32, u32, u32)>(self, 12)(self, v, 1, 0, 0);
          break;
        }
        case 2: {
          const u32 x = m.below(10);
          at<void (*)(ob::This, u32, u32, u32)>(self, 14)(self, x, 1, 1);
          break;
        }
        case 3: {
          const u64 threads = m.below(1000);
          const u64 groups_ = m.below(50);
          li::note_dispatch_x(threads, groups_);
          break;
        }
        case 4:
        case 19: {
          const f64 frames = kFrames[m.below(4)];
          li::dispatch_x_line(frames);
          const auto [draws, dispatches] = li::take_counts();
          line(std::format("  counts {} {} indirect {}", draws, dispatches, li::take_indirect()));
          break;
        }
        case 5: {
          const bool wide = m.below(2) == 1;
          const u32 a = m.below(4);
          u64 address = 0;
          if (a == 1) {
            address = 8;
          } else if (a >= 2) {
            const u32 slot = m.below(16);
            address = kArena + 8 * u64{slot};
          }
          const u32 comparison = m.below(10);
          const u32 reference = m.below(48);
          if (wide) {
            at<void (*)(ob::This, u64, u32, u64, u32)>(self, 72)(self, address, comparison, u64{reference}, 0);
          } else {
            const u32 mask = kMasks[m.below(3)];
            at<void (*)(ob::This, u64, u32, u32, u32, u32)>(self, 71)(self, address, comparison, reference, mask, 0);
          }
          break;
        }
        case 6: {
          const bool wide = m.below(2) == 1;
          const u64 address = kWrites[m.below(3)];
          const u64 value = m.next();
          if (wide) {
            const u32 flags = m.below(3);
            at<void (*)(ob::This, u64, u64, u32, u32)>(self, 70)(self, address, value, 0, flags);
          } else {
            at<void (*)(ob::This, u64, u32, u32, u32)>(self, 69)(self, address, static_cast<u32>(value), 0, 0);
          }
          break;
        }
        case 7: {
          const bool wait = m.below(2) == 1;
          const u32 flags = kSyncFlags[m.below(3)];
          const u32 control = m.below(3);
          at<void (*)(ob::This, u32, u32, u64, u64)>(self, wait ? 130 : 129)(self, flags, control, 0, 0);
          break;
        }
        case 8: {
          const u32 count = 1 + m.below(3);
          std::vector<li::Barrier> given;
          for (u32 i = 0; i < count; ++i) {
            const u32 kind = m.below(4);
            const u32 first = m.below(3);
            const u32 flags = m.below(2);
            given.push_back({kind, flags, first == 0 ? nullptr : buffers[first - 1], 0, 0});
          }
          (void)at<u32 (*)(ob::This, u32, const li::Barrier*)>(self, 26)(self, count, given.data());
          break;
        }
        case 9: {
          const u32 count = m.below(3);
          at_newer<void (*)(ob::This, u32, const u8*)>(self, 146)(self, count, groups.data());
          break;
        }
        case 10: {
          const u32 s = m.below(5);
          const u32 a = m.below(3);
          const u64 offset = u64{m.below(4)} * 16;
          const u32 k = m.below(4);
          const u64 count_offset = u64{m.below(2)} * 4;
          const u32 max = m.below(8);
          const ob::This signature = s == 4 ? nullptr : signatures[s];
          const ob::This arguments = a == 0 ? nullptr : buffers[a - 1];
          const ob::This count = k == 0 ? nullptr : k == 1 ? buffers[1] : k == 2 ? g_textures[0].object : buffers[0];
          at<void (*)(ob::This, ob::This, u32, ob::This, u64, ob::This, u64)>(self, 59)(self, signature, max, arguments,
                                                                                        offset, count, count_offset);
          break;
        }
        case 11: {
          const u64 dst = kMems[m.below(6)];
          const u64 src = kMems[m.below(6)];
          const u64 len = kLens[m.below(4)];
          at<void (*)(ob::This, u64, u64, u64, u32)>(self, 60)(self, dst, src, len, 0);
          break;
        }
        case 12: {
          const u32 which = m.below(6);
          const u32 slot = m.below(8);
          const u64 address = kViews[m.below(4)];
          g_hooked = m.below(2) == 1;
          at<void (*)(ob::This, u32, u64)>(self, 41 + which)(self, slot, address);
          break;
        }
        case 13: {
          const ob::This dst = objects[m.below(6)];
          const ob::This src = objects[m.below(6)];
          at<void (*)(ob::This, ob::This, ob::This)>(self, 17)(self, dst, src);
          break;
        }
        case 14: {
          const auto location = [&](Mix& mx) {
            li::CopyLocation loc{};
            const u32 kind = mx.below(3);
            if (kind == 0) {
              loc.resource = g_textures[mx.below(4)].object;
              loc.kind = 0;
              loc.footprint.offset = mx.below(3);  // the subresource index in the footprint's place
            } else if (kind == 1) {
              loc.resource = buffers[mx.below(2)];
              loc.kind = 1;
              loc.footprint = footprint(mx);
            } else {
              loc.resource = g_textures[mx.below(4)].object;
              loc.kind = 1;
              loc.footprint = footprint(mx);
            }
            return loc;
          };
          const li::CopyLocation dst = location(m);
          const li::CopyLocation src = location(m);
          const u32 corner = m.below(4);
          const bool boxed = m.below(2) == 1;
          const u32 right = 1 + m.below(16);
          const u32 bottom = 1 + m.below(16);
          const std::array<u32, 6> b = {0, 0, 0, right, bottom, 1};
          const u32 x = corner == 3 ? 1 : 0;
          using Copy = void (*)(ob::This, const li::CopyLocation*, u32, u32, u32, const li::CopyLocation*,
                                const std::array<u32, 6>*);
          at<Copy>(self, 16)(self, &dst, x, 0, 0, &src, boxed ? &b : nullptr);
          break;
        }
        case 15: {
          const ob::This resource = g_textures[m.below(4)].object;
          const u32 sub = m.below(4);
          const bool made = li::copy_into_block(self, resource, sub, block, rs::PlacedFootprint{});
          line(std::format("  block {}", made));
          break;
        }
        case 16: {
          const ob::This dst = g_textures[m.below(4)].object;
          const u32 dst_sub = m.below(2);
          const ob::This src = g_textures[m.below(4)].object;
          const u32 src_sub = m.below(2);
          const u32 format = m.below(100);
          at<void (*)(ob::This, ob::This, u32, ob::This, u32, u32)>(self, 19)(self, dst, dst_sub, src, src_sub, format);
          break;
        }
        case 17: {
          const u64 handle = m.below(5);
          const bool none = m.below(8) == 0;
          std::array<f32, 4> color{};
          for (f32& v : color) v = kFloats[m.below(14)];
          const u32 count = m.below(3);
          const li::Rect* const r = m.below(2) == 1 ? rects.data() : nullptr;
          at<void (*)(ob::This, u64, const std::array<f32, 4>*, u32, const li::Rect*)>(self, 52)(
              self, handle, none ? nullptr : &color, count, r);
          break;
        }
        default: {
          const u64 handle = m.below(5);
          const u32 flags = m.below(4);
          const f32 depth = kFloats[m.below(14)];
          const u8 stencil = static_cast<u8>(m.below(256));
          const u32 count = m.below(3);
          const li::Rect* const r = m.below(2) == 1 ? rects.data() : nullptr;
          at<void (*)(ob::This, u64, u32, f32, u8, u32, const li::Rect*)>(self, 51)(self, handle, flags, depth, stencil,
                                                                                    count, r);
          break;
        }
      }
    }
  }
  return 0;
}

}  // namespace

// The mode of this file; -1 where `argv[1]` is not it.
int gpu_list_diag_run(int argc, char** argv) {
  if (argc >= 3 && std::strcmp(argv[1], "gpu-list-diag") == 0) return cases(std::strtoull(argv[2], nullptr, 10));
  return -1;
}
