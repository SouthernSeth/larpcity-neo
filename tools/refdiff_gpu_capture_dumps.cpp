// `refdiff gpu-capture-dumps <n>` (refdiff-rs gpu_capture_diag's second part: capture.rs as it is, built with its
// diagnostics feature, on stand-in D3D12 objects; its src/dumps.rs draws the same): the target dumps, cells and
// bytes. Two parts (the Rust runs each in children of its own, a OnceLock reading each switch once a process; here
// the switches are read again):
// - the parser of LARP_DUMP_DRAW_BYTES: `n / 2` texts made of entries and follows, well formed or not (numbers past
// their
//   types, shifts past 31, repeats past 65536, lengths past 1 MiB, separators missing, a character put in, Unicode
//   spaces, a lone surrogate), and what the parser kept of each;
// - `n` cases with LARP_DUMP_TARGETS on, then `n` with it off, a capture folder, LARP_CAPTURE_FRAMES=3 and a fixed
//   LARP_DUMP_DRAW_BYTES. A case says whether there is a host, then runs 4 to 19 of: a present, the capture key (and
//   0 to 3 presents on), a file named `now`, note_target (a host copy made of a stand-in texture of a drawn shape, or
//   none), dump_targets (each target's list, barriers, read back and stencil plane, the copies' bytes drawn when the
//   list runs, the PNG written), probe_cells, cells_of_draw of slots probed, draw_bytes of drawn views (title memory
//   and three host buffers whose bytes agree or not), a flood of probes or views past the slots, bytes_wanted, a byte
//   of a host buffer changed, to_rgba of drawn rows, listed, the host taken or given. The folder's files made or
//   changed are printed at the end of a case (PNGs by length and FNV-1a hash; text past 1500 bytes by length, lines and
//   hash, and its first and last two lines, cut at 160 characters).
// The stand-ins say every call and draw their answers from the same Mix as the driver. The PNGs' writers run in
// place here (a thread of their own in the Rust): their lines are printed after dump_targets, sorted, the folder's
// path as `<folder>`, as the Rust's are once its threads are done.
// shader_replace.h first: its `interface` names are a macro once windows.h is in (capture.h).
// clang-format off
#include "larp/gpu/shader_replace.h"
#include "larp/gpu/capture.h"
// clang-format on

#include <algorithm>
#include <array>
#include <bit>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "larp/gpu/resource.h"

using namespace larp;

namespace {

namespace cp = gpu::capture;
namespace cd = gpu::capture::detail;
using gpu::barriers::Texture;

struct Mix {
  u64 s;
  u64 next() {
    u64 z = (s += 0x9e37'79b9'7f4a'7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58'476d'1ce4'e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d0'49bb'1331'11ebull;
    return z ^ (z >> 31);
  }
};
Mix g_mix{0};
u32 r(u32 n) { return static_cast<u32>(g_mix.next() % n); }

u64 fnv(std::string_view bytes, u64 h = 0xcbf2'9ce4'8422'2325ull) {
  for (const char b : bytes) h = (h ^ static_cast<u8>(b)) * 0x100'0000'01b3ull;
  return h;
}
u64 fnv(std::span<const u8> bytes) {
  return fnv(std::string_view(reinterpret_cast<const char*>(bytes.data()), bytes.size()));
}

void print(const std::string& line) { std::printf("%s\n", line.c_str()); }

// Quiet: the stand-ins' lines go into a hash instead (the floods).
bool g_quiet = false;
u64 g_quiet_hash = 0xcbf2'9ce4'8422'2325ull;
void say(const std::string& line) {
  if (g_quiet) {
    g_quiet_hash = fnv("\n", fnv(line, g_quiet_hash));
  } else {
    print(line);
  }
}

constexpr std::array<i32, 16> kTargetFormats = {28, 87, 2, 10, 26, 24, 42, 41, 45, 20, 55, 61, 85, 3, 49, 115};
constexpr std::array<u32, 38> kFootFormats = {1,  2,  9,  10, 11, 15, 16,  19, 20, 23, 26, 27, 30,
                                              33, 35, 39, 41, 42, 44, 45,  48, 53, 54, 56, 57, 61,
                                              65, 85, 86, 87, 89, 91, 115, 0,  3,  17, 70, 100};
constexpr std::array<i32, 9> kCellFormats = {27, 28, 29, 87, 90, 91, 2, 88, 10};
constexpr std::array<i32, 3> kDimensions = {1, 2, 4};
constexpr std::array<u64, 7> kWidths = {64, 63, 1920, 1280, 0x1'0000'0100, 100, 4};
constexpr std::array<u32, 7> kHeights = {64, 63, 1080, 720, 0, 4000, 4};
constexpr std::array<u32, 3> kPixels = {0, 0x1122'3344, 0xff00'ff00};
constexpr std::array<u8, 8> kPalette = {0x00, 0x80, 0x3c, 0x7f, 0xff, 0x7c, 0x01, 0x40};
constexpr std::array<u32, 19> kWords = {0,           0x3f80'0000, 0x8000'0000, 0x7f80'0000, 0xff80'0000,
                                        0x7fc0'0000, 1,           0x0080'0000, 0x4b80'0000, 0xffff'ffff,
                                        0x00ff'ffff, 0x0100'0000, 0x3c00'3c00, 0x7c00'fc00, 0x8000'8000,
                                        0x0000'ffff, 0x5f80'0000, 0x38d1'b717, 0x2edb'e6ff};
constexpr std::array<std::string_view, 4> kLabels = {"s1+8 srv", "root3 cbv", "u8 uav", "slot@s0+4"};
constexpr std::array<std::string_view, 3> kNotes = {"s1+8: no host slot", "root2: null", "heap pick 3"};
constexpr std::array<std::string_view, 3> kViewNotes = {"", "srv", "cbv 0x40"};
constexpr std::array<std::string_view, 3> kStages = {"0123abcd", "deadbeef", "ps 77"};
constexpr std::array<std::string_view, 3> kWhats = {"buffer 0x40", "upload", "shadow 3"};
constexpr std::array<u64, 8> kLens = {0, 1, 3, 4, 7, 64, 2048, 3000};
constexpr std::array<u64, 6> kOffsets = {0, 4, 0x100, 0xff0, 0x1000, 0x2000};
constexpr std::array<u64, 5> kHeld = {0, 8, 64, 4096, ~u64{0}};
constexpr std::array<u64, 3> kSourceWidths = {0x1000, 0x2000, 0x100};
constexpr std::array<usize, 3> kTargets = {0x2000, 0x7ff6'0000'1000, 0};
constexpr std::array<u32, 42> kF32Edges = {
    0x0000'0000, 0x8000'0000, 0x3f80'0000, 0xbf80'0000, 0x3dcc'cccd, 0x38d1'b717, 0x38d1'b716, 0x38d1'b718, 0x5a0e'1bca,
    0x5a0e'1bc9, 0x5a0e'1bcb, 0x7f7f'ffff, 0xff7f'ffff, 0x0080'0000, 0x0000'0001, 0x3380'0000, 0x477f'e000, 0xc05f'4000,
    0x7fc0'0000, 0xffc0'0000, 0x7f80'0001, 0x7f80'0000, 0xff80'0000, 0x4cbe'bc20, 0x4b80'0000, 0x4b80'0001, 0x3e99'999a,
    0x4020'0000, 0x3f00'0000, 0x5863'5fa9, 0x5b31'a2bc, 0x37a7'c5ac, 0x007f'ffff, 0x3f7f'ffff, 0x3f80'0001, 0x461c'4000,
    0x4974'2400, 0x4e6e'6b28, 0x5f80'0000, 0x3a83'126f, 0x3a83'126e, 0x2edb'e6ff};
constexpr std::string_view kBytesSwitch = "AbC:s1+8@root3.2,dead:u8@s0+4.1>>4&255*16#32^3/8:bad,";
constexpr std::string_view kFolder = "F:\\cap";

// Whether to_rgba makes a picture of a format.
bool handled(i32 f) {
  return (f >= 1 && f <= 2) || (f >= 9 && f <= 16) || (f >= 19 && f <= 65) || (f >= 85 && f <= 93) || f == 115;
}

// Title memory: the byte at an address.
u8 title_byte(u64 a) { return static_cast<u8>((a * 7) ^ (a >> 5)); }

// Bytes as the driver draws them: random, from a palette, from a list of words (floats and halves at their edges),
// or one value.
void fill(std::span<u8> buf) {
  const u32 style = r(4);
  if (style == 0) {
    for (u8& b : buf) b = static_cast<u8>(r(256));
  } else if (style == 1) {
    for (u8& b : buf) b = kPalette[r(8)];
  } else if (style == 2) {
    for (usize i = 0; i < buf.size(); i += 4) {
      const u32 w = kWords[r(19)];
      for (usize k = 0; k < std::min<usize>(4, buf.size() - i); ++k) buf[i + k] = static_cast<u8>(w >> (8 * k));
    }
  } else {
    const auto v = static_cast<u8>(r(256));
    std::ranges::fill(buf, v);
  }
}

// ---- The stand-in D3D12 objects: resources (COM objects: a host copy releases its texture, and reads its desc),
// lists and the device (only ever handed to the stand-in calls).

class FakeResource final : public ID3D12Resource {
 public:
  FakeResource(u64 id, usize width, const D3D12_RESOURCE_DESC& desc) : id(id), size(width), desc(desc) {
    // calloc: the cells' buffer is 512 MiB, of which a few pages are touched.
    bytes = static_cast<u8*>(std::calloc(std::max<usize>(width, 1), 1));
  }
  HRESULT STDMETHODCALLTYPE QueryInterface(REFIID, void** out) override {
    *out = nullptr;
    return E_NOINTERFACE;
  }
  // Never freed, as the Rust's.
  ULONG STDMETHODCALLTYPE AddRef() override { return ++refs; }
  ULONG STDMETHODCALLTYPE Release() override { return --refs; }
  HRESULT STDMETHODCALLTYPE GetPrivateData(REFGUID, UINT*, void*) override { return E_NOTIMPL; }
  HRESULT STDMETHODCALLTYPE SetPrivateData(REFGUID, UINT, const void*) override { return E_NOTIMPL; }
  HRESULT STDMETHODCALLTYPE SetPrivateDataInterface(REFGUID, const IUnknown*) override { return E_NOTIMPL; }
  HRESULT STDMETHODCALLTYPE SetName(LPCWSTR) override { return E_NOTIMPL; }
  HRESULT STDMETHODCALLTYPE GetDevice(REFIID, void** out) override {
    *out = nullptr;
    return E_NOINTERFACE;
  }
  HRESULT STDMETHODCALLTYPE Map(UINT, const D3D12_RANGE*, void**) override { return E_NOTIMPL; }
  void STDMETHODCALLTYPE Unmap(UINT, const D3D12_RANGE*) override {}
  D3D12_RESOURCE_DESC STDMETHODCALLTYPE GetDesc() override { return desc; }
  D3D12_GPU_VIRTUAL_ADDRESS STDMETHODCALLTYPE GetGPUVirtualAddress() override { return 0; }
  HRESULT STDMETHODCALLTYPE WriteToSubresource(UINT, const D3D12_BOX*, const void*, UINT, UINT) override {
    return E_NOTIMPL;
  }
  HRESULT STDMETHODCALLTYPE ReadFromSubresource(void*, UINT, UINT, UINT, const D3D12_BOX*) override {
    return E_NOTIMPL;
  }
  HRESULT STDMETHODCALLTYPE GetHeapProperties(D3D12_HEAP_PROPERTIES*, D3D12_HEAP_FLAGS*) override { return E_NOTIMPL; }

  u64 id;
  ULONG refs = 1;
  u8* bytes = nullptr;
  usize size;
  D3D12_RESOURCE_DESC desc;
  // The footprint (subresource, format) a readback buffer was made for.
  std::optional<std::pair<u32, i32>> tag;
};

struct FakeList {
  u64 id;
  // The copies to run: their buffers.
  std::vector<FakeResource*> pending;
};
// A host list (list::HostList here): its command list.
struct FakeHostList {
  FakeList* list;
};

FakeResource* fake(ID3D12Resource* r) { return static_cast<FakeResource*>(r); }
u64 id_of(ID3D12Resource* r) { return r == nullptr ? 0 : fake(r)->id; }
u64 id_of(ID3D12GraphicsCommandList* l) { return reinterpret_cast<FakeList*>(l)->id; }
u64 id_of(const gpu::list::HostList* l) { return reinterpret_cast<const FakeHostList*>(l)->list->id; }
FakeResource* make(u64 id, usize width, const D3D12_RESOURCE_DESC& desc) { return new FakeResource(id, width, desc); }

u64 g_next_id = 100;
u64 g_next_list = 300;
std::optional<std::pair<u32, i32>> g_last_foot;
u64 g_presented = 0;
bool g_host_on = true;
bool g_all = false;
std::optional<std::string> g_bytes_env;
ID3D12Device* g_device = nullptr;
std::optional<D3D12_RESOURCE_DESC> g_copy;

// ---- The folder, in memory: its files' bytes, the file `now`; the writers' lines.

std::map<std::string, std::string> g_files;
bool g_now = false;
bool g_in_thread = false;
std::vector<std::string> g_thread_lines;

std::string name_of(std::string_view path) {
  const std::string prefix = std::string(kFolder) + "\\";
  if (!path.starts_with(prefix)) std::abort();
  return std::string(path.substr(prefix.size()));
}

std::optional<std::string> env(std::string_view name) {
  if (name == "LARP_CAPTURE") return std::string(kFolder);
  if (name == "LARP_CAPTURE_FRAMES") return std::string("3");
  if (name == "LARP_DUMP_DRAW_BYTES") return g_bytes_env;
  return std::nullopt;
}

void log_line(Level level, std::string_view text) {
  const char* l = level == Level::Warn ? "W" : level == Level::Debug ? "D" : level == Level::Trace ? "T" : "?";
  std::string line = std::format("{}: {}", l, text);
  if (!g_in_thread) {
    print(line);
    return;
  }
  for (usize at = line.find(kFolder); at != std::string::npos; at = line.find(kFolder, at)) {
    line.replace(at, kFolder.size(), "<folder>");
  }
  g_thread_lines.push_back(line);
}

std::string location(const D3D12_TEXTURE_COPY_LOCATION& l) {
  const u64 id = id_of(l.pResource);
  if (l.Type == D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT) {
    const D3D12_SUBRESOURCE_FOOTPRINT& f = l.PlacedFootprint.Footprint;
    return std::format("r{} placed {} f{} {}x{}x{} p{}", id, l.PlacedFootprint.Offset, static_cast<i32>(f.Format),
                       f.Width, f.Height, f.Depth, f.RowPitch);
  }
  return std::format("r{} sub {}", id, l.SubresourceIndex);
}

std::string textures_text(std::span<const Texture> barriers) {
  std::string out;
  for (const Texture& t : barriers) {
    if (!out.empty()) out += ", ";
    out += std::format("r{} s{:#x}>{:#x} a{:#x}>{:#x} l{}>{} sub[{}, {}, {}, {}, {}, {}] f{}",
                       id_of(static_cast<ID3D12Resource*>(t.resource)), t.sync[0], t.sync[1], t.access[0], t.access[1],
                       t.layout[0], t.layout[1], t.sub[0], t.sub[1], t.sub[2], t.sub[3], t.sub[4], t.sub[5], t.flags);
  }
  return out;
}

cp::CaptureCalls stand_ins() {
  cp::CaptureCalls c;
  c.env = &env;
  c.switch_on = [](std::string_view name) { return name == "LARP_DUMP_TARGETS" && g_all; };
  c.presented = [] { return g_presented; };
  c.remove_file = [](std::string_view path) { return name_of(path) == "now" && std::exchange(g_now, false); };
  c.write_file = [](std::string_view path, std::span<const u8> bytes) -> std::optional<std::string> {
    g_files[name_of(path)].assign(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    return std::nullopt;
  };
  c.compress = &cp::zlib_stored;
  c.spawn = [](std::string_view, std::function<void()> work) -> std::optional<std::string> {
    g_in_thread = true;
    work();
    g_in_thread = false;
    return std::nullopt;
  };
  c.log = &log_line;
  c.get_desc = [](ID3D12Resource* resource) {
    say(std::format("  desc r{}", id_of(resource)));
    return fake(resource)->desc;
  };
  c.copyable_footprints = [](ID3D12Device*, const D3D12_RESOURCE_DESC& d, u32 sub,
                             D3D12_PLACED_SUBRESOURCE_FOOTPRINT& footprint, u64& total) {
    const u32 w = 1 + r(6);
    const u32 h = 1 + r(6);
    const u32 pick = r(2);
    const i32 format = pick == 0 ? static_cast<i32>(d.Format) : static_cast<i32>(kFootFormats[r(38)]);
    const u32 pad = 4 * r(3);
    const u32 pitch = w * 16 + pad;
    const u64 size = u64{pitch} * h;
    say(std::format("  footprints sub {} f{} -> f{} {}x{} p{} total {}", sub, static_cast<i32>(d.Format), format, w, h,
                    pitch, size));
    g_last_foot = std::pair{sub, format};
    footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT{0, {static_cast<DXGI_FORMAT>(format), w, h, 1, pitch}};
    total = size;
  };
  c.create_committed = [](ID3D12Device*, const D3D12_HEAP_PROPERTIES& h, D3D12_HEAP_FLAGS flags,
                          const D3D12_RESOURCE_DESC& d, D3D12_RESOURCE_STATES state, ID3D12Resource** out) -> HRESULT {
    const std::optional<std::pair<u32, i32>> tag = std::exchange(g_last_foot, std::nullopt);
    const u32 answer = r(8);
    const std::string line = std::format(
        "  create heap {} flags {} dim {} width {} height {} mips {} format {} samples {} layout {} state {} clear 1 "
        "iid 1",
        static_cast<i32>(h.Type), static_cast<i32>(flags), static_cast<i32>(d.Dimension), d.Width, d.Height,
        d.MipLevels, static_cast<i32>(d.Format), d.SampleDesc.Count, static_cast<i32>(d.Layout),
        static_cast<i32>(state));
    if (answer == 0) {
      say(line + " -> fail");
      *out = nullptr;
      return E_OUTOFMEMORY;
    }
    if (answer == 1) {
      say(line + " -> none");
      *out = nullptr;
      return S_OK;
    }
    const u64 id = g_next_id++;
    say(line + std::format(" -> r{}", id));
    FakeResource* made = make(id, static_cast<usize>(d.Width), d);
    made->tag = tag;
    *out = made;
    return S_OK;
  };
  // (Said always: the Rust's hostmem stand-in prints it as it is.)
  c.committed = [](const D3D12_HEAP_PROPERTIES& heap, ID3D12Resource* resource) {
    print(std::format("  committed heap {} r{}", static_cast<i32>(heap.Type), id_of(resource)));
  };
  c.copy_texture_region = [](ID3D12GraphicsCommandList* list, const D3D12_TEXTURE_COPY_LOCATION& to,
                             const D3D12_TEXTURE_COPY_LOCATION& from) {
    say(std::format("  copy l{} to {} at 0,0,0 from {}", id_of(list), location(to), location(from)));
    reinterpret_cast<FakeList*>(list)->pending.push_back(fake(to.pResource));
  };
  c.copy_texture_box = [](ID3D12GraphicsCommandList* list, const D3D12_TEXTURE_COPY_LOCATION& to,
                          const D3D12_TEXTURE_COPY_LOCATION& from, const D3D12_BOX& b) {
    say(std::format("  copy l{} to {} at 0,0,0 from {} box {},{},{},{},{},{}", id_of(list), location(to),
                    location(from), b.left, b.top, b.front, b.right, b.bottom, b.back));
    // The pixel: one of three values (a quiet flood writes none).
    if (!g_quiet) {
      const u32 v = kPixels[r(3)];
      u8* at = fake(to.pResource)->bytes + to.PlacedFootprint.Offset;
      for (usize k = 0; k < 4; ++k) at[k] = static_cast<u8>(v >> (8 * k));
    }
  };
  c.map = [](ID3D12Resource* resource, void** data) -> HRESULT {
    const bool ok = r(10) != 0;
    say(std::format("  map r{} -> {}", id_of(resource), ok ? 1 : 0));
    if (!ok) return E_OUTOFMEMORY;
    *data = fake(resource)->bytes;
    return S_OK;
  };
  c.unmap = [](ID3D12Resource* resource) { say(std::format("  unmap r{}", id_of(resource))); };
  // The ops files are not made here; the cells' and bytes' files are.
  struct Open {
    std::string name;
  };
  c.create_file = [](std::string_view path) -> void* {
    const std::string name = name_of(path);
    g_files[name].clear();
    return new Open{name};
  };
  c.append_file = [](void* file, std::string_view text) { g_files[static_cast<Open*>(file)->name] += text; };
  c.close_file = [](void* file) { delete static_cast<Open*>(file); };
  c.host_device = []() -> ID3D12Device* {
    say(std::format("  host -> {}", g_host_on ? 1 : 0));
    return g_host_on ? g_device : nullptr;
  };
  c.new_list = []() -> gpu::list::HostList* {
    const bool ok = r(6) != 0;
    if (!ok) {
      say("  new_list -> err");
      return nullptr;
    }
    const u64 id = g_next_list++;
    say(std::format("  new_list -> l{}", id));
    return reinterpret_cast<gpu::list::HostList*>(new FakeHostList{new FakeList{id, {}}});
  };
  c.list_commands = [](const gpu::list::HostList* list) {
    return reinterpret_cast<ID3D12GraphicsCommandList*>(reinterpret_cast<const FakeHostList*>(list)->list);
  };
  c.close_list = [](const gpu::list::HostList* list) { say(std::format("  close l{}", id_of(list))); };
  c.execute = [](const gpu::list::HostList* list) {
    say(std::format("  execute l{}", id_of(list)));
    FakeList* const l = reinterpret_cast<const FakeHostList*>(list)->list;
    for (FakeResource* p : std::exchange(l->pending, {})) {
      fill(std::span<u8>(p->bytes, p->size));
      say(std::format("  filled r{}", p->id));
    }
  };
  c.drop_list = [](gpu::list::HostList* list) { say(std::format("  drop l{}", id_of(list))); };
  c.read_title = [](u64 at, std::span<u8> out) {
    const bool ok = r(5) != 0;
    say(std::format("  read_title {:#x} {} -> {}", at, out.size(), ok ? 1 : 0));
    if (ok) {
      for (usize i = 0; i < out.size(); ++i) out[i] = title_byte(at + i);
    }
    return ok;
  };
  c.host_copy = [](gpu::object::This resource) -> std::shared_ptr<gpu::resource::HostTexture> {
    const auto at = reinterpret_cast<usize>(resource);
    if (!g_copy) {
      say(std::format("  host_copy {:#x} -> none", at));
      return nullptr;
    }
    const u64 id = g_next_id++;
    say(std::format("  host_copy {:#x} -> r{}", at, id));
    return gpu::resource::detail::texture_for_tests(make(id, 0, *g_copy), 0, std::nullopt);
  };
  c.bracket = [](const gpu::resource::HostTexture& copy, u32 access) {
    const u32 n = r(3);
    say(std::format("  bracket r{} {:#x} -> {}", id_of(copy.texture), access, n));
    std::pair<std::vector<Texture>, std::vector<Texture>> out;
    for (u32 k = 0; k < n; ++k) {
      const u32 layout = r(4);
      const std::array<u32, 6> sub = {k, 1, 0, 1, 0, 1};
      out.first.push_back(Texture{{1, 0x200}, {0, access}, {layout, 7}, copy.texture, sub, 0});
      out.second.push_back(Texture{{0x200, 1}, {access, 0}, {7, layout}, copy.texture, sub, 0});
    }
    return out;
  };
  c.read_first = [](ID3D12Resource* texture, u32 last, bool depth) -> std::optional<std::array<Texture, 2>> {
    const bool ok = r(6) != 0;
    say(std::format("  read_first r{} {:#x} {} -> {}", id_of(texture), last, depth ? 1 : 0, ok ? 1 : 0));
    if (!ok) return std::nullopt;
    const std::array<u32, 6> sub{};
    return std::array<Texture, 2>{Texture{{1, 0x200}, {0, 0x800}, {2, 7}, texture, sub, 0},
                                  Texture{{0x200, 1}, {0x800, 0}, {7, 2}, texture, sub, 0}};
  };
  c.record_textures = [](ID3D12GraphicsCommandList* list, std::span<const Texture> barriers) {
    say(std::format("  barriers l{} [{}]", id_of(list), textures_text(barriers)));
  };
  c.wait_dump = [](const gpu::list::HostList* list) { say(std::format("  wait dump l{}", id_of(list))); };
  c.copy_buffer_region = [](ID3D12GraphicsCommandList* list, ID3D12Resource* to, u64 to_offset, ID3D12Resource* from,
                            u64 from_offset, u64 n) {
    say(std::format("  copy_buffer l{} to r{}+{:#x} from r{}+{:#x} {}", id_of(list), id_of(to), to_offset, id_of(from),
                    from_offset, n));
    std::memcpy(fake(to)->bytes + to_offset, fake(from)->bytes + from_offset, static_cast<usize>(n));
  };
  return c;
}

std::vector<std::string_view> split_lines(std::string_view text) {
  std::vector<std::string_view> out;
  for (;;) {
    const usize at = text.find('\n');
    out.push_back(text.substr(0, at));
    if (at == std::string_view::npos) return out;
    text.remove_prefix(at + 1);
  }
}

void say_files(std::map<std::string, std::string>& seen) {
  for (const auto& [name, bytes] : g_files) {
    const auto old = seen.find(name);
    if (old != seen.end() && old->second == bytes) continue;
    if (name.ends_with(".png")) {
      print(std::format(" file {} {} bytes hash {:016x}", name, bytes.size(), fnv(bytes)));
      seen[name] = bytes;
      continue;
    }
    std::string said;
    usize from = 0;
    if (old != seen.end() && bytes.starts_with(old->second)) {
      said = std::format("+{} of ", bytes.size() - old->second.size());
      from = old->second.size();
    }
    const std::string_view text = std::string_view(bytes).substr(from);
    const std::vector<std::string_view> lines = split_lines(text);
    if (text.size() <= 1500) {
      print(std::format(" file {} {}{} bytes", name, said, bytes.size()));
      for (const std::string_view l : lines) print(std::format("  | {}", l));
    } else {
      print(
          std::format(" file {} {}{} bytes {} lines hash {:016x}", name, said, bytes.size(), lines.size(), fnv(text)));
      // (Their first 160 characters: the bytes file's first line is long.)
      for (usize i = 0; i < 2; ++i) print(std::format("  | {}", lines[i].substr(0, 160)));
      print("  ...");
      for (usize i = lines.size() - 2; i < lines.size(); ++i) print(std::format("  | {}", lines[i].substr(0, 160)));
    }
    seen[name] = bytes;
  }
}

// ---- LARP_DUMP_DRAW_BYTES' texts.

constexpr std::array<std::string_view, 12> kViews = {"s1+8", "root3", "u8", "s0+4", "s+1",    "s1+",
                                                     "root", "u",     "x3", "S1+8", "root03", "u+8"};
constexpr std::array<std::string_view, 11> kNumbers = {
    "0", "7", "+3", "", "4294967295", "4294967296", "18446744073709551615", "18446744073709551616", "x", "-1", "12"};
constexpr std::array<std::string_view, 7> kShifts = {"0", "31", "32", "+5", "", "x", "4"};
constexpr std::array<std::string_view, 4> kShiftMarks = {">>", ">>", ">>", ">"};
constexpr std::array<std::string_view, 8> kLenTexts = {"0", "1", "64", "2048", "1048576", "1048577", "+9", ""};
constexpr std::array<std::string_view, 9> kRepeats = {"1/0", "0/4", "3/8",  "65537/16", "4",
                                                      "x/1", "2/",  "1/+2", "70000/4"};
constexpr std::string_view kPutIn = ".@&>*#^/:+u ";
constexpr std::array<std::string_view, 4> kSeparators = {",", ", ", ",,", " ,\xc2\xa0"};
constexpr std::array<std::string_view, 4> kPads = {" ", "\xe3\x80\x80", "\t", ""};
constexpr std::array<std::string_view, 6> kHashes = {"AbC",
                                                     "dead",
                                                     "0123ABcd",
                                                     "",
                                                     "\xc3\x89"
                                                     "9f",
                                                     "x:y"};

std::string follow_text() {
  const u32 kind = r(4);
  std::string f;
  if (kind == 3) {
    f += "heap@";
    if (r(6) != 0) f += "u";
    f += kNumbers[r(11)];
    f += "&";
    f += kNumbers[r(11)];
    f += kShiftMarks[r(4)];
    f += kShifts[r(7)];
    f += "&";
    f += kNumbers[r(11)];
  } else {
    const std::string_view target = kind == 2 ? std::string_view("slot") : kViews[r(12)];
    f += target;
    f += "@";
    f += kViews[r(12)];
    f += ".";
    f += kNumbers[r(11)];
    if (r(3) == 0) {
      f += ">>";
      f += kShifts[r(7)];
    }
    if (r(3) == 0) {
      f += "&";
      f += kNumbers[r(11)];
    }
  }
  if (r(3) == 0) {
    f += "*";
    f += kNumbers[r(11)];
  }
  if (r(3) == 0) {
    f += "#";
    f += kLenTexts[r(8)];
  }
  if (r(4) == 0) {
    f += "^";
    f += kRepeats[r(9)];
  }
  if (r(8) == 0) {
    const usize at = r(static_cast<u32>(f.size()) + 1);
    const char c = kPutIn[r(static_cast<u32>(kPutIn.size()))];
    f.insert(f.begin() + static_cast<std::ptrdiff_t>(at), c);
  }
  return f;
}

std::pair<std::string, bool> bytes_text() {
  const u32 entries = r(4);
  std::string s;
  for (u32 e = 0; e < entries; ++e) {
    if (e > 0) s += kSeparators[r(4)];
    s += kPads[r(4)];
    s += kHashes[r(6)];
    const u32 follows = r(4);
    for (u32 k = 0; k < follows; ++k) {
      s += ":";
      s += follow_text();
    }
    if (r(4) == 0) s += "\xe2\x80\xa8";
  }
  const bool lone = r(16) == 0;
  return {s, lone};
}

// Control characters and backslashes as `\xNN`.
std::string escape(std::string_view s) {
  std::string out;
  for (const char c : s) {
    if (static_cast<u8>(c) < 0x20 || c == '\\') {
      out += std::format("\\x{:02x}", static_cast<u8>(c));
    } else {
      out += c;
    }
  }
  return out;
}

void reset() {
  cd::forget_diagnostics_for_tests();
  cd::forget_for_tests();
  g_files.clear();
  g_now = false;
  g_presented = 0;
  g_next_id = 100;
  g_next_list = 300;
  g_last_foot.reset();
  g_host_on = true;
  g_copy.reset();
  g_thread_lines.clear();
}

void parse_cases(u64 n) {
  g_mix.s = 0xd0e5'0001;
  print("parse cases");
  for (u64 k = 0; k < (n + 1) / 2; ++k) {
    const auto [text, lone] = bytes_text();
    print(std::format("parse {} lone {} {}", k, lone ? 1 : 0, escape(text)));
    reset();
    // The child's std::env::var: no value (none set, or a lone surrogate after it) reads as empty.
    const std::string read = lone ? std::string() : text;
    for (const cp::BytesWanted& w : cd::parse_bytes(read)) {
      print(std::format(" entry {} follows {}", escape(w.hash), w.follows.size()));
      for (const cp::Follow& f : w.follows) {
        const std::string pick =
            f.pick ? std::format("u{} {} {} {}", f.pick->user, f.pick->slot_mask, f.pick->shift, f.pick->element_mask)
                   : std::string("none");
        print(std::format("  {} {} word {} shift {} mask {} scale {} len {} count {} stride {} pick {}",
                          escape(f.target), escape(f.source), f.word, f.shift, f.mask, f.scale, f.len, f.count,
                          f.stride, pick));
      }
    }
  }
}

// Rust's Display and Debug of f32 (the lines print both): edges, random bits, values of a middle range, halves.
void f32_cases(u64 n) {
  print("f32 values");
  g_mix.s = 0xd0e5'0004;
  const auto say_f32 = [](u32 bits) {
    const f32 v = std::bit_cast<f32>(bits);
    print(std::format("f32 {:08x} {} {}", bits, cd::f32_display(v), cd::f32_debug(v)));
  };
  for (const u32 bits : kF32Edges) say_f32(bits);
  for (u64 k = 0; k < n * 8; ++k) {
    const u32 kind = r(3);
    u32 bits = 0;
    if (kind == 0) {
      const u32 hi = r(65536);
      const u32 lo = r(65536);
      bits = (hi << 16) | lo;
    } else if (kind == 1) {
      const u32 sign = r(2);
      const u32 exp = 100 + r(56);
      const u32 hi = r(1 << 12);
      const u32 lo = r(1 << 11);
      bits = (sign << 31) | (exp << 23) | (hi << 11) | lo;
    } else {
      const auto h = static_cast<u16>(r(65536));
      bits = std::bit_cast<u32>(cd::half(h));
    }
    say_f32(bits);
  }
}

FakeResource* desc_target(FakeResource* t, i32 format, u32 samples, i32 dimension, u64 width, u32 height) {
  D3D12_RESOURCE_DESC d{};
  d.Dimension = static_cast<D3D12_RESOURCE_DIMENSION>(dimension);
  d.Width = width;
  d.Height = height;
  d.DepthOrArraySize = 1;
  d.MipLevels = 1;
  d.Format = static_cast<DXGI_FORMAT>(format);
  d.SampleDesc = DXGI_SAMPLE_DESC{samples, 0};
  t->desc = d;
  return t;
}

void thread_lines() {
  std::ranges::sort(g_thread_lines);
  for (const std::string& l : g_thread_lines) print(std::format(" thread {}", l));
  g_thread_lines.clear();
}

void run_cases(u64 n, bool all) {
  print(std::format("run all={}", all ? 1 : 0));
  reset();
  g_all = all;
  g_bytes_env = std::string(kBytesSwitch);
  g_mix.s = 0xd0e5'0002 + (all ? 1 : 0);
  g_device = reinterpret_cast<ID3D12Device*>(new FakeList{7, {}});
  // The draws' list (never dropped), the texture of the cells' probes, the host buffers of the views.
  auto* const list = new FakeHostList{new FakeList{9, {}}};
  const auto* const host_list = reinterpret_cast<const gpu::list::HostList*>(list);
  auto* const commands = reinterpret_cast<ID3D12GraphicsCommandList*>(list->list);
  FakeResource* const cell_texture = make(2, 0, D3D12_RESOURCE_DESC{});
  std::array<FakeResource*, 3> sources{};
  for (usize i = 0; i < sources.size(); ++i) {
    D3D12_RESOURCE_DESC d{};
    d.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    d.Width = kSourceWidths[i];
    sources[i] = make(50 + i, static_cast<usize>(kSourceWidths[i]), d);
    for (usize k = 0; k < sources[i]->size; ++k) sources[i]->bytes[k] = title_byte(k);
  }

  std::vector<u64> slots;
  std::map<std::string, std::string> seen;
  for (u64 c = 0; c < n; ++c) {
    print(std::format("case {}", c));
    g_host_on = r(8) != 0;
    print(std::format(" host {}", g_host_on ? 1 : 0));
    const u32 steps = 4 + r(16);
    for (u32 s = 0; s < steps; ++s) {
      const u32 what = r(26);
      if (what <= 2) {
        const u32 k = r(8);
        if (k == 0) {
          g_presented = r(40);
        } else {
          g_presented += k % 3;
        }
        print(std::format(" presented {}", g_presented));
      } else if (what <= 4) {
        // The key, and on into the frames it captures (or not yet).
        const u64 on = r(4);
        print(std::format(" key, on {}", on));
        cp::key();
        g_presented += on;
      } else if (what == 5) {
        print(" now file");
        g_now = true;
      } else if (what <= 8) {
        const u32 k = r(6);
        const usize resource = k == 0 ? 0 : usize{0x1000} * k;
        const u32 copy = r(4);
        if (copy == 0) {
          g_copy.reset();
          print(std::format(" note {:#x} copy none", resource));
        } else {
          const i32 format = kTargetFormats[r(16)];
          const u32 samples = r(8) == 0 ? 4 : 1;
          const i32 dimension = r(8) == 0 ? kDimensions[r(3)] : 3;
          const u64 width = kWidths[r(7)];
          const u32 height = kHeights[r(7)];
          const u16 mips = r(4) == 0 ? 2 : 1;
          const u16 depth = r(4) == 0 ? 6 : 1;
          print(std::format(" note {:#x} copy f{} s{} d{} {}x{} m{} a{}", resource, format, samples, dimension, width,
                            height, mips, depth));
          D3D12_RESOURCE_DESC d{};
          d.Dimension = static_cast<D3D12_RESOURCE_DIMENSION>(dimension);
          d.Width = width;
          d.Height = height;
          d.DepthOrArraySize = depth;
          d.MipLevels = mips;
          d.Format = static_cast<DXGI_FORMAT>(format);
          d.SampleDesc = DXGI_SAMPLE_DESC{samples, 0};
          g_copy = d;
        }
        cp::note_target(reinterpret_cast<gpu::object::This>(resource));
      } else if (what <= 10) {
        const u32 f = r(4);
        const u64 frame = f == 0 ? g_presented + 3 : g_presented;
        print(std::format(" dump {}", frame));
        cp::dump_targets(frame);
        thread_lines();
        slots.clear();
      } else if (what <= 13) {
        const i32 format = kCellFormats[r(9)];
        const u32 samples = r(8) == 0 ? 2 : 1;
        const i32 dimension = r(10) == 0 ? kDimensions[r(3)] : 3;
        const u64 width = kWidths[r(7)];
        const u32 height = kHeights[r(7)];
        print(std::format(" cells f{} s{} d{} {}x{}", format, samples, dimension, width, height));
        desc_target(cell_texture, format, samples, dimension, width, height);
        const std::optional<u64> got = cp::probe_cells(commands, cell_texture);
        print(got ? std::format("  -> Some({})", *got) : std::string("  -> None"));
        if (got) slots.push_back(*got);
      } else if (what <= 15) {
        if (slots.empty()) {
          print(" cells_of_draw none");
        } else {
          const u64 op = r(50);
          const usize target = kTargets[r(3)];
          const u64 before = slots[r(static_cast<u32>(slots.size()))];
          const u64 after = slots[r(static_cast<u32>(slots.size()))];
          print(std::format(" cells_of_draw {} {:#x} {} {}", op, target, before, after));
          cp::cells_of_draw(op, target, before, after);
        }
      } else if (what <= 18) {
        const u64 op = r(60);
        const std::string_view stage = kStages[r(3)];
        const u32 count = r(3);
        std::vector<std::string> notes;
        for (u32 k = 0; k < count; ++k) notes.emplace_back(kNotes[r(3)]);
        const u32 n_views = r(5);
        std::vector<cp::ByteView> views;
        for (u32 k = 0; k < n_views; ++k) {
          const std::string_view label = kLabels[r(4)];
          const u64 len = kLens[r(8)];
          const std::string_view note = kViewNotes[r(3)];
          const u32 h = r(4);
          u64 at = 0x40;
          std::expected<cp::ByteView::Host, std::string> host = std::unexpected(std::string());
          if (h == 0) {
            host = std::unexpected(std::format("not on the host ({})", op));
          } else {
            const u32 b = r(3);
            const u64 offset = kOffsets[r(6)];
            const std::string_view what_text = kWhats[r(3)];
            const u64 held = kHeld[r(5)];
            at = offset;
            host = cp::ByteView::Host{sources[b], offset, std::string(what_text), held};
          }
          const u32 a = r(4);
          u64 address = 0;
          if (a == 1) {
            address = at;
          } else if (a >= 2) {
            address = 0x10000 + 4 * u64{r(64)};
          }
          views.push_back(cp::ByteView{std::string(label), address, len, std::string(note), std::move(host)});
        }
        print(std::format(" bytes op {} stage {} notes {} views {}", op, stage, count, n_views));
        cp::draw_bytes(host_list, op, std::string(stage), std::move(notes), std::move(views));
      } else if (what == 19) {
        const u32 which = r(2);
        if (r(4) != 0) {
          print(" flood none");
        } else if (which == 0) {
          desc_target(cell_texture, 28, 1, D3D12_RESOURCE_DIMENSION_TEXTURE2D, 1920, 1080);
          g_quiet = true;
          g_quiet_hash = 0xcbf2'9ce4'8422'2325ull;
          u64 some = 0;
          std::optional<u64> last;
          for (u32 k = 0; k < 21846; ++k) {
            if (const std::optional<u64> b = cp::probe_cells(commands, cell_texture)) {
              some += 1;
              last = b;
            }
          }
          g_quiet = false;
          print(std::format(" flood cells {} last {} hash {:016x}", some,
                            last ? std::format("Some({})", *last) : std::string("None"), g_quiet_hash));
          if (last) slots.push_back(*last);
        } else {
          std::vector<cp::ByteView> views;
          for (u32 k = 0; k < 4100; ++k) {
            views.push_back(cp::ByteView{"flood", 0x40, 4, "", cp::ByteView::Host{sources[0], 0, "flood", 4096}});
          }
          g_quiet = true;
          g_quiet_hash = 0xcbf2'9ce4'8422'2325ull;
          cp::draw_bytes(host_list, 999, "flood", {}, std::move(views));
          g_quiet = false;
          print(std::format(" flood bytes hash {:016x}", g_quiet_hash));
        }
      } else if (what == 20) {
        const std::vector<cp::BytesWanted>* w = cp::bytes_wanted();
        print(std::format(" wanted {}", w == nullptr ? std::string("none") : std::to_string(w->size())));
      } else if (what == 21) {
        const u32 b = r(3);
        const u32 at = r(static_cast<u32>(kSourceWidths[b]));
        sources[b]->bytes[at] ^= 0x5a;
        print(std::format(" flip r{} {:#x}", 50 + b, at));
      } else if (what <= 23) {
        const u32 pick = r(3);
        const u32 format = pick == 0 ? r(120) : kFootFormats[r(38)];
        const usize w = r(6);
        const usize h = r(6);
        const usize pitch = w * 16 + 4 * usize{r(3)};
        std::vector<u8> rows(pitch * h);
        fill(rows);
        print(std::format(" to_rgba f{} {}x{} p{}", format, w, h, pitch));
        const std::optional<std::vector<u8>> o = cd::to_rgba(format, w, h, pitch, rows);
        if (!o) {
          print("  -> none");
        } else {
          std::string shown;
          if (o->size() <= 64) {
            for (const u8 b : *o) shown += std::format("{:02x}", b);
          }
          print(std::format("  -> {} bytes hash {:016x} {}", o->size(), fnv(*o), shown));
        }
      } else if (what == 24) {
        const u64 frame = g_presented + r(4);
        const bool l = cp::listed(frame);
        print(std::format(" listed {} {}", frame, l ? 1 : 0));
      } else {
        g_host_on = r(8) != 0;
        print(std::format(" host {}", g_host_on ? 1 : 0));
      }
    }
    print(std::format(" now file {}", g_now ? 1 : 0));
    say_files(seen);
  }
}

int cases(u64 n) {
  const cp::CaptureCalls saved = cp::capture_calls();
  cp::set_capture_calls(stand_ins());
  cd::set_diagnostics(true);
  parse_cases(n);
  f32_cases(n);
  run_cases(n, true);
  run_cases(n, false);
  reset();
  cd::set_diagnostics(std::nullopt);
  cp::set_capture_calls(saved);
  return 0;
}

}  // namespace

// The mode of this file; -1 where `argv[1]` is not it.
int gpu_capture_dumps_run(int argc, char** argv) {
  if (argc >= 3 && std::strcmp(argv[1], "gpu-capture-dumps") == 0) return cases(std::strtoull(argv[2], nullptr, 10));
  return -1;
}
