// capture.rs's diagnostics, second part (gpu/capture.h): what refdiff_gpu_capture_dumps does not reach. Off (a release
// build's default) the target dumps, cells and bytes ask nothing and keep nothing; entries that are not there (no
// host, Host::execute not ported) make a dump do nothing; LARP_DUMP_DRAW_BYTES is read once and only asked for in a
// dumped frame; a probe of the cells whose barriers are not given keeps its slot, and the slots run out; the bytes
// file's lines for a view the same, cut, different or not read; Rust's Display and Debug of f32 at their edges;
// half and small_float; and capture.rs's own packed_bgr_tests. The rest against the Rust is the refdiff's. The table
// and the switches are put back.
#include <bit>
#include <cmath>
#include <format>
#include <limits>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include "check.h"
#include "larp/gpu/capture.h"
#include "larp/gpu/resource.h"

using namespace larp;
namespace cp = larp::gpu::capture;
namespace cd = larp::gpu::capture::detail;

#define CK(...) CHECK((__VA_ARGS__))

namespace {

// A resource: COM-shaped (a host copy releases its texture, the dumps their buffers), never freed.
class Res final : public ID3D12Resource {
 public:
  explicit Res(const D3D12_RESOURCE_DESC& d, usize size = 0) : desc(d), bytes(size, 0) {}
  HRESULT STDMETHODCALLTYPE QueryInterface(REFIID, void** out) override {
    *out = nullptr;
    return E_NOINTERFACE;
  }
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

  D3D12_RESOURCE_DESC desc;
  std::vector<u8> bytes;
  ULONG refs = 1;
};

D3D12_RESOURCE_DESC texture_desc(DXGI_FORMAT format, u64 width, u32 height) {
  D3D12_RESOURCE_DESC d{};
  d.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
  d.Width = width;
  d.Height = height;
  d.DepthOrArraySize = 1;
  d.MipLevels = 1;
  d.Format = format;
  d.SampleDesc.Count = 1;
  return d;
}

// The stand-ins' state.
bool g_dump_targets = false;
std::optional<std::string> g_bytes_switch;
int g_switch_reads = 0;
u64 g_presented = 0;
bool g_host = true;
std::vector<std::string> g_seen;
std::vector<std::string> g_logged;
std::map<std::string, std::string> g_files;
int g_device = 0;
int g_list = 0;
// What read_title answers: the bytes at an address are its low byte plus their place.
bool g_title_ok = true;

std::optional<std::string> env(std::string_view name) {
  if (name == "LARP_CAPTURE") return std::string("C:\\cap");
  if (name == "LARP_CAPTURE_FRAMES") return std::string("5");
  if (name == "LARP_DUMP_DRAW_BYTES") {
    ++g_switch_reads;
    return g_bytes_switch;
  }
  return std::nullopt;
}
struct Open {
  std::string path;
};

cp::CaptureCalls stand_ins() {
  cp::CaptureCalls c;
  c.env = &env;
  c.switch_on = [](std::string_view name) { return name == "LARP_DUMP_TARGETS" && g_dump_targets; };
  c.presented = [] { return g_presented; };
  c.remove_file = [](std::string_view) { return false; };
  c.write_file = [](std::string_view path, std::span<const u8> bytes) -> std::optional<std::string> {
    g_files[std::string(path)].assign(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    return std::nullopt;
  };
  c.spawn = [](std::string_view, std::function<void()> work) -> std::optional<std::string> {
    work();
    return std::nullopt;
  };
  c.log = [](Level, std::string_view text) { g_logged.emplace_back(text); };
  c.get_desc = [](ID3D12Resource* r) {
    g_seen.emplace_back("desc");
    return static_cast<Res*>(r)->desc;
  };
  c.copyable_footprints = [](ID3D12Device*, const D3D12_RESOURCE_DESC& d, u32 sub,
                             D3D12_PLACED_SUBRESOURCE_FOOTPRINT& footprint, u64& total) {
    g_seen.push_back(std::format("footprints {}", sub));
    footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT{0, {d.Format, 2, 2, 1, 16}};
    total = 32;
  };
  c.create_committed = [](ID3D12Device*, const D3D12_HEAP_PROPERTIES&, D3D12_HEAP_FLAGS, const D3D12_RESOURCE_DESC& d,
                          D3D12_RESOURCE_STATES, ID3D12Resource** out) -> HRESULT {
    g_seen.push_back(std::format("create {}", d.Width));
    // The cells' buffer (512 MiB) is not made here: its slots are counted without it being read.
    *out = new Res(d, d.Width > (u64{1} << 24) ? 0 : static_cast<usize>(d.Width));
    return S_OK;
  };
  c.committed = [](const D3D12_HEAP_PROPERTIES&, ID3D12Resource*) { g_seen.emplace_back("committed"); };
  c.copy_texture_region = [](ID3D12GraphicsCommandList*, const D3D12_TEXTURE_COPY_LOCATION& to,
                             const D3D12_TEXTURE_COPY_LOCATION&) {
    g_seen.emplace_back("copy");
    // The texture's rows: 2x2 of red, green, blue, white.
    static constexpr u8 kRows[] = {255, 0, 0,   9, 0,   255, 0,   9, 0, 0, 0, 0, 0, 0, 0, 0,
                                   0,   0, 255, 9, 255, 255, 255, 9, 0, 0, 0, 0, 0, 0, 0, 0};
    std::ranges::copy(kRows, static_cast<Res*>(to.pResource)->bytes.begin());
  };
  c.copy_texture_box = [](ID3D12GraphicsCommandList*, const D3D12_TEXTURE_COPY_LOCATION&,
                          const D3D12_TEXTURE_COPY_LOCATION&, const D3D12_BOX&) { g_seen.emplace_back("box"); };
  c.map = [](ID3D12Resource* r, void** data) -> HRESULT {
    g_seen.emplace_back("map");
    *data = static_cast<Res*>(r)->bytes.data();
    return S_OK;
  };
  c.unmap = [](ID3D12Resource*) { g_seen.emplace_back("unmap"); };
  c.create_file = [](std::string_view path) -> void* {
    g_files[std::string(path)].clear();
    return new Open{std::string(path)};
  };
  c.append_file = [](void* file, std::string_view text) { g_files[static_cast<Open*>(file)->path] += text; };
  c.close_file = [](void* file) { delete static_cast<Open*>(file); };
  c.host_device = []() -> ID3D12Device* {
    g_seen.emplace_back("host");
    return g_host ? reinterpret_cast<ID3D12Device*>(&g_device) : nullptr;
  };
  c.new_list = []() -> gpu::list::HostList* {
    g_seen.emplace_back("new list");
    return reinterpret_cast<gpu::list::HostList*>(&g_list);
  };
  c.list_commands = [](const gpu::list::HostList*) { return reinterpret_cast<ID3D12GraphicsCommandList*>(&g_list); };
  c.close_list = [](const gpu::list::HostList*) { g_seen.emplace_back("close"); };
  c.drop_list = [](gpu::list::HostList*) { g_seen.emplace_back("drop"); };
  c.read_title = [](u64 at, std::span<u8> out) {
    g_seen.emplace_back("title");
    for (usize i = 0; i < out.size(); ++i) out[i] = static_cast<u8>(at + i);
    return g_title_ok;
  };
  c.host_copy = [](gpu::object::This) -> std::shared_ptr<gpu::resource::HostTexture> {
    g_seen.emplace_back("host copy");
    return gpu::resource::detail::texture_for_tests(new Res(texture_desc(DXGI_FORMAT_R8G8B8A8_UNORM, 1920, 1080)), 0,
                                                    std::nullopt);
  };
  c.bracket = [](const gpu::resource::HostTexture&, u32) {
    g_seen.emplace_back("bracket");
    return std::pair<std::vector<gpu::barriers::Texture>, std::vector<gpu::barriers::Texture>>{};
  };
  c.read_first = [](ID3D12Resource*, u32, bool) -> std::optional<std::array<gpu::barriers::Texture, 2>> {
    g_seen.emplace_back("read first");
    return std::nullopt;
  };
  c.record_textures = [](ID3D12GraphicsCommandList*, std::span<const gpu::barriers::Texture>) {
    g_seen.emplace_back("barriers");
  };
  c.wait_dump = [](const gpu::list::HostList*) { g_seen.emplace_back("wait"); };
  c.copy_buffer_region = [](ID3D12GraphicsCommandList*, ID3D12Resource* to, u64 to_offset, ID3D12Resource* from,
                            u64 from_offset, u64 n) {
    g_seen.emplace_back("copy buffer");
    std::copy_n(static_cast<Res*>(from)->bytes.begin() + static_cast<std::ptrdiff_t>(from_offset), n,
                static_cast<Res*>(to)->bytes.begin() + static_cast<std::ptrdiff_t>(to_offset));
  };
  // execute is left null: the real one is not there (Host::execute, host-17) until a test sets it.
  return c;
}

void afresh() {
  cd::forget_diagnostics_for_tests();
  cd::forget_for_tests();
  g_dump_targets = false;
  g_bytes_switch.reset();
  g_switch_reads = 0;
  g_presented = 0;
  g_host = true;
  g_title_ok = true;
  g_seen.clear();
  g_logged.clear();
  g_files.clear();
}

void put_back(const cp::CaptureCalls& saved) {
  cd::forget_diagnostics_for_tests();
  cd::forget_for_tests();
  cd::set_diagnostics(std::nullopt);
  cp::set_capture_calls(saved);
}

auto* const kTitleTexture = reinterpret_cast<gpu::object::This>(usize{0x1000});

}  // namespace

TEST(gpu_capture_dumps_off_keeps_nothing) {
  const cp::CaptureCalls saved = cp::capture_calls();
  cp::set_capture_calls(stand_ins());
  afresh();
  cd::set_diagnostics(false);
  // Frame 5 is listed and LARP_DUMP_TARGETS on: on, every one of these would ask or keep something.
  g_dump_targets = true;
  g_bytes_switch = "abc:s1+8@root3.2";
  g_presented = 4;
  cp::note_target(kTitleTexture);
  Res target(texture_desc(DXGI_FORMAT_R8G8B8A8_UNORM, 1920, 1080));
  CK(!cp::probe_cells(reinterpret_cast<ID3D12GraphicsCommandList*>(&g_list), &target));
  cp::cells_of_draw(1, 0x2000, 0, 0);
  Res buffer(D3D12_RESOURCE_DESC{}, 64);
  std::vector<cp::ByteView> views;
  views.push_back(cp::ByteView{"s1+8 srv", 0x40, 16, "", cp::ByteView::Host{&buffer, 0, "buffer", 64}});
  cp::draw_bytes(reinterpret_cast<gpu::list::HostList*>(&g_list), 1, "abc", {}, std::move(views));
  CK(cp::bytes_wanted() == nullptr);
  cp::dump_targets(5);
  CK(g_seen.empty() && g_logged.empty() && g_files.empty() && g_switch_reads == 0);
  put_back(saved);
}

TEST(gpu_capture_dumps_entries_not_there) {
  const cp::CaptureCalls saved = cp::capture_calls();
  cp::set_capture_calls(stand_ins());
  afresh();
  cd::set_diagnostics(true);
  g_dump_targets = true;
  g_presented = 4;
  cp::note_target(kTitleTexture);
  // A title texture already noted is not asked for again; a null one is not asked for.
  cp::note_target(kTitleTexture);
  cp::note_target(nullptr);
  CK(g_seen == std::vector<std::string>{"host copy"});
  // No host: the targets are let go, nothing else is asked.
  g_seen.clear();
  g_host = false;
  cp::dump_targets(5);
  CK(g_seen == std::vector<std::string>{"host"});
  // A host but no Host::execute (the real table's until host-17): the target is not dumped, no list made.
  g_seen.clear();
  g_host = true;
  cp::note_target(kTitleTexture);
  cp::dump_targets(5);
  CK(g_seen == std::vector<std::string>{"host copy", "host", "desc"} && g_files.empty());
  put_back(saved);
}

TEST(gpu_capture_dumps_a_target) {
  const cp::CaptureCalls saved = cp::capture_calls();
  cp::CaptureCalls calls = stand_ins();
  calls.execute = [](const gpu::list::HostList*) { g_seen.emplace_back("execute"); };
  cp::set_capture_calls(calls);
  afresh();
  cd::set_diagnostics(true);
  g_dump_targets = true;
  g_presented = 4;
  cp::note_target(kTitleTexture);
  cp::dump_targets(5);
  CK(g_seen == std::vector<std::string>{"host copy", "host", "desc", "new list", "bracket", "barriers", "desc",
                                        "footprints 0", "create 32", "committed", "copy", "barriers", "close",
                                        "execute", "map", "unmap", "drop"});
  // Half size: one pixel, the first.
  const std::string& png = g_files["C:\\cap\\frame-5-00-0x1000-1920x1080-f28.png"];
  // Signature, IHDR, IDAT (a zlib stream of one stored block of 4 bytes), IEND.
  CK(png.size() == 8 + 25 + (12 + 2 + 5 + 4 + 4) + 12);
  CK(png.find(std::string("\x00\xff\x00\x00", 4)) != std::string::npos);
  put_back(saved);
}

TEST(gpu_capture_dumps_bytes_switch_read_once) {
  const cp::CaptureCalls saved = cp::capture_calls();
  cp::set_capture_calls(stand_ins());
  afresh();
  cd::set_diagnostics(true);
  g_bytes_switch = "AbC:s1+8@root3.2:bad, dead";
  // Not a dumped frame: read, kept, none given.
  g_presented = 0;
  CK(cp::bytes_wanted() == nullptr && g_switch_reads == 1);
  CK(g_logged.size() == 2 && g_logged[0].ends_with("entry=AbC:s1+8@root3.2:bad follow=bad") &&
     g_logged[1].ends_with("programs=2"));
  // Frame 5, listed (LARP_CAPTURE_FRAMES), its targets dumped: given, not read again.
  g_dump_targets = true;
  g_presented = 4;
  const std::vector<cp::BytesWanted>* wanted = cp::bytes_wanted();
  CK(wanted != nullptr && wanted->size() == 2 && (*wanted)[0].hash == "abc" && (*wanted)[1].hash == "dead" &&
     g_switch_reads == 1);
  // LARP_DUMP_TARGETS off: a listed frame is not dumped (not asked for on demand).
  cd::forget_dumps_for_tests();
  g_dump_targets = false;
  CK(cp::bytes_wanted() == nullptr && g_switch_reads == 2);
  // Unset: nothing, ever.
  cd::forget_dumps_for_tests();
  g_bytes_switch.reset();
  g_dump_targets = true;
  CK(cp::bytes_wanted() == nullptr);
  put_back(saved);
}

TEST(gpu_capture_dumps_parse_bytes) {
  const cp::CaptureCalls saved = cp::capture_calls();
  cp::set_capture_calls(stand_ins());
  afresh();
  const std::vector<cp::BytesWanted> w = cd::parse_bytes(
      " AbC:s1+8@root3.2>>4&255*16#32^3/8:heap@u5&1023>>10&4095*16:slot@s0+4.1#2000000^70000/4,,"
      "x:s1+8@root3.x:heap@u5&1023>>10&4095^2/4:u8@s1+8.1>>32:root3@u8.+1&+7\t");
  CK(w.size() == 2 && w[0].hash == "abc" && w[0].follows.size() == 3 && w[1].hash == "x" && w[1].follows.size() == 1);
  const cp::Follow& a = w[0].follows[0];
  CK(a.target == "s1+8" && a.source == "root3" && a.word == 2 && a.shift == 4 && a.mask == 255 && a.scale == 16 &&
     a.len == 32 && a.count == 3 && a.stride == 8 && !a.pick);
  const cp::Follow& h = w[0].follows[1];
  CK(h.target == "heap" && h.source == "u5" && h.word == 0 && h.mask == 0xffff'ffff && h.scale == 16 && h.len == 64 &&
     h.count == 1 && h.pick && h.pick->user == 5 && h.pick->slot_mask == 1023 && h.pick->shift == 10 &&
     h.pick->element_mask == 4095);
  // Lengths and repeats cut to their most.
  const cp::Follow& s = w[0].follows[2];
  CK(s.target == "slot" && s.len == cp::kFollowMost && s.count == cp::kFollowElements && s.stride == 4);
  const cp::Follow& p = w[1].follows[0];
  CK(p.target == "root3" && p.source == "u8" && p.word == 1 && p.mask == 7);
  // Left out, each said: a word not a number, a heap pick repeated, a shift past 31.
  CK(g_logged.size() == 4 && g_logged[0].ends_with("follow=s1+8@root3.x") &&
     g_logged[1].ends_with("follow=heap@u5&1023>>10&4095^2/4") && g_logged[2].ends_with("follow=u8@s1+8.1>>32") &&
     g_logged[3].ends_with("programs=2"));
  g_logged.clear();
  CK(cd::parse_bytes(" ,\xe3\x80\x80, ").empty() && g_logged.empty());
  put_back(saved);
}

TEST(gpu_capture_dumps_bytes_file) {
  const cp::CaptureCalls saved = cp::capture_calls();
  cp::CaptureCalls calls = stand_ins();
  calls.execute = [](const gpu::list::HostList*) {};
  cp::set_capture_calls(calls);
  afresh();
  cd::set_diagnostics(true);
  // A host buffer whose bytes are those of title memory at 0x40 (read_title's), one changed at 0x4a.
  Res buffer(D3D12_RESOURCE_DESC{D3D12_RESOURCE_DIMENSION_BUFFER, 0, 0x20}, 0x20);
  for (usize i = 0; i < 0x20; ++i) buffer.bytes[i] = static_cast<u8>(0x40 + i);
  buffer.bytes[0xa] = 0;
  g_presented = 6;
  std::vector<cp::ByteView> views;
  views.push_back(cp::ByteView{"s1+8 srv", 0x40, 8, "", cp::ByteView::Host{&buffer, 0, "buffer", 64}});
  views.push_back(cp::ByteView{"root3 cbv", 0x50, 32, "cbv", cp::ByteView::Host{&buffer, 0x10, "buffer", 64}});
  views.push_back(cp::ByteView{"u8 uav", 0x40, 16, "", cp::ByteView::Host{&buffer, 0, "buffer", 16}});
  views.push_back(cp::ByteView{"u9 uav", 0, 6, "", std::unexpected(std::string("no host copy"))});
  views.push_back(cp::ByteView{"u10 uav", 0x40, 4, "", cp::ByteView::Host{&buffer, 0x40, "buffer", 64}});
  cp::draw_bytes(reinterpret_cast<gpu::list::HostList*>(&g_list), 3, "abc", {"a note"}, std::move(views));
  cp::dump_targets(7);
  const std::string& text = g_files["C:\\cap\\frame-7-bytes.txt"];
  const usize body = text.find("\nop 3");
  CK(body != std::string::npos);
  CK(text.substr(body + 1) ==
     "op 3 stage abc\n"
     "  a note\n"
     "  s1+8 srv 0x40 8 bytes host buffer+0x0: same\n"
     "    both  43424140 47464544\n"
     "  root3 cbv 0x50 32 bytes (cbv) host buffer+0x10: same (host cut at the end of what it holds)\n"
     "    both  53525150 57565554 5b5a5958 5f5e5d5c 63626160 67666564 6b6a6968 6f6e6d6c\n"
     "  u8 uav 0x40 16 bytes host buffer+0x0: DIFFERS (1 of 16 bytes)\n"
     "    title 43424140 47464544 4b4a4948 4f4e4d4c\n"
     "    host  43424140 47464544 4b004948 4f4e4d4c\n"
     "  u9 uav 0x0 6 bytes host not read: no host copy; title unreadable\n"
     "  u10 uav 0x40 4 bytes host not read: buffer: offset 0x40 past its end (0x20), or nothing held there; title "
     "read\n"
     "    title 43424140\n");
  put_back(saved);
}

TEST(gpu_capture_dumps_cells_slots) {
  const cp::CaptureCalls saved = cp::capture_calls();
  cp::set_capture_calls(stand_ins());
  afresh();
  cd::set_diagnostics(true);
  g_dump_targets = true;
  g_presented = 4;
  Res target(texture_desc(DXGI_FORMAT_R8G8B8A8_UNORM, 1920, 1080));
  auto* const list = reinterpret_cast<ID3D12GraphicsCommandList*>(&g_list);
  // Barriers not given: no copies, but the grid's slots are handed out all the same (the Rust's order).
  CK(!cp::probe_cells(list, &target));
  CK(g_seen == std::vector<std::string>{"desc", "host", "create 536870912", "committed", "read first"});
  u64 given = 0;
  for (int i = 0; i < 21846; ++i) given += cp::probe_cells(list, &target) ? 1 : 0;
  // 2^20 slots of 48: 21845 grids, the first included; then none.
  CK(given == 0 && std::ranges::count(g_seen, std::string("read first")) == 21845);
  // A target of another format, or under 64 pixels: not read.
  g_seen.clear();
  Res narrow(texture_desc(DXGI_FORMAT_R8G8B8A8_UNORM, 63, 1080));
  Res other(texture_desc(DXGI_FORMAT_R16G16B16A16_FLOAT, 1920, 1080));
  CK(!cp::probe_cells(list, &narrow) && !cp::probe_cells(list, &other));
  CK(g_seen == std::vector<std::string>{"desc", "desc"});
  put_back(saved);
}

TEST(gpu_capture_dumps_f32_text) {
  const auto both = [](f32 v, std::string_view display, std::string_view debug) {
    return cd::f32_display(v) == display && cd::f32_debug(v) == debug;
  };
  CK(both(0.0f, "0", "0.0") && both(-0.0f, "-0", "-0.0") && both(1.0f, "1", "1.0") && both(0.1f, "0.1", "0.1"));
  CK(both(1e-7f, "0.0000001", "1e-7") && both(1e16f, "10000000000000000", "1e16"));
  CK(both(1.5e-5f, "0.000015", "1.5e-5") && both(1e-4f, "0.0001", "0.0001") && both(65504.0f, "65504", "65504.0"));
  CK(both(std::numeric_limits<f32>::max(), "340282350000000000000000000000000000000", "3.4028235e38"));
  CK(both(std::numeric_limits<f32>::denorm_min(), "0.000000000000000000000000000000000000000000001", "1e-45"));
  // Halfway between two shortest: the upper one, as Rust's.
  CK(both(3.48828125f, "3.4882813", "3.4882813") && both(-3.48828125f, "-3.4882813", "-3.4882813"));
  const f32 inf = std::numeric_limits<f32>::infinity();
  CK(both(std::nanf(""), "NaN", "NaN") && both(inf, "inf", "inf") && both(-inf, "-inf", "-inf"));
}

TEST(gpu_capture_dumps_half_and_small_float) {
  CK(cd::half(0x3c00) == 1.0f && cd::half(0xc000) == -2.0f && cd::half(0x0001) == std::ldexp(1.0f, -24));
  CK(cd::half(0x7bff) == 65504.0f && std::isinf(cd::half(0x7c00)) && std::isnan(cd::half(0x7e00)));
  CK(cd::half(0x8000) == 0.0f && std::signbit(cd::half(0x8000)));
  CK(cd::small_float(15 << 6, 6) == 1.0f && cd::small_float((16 << 6) | 32, 6) == 3.0f);
  CK(cd::small_float(1, 6) == std::ldexp(1.0f, -20) && cd::small_float(1, 5) == std::ldexp(1.0f, -19));
  CK(std::isinf(cd::small_float(31 << 6, 6)) && std::isnan(cd::small_float((31 << 5) | 1, 5)));
}

// capture.rs's packed_bgr_tests: each 2x2 target has red, green, blue and a mixed color. The first row has a padding
// word, and alpha bits do not affect the RGB dump.
TEST(gpu_capture_dumps_packed_bgr_targets_preserve_color_and_skip_row_padding) {
  struct Case {
    u32 format;
    std::array<u16, 4> words;
    std::array<u8, 4> mixed;
  };
  for (const Case& c : {Case{85, {0xf800, 0x07e0, 0x001f, 0x8408}, {132, 130, 66, 255}},
                        Case{86, {0x7c00, 0x03e0, 0x801f, 0xc208}, {132, 132, 66, 255}},
                        Case{115, {0x0f00, 0x00f0, 0xf00f, 0xf841}, {136, 68, 17, 255}}}) {
    std::vector<u8> rows;
    for (const u16 w : {c.words[0], c.words[1], u16{0xcafe}, c.words[2], c.words[3]}) {
      rows.push_back(static_cast<u8>(w));
      rows.push_back(static_cast<u8>(w >> 8));
    }
    std::vector<u8> expected = {255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255};
    expected.insert(expected.end(), c.mixed.begin(), c.mixed.end());
    CK(cd::to_rgba(c.format, 2, 2, 6, rows) == std::optional<std::vector<u8>>(expected));
  }
}
