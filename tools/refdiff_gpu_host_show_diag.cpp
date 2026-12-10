// `refdiff gpu-host-show-diag <n> [off]` (the Rust side: host.rs 16951-17224 with 5906-5907, 14396-14430,
// 14525-14548, 15811-15834, 17422-17423 and 17481-17499 verbatim, built with its diagnostics feature, or without it
// for `off`, with the same driver on the same stand-ins): host_show.cpp's Host::present with show_diagnostics() on
// (or off), through host_present.cpp's presenter. Per case: a script of HRESULTs and values the stand-ins answer
// from in order (0 once empty), the textures (the shown one, r50, and up to two planes over it, each a format and a
// size), whether presents are sent ahead, Streamline live, the native output, reflex's frame, FINISHED; then 1-3
// operations: present a frame, or drop the presenter. Every call outside host_show.cpp and host_present.cpp is a
// stand-in that says it, capture's probe and black and the pass recorder's rows among them; the presenter's calls
// that the Rust side's stand-in Host::presenter leaves out are silent. The host and its presenter hold across cases
// on both sides. Never two draws of the Mix in one expression.
#include "larp/gpu/host_show.h"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <format>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include "larp/gpu/host.h"
#include "larp/gpu/host_present.h"

using namespace larp;

namespace {

namespace ho = larp::gpu::host;
namespace rs = larp::gpu::resource;
namespace ba = larp::gpu::barriers;
using larp::gpu::host::WinError;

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

std::string g_out;
void say(std::string s) {
  g_out += s;
  g_out += '\n';
}
std::string hx(usize v) { return std::format("{:#x}", v); }
std::string hx(void* p) { return hx(reinterpret_cast<usize>(p)); }

struct Case {
  std::deque<i32> hrs;
  std::deque<i32> vals;
  u32 next_object = 0;
  // (id, format, width, height) of the textures; late, Streamline live, NATIVE_OUTPUT, reflex's frame, FINISHED.
  std::vector<std::tuple<u32, i32, u64, u32>> descs;
  bool late = false;
  bool live = false;
  std::optional<std::pair<u32, u32>> native;
  u64 reflex = 0;
  u64 finished = 0;
};
Case g;

i32 hr() {
  if (g.hrs.empty()) return 0;
  const i32 h = g.hrs.front();
  g.hrs.pop_front();
  return h;
}
i32 val() {
  if (g.vals.empty()) return 0;
  const i32 v = g.vals.front();
  g.vals.pop_front();
  return v;
}
u32 object() { return ++g.next_object; }
// Objects are their numbers.
void* obj(u32 id) { return reinterpret_cast<void*>(usize{id}); }
u32 id_of(const void* o) { return static_cast<u32>(reinterpret_cast<usize>(o)); }

std::string err_text(const WinError& e) {
  return std::format("err {:#010x} {}", static_cast<u32>(e.code()), ho::error_text(e));
}
std::expected<void, WinError> hr_of(const std::string& what) {
  const i32 h = hr();
  if (h == 0) {
    say(what + " -> ok");
    return {};
  }
  const WinError e = ho::error_from_hresult(h);
  say(std::format("{} -> {}", what, err_text(e)));
  return std::unexpected(e);
}
std::expected<void*, WinError> fresh(const std::string& what) {
  const i32 h = hr();
  if (h == 0) {
    const u32 id = object();
    say(std::format("{} -> o{}", what, id));
    return obj(id);
  }
  const WinError e = ho::error_from_hresult(h);
  say(std::format("{} -> {}", what, err_text(e)));
  return std::unexpected(e);
}

// The factories, cast to anything, and the swap chain's parent: silent (the Rust side's presenter has none).
void* const kFactory = reinterpret_cast<void*>(usize{0x7001});
void* const kParent = reinterpret_cast<void*>(usize{0x7002});

ho::PresentCalls stand_ins() {
  ho::PresentCalls c;
  c.is_window = [](void* hwnd) {
    const bool alive = val() % 4 != 0;
    say(std::format("IsWindow {} -> {}", hx(hwnd), alive));
    return alive;
  };
  // No title window: the presenter makes its own.
  c.enum_windows = [](bool (*)(void*, void*), void*) {};
  c.window_process = [](void*) { return u32{0}; };
  c.current_process = [] { return u32{1}; };
  c.is_window_visible = [](void*) { return false; };
  c.window = [](u32 width, u32 height) -> std::expected<void*, WinError> {
    const usize h = 0x10000 + usize{object()} * 0x10;
    say(std::format("window {}x{} -> {}", width, height, hx(h)));
    return reinterpret_cast<void*>(h);
  };
  c.set_dpi_context = [](iptr) { return iptr{0}; };
  c.monitor_from_window = [](void* hwnd) { return hwnd; };
  c.monitor_rect = [](void*) -> std::optional<ho::Rect> { return std::nullopt; };
  c.dpi_for_monitor = [](void*, u32, u32*, u32*) { return i32{-1}; };
  c.client_rect = [](void*) -> std::optional<ho::Rect> { return std::nullopt; };
  c.post_message = [](void*, u32) { return true; };
  c.env = [](const char*) -> std::optional<std::string> { return std::nullopt; };
  c.create_factory = []() -> std::expected<void*, WinError> { return kFactory; };
  c.cast = [](void* object, ho::Iface) -> std::expected<void*, WinError> { return object; };
  c.check_tearing = [](void*, i32* allowed) -> std::expected<void, WinError> {
    *allowed = 0;
    return {};
  };
  c.create_swap_chain = [](void*, void*, void* hwnd, const ho::SwapDesc& d) {
    return fresh(std::format("CreateSwapChainForHwnd {} {}x{} f{} buffers {} flags {:#x}", hx(hwnd), d.width, d.height,
                             d.format, d.buffers, d.flags));
  };
  c.parent_factory = [](void*) -> std::expected<void*, WinError> { return kParent; };
  c.associate = [](void*, void*, u32) -> std::expected<void, WinError> { return {}; };
  c.release = [](void*) {};
  c.slfg_ready = [] { return false; };
  c.slfg_buffers = [] { return u32{2}; };
  c.slfg_swap_chain_factory = [](void*) -> std::optional<std::pair<void*, void*>> { return std::nullopt; };
  c.slfg_swap_chain_made = [](bool, const WinError*) {};
  c.hdr_apply_swap_chain = [](void* swap_chain, i32 format) {
    say(std::format("hdr::apply_swap_chain o{} {}", id_of(swap_chain), format));
  };
  c.overlay_presented = [] { say("overlay::perf::presented"); };
  c.new_list = [](const ho::Host&) -> std::expected<gpu::list::HostList*, WinError> {
    auto r = hr_of("new_list");
    if (!r) return std::unexpected(r.error());
    const u32 id = object();
    say(std::format("  l{}", id));
    return reinterpret_cast<gpu::list::HostList*>(usize{id});
  };
  c.list_close = [](gpu::list::HostList* list) { say(std::format("close l{}", id_of(list))); };
  c.drop_list = [](gpu::list::HostList*) {};
  c.log_video_memory = [](const ho::Host&, std::string_view when) { say(std::format("log_video_memory {}", when)); };
  c.log = [](Level level, std::string_view text) {
    const char* lv = level == Level::Warn    ? "WARN"
                     : level == Level::Info  ? "INFO"
                     : level == Level::Debug ? "DEBUG"
                                             : "?";
    say(std::format("{} {}", lv, text));
  };
  return c;
}

// A texture's resource: its number (the stand-ins answer for it).
class Fake final : public ID3D12Resource {
 public:
  explicit Fake(u32 id) : id_(id) {}
  u32 id() const { return id_; }
  HRESULT STDMETHODCALLTYPE QueryInterface(REFIID, void** out) override {
    *out = nullptr;
    return E_NOINTERFACE;
  }
  ULONG STDMETHODCALLTYPE AddRef() override { return ++refs_; }
  ULONG STDMETHODCALLTYPE Release() override {
    const ULONG left = --refs_;
    if (left == 0) delete this;
    return left;
  }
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
  D3D12_RESOURCE_DESC STDMETHODCALLTYPE GetDesc() override {
    D3D12_RESOURCE_DESC d{};
    d.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    d.Width = 64;
    d.Height = 64;
    d.DepthOrArraySize = 1;
    d.MipLevels = 1;
    d.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    d.SampleDesc.Count = 1;
    return d;
  }
  D3D12_GPU_VIRTUAL_ADDRESS STDMETHODCALLTYPE GetGPUVirtualAddress() override { return 0; }
  HRESULT STDMETHODCALLTYPE WriteToSubresource(UINT, const D3D12_BOX*, const void*, UINT, UINT) override {
    return E_NOTIMPL;
  }
  HRESULT STDMETHODCALLTYPE ReadFromSubresource(void*, UINT, UINT, UINT, const D3D12_BOX*) override {
    return E_NOTIMPL;
  }
  HRESULT STDMETHODCALLTYPE GetHeapProperties(D3D12_HEAP_PROPERTIES*, D3D12_HEAP_FLAGS*) override { return E_NOTIMPL; }

 private:
  ~Fake() = default;
  u32 id_;
  ULONG refs_ = 1;
};

// A resource's number: a Fake's, or the pointer's value for the numbers the stand-ins give out.
u32 rid(const void* r) {
  const usize v = reinterpret_cast<usize>(r);
  if (v < 0x10000) return static_cast<u32>(v);
  return static_cast<const Fake*>(static_cast<const ID3D12Resource*>(r))->id();
}
ID3D12Resource* res(u32 id) { return reinterpret_cast<ID3D12Resource*>(usize{id}); }
std::string join(const std::vector<std::string>& v, std::string_view by) {
  std::string out;
  for (usize i = 0; i < v.size(); ++i) {
    if (i != 0) out += by;
    out += v[i];
  }
  return out;
}

// The textures of the case, to name the addresses execute_own is given.
std::vector<std::pair<usize, u32>> g_textures;

ho::ShowCalls show_stand_ins() {
  ho::ShowCalls c;
  c.desc = [](ID3D12Resource* t) {
    const u32 id = rid(t);
    i32 f = 0;
    u64 w = 0;
    u32 h = 0;
    for (const auto& [i, df, dw, dh] : g.descs) {
      if (i == id) {
        f = df;
        w = dw;
        h = dh;
        break;
      }
    }
    say(std::format("GetDesc r{} -> f{} {}x{}", id, f, w, h));
    return ho::ShownDesc{f, w, h};
  };
  c.native_output = []() -> std::optional<std::pair<u32, u32>> {
    say(std::format("NATIVE_OUTPUT -> {}",
                    g.native ? std::format("{}x{}", g.native->first, g.native->second) : std::string("none")));
    return g.native;
  };
  c.print_line = [](std::string_view text) { say(std::string(text)); };
  c.for_planes = [](std::pair<u32, u32> own, std::span<const std::pair<u32, u32>> over) {
    std::vector<std::string> o;
    for (const auto& p : over) o.push_back(std::format("{}x{}", p.first, p.second));
    const i32 pick = val() % 3;
    const std::pair<u32, u32> size = pick == 0 ? std::pair<u32, u32>{1920, 1080} : own;
    say(std::format("for_planes {}x{} [{}] -> {}x{}", own.first, own.second, join(o, " "), size.first, size.second));
    return size;
  };
  c.exposure_active = [] {
    const bool a = val() % 5 == 1;
    say(std::format("exposure_active -> {}", a));
    return a;
  };
  c.aspect_viewport = [](std::array<u32, 2> size) {
    const bool a = val() % 4 == 1;
    say(std::format("aspect_viewport {}x{} -> {}", size[0], size[1], a));
    return a;
  };
  c.settle_now = [](usize why) { say(std::format("settle_now {}", why)); };
  c.dlssfg_before_resize = [] { say("dlssfg::before_resize"); };
  c.dlssfg_present = [](const ho::Host&, void* swap, const rs::HostTexture& shown, std::span<const ho::Laid> over,
                        std::array<u32, 2> size, std::array<u32, 2> window, i32 format, bool plain) {
    std::vector<std::string> o;
    for (const auto& [t, f] : over) o.push_back(std::format("r{} f{}", rid(t->texture), f));
    const bool shows = val() % 4 == 1;
    say(std::format("dlssfg::present o{} r{} [{}] {}x{} {}x{} f{} {} -> {}", id_of(swap), rid(shown.texture),
                    join(o, ", "), size[0], size[1], window[0], window[1], format, plain, shows));
    return shows;
  };
  c.slfg_resizing = [] { say("slfg::resizing"); };
  c.slfg_live = [] {
    say(std::format("slfg::live -> {}", g.live));
    return g.live;
  };
  c.slfg_before_present = [](u64 frame, std::array<u32, 2> size) {
    say(std::format("slfg::before_present {} {}x{}", frame, size[0], size[1]));
  };
  c.slfg_after_present = [] { say("slfg::after_present"); };
  c.resize_buffers = [](void* swap, u32 count, u32 w, u32 h, i32 format, u32 flags) {
    return hr_of(std::format("ResizeBuffers o{} {} {}x{} f{} {:#x}", id_of(swap), count, w, h, format, flags));
  };
  c.back_index = [](void* swap) {
    const i32 v = val() % 3;
    const u32 i = static_cast<u32>(v < 0 ? -v : v);
    say(std::format("GetCurrentBackBufferIndex o{} -> {}", id_of(swap), i));
    return i;
  };
  c.back_buffer = [](void* swap, u32 index) -> std::expected<ID3D12Resource*, WinError> {
    auto r = fresh(std::format("GetBuffer o{} {}", id_of(swap), index));
    if (!r) return std::unexpected(r.error());
    return static_cast<ID3D12Resource*>(*r);
  };
  c.present = [](void* swap, u32 interval, u32 flags) {
    const i32 h = hr();
    say(std::format("Present o{} {} {:#x} -> {:#x}", id_of(swap), interval, flags, static_cast<u32>(h)));
    return h;
  };
  c.capture_wanted = [](u64 frame) {
    const bool w = val() % 4 == 1;
    say(std::format("capture::wanted {} -> {}", frame, w));
    return w;
  };
  c.capture_listed = [](u64 frame) {
    const bool w = val() % 6 == 1;
    say(std::format("capture::listed {} -> {}", frame, w));
    return w;
  };
  c.capture_read_back = [](const ho::Host& host, ID3D12GraphicsCommandList* list,
                           ID3D12Resource* texture) -> std::optional<ho::ReadBack> {
    const bool made = val() % 3 != 0;
    std::optional<ho::ReadBack> got;
    if (made) {
      got.emplace();
      got->buffer = res(object());
      got->footprint.Offset = 7;
    }
    say(std::format("capture::read_back o{} l{} r{} -> {}", id_of(host.device), id_of(list), rid(texture),
                    got ? std::format("r{}", rid(got->buffer)) : std::string("none")));
    return got;
  };
  c.capture_save_read_back = [](u64 frame, const ho::ReadBack& r) {
    say(std::format("capture::save_read_back {} r{} {}", frame, rid(r.buffer), r.footprint.Offset));
  };
  c.late = [] {
    say(std::format("late -> {}", g.late));
    return g.late;
  };
  c.finished = [] { return g.finished; };
  c.list_reset = [](gpu::list::HostList* list) { say(std::format("reset l{}", id_of(list))); };
  c.command_list = [](gpu::list::HostList* list) { return reinterpret_cast<ID3D12GraphicsCommandList*>(list); };
  c.cardzones_layer = [](ID3D12GraphicsCommandList* list, bool ahead, const char* name) {
    say(std::format("cardzones::layer l{} {} {}", id_of(list), ahead, name));
  };
  c.cardzones_layer_close = [](ID3D12GraphicsCommandList* list) {
    say(std::format("cardzones::layer_close l{}", id_of(list)));
  };
  c.bracket = [](const rs::HostTexture& t, u32 access) {
    say(std::format("bracket r{} {:#x}", rid(t.texture), access));
    ba::Texture there{};
    there.resource = t.texture;
    there.access = {access, 0};
    there.flags = 1;
    ba::Texture back = there;
    back.flags = 2;
    return std::pair{std::vector<ba::Texture>{there}, std::vector<ba::Texture>{back}};
  };
  c.record_textures = [](ID3D12GraphicsCommandList* list, std::span<const ba::Texture> b) {
    std::vector<std::string> s;
    for (const ba::Texture& x : b) s.push_back(std::format("r{}/{:#x}/{}", rid(x.resource), x.access[0], x.flags));
    say(std::format("record_textures l{} [{}]", id_of(list), join(s, " ")));
  };
  c.barrier = [](ID3D12GraphicsCommandList* list, const ho::Transition& t) {
    say(std::format("ResourceBarrier l{} r{} {:#x}>{:#x}", id_of(list), rid(t.resource), t.before, t.after));
  };
  c.copy_resource = [](ID3D12GraphicsCommandList* list, ID3D12Resource* to, ID3D12Resource* from) {
    say(std::format("CopyResource l{} r{} r{}", id_of(list), rid(to), rid(from)));
  };
  c.planes_record = [](const ho::Host&, ID3D12GraphicsCommandList* list, ID3D12Resource* back, std::array<u32, 2> size,
                       i32 format, ID3D12Resource* plane, i32 viewed, bool blend) {
    say(std::format("planes::record l{} r{} {}x{} f{} r{} f{} {}", id_of(list), rid(back), size[0], size[1], format,
                    rid(plane), viewed, blend));
    return true;
  };
  c.overlay_shown = [] {
    const bool s = val() % 3 == 1;
    say(std::format("overlay::shown -> {}", s));
    return s;
  };
  c.overlay_record = [](const ho::Host&, ID3D12GraphicsCommandList* list, ID3D12Resource* back, i32 format, u32 w,
                        u32 h) -> std::optional<std::vector<ID3D12Resource*>> {
    const i32 v = val() % 3;
    const u32 n = static_cast<u32>(v < 0 ? -v : v);
    std::optional<std::vector<ID3D12Resource*>> got;
    if (n > 0) {
      got.emplace();
      for (u32 i = 0; i < n; ++i) got->push_back(res(object()));
    }
    std::string named = "none";
    if (got) {
      std::vector<std::string> s;
      for (ID3D12Resource* r : *got) s.push_back(std::format("r{}", rid(r)));
      named = join(s, " ");
    }
    say(std::format("overlay::record l{} r{} f{} {}x{} -> {}", id_of(list), rid(back), format, w, h, named));
    return got;
  };
  c.retire = [](std::vector<ID3D12Resource*> panel) {
    std::vector<std::string> s;
    for (ID3D12Resource* r : panel) s.push_back(std::format("r{}", rid(r)));
    say(std::format("retire {}", join(s, " ")));
  };
  c.execute_own = [](const ho::Host&, gpu::list::HostList* list, std::span<const usize> textures) {
    std::vector<std::string> named;
    for (const usize a : textures) {
      std::string n = "?";
      for (const auto& [at, id] : g_textures) {
        if (at == a) {
          n = std::format("r{}", id);
          break;
        }
      }
      named.push_back(n);
    }
    const u64 flown = 1000 + u64{object()};
    say(std::format("execute_own l{} {} -> {}", id_of(list), join(named, " "), flown));
    return flown;
  };
  c.execute = [](const ho::Host&, gpu::list::HostList* list) { say(std::format("execute l{}", id_of(list))); };
  c.reflex_presenting = [] {
    say(std::format("reflex::presenting -> {}", g.reflex));
    return g.reflex;
  };
  c.now_ns = [] { return i64{0}; };
  c.present_ahead = [](u64 flown, u64 air, i64) { say(std::format("present_ahead {} {}", flown, air)); };
  c.meter_frame = [](ho::Meter&, void* hwnd) { say(std::format("meter frame {}", hx(hwnd))); };
  // The diagnostics' calls.
  c.capture_probe = [](const ho::Host& host, ID3D12GraphicsCommandList* list, ID3D12Resource* texture) {
    const bool made = val() % 3 != 0;
    ID3D12Resource* got = made ? res(object()) : nullptr;
    say(std::format("capture::probe o{} l{} r{} -> {}", id_of(host.device), id_of(list), rid(texture),
                    got != nullptr ? std::format("r{}", rid(got)) : std::string("none")));
    return got;
  };
  c.capture_black = [](ID3D12Resource* buffer) {
    const bool b = val() % 2 == 0;
    say(std::format("capture::black r{} -> {}", rid(buffer), b));
    return b;
  };
  c.passrec_rows = [](ID3D12GraphicsCommandList* list, ID3D12Resource* texture, u64 frame) {
    const bool r = val() % 2 == 1;
    say(std::format("passrec::rows l{} r{} {} -> {}", id_of(list), rid(texture), frame, r));
    return r;
  };
  c.passrec_rows_sent = [](bool recorded, u64 flown) { say(std::format("passrec::rows_sent {} {}", recorded, flown)); };
  return c;
}

constexpr std::array<u32, 5> kHrs{0x8000'4005, 0x8007'000E, 0x8007'0057, 0x887A'0001, 0x887A'0005};
constexpr std::array<i32, 9> kFormats{28, 27, 29, 87, 90, 24, 10, 2, 41};
constexpr std::array<std::pair<u32, u32>, 5> kSizes{
    std::pair<u32, u32>{1920, 1080}, {1280, 720}, {3840, 2160}, {800, 600}, {1920, 1080}};

}  // namespace

int gpu_host_show_diag_run(int argc, char** argv) {
  if (argc < 2 || std::string_view(argv[1]) != "gpu-host-show-diag") return -1;
  const u64 n = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 100;
  const bool on = !(argc > 3 && std::string_view(argv[3]) == "off");
  const ho::PresentCalls saved = ho::present_calls();
  const ho::ShowCalls saved_show = ho::show_calls();
  ho::set_present_calls(stand_ins());
  ho::set_show_calls(show_stand_ins());
  ho::detail::set_show_diagnostics(on);
  // The stand-in host: its device o800 (never released; the Rust's).
  auto* host = new ho::Host();
  host->device = reinterpret_cast<ID3D12Device*>(obj(800));
  Mix m{0x51e9'7a3c};
  std::string all;
  say(std::format("diagnostics {}", on ? "on" : "off"));
  for (u64 kase = 0; kase < n; ++kase) {
    say(std::format("case {}", kase));
    Case c;
    u32 k = m.below(12);
    for (u32 i = 0; i < k; ++i) {
      const bool bad = m.below(6) == 0;
      i32 h = 0;
      if (bad) {
        const u32 at = m.below(5);
        h = static_cast<i32>(kHrs[at]);
      }
      c.hrs.push_back(h);
    }
    k = 20 + m.below(60);
    for (u32 i = 0; i < k; ++i) {
      const u32 r = m.below(6);
      i32 v = 0;
      switch (r) {
        case 0:
          v = 0;
          break;
        case 1:
          v = static_cast<i32>(m.below(5000));
          break;
        case 2:
          v = -static_cast<i32>(m.below(3000));
          break;
        case 3:
          v = static_cast<i32>(m.below(12));
          break;
        case 4:
          v = static_cast<i32>(m.below(100));
          break;
        default:
          v = static_cast<i32>(m.below(2));
          break;
      }
      c.vals.push_back(v);
    }
    c.late = m.below(2) == 0;
    c.live = m.below(5) == 0;
    const bool has_native = m.below(3) == 0;
    if (has_native) {
      const u32 at = m.below(5);
      c.native = kSizes[at];
    }
    c.reflex = m.below(100);
    c.finished = 1000 + u64{m.below(12)};
    const u32 planes = m.below(3);
    for (u32 t = 0; t <= planes; ++t) {
      const u32 fi = m.below(9);
      const i32 f = kFormats[fi];
      const bool odd = m.below(6) == 0;
      std::pair<u32, u32> s;
      if (odd) {
        const u32 w = m.below(4000) + 1;
        const u32 h = m.below(3000) + 1;
        s = {w, h};
      } else {
        const u32 at = m.below(5);
        s = kSizes[at];
      }
      c.descs.emplace_back(50 + t, f, u64{s.first}, s.second);
    }
    g = std::move(c);
    const auto shown = rs::detail::texture_for_tests(new Fake(50), 0, std::nullopt);
    std::vector<std::shared_ptr<rs::HostTexture>> over;
    for (u32 t = 1; t <= planes; ++t) over.push_back(rs::detail::texture_for_tests(new Fake(50 + t), 0, std::nullopt));
    g_textures.clear();
    g_textures.emplace_back(reinterpret_cast<usize>(shown.get()), 50);
    for (const auto& p : over) g_textures.emplace_back(reinterpret_cast<usize>(p.get()), rid(p->texture));
    const u32 ops = 1 + m.below(3);
    for (u32 o = 0; o < ops; ++o) {
      const u32 op = m.below(8);
      if (op == 0) {
        say("op drop presenter");
        ho::drop_presenter(*host);
        continue;
      }
      const u64 frame = m.below(1000);
      say(std::format("op present {} planes {}", frame, planes));
      const std::optional<bool> r = ho::present(*host, *shown, over, frame);
      say(r ? std::format("present some {}", *r) : std::string("present none"));
    }
    say(std::format("end {:#x} {:#x}", ho::g_output_size.load(), ho::g_shown_in.load()));
    all += g_out;
    g_out.clear();
    if (all.size() > (usize{1} << 20)) {
      std::fwrite(all.data(), 1, all.size(), stdout);
      all.clear();
    }
  }
  all += g_out;
  g_out.clear();
  std::fwrite(all.data(), 1, all.size(), stdout);
  ho::drop_presenter(*host);
  host->device = nullptr;
  ho::detail::set_show_diagnostics(std::nullopt);
  ho::set_show_calls(saved_show);
  ho::set_present_calls(saved);
  return 0;
}
