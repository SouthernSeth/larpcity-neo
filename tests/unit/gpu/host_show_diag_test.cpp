// Host::present's diagnostics (gpu/host_show.h): capture's probe and black, the pass recorder's rows, on stand-in
// calls (no window is made or shown and no device is used). Each test saves the tables, statics and the diagnostics
// switch it changes and puts them back, and drops the presenter it made.
#include "larp/gpu/host_show.h"

#include <format>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "check.h"
#include "larp/gpu/host.h"
#include "larp/gpu/host_present.h"

namespace {

namespace ho = larp::gpu::host;
namespace rs = larp::gpu::resource;
using larp::i32;
using larp::iptr;
using larp::u32;
using larp::u64;
using larp::usize;

std::vector<std::string> g_said;
bool g_late = false;
bool g_shows = false;
bool g_black = true;
bool g_rows = true;

void* at(usize v) { return reinterpret_cast<void*>(v); }

struct Saved {
  ho::PresentCalls present = ho::present_calls();
  ho::ShowCalls show = ho::show_calls();
  usize shown = ho::g_shown_in.load();
  bool tearing = ho::g_tearing.load();
  bool oversized = ho::g_oversized_swapchain.load();
  iptr window = ho::g_present_window.load();
  u64 size = ho::g_output_size.load();
  Saved() {
    g_said.clear();
    g_late = false;
    g_shows = false;
    g_black = true;
    g_rows = true;
  }
  ~Saved() {
    ho::detail::set_show_diagnostics(std::nullopt);
    ho::set_show_calls(show);
    ho::set_present_calls(present);
    ho::g_shown_in.store(shown);
    ho::g_tearing.store(tearing);
    ho::g_oversized_swapchain.store(oversized);
    ho::g_present_window.store(window);
    ho::g_output_size.store(size);
  }
};

// The presenter's calls: the title's window 0x200, a 2560x1440 monitor, every object made; given-back objects said.
ho::PresentCalls presenting() {
  ho::PresentCalls c;
  c.is_window = [](void*) { return true; };
  c.enum_windows = [](bool (*visit)(void*, void*), void* context) { (void)visit(at(0x200), context); };
  c.window_process = [](void*) { return u32{7}; };
  c.current_process = [] { return u32{7}; };
  c.is_window_visible = [](void*) { return true; };
  c.set_dpi_context = [](iptr) { return iptr{0}; };
  c.monitor_from_window = [](void* hwnd) { return hwnd; };
  c.monitor_rect = [](void*) -> std::optional<ho::Rect> { return ho::Rect{0, 0, 2560, 1440}; };
  c.post_message = [](void*, u32) { return true; };
  c.env = [](const char*) -> std::optional<std::string> { return std::nullopt; };
  c.create_factory = []() -> std::expected<void*, ho::WinError> { return at(1); };
  c.cast = [](void* o, ho::Iface) -> std::expected<void*, ho::WinError> { return at(reinterpret_cast<usize>(o) + 10); };
  c.check_tearing = [](void*, i32* allowed) -> std::expected<void, ho::WinError> {
    *allowed = 0;
    return {};
  };
  c.create_swap_chain = [](void*, void*, void*, const ho::SwapDesc&) -> std::expected<void*, ho::WinError> {
    return at(2);
  };
  c.parent_factory = [](void*) -> std::expected<void*, ho::WinError> { return at(3); };
  c.associate = [](void*, void*, u32) -> std::expected<void, ho::WinError> { return {}; };
  c.release = [](void* o) {
    if (o == at(0x99)) g_said.emplace_back("release probe");
  };
  c.hdr_apply_swap_chain = [](void*, i32) {};
  c.overlay_presented = [] {};
  c.new_list = [](const ho::Host&) -> std::expected<larp::gpu::list::HostList*, ho::WinError> {
    return static_cast<larp::gpu::list::HostList*>(at(0x40));
  };
  c.list_close = [](larp::gpu::list::HostList*) {};
  c.drop_list = [](larp::gpu::list::HostList*) {};
  c.log_video_memory = [](const ho::Host&, std::string_view) {};
  c.log = [](larp::Level, std::string_view) {};
  return c;
}

// Host::present's calls: textures of 1920x1080, copied whole; presents sent ahead as g_late says, frame generation
// showing the frame as g_shows says; the diagnostics' calls said, the probe the buffer 0x99.
ho::ShowCalls showing() {
  ho::ShowCalls c;
  c.desc = [](ID3D12Resource*) { return ho::ShownDesc{28, 1920, 1080}; };
  c.for_planes = [](std::pair<u32, u32> own, std::span<const std::pair<u32, u32>>) { return own; };
  c.exposure_active = [] { return false; };
  c.aspect_viewport = [](std::array<u32, 2>) { return false; };
  c.dlssfg_present = [](const ho::Host&, void*, const rs::HostTexture&, std::span<const ho::Laid>, std::array<u32, 2>,
                        std::array<u32, 2>, i32, bool) { return g_shows; };
  c.resize_buffers = [](void*, u32, u32, u32, i32, u32) -> std::expected<void, ho::WinError> { return {}; };
  c.back_index = [](void*) { return u32{0}; };
  c.back_buffer = [](void*, u32) -> std::expected<ID3D12Resource*, ho::WinError> {
    return static_cast<ID3D12Resource*>(at(0x77));
  };
  c.present = [](void*, u32, u32) {
    g_said.emplace_back("Present");
    return 0;
  };
  c.late = [] { return g_late; };
  c.finished = [] { return u64{0}; };
  c.list_reset = [](larp::gpu::list::HostList*) {};
  c.command_list = [](larp::gpu::list::HostList* l) { return reinterpret_cast<ID3D12GraphicsCommandList*>(l); };
  c.cardzones_layer = [](ID3D12GraphicsCommandList*, bool, const char*) {};
  c.cardzones_layer_close = [](ID3D12GraphicsCommandList*) { g_said.emplace_back("layer_close"); };
  c.bracket = [](const rs::HostTexture&, u32) {
    return std::pair{std::vector<larp::gpu::barriers::Texture>{}, std::vector<larp::gpu::barriers::Texture>{}};
  };
  c.record_textures = [](ID3D12GraphicsCommandList*, std::span<const larp::gpu::barriers::Texture>) {};
  c.barrier = [](ID3D12GraphicsCommandList*, const ho::Transition&) {};
  c.copy_resource = [](ID3D12GraphicsCommandList*, ID3D12Resource*, ID3D12Resource*) {};
  c.planes_record = [](const ho::Host&, ID3D12GraphicsCommandList*, ID3D12Resource*, std::array<u32, 2>, i32,
                       ID3D12Resource*, i32, bool) { return true; };
  c.overlay_shown = [] { return false; };
  c.execute = [](const ho::Host&, larp::gpu::list::HostList*) { g_said.emplace_back("execute"); };
  c.execute_own = [](const ho::Host&, larp::gpu::list::HostList*, std::span<const usize>) {
    g_said.emplace_back("execute_own");
    return u64{1234};
  };
  c.now_ns = [] { return larp::i64{0}; };
  c.present_ahead = [](u64, u64, larp::i64) {};
  c.meter_frame = [](ho::Meter&, void*) { g_said.emplace_back("meter"); };
  c.capture_probe = [](const ho::Host&, ID3D12GraphicsCommandList*, ID3D12Resource* texture) {
    g_said.push_back(std::format("probe {}", texture->GetDesc().Width));
    return static_cast<ID3D12Resource*>(at(0x99));
  };
  c.capture_black = [](ID3D12Resource* buffer) {
    g_said.push_back(std::format("black {}", buffer == at(0x99)));
    return g_black;
  };
  c.passrec_rows = [](ID3D12GraphicsCommandList*, ID3D12Resource* texture, u64 frame) {
    g_said.push_back(std::format("rows {} {}", texture->GetDesc().Width, frame));
    return g_rows;
  };
  c.passrec_rows_sent = [](bool recorded, u64 flown) {
    g_said.push_back(std::format("rows_sent {} {}", recorded, flown));
  };
  return c;
}

// A texture whose resource answers GetDesc with a 64-wide texture (the stand-ins answer for everything else).
class Plain final : public ID3D12Resource {
 public:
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
  ~Plain() = default;
  ULONG refs_ = 1;
};

std::shared_ptr<rs::HostTexture> texture() { return rs::detail::texture_for_tests(new Plain(), 0, std::nullopt); }

// The diagnostics' calls and the steps around them that g_said keeps, in order.
std::vector<std::string> diag_said() {
  std::vector<std::string> out;
  for (const std::string& s : g_said) {
    if (s != "meter") out.push_back(s);
  }
  return out;
}

}  // namespace

// The switch: none follows the build (LARP_DIAGNOSTICS), else it says.
TEST(gpu_host_show_diag_switch) {
  const Saved saved;
  ho::detail::set_show_diagnostics(std::nullopt);
#if defined(LARP_DIAGNOSTICS)
  CHECK(ho::show_diagnostics());
#else
  CHECK(!ho::show_diagnostics());
#endif
  ho::detail::set_show_diagnostics(true);
  CHECK(ho::show_diagnostics());
  ho::detail::set_show_diagnostics(false);
  CHECK(!ho::show_diagnostics());
}

// Diagnostics off keep nothing: no probe, no rows, the frame never black.
TEST(gpu_host_show_diag_off_keeps_nothing) {
  const Saved saved;
  ho::set_present_calls(presenting());
  ho::set_show_calls(showing());
  ho::detail::set_show_diagnostics(false);
  ho::Host host;
  const auto shown = texture();
  CHECK(ho::present(host, *shown, {}, 5) == std::optional<bool>(false));
  const std::vector<std::string> want{"layer_close", "execute", "Present"};
  CHECK(diag_said() == want);
  ho::drop_presenter(host);
}

// A list of its own: the shown picture probed and its rows recorded before the list closes, the rows said sent
// (flown 0) once it is executed, before Present; the probe read black after the meter, then given back.
TEST(gpu_host_show_diag_own_list_probes) {
  const Saved saved;
  ho::set_present_calls(presenting());
  ho::set_show_calls(showing());
  ho::detail::set_show_diagnostics(true);
  ho::Host host;
  const auto shown = texture();
  CHECK(ho::present(host, *shown, {}, 5) == std::optional<bool>(true));
  const std::vector<std::string> want{"probe 64",         "rows 64 5", "layer_close", "execute",
                                      "rows_sent true 0", "Present",   "black true",  "release probe"};
  CHECK(diag_said() == want);
  CHECK(g_said.size() >= 3 && g_said[g_said.size() - 3] == "meter");
  g_said.clear();
  g_black = false;
  g_rows = false;
  CHECK(ho::present(host, *shown, {}, 6) == std::optional<bool>(false));
  const std::vector<std::string> want2{"probe 64",          "rows 64 6", "layer_close", "execute",
                                       "rows_sent false 0", "Present",   "black true",  "release probe"};
  CHECK(diag_said() == want2);
  ho::drop_presenter(host);
}

// Sent ahead: no probe (the frame is never black), the rows said sent as the submission the list flew as.
TEST(gpu_host_show_diag_sent_ahead_no_probe) {
  const Saved saved;
  ho::set_present_calls(presenting());
  ho::set_show_calls(showing());
  ho::detail::set_show_diagnostics(true);
  g_late = true;
  ho::Host host;
  const auto shown = texture();
  CHECK(ho::present(host, *shown, {}, 9) == std::optional<bool>(false));
  const std::vector<std::string> want{"rows 64 9", "layer_close", "execute_own", "rows_sent true 1234", "Present"};
  CHECK(diag_said() == want);
  ho::drop_presenter(host);
}

// Frame generation showing the frame itself: nothing of the diagnostics, and not black.
TEST(gpu_host_show_diag_generated_frame) {
  const Saved saved;
  ho::set_present_calls(presenting());
  ho::set_show_calls(showing());
  ho::detail::set_show_diagnostics(true);
  g_shows = true;
  ho::Host host;
  const auto shown = texture();
  CHECK(ho::present(host, *shown, {}, 3) == std::optional<bool>(false));
  CHECK(diag_said().empty());
  ho::drop_presenter(host);
}

// Diagnostics on with no capture or pass recorder (the real table's unset entries): presented, never black.
TEST(gpu_host_show_diag_unset_entries) {
  const Saved saved;
  ho::set_present_calls(presenting());
  ho::ShowCalls c = showing();
  ho::set_show_calls(c);
  ho::detail::set_show_diagnostics(true);
  // set_show_calls keeps the real entries for unset ones, and the real table has none of these.
  ho::ShowCalls bare = ho::show_calls();
  CHECK(bare.capture_probe != nullptr);
  ho::set_show_calls(ho::ShowCalls{});
  bare = ho::show_calls();
  CHECK(bare.capture_probe == nullptr && bare.capture_black == nullptr && bare.passrec_rows == nullptr &&
        bare.passrec_rows_sent == nullptr);
  c.capture_probe = nullptr;
  c.capture_black = nullptr;
  c.passrec_rows = nullptr;
  c.passrec_rows_sent = nullptr;
  ho::set_show_calls(c);
  ho::Host host;
  const auto shown = texture();
  CHECK(ho::present(host, *shown, {}, 4) == std::optional<bool>(false));
  const std::vector<std::string> want{"layer_close", "execute", "Present"};
  CHECK(diag_said() == want);
  ho::drop_presenter(host);
}
