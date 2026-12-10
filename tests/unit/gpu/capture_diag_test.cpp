// capture.rs's diagnostics (gpu/capture.h): what refdiff_gpu_capture_diag does not reach. Off (a release build's
// default) an operation makes no line and asks nothing, the probe reads nothing and black keeps no level, and the
// world's first frame writes no ring; on, without a capture folder or without LARP_CAPTURE_WORLD, nothing is kept;
// the line numbers are each thread's own; and capture.rs's own probe_shape_tests. The rest against the Rust is the
// refdiff's. The table and the switches are put back.
#include <format>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include "check.h"
#include "larp/gpu/capture.h"

using namespace larp;
namespace cp = larp::gpu::capture;
namespace cd = larp::gpu::capture::detail;

#define CK(...) CHECK((__VA_ARGS__))

namespace {

// The stand-ins' state.
const char* g_folder = nullptr;
bool g_world_on = false;
u64 g_presented = 0;
std::vector<std::string> g_seen;
std::map<std::string, std::string> g_files;

std::optional<std::string> env(std::string_view name) {
  if (name == "LARP_CAPTURE" && g_folder != nullptr) return std::string(g_folder);
  if (name == "LARP_CAPTURE_FRAMES") return std::string("5");
  return std::nullopt;
}
bool switch_on(std::string_view) { return g_world_on; }
u64 presented() { return g_presented; }
bool remove_file(std::string_view) { return false; }
std::optional<std::string> write_file(std::string_view path, std::span<const u8> bytes) {
  g_seen.push_back("write " + std::string(path));
  g_files[std::string(path)].assign(reinterpret_cast<const char*>(bytes.data()), bytes.size());
  return std::nullopt;
}
void log_line(Level, std::string_view) {}
struct Open {
  std::string path;
};
void* create_file(std::string_view path) {
  g_seen.push_back("create " + std::string(path));
  if (path.ends_with("frame-9-ops.txt")) return nullptr;
  g_files[std::string(path)].clear();
  return new Open{std::string(path)};
}
void append_file(void* file, std::string_view text) { g_files[static_cast<Open*>(file)->path] += text; }
void close_file(void* file) {
  g_seen.push_back("close " + static_cast<Open*>(file)->path);
  delete static_cast<Open*>(file);
}

// A texture and buffers: a description, bytes.
struct Fake {
  D3D12_RESOURCE_DESC desc{};
  std::vector<u8> bytes;
};
HRESULT g_create = S_OK;
bool g_map_ok = true;
D3D12_RESOURCE_DESC get_desc(ID3D12Resource* r) {
  g_seen.push_back("desc");
  return reinterpret_cast<Fake*>(r)->desc;
}
HRESULT create_committed(ID3D12Device*, const D3D12_HEAP_PROPERTIES&, D3D12_HEAP_FLAGS, const D3D12_RESOURCE_DESC& d,
                         D3D12_RESOURCE_STATES, ID3D12Resource** out) {
  g_seen.push_back("create buffer");
  *out = nullptr;
  if (FAILED(g_create)) return g_create;
  auto* f = new Fake;
  f->bytes.assign(static_cast<usize>(d.Width), 0);
  *out = reinterpret_cast<ID3D12Resource*>(f);
  return S_OK;
}
void committed(const D3D12_HEAP_PROPERTIES&, ID3D12Resource*) { g_seen.push_back("committed"); }
std::vector<D3D12_BOX> g_boxes;
void copy_texture_box(ID3D12GraphicsCommandList*, const D3D12_TEXTURE_COPY_LOCATION&,
                      const D3D12_TEXTURE_COPY_LOCATION&, const D3D12_BOX& b) {
  g_boxes.push_back(b);
}
HRESULT map(ID3D12Resource* r, void** data) {
  g_seen.push_back("map");
  if (!g_map_ok) return E_FAIL;
  *data = reinterpret_cast<Fake*>(r)->bytes.data();
  return S_OK;
}
void unmap(ID3D12Resource*) { g_seen.push_back("unmap"); }

cp::CaptureCalls stand_ins() {
  cp::CaptureCalls c;
  c.env = &env;
  c.switch_on = &switch_on;
  c.presented = &presented;
  c.remove_file = &remove_file;
  c.write_file = &write_file;
  c.log = &log_line;
  c.get_desc = &get_desc;
  c.create_committed = &create_committed;
  c.committed = &committed;
  c.copy_texture_box = &copy_texture_box;
  c.map = &map;
  c.unmap = &unmap;
  c.create_file = &create_file;
  c.append_file = &append_file;
  c.close_file = &close_file;
  return c;
}

// Starts afresh: the folder (or none) and the world switch; nothing seen.
void afresh(const char* folder, bool world_on) {
  g_folder = folder;
  g_world_on = world_on;
  g_presented = 0;
  cd::forget_diagnostics_for_tests();
  cd::forget_for_tests();
  g_seen.clear();
  g_files.clear();
  g_boxes.clear();
}

void put_back(const cp::CaptureCalls& saved) {
  cd::forget_diagnostics_for_tests();
  cd::forget_for_tests();
  cd::set_diagnostics(std::nullopt);
  cp::set_capture_calls(saved);
}

Fake texture_of(DXGI_FORMAT format, u64 width, u32 height) {
  Fake t;
  t.desc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
  t.desc.Width = width;
  t.desc.Height = height;
  t.desc.Format = format;
  t.desc.SampleDesc.Count = 1;
  return t;
}

}  // namespace

TEST(gpu_capture_diag_off_keeps_nothing) {
  const cp::CaptureCalls saved = cp::capture_calls();
  cp::set_capture_calls(stand_ins());
  afresh("C:\\cap", true);
  cd::set_diagnostics(false);
  CK(!cp::diagnostics());
  int asked = 0;
  // Frame 5 is listed: on, the line would go to frame-5-ops.txt; before the world, to the ring.
  g_presented = 4;
  cp::op(0x10, [&] { return std::to_string(++asked); });
  g_presented = 0;
  cp::op(0x10, [&] { return std::to_string(++asked); });
  CK(asked == 0 && g_seen.empty() && cp::last_op() == 0 && cd::ring().empty());
  // keep_last_op still runs what it is given.
  CK(cp::keep_last_op([] { return 7; }) == 7);
  Fake t = texture_of(DXGI_FORMAT_R8G8B8A8_UNORM, 1920, 1080);
  CK(cp::probe(nullptr, nullptr, reinterpret_cast<ID3D12Resource*>(&t)) == nullptr);
  Fake b;
  b.bytes.assign(8192, 0);
  CK(!cp::black(reinterpret_cast<ID3D12Resource*>(&b)));
  CK(g_seen.empty() && g_boxes.empty() && cp::recent_levels().empty());
  // The world's first frame: no ring written.
  cp::frame_drew(10, 600);
  CK(cd::world() == 10 && g_files.empty());
  put_back(saved);
}

TEST(gpu_capture_diag_ops_lines) {
  const cp::CaptureCalls saved = cp::capture_calls();
  cp::set_capture_calls(stand_ins());
  cd::set_diagnostics(true);
  int asked = 0;
  const auto line = [&] { return std::format("draw {}", ++asked); };

  // No folder: a listed frame's line is not made; without LARP_CAPTURE_WORLD, no ring.
  afresh(nullptr, false);
  g_presented = 4;
  cp::op(0x10, line);
  g_presented = 0;
  cp::op(0x10, line);
  CK(asked == 0 && g_seen.empty() && cd::ring().empty());

  // A folder: frame 5's lines, numbered; the number is this thread's.
  afresh("C:\\cap", false);
  g_presented = 4;
  cp::op(0x10, line);
  cp::op(0, line);
  CK(g_files["C:\\cap\\frame-5-ops.txt"] == "1 list 0x10 draw 1\n2 list 0x0 draw 2\n" && cp::last_op() == 2);
  u64 other = 99;
  std::thread([&] { other = cp::last_op(); }).join();
  CK(other == 0);
  // keep_last_op: the line is added, the number stays.
  CK(cp::keep_last_op([&] {
       cp::op(0x20, line);
       return cp::last_op();
     }) == 3);
  CK(cp::last_op() == 2);
  // Three files open: a fourth closes the oldest. The key at presented 10 asks for frame 13 (a run of 5, as
  // LARP_CAPTURE_FRAMES=5 reads): the lines of frames 13 to 16.
  cd::forget_for_tests();
  g_seen.clear();
  g_presented = 10;
  cp::key();
  for (const u64 p : {12, 13, 14, 15}) {
    g_presented = p;
    cp::op(0x30, line);
  }
  CK(g_seen == std::vector<std::string>{"create C:\\cap\\frame-13-ops.txt", "create C:\\cap\\frame-14-ops.txt",
                                        "create C:\\cap\\frame-15-ops.txt", "close C:\\cap\\frame-5-ops.txt",
                                        "create C:\\cap\\frame-16-ops.txt", "close C:\\cap\\frame-13-ops.txt"});
  // Frame 5, older than every open one: its line is made but its file not made anew.
  g_seen.clear();
  g_presented = 4;
  const int before = asked;
  cp::op(0x30, line);
  CK(g_seen.empty() && asked == before + 1);
  CK(g_files["C:\\cap\\frame-5-ops.txt"] == "1 list 0x10 draw 1\n2 list 0x0 draw 2\n3 list 0x20 draw 3\n");
  // frame-9-ops.txt cannot be made (the stand-in): nothing is kept.
  cd::forget_diagnostics_for_tests();
  g_presented = 5;
  cp::key();
  g_presented = 7;
  g_seen.clear();
  cp::op(0x30, line);
  CK(g_seen.size() == 1 && g_seen[0] == "create C:\\cap\\frame-8-ops.txt");
  g_presented = 8;
  g_seen.clear();
  cp::op(0x30, line);
  CK(g_seen.size() == 1 && g_seen[0] == "create C:\\cap\\frame-9-ops.txt" && cp::last_op() == 1);
  put_back(saved);
}

TEST(gpu_capture_diag_ring_before_the_world) {
  const cp::CaptureCalls saved = cp::capture_calls();
  cp::set_capture_calls(stand_ins());
  cd::set_diagnostics(true);
  afresh("C:\\cap", true);
  int asked = 0;
  const auto line = [&] { return std::format("draw {}", ++asked); };
  // At most 300 lines of a frame; the 301st is not made.
  g_presented = 20;
  for (int i = 0; i < 301; ++i) cp::op(0x10, line);
  std::vector<std::string> ring = cd::ring();
  CK(asked == 300 && ring.size() == 300 && ring.front() == "frame 21 list 0x10 draw 1" &&
     ring.back() == "frame 21 list 0x10 draw 300");
  // At most 6000 lines: the oldest go.
  for (u64 f = 22; f < 42; ++f) {
    g_presented = f;
    for (int i = 0; i < 300; ++i) cp::op(0x10, line);
  }
  ring = cd::ring();
  CK(ring.size() == 6000 && ring.front() == "frame 23 list 0x10 draw 301" &&
     ring.back() == "frame 42 list 0x10 draw 6300");
  // The world's first frame: written out with line breaks between lines, and taken.
  cp::frame_drew(41, 100);
  CK(g_files.empty());
  cp::frame_drew(42, 700);
  const std::string& text = g_files["C:\\cap\\before-world-ops.txt"];
  CK(text.starts_with("frame 23 list 0x10 draw 301\nframe 23") && text.ends_with("frame 42 list 0x10 draw 6300"));
  CK(cd::ring().empty());
  // In the world, a frame not captured makes no line.
  g_presented = 50;
  cp::op(0x10, line);
  CK(asked == 6300 && cd::ring().empty());
  put_back(saved);
}

TEST(gpu_capture_diag_probe_and_black) {
  const cp::CaptureCalls saved = cp::capture_calls();
  cp::set_capture_calls(stand_ins());
  cd::set_diagnostics(true);
  afresh(nullptr, false);
  Fake t = texture_of(DXGI_FORMAT_B8G8R8A8_UNORM, 1920, 1080);
  auto* const texture = reinterpret_cast<ID3D12Resource*>(&t);
  // No buffer made: none, nothing copied.
  g_create = E_OUTOFMEMORY;
  CK(cp::probe(nullptr, nullptr, texture) == nullptr && g_boxes.empty());
  g_create = S_OK;
  // The grid: the centres of 4x4 cells.
  ID3D12Resource* const buffer = cp::probe(nullptr, nullptr, texture);
  REQUIRE(buffer != nullptr);
  REQUIRE(g_boxes.size() == 16);
  CK(g_boxes[0].left == 240 && g_boxes[0].top == 135 && g_boxes[0].right == 241 && g_boxes[0].back == 1);
  CK(g_boxes[15].left == 1680 && g_boxes[15].top == 945);
  // Black below 8; the brightest channel of the first three bytes of each slot (the fourth, alpha, not read).
  auto& bytes = reinterpret_cast<Fake*>(buffer)->bytes;
  bytes[3] = 255;
  bytes[15 * 512 + 2] = 7;
  CK(cp::black(buffer));
  bytes[512] = 8;
  CK(!cp::black(buffer));
  // A buffer not mapped: not black, no level kept.
  g_map_ok = false;
  CK(!cp::black(buffer));
  g_map_ok = true;
  CK(cp::recent_levels() == std::vector<u8>{7, 8});
  // The last 12 levels.
  for (u8 i = 0; i < 12; ++i) {
    bytes[512] = i;
    (void)cp::black(buffer);
  }
  CK(cp::recent_levels().size() == 12 && cp::recent_levels().front() == 7 && cp::recent_levels().back() == 11);
  delete reinterpret_cast<Fake*>(buffer);
  put_back(saved);
}

// capture.rs's probe_shape_tests.
TEST(gpu_capture_diag_probeable) {
  constexpr i32 kTexture2d = 3;
  constexpr i32 kTexture1d = 2;
  constexpr i32 kTexture3d = 4;
  // Multisampled.
  CK(!cd::probeable(27, 2, kTexture2d, 1920, 1080));
  CK(!cd::probeable(27, 4, kTexture2d, 1920, 1080));
  // Not TEXTURE2D.
  CK(!cd::probeable(27, 1, kTexture1d, 1920, 1080));
  CK(!cd::probeable(27, 1, kTexture3d, 1920, 1080));
  CK(!cd::probeable(27, 1, 0, 1920, 1080));
  // Degenerate extents.
  CK(!cd::probeable(27, 1, kTexture2d, 63, 1080));
  CK(!cd::probeable(27, 1, kTexture2d, 1920, 0));
  CK(!cd::probeable(27, 1, kTexture2d, 0, 0));
  // Formats outside the 8-bit colour set.
  CK(!cd::probeable(0, 1, kTexture2d, 1920, 1080));
  for (const i32 format : {27, 28, 29, 87, 90, 91}) {
    CK(cd::probeable(format, 1, kTexture2d, 1920, 1080));
    CK(cd::probeable(format, 1, kTexture2d, 64, 64));
  }
}
