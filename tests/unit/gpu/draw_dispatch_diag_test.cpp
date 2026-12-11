// draw.rs's diagnostics of State's dispatch, dispatch_mesh, draw and
// draw_indexed (gpu/draw_dispatch.h, gpu/draw_draw.h) and draw_diag.h's
// trace, reads, describe, FRAME, dropped and list_dropped_roots: without
// diagnostics nothing is kept or asked; with them, the asks in order, and
// what the refdiff gpu-draw-dispatch-diag cannot reach: `{:?}`'s escapes of
// control characters, FRAME's 256 lines and TRACED's 64, the constants'
// cut at 48 and the real helpers doing nothing when off.
#include <array>
#include <atomic>
#include <format>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "check.h"
#include "larp/gpu/draw_diag.h"
#include "larp/gpu/draw_dispatch.h"
#include "larp/gpu/draw_draw.h"

using namespace larp;
namespace dr = larp::gpu::draw;
namespace ds = larp::gpu::descriptor;
using larp::shader::ResourceType;
using larp::shader::RootType;

#define CK(...) CHECK((__VA_ARGS__))

namespace {

struct Shader {
  std::string hash = "0badf00d11";
};
struct Used {
  RootType root = RootType::Table;
  ResourceType kind = ResourceType::Srv;
  u8 slot = 0;
  u32 table_offset_dwords = 0;
};
struct Trans {
  std::vector<Used> used;
};
struct Stage {
  std::shared_ptr<Shader> shader = std::make_shared<Shader>();
  Trans t;
  const Trans& translated() const { return t; }
};
struct Pipe {
  bool compute = true;
  bool mesh = false;
  bool rects = false;
  std::vector<Stage> stages{Stage{}};
  std::string name = "cs";
};
struct Sent {
  void forget(bool, u32) {}
};
struct St {
  usize pipeline = 0x40;
  u32 topology = 4;
  usize depth = 0;
  std::vector<usize> targets;
  std::optional<u32> input_vertex;
  std::vector<dr::Viewport> viewports;
  std::vector<dr::Rect> scissors;
  std::vector<dr::Rect> hud_scissors;
  u8 hud_radar_group = 0;
  std::array<dr::VertexView, 1> vertex{dr::VertexView{0x5000, 96, 12}};
  std::vector<dr::Root> graphics;
  std::vector<dr::Root> compute;
  Sent sent;
  bool ready = true;
  bool masked_out() const { return false; }
  bool prepare(const dr::HostList*, bool) const { return ready; }
  bool prepare_for(const dr::HostList*, bool, bool) const { return ready; }
  const std::vector<dr::Root>& roots_ref(bool cs) const { return cs ? compute : graphics; }
};

// Each ask of the diagnostics said into `log`.
struct Fake {
  using Token = int;
  Pipe pipe;
  bool skipped = false;
  bool builder = false;
  bool no_pipeline = false;
  bool mesh = true;
  bool listed_frame = false;
  std::optional<std::pair<u64, u64>> extent;
  std::optional<ds::View> the_view;
  std::vector<std::string> log;

  bool is_skipped(usize) const { return skipped; }
  bool is_builder(usize) const { return builder; }
  const Pipe* host_pipeline(usize) const { return no_pipeline ? nullptr : &pipe; }
  void dropped() { log.emplace_back("dropped"); }
  void dispatched() {}
  void drawn() {}
  void once_builder() {}
  void once_no_pipeline(usize) {}
  void once_graphics() {}
  void once_mesh_cut(u32) {}
  void once_indexed_rects() {}
  void once_frontend() {}
  bool bind(St&, const dr::HostList*, const Pipe&, bool) const { return true; }
  std::array<u32, 3> groups_of(const Pipe&, std::array<u32, 3> n) const { return {n[0] / 64, n[1], n[2]}; }
  std::optional<std::pair<u32, u32>> group_base(const Pipe&) const { return std::nullopt; }
  template <class F>
  void note_program(const dr::HostList*, F&& what) {
    log.push_back("program " + what());
  }
  void compute_root_constant(const dr::HostList*, u32, u32, u32) {}
  void dispatch(const dr::HostList*, u32, u32, u32) { log.emplace_back("dispatch"); }
  std::optional<int> mesh_commands(const dr::HostList*) const {
    if (mesh) return 6;
    return std::nullopt;
  }
  void dispatch_mesh(int, u32, u32, u32) { log.emplace_back("mesh"); }
  bool queries_open(const dr::HostList*) const { return false; }
  void query_drawn(const dr::HostList*, bool) {}
  bool hudless_wanted() const { return false; }
  void before_target_draw(const dr::HostList*, usize, const Pipe&, bool) {}
  bool rectangles(const St&, const dr::HostList*, u32, u32) const { return true; }
  bool hud_layout_active() const { return false; }
  std::optional<int> host_copy_made(usize) const { return std::nullopt; }
  std::array<u64, 3> texture_desc(int) const { return {}; }
  std::optional<dr::Viewport> hud_layout_viewport(const dr::Viewport&, bool) const { return std::nullopt; }
  std::optional<std::pair<u32, u32>> native_output() const { return std::nullopt; }
  void viewports(const dr::HostList*, std::span<const dr::Viewport>) {}
  void scissors(const dr::HostList*, std::span<const dr::Rect>) {}
  void draw_instanced(const dr::HostList*, u32, u32, u32, u32) { log.emplace_back("draw"); }
  void draw_indexed_instanced(const dr::HostList*, u32, u32, u32, i32, u32) { log.emplace_back("indexed"); }
  void queried(const St&, const dr::HostList*, bool) {}
  // --- diagnostics ---
  void note_drop(usize) { log.emplace_back("drop"); }
  void note_why_of(usize, const std::string& why) { log.push_back("why " + why); }
  void list_dropped_roots(const St&, std::array<u32, 3> g) {
    log.push_back(std::format("roots {}x{}x{}", g[0], g[1], g[2]));
  }
  void note_dispatch_x(u64 threads, u64 groups) { log.push_back(std::format("x {} {}", threads, groups)); }
  template <class F>
  void note_op(const dr::HostList*, F&& line) {
    log.push_back("op " + line());
  }
  std::string op_text(const St&, std::string kind, bool compute) const {
    return std::format("{}{}", kind, compute ? " cs" : "");
  }
  void trace(const St&, std::string_view kind, u32 count, u32 first) {
    log.push_back(std::format("trace {} {} {}", kind, count, first));
  }
  void draw_bytes(const St&, const dr::HostList*, std::optional<dr::ByteView> v) {
    log.push_back(v ? "bytes record" : "bytes");
  }
  std::optional<dr::Cells> cells_before(const St&, const dr::HostList*) {
    log.emplace_back("cells before");
    return std::nullopt;
  }
  template <class F>
  Token record_before(const St&, const dr::HostList*, bool compute, F&& what) {
    log.push_back(std::format("record{} {}", compute ? " cs" : "", what()));
    return 1;
  }
  void passrec_after(const dr::HostList*, Token) { log.emplace_back("after"); }
  void cells_after(const St&, const dr::HostList*, std::optional<dr::Cells>) { log.emplace_back("cells after"); }
  void note_views(St&, const dr::HostList*, bool compute, std::optional<std::optional<std::pair<u64, u64>>> i) {
    log.push_back(std::format("views{}{}", compute ? " cs" : "", i ? " indirect" : ""));
  }
  void mark_dropped(usize) { log.emplace_back("marked"); }
  // --- trace's and describe's (the helpers run on this Fake too) ---
  bool debug_enabled() const { return true; }
  bool listed(u64) const { return listed_frame; }
  u64 presented() const { return 0; }
  std::optional<int> host_made(usize) const { return std::nullopt; }
  dr::TextureDesc resource_desc(int) const { return {}; }
  std::optional<ds::View> view(u64) const { return the_view; }
  std::optional<std::pair<u64, u64>> buffer_range(const ds::View&) const { return std::nullopt; }
  bool committed(u64, usize) const { return false; }
  bool read_into(u64, std::span<u8>) const { return false; }
  std::string debug_f32(f32) const { return "f"; }
  template <class F>
  void capture_op(usize list, F&& what) {
    log.push_back(std::format("capture {} {}", list, what()));
  }
  std::optional<std::pair<u64, u64>> shadow_extent(u64) const { return extent; }
};

// Diagnostics forced for one test, LARP_DIAGNOSTICS's say after.
struct Forced {
  explicit Forced(bool on) { dr::detail::set_diagnostics(on); }
  ~Forced() { dr::detail::set_diagnostics(std::nullopt); }
};

std::vector<std::string> g_lines;
void keep(std::string_view line) { g_lines.emplace_back(line); }

using Log = std::vector<std::string>;

}  // namespace

TEST(draw_dispatch_diag_off_keeps_nothing) {
  const Forced off(false);
  Fake a;
  St st;
  a.skipped = true;
  dr::dispatch_by(a, st, nullptr, 1, 1, 1, false);
  a.skipped = false;
  a.no_pipeline = true;
  dr::dispatch_by(a, st, nullptr, 1, 1, 1, false);
  a.no_pipeline = false;
  CK((a.log == Log{"dropped", "dropped"}));
  a.log.clear();
  dr::dispatch_by(a, st, nullptr, 640, 2, 1, true);
  CK((a.log == Log{"program dispatch cs", "dispatch"}));
  a.log.clear();
  a.pipe.compute = false;
  dr::draw_by(a, st, nullptr, 3, 1, 0, 0);
  dr::draw_indexed_by(a, st, nullptr, 3, 1, 0, 0, 0);
  a.mesh = false;
  dr::dispatch_mesh_by(a, st, nullptr, 5);
  CK((a.log == Log{"program draw cs", "draw", "program indexed cs", "indexed", "dropped"}));
  // The real helpers do nothing.
  (void)dr::take_frame();
  dr::State state;
  dr::trace(state, "draw", 3, 0);
  dr::mark_dropped(0x40);
  dr::list_dropped_roots(state, {1, 1, 1});
  CK(dr::take_frame().empty());
}

TEST(draw_dispatch_diag_dispatch_asks_in_order) {
  const Forced on(true);
  Fake a;
  St st;
  a.skipped = true;
  dr::dispatch_by(a, st, nullptr, 1, 2, 3, false);
  a.skipped = false;
  a.builder = true;
  dr::dispatch_by(a, st, nullptr, 1, 2, 3, false);
  a.builder = false;
  a.no_pipeline = true;
  dr::dispatch_by(a, st, nullptr, 1, 2, 3, false);
  a.no_pipeline = false;
  CK((a.log == Log{"dropped", "drop", "dropped",
                   "why a stage of the console's ray-tracing structure builder, which never runs", "dropped", "drop",
                   "roots 1x2x3"}));
  a.log.clear();
  // In threads: the threads and groups counted (the products wrap).
  dr::dispatch_by(a, st, nullptr, 640, 0x8000'0000, 0x8000'0000, true);
  CK((a.log == Log{"x 0 9223372036854775808", "op dispatch 10x2147483648x2147483648 cs",
                   "record cs dispatch 10x2147483648x2147483648", "dispatch", "after", "views cs"}));
  a.log.clear();
  dr::dispatch_by(a, st, nullptr, 640, 3, 1, true);
  CK(a.log.front() == "x 1920 30");
  a.log.clear();
  dr::dispatch_by(a, st, nullptr, 640, 3, 1, false);
  CK(a.log.front() == "op dispatch 640x3x1 cs");
}

TEST(draw_dispatch_diag_draws_ask_in_order) {
  const Forced on(true);
  Fake a;
  St st;
  a.pipe.compute = false;
  dr::dispatch_mesh_by(a, st, nullptr, 70'000);
  CK((a.log == Log{"trace mesh 65535 0", "op mesh 65535", "bytes", "cells before", "record mesh 65535", "mesh", "after",
                   "cells after", "views"}));
  a.log.clear();
  a.mesh = false;
  dr::dispatch_mesh_by(a, st, nullptr, 5);
  CK((a.log == Log{"trace mesh 5 0", "dropped", "marked"}));
  a.log.clear();
  dr::draw_by(a, st, nullptr, 9, 2, 30, 1);
  CK((a.log == Log{"trace draw 9 30", "op draw 9x2", "bytes", "cells before", "record draw 9x2 from 30 instance 1",
                   "draw", "after", "cells after", "views"}));
  a.log.clear();
  // Rectangles expanded: drawn as their triangles from 0.
  st.topology = dr::kRectangles;
  dr::draw_by(a, st, nullptr, 9, 2, 30, 1);
  CK(a.log[1] == "op draw 18x2" && a.log[4] == "record draw 18x2 from 0 instance 1");
  a.log.clear();
  // Indexed rectangles: not drawn, marked.
  dr::draw_indexed_by(a, st, nullptr, 6, 1, 4, -2, 0);
  CK((a.log == Log{"trace indexed 6 4", "dropped", "marked"}));
  a.log.clear();
  st.topology = 4;
  dr::draw_indexed_by(a, st, nullptr, 6, 1, 4, -2, 3);
  CK(a.log[4] == "record indexed 6x1 from 4 base -2 instance 3" && a.log[5] == "indexed");
}

TEST(draw_dispatch_diag_frame_and_traced) {
  const Forced on(true);
  (void)dr::take_frame();
  // Marking with no line: nothing.
  dr::detail::frame_mark_dropped();
  CK(dr::take_frame().empty());
  Fake a;
  St st;
  st.graphics = {dr::RootTable{0x100}};
  a.pipe.compute = false;
  a.pipe.stages[0].t.used = {Used{RootType::Table, ResourceType::Uav, 0, 2},
                             Used{static_cast<RootType>(2), static_cast<ResourceType>(7), 1, 0}};
  a.the_view = ds::Sampler{};
  g_lines.clear();
  dr::detail::set_line_sink(&keep);
  dr::detail::traced().store(62);
  for (u32 i = 0; i < 300; ++i) dr::trace_by(a, st, "draw", i, 1);
  // Two logged before TRACED's 64; then those of a listed frame only.
  a.listed_frame = true;
  dr::trace_by(a, st, "indexed", 7, 2);
  dr::detail::set_line_sink(nullptr);
  REQUIRE(g_lines.size() == 3);
  CK(g_lines[0] ==
     "draw draw 0 from 1 topology 4 pipeline 0x40 targets [] vb 0x5000+96 stride 12 reads [\"0badf00d11 Uav s0+2: "
     "Sampler([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])\", \"0badf00d11 Other(7) s1+0: Other(2)\"]");
  CK(g_lines[2].starts_with("draw indexed 7 from 2 "));
  // The frame keeps 256 lines; the last marked.
  dr::mark_dropped_by(a, 0x40);
  const std::vector<std::string> frame = dr::take_frame();
  REQUIRE(frame.size() == 256);
  CK(frame[0] == g_lines[0].substr(5) && frame[255].starts_with("draw 255 from 1 ") &&
     frame[255].ends_with("Other(2)\"] DROPPED"));
  CK(dr::take_frame().empty());
}

TEST(draw_dispatch_diag_texts) {
  using dr::detail::debug_str;
  CK(debug_str("a\"b\\c\td\ne\rf'g") == "\"a\\\"b\\\\c\\td\\ne\\rf'g\"");
  CK(debug_str(std::string_view("\0\x01\x1f\x7f\xc3\xa9", 6)) == "\"\\0\\u{1}\\u{1f}\\u{7f}\xc3\xa9\"");
  CK(dr::detail::debug_strs(std::vector<std::string>{}) == "[]");
  CK(dr::detail::debug_root(RootType::SamplerHeap) == "SamplerHeap");
  CK(dr::detail::debug_root(static_cast<RootType>(70)) == "Other(70)");
  CK(dr::detail::debug_kind(ResourceType::Cbv) == "Cbv");
  CK(dr::detail::debug_kind(static_cast<ResourceType>(255)) == "Other(255)");
  Fake a;
  // `{:?}` cut at 60 characters; a constant not committed in decimal.
  ds::ConsoleSampler cs;
  cs.desc.fill(123456);
  const std::string s = dr::describe_by(a, ds::View{cs});
  CK(s.size() == 60 && s.starts_with("ConsoleSampler([123456, 123456, "));
  CK(dr::describe_by(a, ds::View{ds::Constant{0x30000, 64}}) == "Constant(196608, 64)");
  CK(dr::describe_by(a, std::nullopt) == "no view");
  // The constants' first 48 words; views with their buffer or none.
  St st;
  dr::RootConstants c;
  for (u32 i = 0; i < 50; ++i) c.words.push_back(i);
  st.compute = {std::monostate{}, dr::RootTable{0x40}, std::move(c), dr::RootView{0x2000, 0}};
  a.log.clear();
  dr::list_dropped_roots_by(a, st, {1, 2, 3});
  REQUIRE(a.log.size() == 1);
  CK(a.log[0].starts_with("capture 0   its roots (1x2x3): 1=table 0x40 2=constants [0, 1, 2, "));
  CK(a.log[0].ends_with(", 2d, 2e, 2f] 3=view 0x2000 in no buffer"));
  a.extent = std::pair<u64, u64>{0x1f00, 0x400};
  st.compute = {dr::RootView{0x2000, 16}};
  a.log.clear();
  dr::list_dropped_roots_by(a, st, {1, 1, 1});
  CK(a.log[0] == "capture 0   its roots (1x1x1): 0=view 0x2000 of 16 bytes in buffer 0x1f00+0x400");
}
