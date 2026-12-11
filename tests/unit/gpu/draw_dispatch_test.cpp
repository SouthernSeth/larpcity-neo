// draw.rs's State::dispatch and State::dispatch_mesh (gpu/draw_dispatch.h,
// gpu-draw-8c): a dispatch over PART groups in parts with the group number
// set before each; dropped dispatches counted; a mesh dispatch cut to 65,535
// groups and dropped without the list's ID3D12GraphicsCommandList6. Through
// the templates with a stand-in of what they ask. The refdiff mode
// gpu-draw-dispatch runs them against the Rust's lines.
#include <array>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "check.h"
#include "larp/gpu/draw_dispatch.h"

using namespace larp;
namespace dr = larp::gpu::draw;

#define CK(...) CHECK((__VA_ARGS__))

namespace {

struct Pipe {
  bool compute = true;
  std::string name = "cs";
};

struct Sent {
  std::vector<std::pair<bool, u32>> forgot;
  void forget(bool compute, u32 param) { forgot.emplace_back(compute, param); }
};

struct St {
  usize pipeline = 0x40;
  Sent sent;
  bool masked = false;
  bool ready = true;
  bool masked_out() const { return masked; }
  bool prepare_for(const dr::HostList*, bool, bool) const { return ready; }
};

struct Fake : dr::DrawDiagNone {
  Pipe pipe;
  bool has_pipe = true;
  bool skipped = false;
  bool binds = true;
  bool has_mesh = true;
  bool queries = true;
  std::optional<std::pair<u32, u32>> base;
  int dropped_ = 0, dispatched_ = 0, drawn_ = 0;
  std::vector<std::tuple<u32, u32, u32>> constants, dispatches, meshes;
  std::vector<std::string> notes;
  std::vector<bool> counted;

  bool is_skipped(usize) const { return skipped; }
  bool is_builder(usize) const { return false; }
  const Pipe* host_pipeline(usize) const { return has_pipe ? &pipe : nullptr; }
  void dropped() { ++dropped_; }
  void dispatched() { ++dispatched_; }
  void drawn() { ++drawn_; }
  void once_builder() {}
  void once_no_pipeline(usize) {}
  void once_graphics() {}
  void once_mesh_cut(u32) {}
  bool bind(St&, const dr::HostList*, const Pipe&, bool) const { return binds; }
  std::array<u32, 3> groups_of(const Pipe&, std::array<u32, 3> n) const { return {n[0] / 64, n[1], n[2]}; }
  std::optional<std::pair<u32, u32>> group_base(const Pipe&) const { return base; }
  template <class F>
  void note_program(const dr::HostList*, F&& what) {
    notes.push_back(what());
  }
  void compute_root_constant(const dr::HostList*, u32 param, u32 value, u32 dword) {
    constants.emplace_back(param, value, dword);
  }
  void dispatch(const dr::HostList*, u32 x, u32 y, u32 z) { dispatches.emplace_back(x, y, z); }
  std::optional<int> mesh_commands(const dr::HostList*) const {
    if (has_mesh) return 6;
    return std::nullopt;
  }
  void dispatch_mesh(int, u32 x, u32 y, u32 z) { meshes.emplace_back(x, y, z); }
  bool queries_open(const dr::HostList*) const { return queries; }
  void query_drawn(const dr::HostList*, bool ran) { counted.push_back(ran); }
};

}  // namespace

TEST(draw_dispatch_in_parts_over_part_groups) {
  // (Without diagnostics: the program is noted by note_program.)
  dr::detail::set_diagnostics(false);
  Fake a;
  St st;
  a.base = std::pair<u32, u32>{3, 1};
  dr::dispatch_by(a, st, nullptr, 150'000, 2, 1, false);
  REQUIRE(a.dispatches.size() == 3);
  CK((a.dispatches[0] == std::tuple<u32, u32, u32>{65'535, 2, 1}));
  CK((a.dispatches[2] == std::tuple<u32, u32, u32>{150'000 - 2 * 65'535, 2, 1}));
  REQUIRE(a.constants.size() == 4);
  CK((a.constants[1] == std::tuple<u32, u32, u32>{3, 65'535, 1}));
  CK((a.constants[3] == std::tuple<u32, u32, u32>{3, 0, 1}));
  CK((st.sent.forgot == std::vector<std::pair<bool, u32>>{{true, 3}}));
  CK(a.dispatched_ == 1 && a.dropped_ == 0);
  CK((a.notes == std::vector<std::string>{"dispatch cs"}));
  // In threads: groups of the program's size, at once.
  dr::dispatch_by(a, st, nullptr, 150'000, 2, 1, true);
  REQUIRE(a.dispatches.size() == 4);
  CK((a.dispatches[3] == std::tuple<u32, u32, u32>{150'000 / 64, 2, 1}));
  dr::detail::set_diagnostics(std::nullopt);
}

TEST(draw_dispatch_dropped_and_counted) {
  Fake a;
  St st;
  a.has_pipe = false;
  dr::dispatch_by(a, st, nullptr, 1, 1, 1, false);
  CK(a.dropped_ == 1 && a.dispatches.empty());
  CK(dr::program_text_by(a, st, "dispatch") == "dispatch");
  a.has_pipe = true;
  a.pipe.compute = false;
  dr::dispatch_by(a, st, nullptr, 1, 1, 1, false);
  CK(a.dropped_ == 1 && a.dispatches.empty());
  a.pipe.compute = true;
  a.binds = false;
  dr::dispatch_by(a, st, nullptr, 1, 1, 1, false);
  CK(a.dropped_ == 2 && a.dispatched_ == 0);
}

TEST(draw_dispatch_mesh_cut_and_dropped) {
  // (Without diagnostics: the program is noted by note_program.)
  dr::detail::set_diagnostics(false);
  Fake a;
  St st;
  dr::dispatch_mesh_by(a, st, nullptr, 70'000);
  REQUIRE(a.meshes.size() == 1);
  CK((a.meshes[0] == std::tuple<u32, u32, u32>{65'535, 1, 1}));
  CK(a.drawn_ == 1 && a.dropped_ == 0);
  CK((a.notes == std::vector<std::string>{"mesh cs"}));
  CK((a.counted == std::vector<bool>{true}));
  a.has_mesh = false;
  dr::dispatch_mesh_by(a, st, nullptr, 5);
  CK(a.meshes.size() == 1 && a.dropped_ == 1);
  CK((a.counted == std::vector<bool>{true, false}));
  st.masked = true;
  dr::dispatch_mesh_by(a, st, nullptr, 5);
  CK(a.dropped_ == 1 && a.counted.size() == 2);
  dr::detail::set_diagnostics(std::nullopt);
}
