// draw.rs's diagnostics of State::execute_indirect and the shared helpers
// (gpu/draw_diag.h, gpu/draw_indirect.h): without diagnostics nothing is
// kept or asked; with them, what the refdiff gpu-draw-indirect-diag cannot
// reach: record_check's tag as Rust's from_str_radix reads it, ViewKey's
// meeting, Views' reuse and State::clear, Shadow::placement, split_report
// with EXEMPT_ASKED not wired, and the real helpers doing nothing when off.
#include "larp/gpu/draw_diag.h"

#include <array>
#include <atomic>
#include <format>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "check.h"
#include "larp/gpu/draw_indirect.h"
#include "larp/gpu/shadow_copy.h"

using namespace larp;
namespace dr = larp::gpu::draw;
namespace sh = larp::gpu::shadow;

#define CK(...) CHECK((__VA_ARGS__))

namespace {

struct Input {
  bool per_instance = false;
};
struct Shader {
  std::string hash = "0badf00d11";
};
struct Stage {
  std::shared_ptr<Shader> shader = std::make_shared<Shader>();
};
struct Pipe {
  bool compute = true;
  bool mesh = false;
  bool rects = false;
  std::vector<Input> inputs;
  std::vector<Stage> stages{Stage{}};
  std::string name = "cs";
};
struct Copy {
  u64 start = 0;
  int buffer = 1;
  u64 offset(u64 address) const { return address - start; }
};
struct Memo {
  bool none = false;
  std::shared_ptr<Copy> find(u64 address, u64, dr::Asker) const {
    if (none) return nullptr;
    return std::make_shared<Copy>(Copy{address & ~u64{0xFFF}, 1});
  }
};
struct Sent {
  void forget(bool, u32) {}
};
struct St {
  usize pipeline = 0x40;
  u32 topology = 4;
  usize host_pipeline = 7;
  std::array<usize, 2> host_roots{5, 6};
  Memo memo;
  Sent sent;
  bool masked_out() const { return false; }
  bool prepare(const dr::HostList*, bool) const { return true; }
  bool prepare_for(const dr::HostList*, bool, bool) const { return true; }
};

// Each ask said into `log`.
struct Fake {
  using Token = int;
  Pipe pipe;
  bool skipped = false;
  bool no_pipeline = false;
  std::optional<std::pair<u32, u32>> base;
  std::optional<gpu::indirect::Bound> exempt;
  bool checked = false;
  std::vector<std::string> log;

  bool is_skipped(usize) const { return skipped; }
  bool is_builder(usize) const { return false; }
  const Pipe* host_pipeline(usize) const { return no_pipeline ? nullptr : &pipe; }
  void once_made_rects() {}
  std::optional<int> host_signature(u32 kind, u32 stride) const { return static_cast<int>(kind * 100 + stride); }
  std::optional<std::pair<u32, u32>> group_base(const Pipe&) const { return base; }
  std::optional<gpu::indirect::Bound> bounded(const std::string&) const { return exempt; }
  void refresh(const std::shared_ptr<Copy>&, const dr::HostList*, u64, u64) {}
  std::optional<std::pair<int, u64>> bound_split(const dr::HostList*, int, u64) const {
    return std::pair<int, u64>{9, 0x300};
  }
  bool bind(St&, const dr::HostList*, const Pipe&, bool) const { return true; }
  template <class F>
  void note_program(const dr::HostList*, F&& what) {
    log.push_back("program " + what());
  }
  void compute_root_constant(const dr::HostList*, u32, u32, u32) {}
  void execute_indirect(const dr::HostList*, int, u32, int, u64, const int*, u64) { log.emplace_back("execute"); }
  void drawn() {}
  void dispatched() {}
  // --- diagnostics ---
  void note_drop(usize) { log.emplace_back("drop"); }
  void note_why(const std::string& why) { log.push_back("why " + why); }
  bool record_check(const dr::HostList*, int, u64, u32 tag) {
    log.push_back(std::format("check {:x}", tag));
    return checked;
  }
  template <class F>
  void note_op(const dr::HostList*, F&& line) {
    log.push_back("op " + line());
  }
  std::string op_text(const St&, std::string kind, bool) const { return kind; }
  u64 copy_id(const std::shared_ptr<Copy>&) const { return 3; }
  std::string_view placement(const std::shared_ptr<Copy>&) const { return "card"; }
  void draw_bytes(const St&, const dr::HostList*, std::optional<dr::BasicByteView<int>> v) {
    log.push_back("bytes " + (v && v->host ? v->host->what : std::string("-")));
  }
  std::optional<dr::Cells> cells_before(const St&, const dr::HostList*) {
    log.emplace_back("cells before");
    return std::nullopt;
  }
  template <class F>
  Token record_before(const St&, const dr::HostList*, bool, F&& what) {
    log.push_back("record " + what());
    return 1;
  }
  void passrec_after(const dr::HostList*, Token) { log.emplace_back("after"); }
  void cells_after(const St&, const dr::HostList*, std::optional<dr::Cells>) { log.emplace_back("cells after"); }
  void note_views(St&, const dr::HostList*, bool, std::optional<std::optional<std::pair<u64, u64>>> indirect) {
    log.push_back(indirect && *indirect ? "views record" : "views clamped");
  }
};

// Diagnostics forced for one test, LARP_DIAGNOSTICS's say after.
struct Forced {
  explicit Forced(bool on) { dr::detail::set_diagnostics(on); }
  ~Forced() { dr::detail::set_diagnostics(std::nullopt); }
};

std::vector<std::string> g_lines;
void keep(std::string_view line) { g_lines.emplace_back(line); }

}  // namespace

TEST(draw_diag_off_keeps_nothing) {
  const Forced off(false);
  CK(!dr::diagnostics());
  Fake a;
  St st;
  // Dropped: no reason counted.
  a.skipped = true;
  CK(!dr::execute_indirect_by(a, st, nullptr, dr::kIndirectDispatch, 12, 1, 0x1010, std::nullopt));
  a.skipped = false;
  a.pipe.compute = false;
  CK(!dr::execute_indirect_by(a, st, nullptr, dr::kIndirectDispatch, 12, 1, 0x1010, std::nullopt));
  CK(a.log.empty());
  // Run as made by the count's bound: no check, the program noted as
  // without diagnostics, nothing else asked.
  a.pipe.compute = true;
  a.base = std::pair<u32, u32>{3, 1};
  a.exempt = gpu::indirect::Bound::Writer;
  a.checked = true;
  CK(dr::execute_indirect_by(a, st, nullptr, dr::kIndirectDispatch, 12, 1, 0x1010, std::nullopt));
  CK((a.log == std::vector<std::string>{"program indirect cs", "execute"}));
  CK(st.host_pipeline == 7 && st.host_roots[1] == 6);
  // The counts of note_based were not kept: the report says none.
  g_lines.clear();
  dr::detail::set_line_sink(&keep);
  dr::split_report(1.0);
  dr::detail::set_line_sink(nullptr);
  REQUIRE(g_lines.size() == 2);
  CK(g_lines[0].find("per frame: 0.0 executed as the title made them (0.0 bounded") != std::string::npos);
  CK(g_lines[0].ends_with("(0 programs), by program, most first: "));
  // The real helpers do nothing.
  dr::State state;
  state.targets = {0x10};
  CK(!dr::cells_before(state, nullptr));
  CK(dr::record_before(state, nullptr, false, [] { return std::string("x"); }) == nullptr);
  dr::note_views(state, nullptr, true, std::nullopt);
  CK(state.uav_views.list == 0 && state.uav_views.keys.empty());
}

TEST(draw_diag_indirect_asks_in_order) {
  const Forced on(true);
  // (The counts start again.)
  dr::detail::set_line_sink(&keep);
  dr::split_report(1.0);
  dr::detail::set_line_sink(nullptr);
  Fake a;
  St st;
  // Skipped and without a host pipeline: note_drop.
  a.skipped = true;
  CK(!dr::execute_indirect_by(a, st, nullptr, dr::kIndirectDraw, 16, 1, 0x1010, std::nullopt));
  a.skipped = false;
  a.no_pipeline = true;
  CK(!dr::execute_indirect_by(a, st, nullptr, dr::kIndirectDraw, 16, 1, 0x1010, std::nullopt));
  a.no_pipeline = false;
  CK((a.log == std::vector<std::string>{"drop", "drop"}));
  a.log.clear();
  // A mismatch and the arguments outside title buffers: why.
  CK(!dr::execute_indirect_by(a, st, nullptr, dr::kIndirectDraw, 16, 1, 0x1010, std::nullopt));
  st.memo.none = true;
  CK(!dr::execute_indirect_by(a, st, nullptr, dr::kIndirectDispatch, 12, 1, 0x1010, std::nullopt));
  st.memo.none = false;
  CK((a.log == std::vector<std::string>{"why indirect kind 0: pipeline mismatch (compute true, mesh false, topology 4)",
                                        "why indirect kind 2: arguments outside title buffers"}));
  a.log.clear();
  // Executed as made, checked: the state's compute pipeline and root
  // forgotten; the tag the hash's first eight digits.
  a.base = std::pair<u32, u32>{3, 1};
  a.exempt = gpu::indirect::Bound::Screen;
  a.checked = true;
  CK(dr::execute_indirect_by(a, st, nullptr, dr::kIndirectDispatch, 12, 1, 0x1010, std::nullopt));
  CK((a.log == std::vector<std::string>{"check badf00d", "op indirect kind 2 max 1 at 0x1010", "bytes copy 3 card",
                                        "record indirect kind 2 max 1 stride 12 at 0x1010", "execute", "after",
                                        "cells after", "views record"}));
  CK(st.host_pipeline == 0 && st.host_roots[0] == 5 && st.host_roots[1] == 0);
  a.log.clear();
  // In parts: no check, the record's bytes not read, clamped; a draw asks
  // the cells before.
  a.exempt.reset();
  CK(dr::execute_indirect_by(a, st, nullptr, dr::kIndirectDispatch, 12, 1, 0x1010, std::nullopt));
  CK(a.log[0] == "op indirect kind 2 max 1 at 0x1010" && a.log[1] == "bytes -");
  CK(a.log[2] == "record indirect kind 2 max 1 stride 12 at 0x1010 in parts" && a.log.back() == "views clamped");
  a.log.clear();
  a.pipe.compute = false;
  a.base.reset();
  CK(dr::execute_indirect_by(a, st, nullptr, dr::kIndirectDraw, 16, 2, 0x1010, std::nullopt));
  CK(a.log[2] == "cells before");
  // The note_based counts: one exempt by its screen's tiles, one split.
  g_lines.clear();
  dr::detail::set_line_sink(&keep);
  dr::split_report(2.0);
  dr::detail::set_line_sink(nullptr);
  REQUIRE(g_lines.size() == 2);
  CK(g_lines[0].find("0.5 executed as the title made them (0.0 bounded by the CPU's caps, 0.0 by their writer's "
                     "groups, 0.5 by the screen's tiles") != std::string::npos);
  CK(
      g_lines[0].ends_with("0.5 executed in two parts through our clamp pass (1 programs), by program, most first: "
                           "0badf00d11 0.5"));
  // EXEMPT_ASKED not wired: read as none.
  CK(g_lines[1].ends_with("0.0 per frame; the most groups in x one asked: 0; a program one of them was of: none"));
}

TEST(draw_diag_hash_tag) {
  using dr::detail::hash_tag;
  CK(hash_tag("1a2b3c4d5e6f7081") == 0x1a2b'3c4du);
  CK(hash_tag("ABCDEF01") == 0xabcd'ef01u);
  // A leading '+' taken; '-' not (unsigned), nor a lone sign's digits.
  CK(hash_tag("+fedcba98") == 0x0fed'cba9u);
  CK(!hash_tag("-1234567"));
  CK(!hash_tag("++123456"));
  CK(!hash_tag("1234567"));
  CK(!hash_tag("12345g78"));
  // The eighth byte inside a character: none; ending one: read (and fails
  // on its byte).
  CK(!hash_tag("0011223\xc3\xa9"));
  CK(
      !hash_tag("001122\xc3\xa9"
                "0"));
  CK(hash_tag("ffffffff\xc3\xa9") == 0xffff'ffffu);
}

TEST(draw_diag_view_keys_and_views) {
  const auto r = [](u64 a, u64 b) { return dr::ViewKey::range(a, b); };
  CK(r(0, 8).meets(r(4, 12)) && !r(0, 8).meets(r(8, 12)) && !r(8, 12).meets(r(0, 8)));
  CK(dr::ViewKey::texture(5).meets(dr::ViewKey::texture(5)) && !dr::ViewKey::texture(5).meets(r(0, 8)));
  CK(!(dr::ViewKey::texture(5) == r(5, 0)));
  dr::Views v;
  v.list = 9;
  v.indirect = true;
  v.bound.push_back(dr::ViewBound{r(0, 8), 1, 2});
  v.keys.push_back(r(0, 8));
  v.reuse();
  CK(v.list == 0 && !v.indirect && v.bound.empty() && v.keys.empty());
  dr::State st;
  st.uav_views.list = 3;
  st.uav_views.bound.push_back(dr::ViewBound{r(0, 8), 1, std::nullopt});
  st.clear();
  CK(st.uav_views.list == 0 && st.uav_views.bound.empty());
}

TEST(draw_diag_shadow_placement) {
  const sh::ShadowRef c = sh::Shadow::make(nullptr, nullptr, 0x1000'0000, 0x20000, 0x1000);
  CK(c->placement() == "pcb");
  c->window = true;
  CK(c->placement() == "pcw");
  c->mapped = true;
  CK(c->placement() == "mapped");
  c->owned_memory = true;
  CK(c->placement() == "owned");
  c->fed_heap = true;
  CK(c->placement() == "fed");
  c->pieces = true;
  CK(c->placement() == "pieces");
  c->pieces = false;
  c->fed_heap = false;
  c->owned_memory = false;
  c->mapped = false;
  c->window = false;
}
