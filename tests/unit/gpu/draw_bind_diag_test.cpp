// draw.rs's State::bind with its diagnostics (gpu/draw_bind.h): nothing
// asked or kept with them off; where bind_by asks them in a stage bind;
// CastUse's reads and `both`; watch_picks_by's table and floats; BindDiag's
// hooks (null: nothing) and bind() asking the watch only with them on. The
// refdiff mode gpu-draw-bind-diag runs bind_by against the Rust's lines.
#include <array>
#include <bit>
#include <cstring>
#include <format>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include "check.h"
#include "larp/gpu/draw_bind.h"
#include "larp/gpu/draw_ready.h"
#include "larp/gpu/pipeline.h"

using namespace larp;
namespace dr = larp::gpu::draw;
namespace ds = larp::gpu::descriptor;
using larp::shader::RootType;

#define CK(...) CHECK((__VA_ARGS__))

namespace {

struct Shader {
  std::string_view stage = "pixel";
  std::string hash = "h1";
};
struct Host {
  std::vector<gpu::UserData> user_data;
};
struct Translated {
  Host host;
  bool stores = false;
  bool stores_by_address = false;
};
struct Plan {
  bool lists = false;
  bool memory = false;
  bool structures = false;
  std::array<std::optional<std::pair<u8, u32>>, 4> structure_user{};
  std::vector<u32> table_used;
  [[nodiscard]] bool is_biased(u8) const noexcept { return false; }
};
struct Stage {
  std::shared_ptr<Shader> shader = std::make_shared<Shader>();
  std::optional<std::pair<u32, u32>> user_data;
  std::vector<std::pair<u8, u32>> root_cbvs, root_srvs, root_uavs;
  bool walks_listed = false;
  bool heap_structures = false;
  Plan plan;
  Translated t;
  [[nodiscard]] const Translated& translated() const { return t; }
};
struct Pipe {
  usize pso = 0x20;
  usize root = 0x30;
  std::string name = "p";
  std::vector<Stage> stages;
};

struct Sent {
  void set(const dr::HostList*, bool, u32, dr::Arg, u64) {}
  void constants(const dr::HostList*, bool, u32, std::span<const u32>) {}
  void begin(bool) {}
};
struct St {
  std::array<usize, 2> heaps{1, 0};
  std::array<usize, 2> host_heaps{};
  std::array<usize, 2> host_roots{};
  usize host_pipeline = 0;
  u64 targets_key = 0;
  std::vector<dr::Root> roots;
  Sent sent;
  struct {
    std::vector<std::pair<u8, u32>> made;
    std::vector<u32> values;
  } scratch;
  template <class F>
  void bind_root_if_changed(bool cs, usize root, F&& set) {
    if (host_roots[cs ? 1 : 0] != root) {
      set();
      host_roots[cs ? 1 : 0] = root;
    }
  }
  void set_again(const dr::HostList*) {}
  std::string targets_name() const { return "t"; }
  const std::vector<dr::Root>& roots_ref(bool) const { return roots; }
  std::optional<dr::MemoryReady> memory_ready(const dr::HostList*, bool, bool) { return dr::MemoryReady{}; }
  u32 host_word(bool, u32, u8, u32, const dr::MemoryReady*) const { return 0x70; }
  u32 user_value(bool, u8, RootType, u32) const { return 0x50; }
  std::optional<u64> structure_view_address(bool, u8, u32) const { return std::nullopt; }
  std::optional<std::tuple<dr::HostRef, u64, u64, u64>> upload_view(const dr::HostList*, u64) { return std::nullopt; }
};

// What bind asks: the tables read through no list, a CAST_USE read and write
// of texture 5 made while they are walked (both ways).
struct Fake {
  using Heap = usize;
  bool memo_scope(const dr::HostList*) { return false; }
  bool pass_state_left(const dr::HostList*) { return false; }
  bool draws_by_pipeline() { return false; }
  template <class F>
  void mark(const dr::HostList*, u64, F&&) {}
  std::string pipeline_name(const Pipe& p) { return p.name; }
  usize id(usize o) { return o; }
  void cast_use_clear() { dr::cast_use().clear(); }
  std::optional<Heap> heap_host(usize h) { return 0x100 + h; }
  void keep(const dr::HostList*, usize) {}
  void descriptor_heaps(const dr::HostList*, std::span<const Heap>) {}
  void root_signature(const dr::HostList*, bool, usize) {}
  void pipeline_state(const dr::HostList*, usize) {}
  void used_pipeline(const dr::HostList*, const std::string&) {}
  void walks_bound(const std::string&) {}
  bool heap_structures(const dr::HostList*, const std::string&) { return true; }
  void walks_unbuilt(const std::string&) {}
  void set_stores(bool) {}
  std::optional<u64> table_lists(St&, const dr::HostList*, const Translated&, const Plan&, bool,
                                 std::vector<std::pair<u8, u32>>&) {
    return 0x900;
  }
  void sampler_tables(St&, const dr::HostList*, const std::vector<u32>&, bool) {
    (void)dr::cast_use().read(5);
    dr::cast_use().wrote(5);
  }
  void once_lists() {}
  void once_memory() {}
  u32 view_bias(St&, bool, u8) { return 3; }
  std::optional<std::pair<u64, u64>> rt_structure(const dr::HostList*, std::optional<u64>, const std::string&, u32) {
    return std::nullopt;
  }
  std::optional<u64> heap_buffers(St&, const dr::HostList*) { return std::nullopt; }
  std::optional<u64> view_shifts(St&, const dr::HostList*) { return std::nullopt; }
  void once_strides() {}
  void once_shifts() {}
  void once_unset_read(u8) {}
  void once_unset_write(u8) {}
  void once_positions(u8) {}
  bool root_srv_at(St&, const dr::HostList*, std::optional<u64>, u32, bool) { return true; }
  std::optional<u64> root_srv(St&, const dr::HostList*, u64, u64, bool) { return 0x60; }
  std::optional<u64> root_view(St&, const dr::HostList*, u64, u64) { return std::nullopt; }
  std::optional<u64> rt_pool() { return std::nullopt; }
  std::optional<u64> rt_counters() { return 0x44; }
  bool root_uav(St&, const dr::HostList*, std::optional<u64>, u32, bool, bool) { return true; }
};

// The diagnostics bind_by asks, noted in order.
struct Fed {
  std::string* said;
  bool on;
  Fed(std::string* s, bool o) : said(s), on(o) {}
  Fed(const Fed&) = delete;
  Fed& operator=(const Fed&) = delete;
  ~Fed() {
    if (on) *said += " fe";
  }
};
struct Diag {
  bool kept = true;
  std::string said;
  bool on() const { return kept; }
  void cast_use_keep() {
    said += " keep";
    dr::cast_use().keep = true;
  }
  template <class S, class P>
  void watch_picks(const S&, const P&, bool) {
    said += " watch";
  }
  Fed fed_stage(bool on, const Stage& s) {
    if (on) said += " fb" + s.shader->hash;
    return Fed(&said, on);
  }
  void walker_bound(const std::string& hash) { said += " wk" + hash; }
  void nullviews_begin() { said += " nb"; }
  void nullviews_end(const Stage& s) { said += " ne" + std::string(s.shader->stage); }
  void nullviews_clear() { said += " nc"; }
  void nullviews_root_made(const Stage&) { said += " nr"; }
  void drawstat_add(usize what, u64 n) { said += " da" + std::to_string(what) + "." + std::to_string(n); }
  bool cast_use_both() { return dr::cast_use().both; }
  void both_ways(const std::string& name) { said += " bw" + name; }
};

Pipe one_stage_pipe() {
  Pipe p;
  Stage s;
  s.plan.memory = true;
  s.plan.table_used = {1};
  s.root_srvs = {{2, 6}};
  s.root_uavs = {{3, 7}};
  p.stages.push_back(s);
  return p;
}

}  // namespace

TEST(draw_bind_diag_off_keeps_nothing) {
  Fake a;
  St st;
  st.roots = {dr::RootTable{}, dr::RootTable{}, dr::RootView{0x1000, 0}, dr::RootView{0x2000, 0}};
  const Pipe p = one_stage_pipe();
  Diag d;
  d.kept = false;
  CK(dr::bind_by(a, st, nullptr, p, false, d));
  CK(d.said.empty());
  // CastUse kept nothing: its reads were not kept, nor `both`.
  CK(dr::cast_use().reads.empty() && !dr::cast_use().both && !dr::cast_use().keep);
  // And without a `D` at all.
  CK(dr::bind_by(a, st, nullptr, p, false));
  CK(dr::cast_use().reads.empty() && !dr::cast_use().both);
}

TEST(draw_bind_diag_asks_in_a_stage_bind) {
  Fake a;
  St st;
  st.roots = {dr::RootTable{}, dr::RootTable{}, dr::RootView{0x1000, 0}, dr::RootView{0x2000, 0}};
  Pipe p = one_stage_pipe();
  Diag d;
  CK(dr::bind_by(a, st, nullptr, p, false, d));
  CK(d.said == " keep watch fbh1 wkh1 nb da21.1 nepixel nc nr nc nr fe bwp");
  CK(dr::cast_use().reads == std::vector<usize>{5});
  // Without memory or structures no walker; a stage that reads no tables,
  // or reads them through lists, is not drawstat's LIST_NONE (and here makes
  // no CAST_USE read: no both_ways).
  p.stages[0].plan.memory = false;
  p.stages[0].plan.table_used.clear();
  d.said.clear();
  CK(dr::bind_by(a, st, nullptr, p, false, d));
  CK(d.said == " keep watch fbh1 nb nepixel nc nr nc nr fe bwp");
  p.stages[0].plan.lists = true;
  p.stages[0].plan.table_used = {1};
  d.said.clear();
  CK(dr::bind_by(a, st, nullptr, p, false, d));
  CK(d.said == " keep watch fbh1 nb nepixel nc nr nc nr fe");
}

TEST(draw_bind_diag_cast_use_both_ways) {
  dr::CastUse c;
  // Not kept: the reads are not noted.
  c.wrote(1);
  CK(c.read(1));
  CK(c.reads.empty() && !c.both);
  c.clear();
  c.keep = true;
  CK(!c.read(2));
  CK(!c.both);
  c.wrote(3);
  CK(!c.both);
  // Moved to unordered access after a read through another format.
  c.wrote(2);
  CK(c.both);
  CK((c.reads == std::vector<usize>{2}));
  c.clear();
  CK(!c.keep && c.reads.empty() && !c.both && c.written.empty());
  // Read after it was moved.
  c.keep = true;
  c.wrote(4);
  CK(c.read(4) && c.both);
}

namespace {

// watch_picks_by's asks: the heap's view, peeks of indices and floats.
struct Picks {
  using Host = usize;
  const dr::PickWatch* watch = nullptr;
  std::optional<ds::View> heap_view;
  std::optional<ds::View> floats_view;
  std::vector<std::string> said;
  const dr::PickWatch* pickwatch_wanted() { return watch; }
  std::optional<Host> pick_host(usize h) { return 0x100 + h; }
  std::optional<u64> heap_handle(usize, u32 index) { return 0x8000 + index; }
  std::optional<ds::View> view(u64 handle) {
    said.push_back(std::format("view {:x}", handle));
    return handle == 0x3000 ? heap_view : floats_view;
  }
  std::optional<std::pair<u64, u64>> buffer_range(const ds::View&) { return std::pair<u64, u64>{0x5000, 0x40}; }
  std::optional<u32> peek_u32(u64 at) {
    said.push_back(std::format("peek {:x}", at));
    return static_cast<u32>(at & 0xff);
  }
  std::optional<std::array<f32, 4>> peek_floats(u64 at) {
    said.push_back(std::format("floats at {:x}", at));
    return std::array<f32, 4>{1, 0.5f, 1, 1};
  }
  dr::PickKey pick_key(Host, u32 index, std::optional<u64>) { return dr::PickKey{index, 0, 0, 1}; }
  bool pick_changed(u64, u32, u32 slot, const dr::PickKey&) { return slot % 8 == 0; }
  std::string describe_pick(Host host, u32 index, std::optional<u64> handle) {
    return std::format("{:x}/{}/{:x}", host, index, handle.value_or(0));
  }
  void say_pick(std::string_view program, u64 table, u32 offset, u32 slot, std::string_view holds) {
    said.push_back(std::format("pick {} {:x} {} {} {}", program, table, offset, slot, holds));
  }
  void floats(std::string_view program, u64 table, std::array<f32, 4> v) {
    said.push_back(std::format("floats {} {:x} {}", program, table, v[1]));
  }
};

}  // namespace

TEST(draw_bind_diag_watch_picks_reads_the_table) {
  St st;
  st.heaps = {2, 0};
  st.roots = {dr::RootTable{0x2ff0}, dr::RootConstants{}};
  Pipe p;
  Stage s;
  s.shader->hash = "abcd";
  s.t.host.user_data = {{3, 0, RootType::Constants, 0}};
  p.stages.push_back(s);
  dr::PickWatch w{"ab", 3, dr::PickNamed{0, 4}, {0, 4}, std::pair<dr::PickNamed, u32>{dr::PickNamed{0, 8}, 16}};
  Picks d;
  d.watch = &w;
  ds::Placed placed;
  placed.desc[10] = 0x1000;
  placed.desc[11] = 1;
  d.heap_view = placed;
  d.floats_view = ds::Constant{0x7000, 64};
  dr::watch_picks_by(d, st, p, false);
  // The table: desc[10] | desc[11] << 32, plus the user data's 0x50.
  CK((d.said == std::vector<std::string>{"view 3000", "peek 100001050", "pick abcd 100001050 0 80 102/80/8050",
                                         "peek 100001054", "view 3010", "floats at 7010",
                                         "floats abcd 100001050 0.5"}));
  // A buffer view's floats from its range; a heap view that is not placed,
  // another program and user data not found: nothing.
  d.said.clear();
  d.floats_view = ds::Shader{};
  dr::watch_picks_by(d, st, p, false);
  CK(d.said.size() == 7 && d.said[5] == "floats at 5010");
  d.said.clear();
  d.heap_view = ds::Constant{};
  dr::watch_picks_by(d, st, p, false);
  CK((d.said == std::vector<std::string>{"view 3000"}));
  d.said.clear();
  w.hash = "b";
  dr::watch_picks_by(d, st, p, false);
  w.hash = "ab";
  w.user = 4;
  dr::watch_picks_by(d, st, p, false);
  CK(d.said.empty());
  // No heap bound, no watch: nothing asked.
  w.user = 3;
  st.heaps = {0, 0};
  dr::watch_picks_by(d, st, p, false);
  d.watch = nullptr;
  st.heaps = {2, 0};
  dr::watch_picks_by(d, st, p, false);
  CK(d.said.empty());
}

namespace {

std::string g_hooked;
std::array<u8, 16> g_memory{};

}  // namespace

TEST(draw_bind_diag_hooks) {
  const dr::BindDiagHooks saved = dr::bind_diag_hooks();
  dr::set_bind_diag_hooks({});
  const auto stage = std::make_shared<gpu::pipeline::Shader>("vertex", "00aa", std::vector<u8>{});
  struct S {
    std::shared_ptr<gpu::pipeline::Shader> shader;
  } s{stage};
  // Null: nothing there, nothing said.
  {
    const auto fed = dr::BindDiag::fed_stage(true, s);
  }
  CK(dr::BindDiag::pickwatch_wanted() == nullptr);
  CK(!dr::BindDiag::peek_u32(0x10));
  CK(dr::BindDiag::pick_key(nullptr, 1, std::nullopt) == dr::PickKey{});
  CK(!dr::BindDiag::pick_changed(1, 2, 3, dr::PickKey{}));
  CK(dr::BindDiag::describe_pick(nullptr, 1, std::nullopt).empty());
  dr::BindDiag::walker_bound("x");
  dr::BindDiag::nullviews_begin();
  dr::BindDiag::drawstat_add(1, 1);
  dr::BindDiag::both_ways("x");

  dr::BindDiagHooks h;
  h.heapfeed_binding_stage = [](std::string_view st, std::string_view hash) {
    g_hooked += std::format(" fb{}.{}", st, hash);
  };
  h.heapfeed_binding_end = [] { g_hooked += " fe"; };
  h.nullviews_end = [](std::string_view st, std::string_view hash) { g_hooked += std::format(" ne{}.{}", st, hash); };
  h.nullviews_root_made = [](std::string_view st, std::string_view hash) {
    g_hooked += std::format(" nr{}.{}", st, hash);
  };
  h.drawstat_add = [](usize what, u64 n) { g_hooked += std::format(" da{}.{}", what, n); };
  h.pickwatch_peek = [](u64 at, std::span<u8> into) {
    if (at + into.size() > g_memory.size()) return false;
    std::memcpy(into.data(), g_memory.data() + at, into.size());
    return true;
  };
  dr::set_bind_diag_hooks(h);
  g_hooked.clear();
  {
    const auto fed = dr::BindDiag::fed_stage(true, s);
    dr::BindDiag::nullviews_end(s);
    dr::BindDiag::nullviews_root_made(s);
    dr::BindDiag::drawstat_add(dr::kDrawstatListNone, 1);
  }
  {
    const auto off = dr::BindDiag::fed_stage(false, s);
  }
  CK(g_hooked == " fbvertex.00aa nevertex.00aa nrvertex.00aa da21.1 fe");
  // pickwatch's peek: none at 0, nor where the bytes are not readable.
  const u32 word = 0x1234'5678;
  std::memcpy(g_memory.data() + 4, &word, 4);
  CK(dr::BindDiag::peek_u32(4) == std::optional<u32>(0x1234'5678));
  CK(!dr::BindDiag::peek_u32(0));
  CK(!dr::BindDiag::peek_floats(4));
  CK(!dr::BindDiag::peek_floats(0));
  dr::set_bind_diag_hooks(saved);
}

namespace {
int g_wanted = 0;
}  // namespace

TEST(draw_bind_diag_bind_asks_the_watch_only_when_on) {
  const dr::DrawHooks draw_saved = dr::draw_hooks();
  const dr::BindDiagHooks saved = dr::bind_diag_hooks();
  dr::set_draw_hooks({});
  dr::BindDiagHooks h;
  h.pickwatch_wanted = []() -> const dr::PickWatch* {
    ++g_wanted;
    return nullptr;
  };
  dr::set_bind_diag_hooks(h);
  dr::State state;
  gpu::pipeline::HostPipeline p;
  g_wanted = 0;
  dr::detail::set_bind_diagnostics(false);
  CK(!dr::bind_diagnostics());
  CK(dr::bind(state, nullptr, p, false));
  CK(g_wanted == 0);
  CK(!dr::cast_use().keep);
  dr::detail::set_bind_diagnostics(true);
  CK(dr::bind_diagnostics());
  CK(dr::bind(state, nullptr, p, true));
  CK(g_wanted == 1);
  CK(dr::cast_use().keep && !dr::cast_use().both);
  dr::detail::set_bind_diagnostics(std::nullopt);
#if defined(LARP_DIAGNOSTICS)
  CK(dr::bind_diagnostics());
#else
  CK(!dr::bind_diagnostics());
#endif
  dr::cast_use().clear();
  dr::set_bind_diag_hooks(saved);
  dr::set_draw_hooks(draw_saved);
}
