// refdiff gpu-draw-dispatch-diag <n>: draw.rs's State::dispatch,
// dispatch_mesh, draw and draw_indexed with their diagnostics
// (gpu/draw_dispatch.h, gpu/draw_draw.h) and the helpers they run
// (gpu/draw_diag.h: trace, reads and describe, FRAME and take_frame,
// dropped, list_dropped_roots, and those of the indirect executions'
// port: draw_bytes, cells_before/after, record_before and record_views,
// note_views and view_keys) against the Rust's lines
// (refdiff-rs-draw-dispatch: draw.rs's items copied verbatim, built with its
// diagnostics feature). Both sides run the same stand-ins, each saying what
// it is asked and drawing its answer from the case's stream at the ask:
// those of tools/refdiff_gpu_draw_indirect_diag.cpp (descriptor's view now
// also drawing structures, placed views with their resource words,
// samplers and console samplers), and the counters DROPPED " dr", DRAWN
// " dn", DISPATCHED " dd", groups_of " go", group_base " gb", the commands
// Dispatch " D", the cast to ID3D12GraphicsCommandList6 " c6",
// DispatchMesh " DM", DrawInstanced " DI", DrawIndexedInstanced " DX",
// masked_out " mo", prepare " pp", hudless's wanted " hw" and
// before_target_draw " bt", rectangles " rx", hud_viewport " hv" and
// native_frontend_viewport " nf" (none), queried " qo", pipeline's
// note_why_of " nwo", list's note_dispatch_x " nx", capture's op " op" (its
// text "<…>" where asked) and listed " ls", queue's presented " qp",
// shadow's extent " sx", a texture's GetDesc " gd", texture's committed
// " tc", host's read_into " ri" (words of chosen f32 values or any), the
// once lines " once<…>" and the log's lines " T<…>" (trace's, and the mesh
// cut's warning, once in the run as the Rust's Once). After each call
// whether the input vertex is kept and the state's views " V…"; now and
// then the frame's lines (take_frame) " F[…]": their lengths, marked "D"
// where dropped.
// A case: Debug logging on or not; 1-3 pipelines (0-2 stages each, of eight
// hashes, some with characters `{:?}` escapes; their used resources, of
// every root and kind, root UAVs and table plans); LARP_DUMP_DRAW_BYTES's
// entries or none; the roots (some with over 48 constants), targets, depth
// and first vertex buffer; then 1-5 calls on one of two host lists: a
// dispatch (in threads or groups, its counts at times past u64 in product),
// a mesh dispatch, a draw or an indexed draw. TRACED runs on over the run
// (64 logged, then only listed frames'). No hash map. Never two draws in one
// expression.
#include <array>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <format>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "larp/gpu/draw_diag.h"
#include "larp/gpu/draw_dispatch.h"
#include "larp/gpu/draw_draw.h"
#include "larp/gpu/pipeline_state.h"

using namespace larp;
namespace dr = larp::gpu::draw;
namespace desc = larp::gpu::descriptor;
using larp::shader::ResourceType;
using larp::shader::RootType;

namespace {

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

Mix g_mix{0};
u32 r(u32 n) { return g_mix.below(n); }

std::string g_said;
template <class... T>
void say(std::format_string<T...> f, T&&... args) {
  g_said += std::format(f, std::forward<T>(args)...);
}
unsigned b(bool v) { return v ? 1u : 0u; }

// f32 bits read as a constant's word: of these or any.
constexpr std::array<u32, 23> kWords = {
    0x00000000, 0x80000000, 0x3f800000, 0x3f000000, 0x3727c5ac, 0x5a0e1bca, 0x5a5529af, 0x4b18967f,
    0x58635fa9, 0x7fc00000, 0x7f800000, 0xff800000, 0x7f7fffff, 0x00000001, 0x3dcccccd, 0x47f12065,
    0x38d1b717, 0x38d1b716, 0x0020aac8, 0x4b800000, 0xb48637bd, 0x38d1b717, 0x5a0e1bc9,
};
u32 word() {
  if (r(3) != 0) return kWords[r(23)];
  return static_cast<u32>(g_mix.next());
}

struct ShaderSI {
  std::string hash;
  std::string_view stage;
};
struct UsedSI {
  RootType root{};
  ResourceType kind{};
  u8 slot = 0;
  u32 table_offset_dwords = 0;
};
struct TransSI {
  bool stores = false;
  bool stores_images = false;
  std::vector<UsedSI> used;
};
struct IndexedSI {
  u8 constant_slot = 0;
  u32 constant_dword = 0;
  u32 byte_offset = 0;
  u32 shift = 0;
};
struct TablePlanSI {
  u8 slot = 0;
  std::vector<std::optional<ResourceType>> named;
  std::vector<IndexedSI> indexed;
};
struct PlanSI {
  std::vector<TablePlanSI> tables;
};
struct StageSI {
  std::shared_ptr<ShaderSI> shader;
  std::vector<std::pair<u8, u32>> root_uavs;
  PlanSI plan;
  TransSI t;
  const TransSI& translated() const { return t; }
};
struct PipeSI {
  bool compute = false;
  bool mesh = false;
  bool rects = false;
  std::vector<StageSI> stages;
  std::string name;
};
std::vector<PipeSI> g_pipes;

struct FollowSI {
  std::string name;
};
struct WantedSI {
  std::string hash;
  std::vector<const FollowSI*> follows;
};
std::deque<FollowSI> g_follows;
std::vector<WantedSI> g_wanted;
bool g_wanted_on = false;
bool g_debug = false;
bool g_cut_said = false;

using BV = dr::BasicByteView<u32>;

struct SentSI {
  void forget(bool compute, u32 param) { say(" sf{}.{}", b(compute), param); }
};

struct StSI {
  usize pipeline = 0;
  u32 topology = 0;
  SentSI sent;
  std::vector<usize> targets;
  usize depth = 0;
  u32 depth_state = 0;
  dr::Views uav_views;
  std::vector<dr::Root> graphics;
  std::vector<dr::Root> compute;
  std::array<dr::VertexView, 2> vertex{};
  std::optional<u32> input_vertex;
  std::vector<dr::Viewport> viewports;
  std::vector<dr::Rect> scissors;
  std::vector<dr::Rect> hud_scissors;
  u8 hud_radar_group = 0;
  bool masked_out() {
    say(" mo");
    return r(8) == 0;
  }
  bool prepare(const dr::HostList*, bool indexed) {
    say(" pp{}", b(indexed));
    return r(5) != 0;
  }
  bool prepare_for(const dr::HostList*, bool indexed, bool mesh) {
    say(" pf{}{}", b(indexed), b(mesh));
    return r(4) != 0;
  }
  const std::vector<dr::Root>& roots_ref(bool cs) const { return cs ? compute : graphics; }
  u32 user_value(bool cs, u8 slot, RootType, u32 dword) const {
    say(" uv{}.{}.{}", b(cs), slot, dword);
    if (r(2) == 0) return r(64);
    return static_cast<u32>(g_mix.next());
  }
};

// The host lists: numbers as HostList::id answers them.
struct ListSI {
  u64 number = 0;
};
const dr::HostList* as_list(const ListSI& l) { return reinterpret_cast<const dr::HostList*>(&l); }
u64 number_of(const dr::HostList* list) { return reinterpret_cast<const ListSI*>(list)->number; }

std::string view_text(const desc::View& v) {
  if (const auto* c = std::get_if<desc::Constant>(&v)) return std::format("C{:x}.{}", c->address, c->size);
  if (const auto* s = std::get_if<desc::Shader>(&v)) return std::format("S{:x}", s->resource);
  if (const auto* u = std::get_if<desc::Unordered>(&v))
    return std::format("U{:x}.{}", u->resource, b(u->desc.has_value()));
  if (const auto* sm = std::get_if<desc::Sampler>(&v)) return std::format("Sm{:x}", sm->desc[0]);
  if (const auto* cs = std::get_if<desc::ConsoleSampler>(&v)) return std::format("CS{:x}", cs->desc[0]);
  const auto& p = std::get<desc::Placed>(v);
  return std::format("P{}.{:x}.{:x}", b(p.unordered), p.desc[10], p.desc[11]);
}

// A sampler's word: small or any.
u32 sampler_word() {
  if (r(2) == 0) return r(10);
  return static_cast<u32>(g_mix.next());
}

struct AskSI {
  using Token = std::optional<u32>;

  // --- dispatch's and dispatch_mesh's ---
  static bool is_skipped(usize p) {
    say(" ks{:x}", p);
    return r(8) == 0;
  }
  static bool is_builder(usize p) {
    say(" kb{:x}", p);
    return r(10) == 0;
  }
  static const PipeSI* host_pipeline(usize p) {
    say(" hp{:x}", p);
    if (r(6) == 0) return nullptr;
    const u32 k = r(static_cast<u32>(g_pipes.size()));
    return &g_pipes[k];
  }
  static void dropped() { say(" dr"); }
  static void drawn() { say(" dn"); }
  static void dispatched() { say(" dd"); }
  static void once_builder() {
    say(" once<ray-tracing structure builder: a stage of the console's is dispatched (its calls are not hooked), not "
        "run>");
  }
  static void once_no_pipeline(usize p) { say(" once<dispatch: dropped, no host pipeline|pipeline={:#x}>", p); }
  static void once_graphics() { say(" once<dispatch: dropped, with a graphics pipeline>"); }
  static void once_mesh_cut(u32 groups) {
    if (g_cut_said) return;
    g_cut_said = true;
    say(" T<a mesh dispatch over 65,535 groups is cut to 65,535 groups={}>", groups);
  }
  static bool bind(StSI&, const dr::HostList*, const PipeSI& p, bool compute) {
    say(" bd{}.{}", p.name, b(compute));
    return r(4) != 0;
  }
  static std::array<u32, 3> groups_of(const PipeSI&, std::array<u32, 3> n) {
    say(" go{}.{}.{}", n[0], n[1], n[2]);
    const u32 d = 1 + r(64);
    return {n[0] / d, n[1], n[2]};
  }
  static std::optional<std::pair<u32, u32>> group_base(const PipeSI&) {
    say(" gb");
    if (r(3) == 0) return std::nullopt;
    const u32 param = r(16);
    const u32 dword = r(8);
    return std::pair<u32, u32>{param, dword};
  }
  template <class F>
  static void note_program(const dr::HostList*, F&&) {
    say(" np");
  }
  static void compute_root_constant(const dr::HostList*, u32 param, u32 value, u32 dword) {
    say(" RC{}.{:x}.{}", param, value, dword);
  }
  static void dispatch(const dr::HostList*, u32 x, u32 y, u32 z) { say(" D{}.{}.{}", x, y, z); }
  static std::optional<int> mesh_commands(const dr::HostList*) {
    say(" c6");
    if (r(5) != 0) return 1;
    return std::nullopt;
  }
  static void dispatch_mesh(int, u32 x, u32 y, u32 z) { say(" DM{}.{}.{}", x, y, z); }
  // queries().open() and query::drawn: the queries always open here.
  static bool queries_open(const dr::HostList*) {
    say(" qo");
    return true;
  }
  static void query_drawn(const dr::HostList*, bool ran) { say("{}", b(ran)); }

  // --- draw's and draw_indexed's ---
  static bool hudless_wanted() {
    say(" hw");
    return r(2) == 1;
  }
  static void before_target_draw(const dr::HostList*, usize target, const PipeSI& p, bool triangle) {
    say(" bt{:x}.{}.{}", target, p.name, b(triangle));
  }
  static bool rectangles(const StSI&, const dr::HostList*, u32 count, u32 first) {
    say(" rx{}.{}", count, first);
    return r(3) != 0;
  }
  // The interface laid out anew and a native output: never here.
  static bool hud_layout_active() {
    say(" hv");
    return false;
  }
  static std::optional<u32> host_copy_made(usize) { return std::nullopt; }
  static std::array<u64, 3> texture_desc(u32) { return {}; }
  static std::optional<dr::Viewport> hud_layout_viewport(const dr::Viewport&, bool) { return std::nullopt; }
  static std::optional<std::pair<u32, u32>> native_output() {
    say(" nf");
    return std::nullopt;
  }
  static void once_frontend() { say(" once<frontend>"); }
  static void once_indexed_rects() { say(" once<rectangles: indexed ones not drawn>"); }
  static void viewports(const dr::HostList*, std::span<const dr::Viewport> v) { say(" vp{}", v.size()); }
  static void scissors(const dr::HostList*, std::span<const dr::Rect> s) { say(" sc{}", s.size()); }
  static void draw_instanced(const dr::HostList*, u32 count, u32 instances, u32 from, u32 first_instance) {
    say(" DI{}.{}.{}.{}", count, instances, from, first_instance);
  }
  static void draw_indexed_instanced(const dr::HostList*, u32 count, u32 instances, u32 first, i32 base,
                                     u32 first_instance) {
    say(" DX{}.{}.{}.{}.{}", count, instances, first, base, first_instance);
  }
  static void queried(const StSI&, const dr::HostList*, bool ran) { say(" qo{}", b(ran)); }

  // --- the diagnostics' ---
  static void note_drop(usize p) { say(" nd{:x}", p); }
  static void note_why_of(usize p, const std::string& why) { say(" nwo{:x}<{}>", p, why); }
  void list_dropped_roots(const StSI& st, std::array<u32, 3> groups) { dr::list_dropped_roots_by(*this, st, groups); }
  static void note_dispatch_x(u64 threads, u64 groups) { say(" nx{}.{}", threads, groups); }
  template <class F>
  static void note_op(const dr::HostList*, F&& what) {
    say(" no");
    if (r(2) == 1) {
      const std::string t = what();
      say("<{}>", t);
    }
  }
  static std::string op_text(const StSI&, const std::string& kind, bool compute) {
    say(" ot");
    return std::format("{}|{}", kind, b(compute));
  }
  void trace(const StSI& st, std::string_view kind, u32 count, u32 first) {
    dr::trace_by(*this, st, kind, count, first);
  }
  void draw_bytes(const StSI& st, const dr::HostList* list, std::optional<BV> arguments) {
    dr::draw_bytes_by(*this, st, list, std::move(arguments));
  }
  std::optional<dr::Cells> cells_before(const StSI& st, const dr::HostList* list) {
    return dr::cells_before_by(*this, st, list);
  }
  template <class F>
  Token record_before(const StSI& st, const dr::HostList* list, bool compute, F&& what) {
    return dr::record_before_by(*this, st, list, compute, std::forward<F>(what));
  }
  static void passrec_after(const dr::HostList*, Token token) {
    if (token) {
      say(" pa{}", *token);
    } else {
      say(" pa-");
    }
  }
  void cells_after(const StSI& st, const dr::HostList* list, std::optional<dr::Cells> cells) {
    dr::cells_after_by(*this, st, list, cells);
  }
  void note_views(StSI& st, const dr::HostList* list, bool compute,
                  std::optional<std::optional<std::pair<u64, u64>>> indirect) {
    dr::note_views_by(*this, st, list, compute, indirect);
  }
  void mark_dropped(usize p) { dr::mark_dropped_by(*this, p); }

  // --- trace's, describe's and list_dropped_roots' ---
  static bool debug_enabled() { return g_debug; }
  static bool listed(u64 n) {
    say(" ls{}", n);
    return r(4) == 0;
  }
  static u64 presented() {
    say(" qp");
    return r(100);
  }
  static dr::TextureDesc resource_desc(u32 texture) {
    say(" gd{}", texture);
    dr::TextureDesc d;
    d.width = r(5000);
    d.height = r(3000);
    if (r(8) == 0) {
      d.format = -1 - static_cast<i32>(r(5));
    } else {
      d.format = static_cast<i32>(r(120));
    }
    if (r(6) == 0) {
      d.flags = -static_cast<i32>(r(100));
    } else {
      d.flags = static_cast<i32>(r(64));
    }
    return d;
  }
  static bool committed(u64 at, usize len) {
    say(" tc{:x}.{}", at, len);
    return r(3) != 0;
  }
  static bool read_into(u64 at, std::span<u8> bytes) {
    say(" ri{:x}", at);
    for (usize k = 0; k < bytes.size() / 4; ++k) {
      const u32 w = word();
      for (usize i = 0; i < 4; ++i) bytes[4 * k + i] = static_cast<u8>(w >> (8 * i));
    }
    return true;
  }
  static std::string debug_f32(f32 v) { return gpu::pipeline::detail::debug_f32(v); }
  template <class F>
  static void capture_op(usize list, F&& what) {
    say(" op{}", list);
    if (r(2) == 1) {
      const std::string t = what();
      say("<{}>", t);
    }
  }
  static std::optional<std::pair<u64, u64>> shadow_extent(u64 address) {
    say(" sx{:x}", address);
    if (r(3) == 0) return std::nullopt;
    const u64 back = r(64);
    u64 len = 0;
    if (r(4) == 0) {
      len = ~u64{0} - u64{r(8)};
    } else {
      len = r(0x1000);
    }
    return std::pair<u64, u64>{address - back, len};
  }

  // --- the shared helpers' ---
  static const std::vector<WantedSI>* bytes_wanted() {
    say(" bw");
    return g_wanted_on ? &g_wanted : nullptr;
  }
  static u64 last_op() {
    say(" lo");
    return r(1000);
  }
  static std::pair<std::vector<std::string>, std::vector<BV>> bytes_of(const StSI&, const StageSI& stage,
                                                                       std::span<const FollowSI* const> follows) {
    std::string names;
    for (usize i = 0; i < follows.size(); ++i) {
      if (i > 0) names += ",";
      names += follows[i]->name;
    }
    say(" bo{}.{}:{}", stage.shader->hash, follows.size(), names);
    const u32 nn = r(3);
    std::vector<std::string> notes;
    for (u32 i = 0; i < nn; ++i) {
      const u32 n = r(100);
      notes.push_back(std::format("n{}", n));
    }
    const u32 nv = r(3);
    std::vector<BV> views;
    for (u32 k = 0; k < nv; ++k) {
      const u64 address = 0x5'0000 + u64{r(256)} * 8;
      const u64 len = r(128);
      BV v;
      if (r(3) == 0) {
        const u32 e = r(10);
        v.host = std::unexpected(std::format("e{}", e));
      } else {
        const u32 buffer = r(4);
        const u64 offset = r(4096);
        const u64 left = r(512);
        v.host = BV::Host{buffer, offset, std::format("w{}", k), left};
      }
      v.label = std::format("v{}", k);
      v.address = address;
      v.len = len;
      v.note = std::format("t{}", k);
      views.push_back(std::move(v));
    }
    return {std::move(notes), std::move(views)};
  }
  static void capture_draw_bytes(const dr::HostList*, u64 op, const std::string& stage,
                                 const std::vector<std::string>& notes, const std::vector<BV>& views) {
    std::string n;
    for (usize i = 0; i < notes.size(); ++i) {
      if (i > 0) n += ";";
      n += notes[i];
    }
    std::string v;
    for (usize i = 0; i < views.size(); ++i) {
      if (i > 0) v += ";";
      const BV& w = views[i];
      const std::string host =
          w.host ? std::format("b{}.{:x}.{}.{}", w.host->buffer, w.host->offset, w.host->what, w.host->left)
                 : std::format("!{}", w.host.error());
      v += std::format("{}@{:x}+{}~{}~{}", w.label, w.address, w.len, w.note, host);
    }
    say(" DB{}.{}[{}][{}]", op, stage, n, v);
  }
  static std::optional<u32> host_made(usize target) {
    say(" hm{:x}", target);
    if (r(4) == 0) return std::nullopt;
    return 50 + r(4);
  }
  static std::optional<u64> probe_cells(const dr::HostList*, u32 texture) {
    say(" pc{}", texture);
    if (r(4) == 0) return std::nullopt;
    return r(1000);
  }
  static void cells_of_draw(u64 op, usize target, u64 before, u64 after) {
    say(" cd{}.{:x}.{}.{}", op, target, before, after);
  }
  static bool passrec_on() {
    say(" po");
    return r(2) == 0;
  }
  static Token passrec_before(const dr::HostList*, const PipeSI& p, const std::function<std::string()>& what,
                              const std::function<std::vector<dr::PassNamed>()>& views, std::span<const usize> targets,
                              std::optional<std::pair<usize, bool>> depth) {
    std::string t;
    for (usize i = 0; i < targets.size(); ++i) {
      if (i > 0) t += ",";
      t += std::format("{:x}", targets[i]);
    }
    const std::string d = depth ? std::format("{:x}.{}", depth->first, b(depth->second)) : std::string("-");
    say(" pb{}[{}]{}", p.name, t, d);
    if (r(2) == 1) {
      const std::string w = what();
      say("<{}>", w);
    }
    if (r(2) == 1) {
      std::string named;
      const std::vector<dr::PassNamed> all = views();
      for (usize i = 0; i < all.size(); ++i) {
        if (i > 0) named += ",";
        named += std::format("{}.{}.{}.{}", all[i].stage, all[i].slot, all[i].entry, view_text(all[i].view));
      }
      say("[{}]", named);
    }
    if (r(3) == 0) return std::nullopt;
    return r(100);
  }
  static std::optional<desc::View> view(u64 handle) {
    say(" dv{:x}", handle);
    const u32 k = r(11);
    switch (k) {
      case 0:
        return std::nullopt;
      case 1:
      case 10: {
        const u64 a = 0x3'0000 + u64{r(16)} * 256;
        const u32 s = r(64);
        return desc::Constant{a, s};
      }
      case 2:
        return desc::Shader{0x600 + usize{r(4)}, std::nullopt};
      case 3: {
        usize res = 0;
        if (r(2) != 0) res = 0x600 + usize{r(4)};
        std::array<u32, 10> d{};
        if (r(2) == 0) {
          d[1] = 11;
        } else {
          d[1] = r(12);
        }
        d[4] = static_cast<u32>(g_mix.next());
        d[5] = r(4);
        return desc::Shader{res, d};
      }
      case 4:
      case 5: {
        const usize res = 0x700 + usize{r(4)};
        std::optional<std::array<u32, 10>> d;
        if (r(2) != 0) d = std::array<u32, 10>{};
        return desc::Unordered{res, 0, d};
      }
      case 6: {
        desc::Placed p;
        p.unordered = r(2) == 0;
        p.resource[0] = r(4);
        p.resource[4] = r(5000);
        p.resource[5] = r(3);
        p.resource[6] = r(3000);
        p.resource[8] = r(120);
        p.resource[11] = r(0x1'0000);
        p.desc[10] = r(0x1'0000);
        p.desc[11] = r(4);
        return p;
      }
      case 7: {
        desc::Sampler s;
        for (u32& w : s.desc) w = sampler_word();
        return s;
      }
      default: {
        desc::ConsoleSampler s;
        for (u32& w : s.desc) w = sampler_word();
        return s;
      }
    }
  }
  static std::optional<std::pair<u64, u64>> buffer_range(const desc::View&) {
    say(" br");
    if (r(3) != 0) return std::nullopt;
    u64 address = 0;
    if (r(4) == 0) {
      address = ~u64{0} - u64{r(8)};
    } else {
      address = 0x2'0000 + u64{r(16)} * 32;
    }
    u64 len = 0;
    if (r(3) != 0) len = r(256);
    return std::pair<u64, u64>{address, len};
  }
  static std::optional<std::pair<u64, u64>> buffer_bytes(usize resource) {
    say(" bb{:x}", resource);
    if (r(2) != 0) return std::nullopt;
    const u64 base = 0x5000 + u64{r(100)} * 8;
    const u64 size = r(32);
    return std::pair<u64, u64>{base, size};
  }
  static std::pair<u64, u64> epochs(const dr::HostList*) {
    say(" ep");
    const u32 calls = r(4);
    const u32 ordering = r(4);
    return {calls, ordering};
  }
  static u64 list_id(const dr::HostList* list) {
    say(" li");
    return number_of(list);
  }
  static void execution(dr::Execution e, bool first) {
    std::string k;
    switch (e.kind) {
      case dr::Execution::Kind::Bound:
        k = std::format("B{}", b(e.ordered));
        break;
      case dr::Execution::Kind::Elsewhere:
        k = "E";
        break;
      case dr::Execution::Kind::Clamped:
        k = "C";
        break;
    }
    say(" ex{}.{}", k, b(first));
  }
  static void unordered(bool indirect) { say(" un{}", b(indirect)); }
};

constexpr std::array<std::string_view, 8> kHashes = {"1a2b3c4d5e6f7081",
                                                     "+fedcba98",
                                                     "ABCDEF0123456789",
                                                     "abc",
                                                     "q\"u\\o\tt'e",
                                                     "0011223\xc3\xa9"
                                                     "45",
                                                     "-1234567",
                                                     ""};
constexpr std::array<std::string_view, 3> kStages = {"vertex", "pixel", "compute"};
constexpr std::array<std::string_view, 5> kPrefixes = {"", "1a2b", "abcdef", "+fed", "q\"u"};
// Descriptor, ImmediateSampler, ResourceHeap, SamplerHeap and two of the
// Rust's Other(n).
constexpr std::array<u32, 6> kRoots = {1, 4, 5, 6, 2, 9};

std::vector<dr::Root> roots() {
  const u32 n = 2 + r(3);
  std::vector<dr::Root> out;
  for (u32 i = 0; i < n; ++i) {
    const u32 k = r(6);
    if (k == 0) {
      out.emplace_back(std::monostate{});
    } else if (k == 1 || k == 4 || k == 5) {
      const u32 t = r(64);
      out.emplace_back(dr::RootTable{0x4000 + u64{t} * 32});
    } else if (k == 2) {
      u32 nw = 0;
      if (r(6) == 0) {
        nw = 45 + r(8);
      } else {
        nw = r(3);
      }
      dr::RootConstants c;
      for (u32 w = 0; w < nw; ++w) {
        if (r(2) == 0) {
          c.words.push_back(r(100));
        } else {
          c.words.push_back(static_cast<u32>(g_mix.next()));
        }
      }
      out.emplace_back(std::move(c));
    } else {
      u64 address = 0;
      if (r(8) == 0) {
        address = ~u64{0} - u64{r(16)};
      } else {
        address = 0x2'0000 + u64{r(16)} * 16;
      }
      u64 size = 0;
      if (r(3) != 0) size = r(64);
      out.emplace_back(dr::RootView{address, size});
    }
  }
  return out;
}

StageSI stage() {
  const u32 h = r(11);
  std::string hash;
  if (h < 8) {
    hash = std::string(kHashes[h]);
  } else {
    const u32 hi = r(0x1000);
    hash = std::format("c0de{:03x}0123456789", hi);
  }
  const u32 sn = r(3);
  const bool stores = r(3) == 0;
  const bool stores_images = r(4) == 0;
  const u32 nu = r(4);
  StageSI s;
  for (u32 i = 0; i < nu; ++i) {
    const u32 rc = r(4);
    RootType root = RootType::Table;
    if (rc == 2) {
      root = RootType::Constants;
    } else if (rc == 3) {
      root = static_cast<RootType>(kRoots[r(6)]);
    }
    const u32 kc = r(8);
    ResourceType kind = ResourceType::Uav;
    if (kc == 4) {
      kind = ResourceType::Srv;
    } else if (kc == 5) {
      kind = ResourceType::Sampler;
    } else if (kc == 6) {
      kind = ResourceType::Cbv;
    } else if (kc == 7) {
      kind = static_cast<ResourceType>(4 + r(250));
    }
    const u8 slot = static_cast<u8>(r(4));
    const u32 offset = r(8);
    s.t.used.push_back(UsedSI{root, kind, slot, offset});
  }
  const u32 nru = r(3);
  for (u32 i = 0; i < nru; ++i) {
    u32 slot = 0;
    if (r(4) == 0) {
      slot = 248 + r(3);
    } else {
      slot = r(4);
    }
    const u32 ours = r(10);
    s.root_uavs.emplace_back(static_cast<u8>(slot), ours);
  }
  const u32 nt = r(3);
  for (u32 i = 0; i < nt; ++i) {
    TablePlanSI tp;
    tp.slot = static_cast<u8>(r(4));
    const u32 nn = r(5);
    for (u32 k = 0; k < nn; ++k) {
      if (r(2) == 0) {
        tp.named.emplace_back(ResourceType::Srv);
      } else {
        tp.named.emplace_back(std::nullopt);
      }
    }
    const u32 ni = r(3);
    for (u32 k = 0; k < ni; ++k) {
      IndexedSI ix;
      ix.constant_slot = static_cast<u8>(r(4));
      ix.constant_dword = r(4);
      ix.byte_offset = r(0x200);
      ix.shift = r(40);
      tp.indexed.push_back(ix);
    }
    s.plan.tables.push_back(std::move(tp));
  }
  s.shader = std::make_shared<ShaderSI>(ShaderSI{std::move(hash), kStages[sn]});
  s.t.stores = stores;
  s.t.stores_images = stores_images;
  return s;
}

std::string key_text(const dr::ViewKey& k) {
  if (k.kind == dr::ViewKey::Kind::Range) return std::format("R{:x}-{:x}", k.a, k.b);
  return std::format("T{:x}", k.a);
}

std::string views_text(const dr::Views& v) {
  std::string bound;
  for (usize i = 0; i < v.bound.size(); ++i) {
    if (i > 0) bound += ",";
    const dr::ViewBound& x = v.bound[i];
    const std::string stored = x.stored ? std::format("{}", *x.stored) : std::string("-");
    bound += std::format("{}/{}/{}", key_text(x.key), x.ordering, stored);
  }
  std::string keys;
  for (usize i = 0; i < v.keys.size(); ++i) {
    if (i > 0) keys += ",";
    keys += key_text(v.keys[i]);
  }
  return std::format(" V{:x}[{}]{}[{}]", v.list, bound, b(v.indirect), keys);
}

void one_case() {
  g_debug = r(4) != 0;
  const u32 np = 1 + r(3);
  g_pipes.clear();
  std::string text;
  for (u32 i = 0; i < np; ++i) {
    const u32 shape = r(4);
    const bool compute = shape == 0 || shape == 1;
    const bool mesh = shape == 2;
    const bool rects = r(3) == 0;
    PipeSI p;
    const u32 ns = r(3);
    for (u32 k = 0; k < ns; ++k) p.stages.push_back(stage());
    text += std::format("{}{}{}{},", b(compute), b(mesh), b(rects), ns);
    p.compute = compute;
    p.mesh = mesh;
    p.rects = rects;
    p.name = std::format("p{}", i);
    g_pipes.push_back(std::move(p));
  }
  g_wanted.clear();
  g_follows.clear();
  g_wanted_on = r(3) != 0;
  if (g_wanted_on) {
    const u32 nw = 1 + r(3);
    for (u32 j = 0; j < nw; ++j) {
      const u32 pre = r(5);
      const u32 nf = r(3);
      WantedSI w;
      w.hash = std::string(kPrefixes[pre]);
      for (u32 f = 0; f < nf; ++f) {
        g_follows.push_back(FollowSI{std::format("f{}.{}", j, f)});
        w.follows.push_back(&g_follows.back());
      }
      g_wanted.push_back(std::move(w));
    }
  }
  AskSI a;
  StSI st;
  const u32 pc = r(16);
  st.graphics = roots();
  st.compute = roots();
  const u32 nt = r(3);
  for (u32 i = 0; i < nt; ++i) {
    const u32 t = r(4);
    st.targets.push_back(0x9000 + usize{t} * 0x10);
  }
  if (r(3) != 0) {
    const u32 d = r(4);
    st.depth = 0xa000 + usize{d} * 0x10;
  }
  constexpr std::array<u32, 3> kDepthStates = {0x10, 0x20, 0};
  st.depth_state = kDepthStates[r(3)];
  u64 address = 0;
  if (r(4) == 0) {
    address = ~u64{0} - u64{r(16)};
  } else {
    address = 0x6'0000 + u64{r(256)} * 16;
  }
  const u32 size = r(4096);
  const u32 stride = r(64);
  st.vertex[0] = dr::VertexView{address, size, stride};
  st.pipeline = 0x1000 + usize{pc} * 0x40;
  dr::detail::cells_read() = {0, 0, 0};
  say(" G{} P[{}] S{:x} W{}", b(g_debug), text, st.pipeline, g_wanted_on ? g_wanted.size() : 0);
  const std::array<ListSI, 2> lists = {ListSI{0x70}, ListSI{0x90}};
  const u32 calls = 1 + r(5);
  for (u32 c = 0; c < calls; ++c) {
    if (r(4) == 0) {
      const u32 pn = r(16);
      st.pipeline = 0x1000 + usize{pn} * 0x40;
      say(" sp{:x}", st.pipeline);
    }
    const u32 tc = r(3);
    st.topology = tc == 0 ? dr::kRectangles : tc + 3;
    st.input_vertex = 7;
    const u32 ln = r(4) == 0 ? 1 : 0;
    const dr::HostList* list = as_list(lists[ln]);
    // note_views of its own now and then (a command before).
    if (r(3) == 0) {
      const bool compute = r(2) == 1;
      const u32 ik = r(3);
      std::optional<std::optional<std::pair<u64, u64>>> indirect;
      if (ik == 1) {
        indirect.emplace(std::nullopt);
      } else if (ik == 2) {
        const u64 at = 0x2'0000 + u64{r(16)} * 16;
        const u64 len = r(64);
        indirect.emplace(std::pair<u64, u64>{at, len});
      }
      say(" NV{}.{}", b(compute), ik);
      dr::note_views_by(a, st, list, compute, indirect);
    }
    const u32 kind = r(4);
    if (kind == 0) {
      const u32 xc = r(4);
      const u32 x = xc == 0 ? 65'000 + r(400'000) : r(5000);
      u32 y = 0;
      if (r(6) == 0) {
        y = static_cast<u32>(g_mix.next());
      } else {
        y = 1 + r(8);
      }
      u32 z = 0;
      if (r(6) == 0) {
        z = static_cast<u32>(g_mix.next());
      } else {
        z = 1 + r(4);
      }
      const bool threads = r(2) == 1;
      say(" |D{}.{}.{}.{}.t{}.l{}", x, y, z, b(threads), st.topology, ln);
      dr::dispatch_by(a, st, list, x, y, z, threads);
    } else if (kind == 1) {
      const u32 xc = r(4);
      const u32 x = xc == 0 ? 65'000 + r(10'000) : r(1000);
      say(" |M{}.t{}.l{}", x, st.topology, ln);
      dr::dispatch_mesh_by(a, st, list, x);
    } else if (kind == 2) {
      const u32 vertices = r(4) == 0 ? 3 : r(100);
      const u32 instances = r(3) == 0 ? 1 : r(4);
      const u32 first = r(50);
      const u32 first_instance = r(4);
      say(" |R{}.{}.{}.{}.t{}.l{}", vertices, instances, first, first_instance, st.topology, ln);
      dr::draw_by(a, st, list, vertices, instances, first, first_instance);
    } else {
      const u32 indices = r(200);
      const u32 instances = r(3) == 0 ? 1 : r(4);
      const u32 first = r(50);
      const i32 base = static_cast<i32>(r(20)) - 10;
      const u32 first_instance = r(4);
      say(" |X{}.{}.{}.{}.{}.t{}.l{}", indices, instances, first, base, first_instance, st.topology, ln);
      dr::draw_indexed_by(a, st, list, indices, instances, first, base, first_instance);
    }
    say(" iv{}", b(st.input_vertex.has_value()));
    g_said += views_text(st.uav_views);
  }
  // The frame's lines now and then: their lengths, and which are marked
  // dropped.
  if (r(6) == 0) {
    const std::vector<std::string> frame = dr::take_frame();
    std::string lines;
    for (usize i = 0; i < frame.size(); ++i) {
      if (i > 0) lines += ",";
      std::string_view l = frame[i];
      if (l.ends_with(" DROPPED")) {
        lines += std::format("{}D", l.size() - 8);
      } else {
        lines += std::format("{}", l.size());
      }
    }
    say(" F[{}]", lines);
  }
}

void sink(std::string_view line) { say(" T<{}>", line); }

}  // namespace

int gpu_draw_dispatch_diag_run(int argc, char** argv) {
  if (argc < 2 || std::string(argv[1]) != "gpu-draw-dispatch-diag") return -1;
  const u64 n = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 3000;
  dr::detail::set_diagnostics(true);
  dr::detail::set_line_sink(&sink);
  g_mix = Mix{0x5d1c'a3e7};
  for (u64 c = 0; c < n; ++c) {
    g_said.clear();
    one_case();
    std::printf("%llu:%s\n", static_cast<unsigned long long>(c), g_said.c_str());
  }
  dr::detail::set_line_sink(nullptr);
  dr::detail::set_diagnostics(std::nullopt);
  return 0;
}
