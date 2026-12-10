// refdiff gpu-draw-indirect-diag <n>: draw.rs's State::execute_indirect with
// its diagnostics (gpu/draw_indirect.h) and the shared helpers it runs
// (gpu/draw_diag.h: note_based and split_report, cells_before/after,
// record_before and record_views, note_views and view_keys, draw_bytes)
// against the Rust's lines (refdiff-rs-draw-indirect: draw.rs's items copied
// verbatim, built with its diagnostics feature). Both sides run the same
// stand-ins, each saying what it is asked and drawing its answer from the
// case's stream at the ask: those of tools/refdiff_gpu_draw_indirect.cpp
// (indirect::bounded now also drawing why), and pipeline::note_drop " nd",
// note_why " nw<…>", indirect::record_check " rc", HostList::note_op " no"
// (its text "<…>" where asked), State::op_text " ot", the copy's id " id"
// and placement " pl", capture's bytes_wanted " bw", last_op " lo",
// draw_bytes " DB" (all it is given) and State::bytes_of " bo", resource's
// host_made " hm", capture's probe_cells " pc" and cells_of_draw " cd",
// passrec's on " po", before " pb" (what and views "<…>" "[…]" where asked)
// and after " pa", barriers' epochs " ep", HostList::id " li", execution
// " ex" and unordered " un", descriptor's view " dv", buffer_range " br",
// resource's buffer_bytes " bb", State::user_value " uv". After each call
// the answer, the host pipeline and roots, and the state's views " V…"; now
// and then the report's lines " T<…>" (split_report, EXEMPT_ASKED set by
// the case).
// A case: EXEMPT_ASKED now and then; 1-3 pipelines (0-2 stages each, of
// seven hashes, tag-parsed or not; their used resources, root UAVs and
// table plans); LARP_DUMP_DRAW_BYTES's entries or none; the roots, targets
// and depth; then 1-4 calls as tools/refdiff_gpu_draw_indirect.cpp's, on one
// of two host lists. No hash map ordering shows (split_report sorts by a
// total order). Never two draws in one expression.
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
#include "larp/gpu/draw_indirect.h"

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

struct InputSI {
  bool per_instance = false;
};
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
  std::vector<InputSI> inputs;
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

std::array<std::atomic<u64>, 3> g_exempt_asked{};

using BV = dr::BasicByteView<u32>;

// A host copy as the memo answers it: where it starts and its buffer.
struct CopySI {
  u64 start = 0;
  u32 buffer = 0;
  u64 offset(u64 address) const { return address - start; }
};

struct MemoSI {
  std::shared_ptr<CopySI> find(u64 address, u64 len, dr::Asker) {
    say(" mf{:x}.{}", address, len);
    if (r(8) == 0) return nullptr;
    const u32 back = r(64);
    const u32 buf = r(4);
    return std::make_shared<CopySI>(CopySI{address - u64{back}, buf});
  }
};

struct SentSI {
  void forget(bool compute, u32 param) { say(" sf{}.{}", b(compute), param); }
};

struct StSI {
  usize pipeline = 0;
  u32 topology = 0;
  usize host_pipeline = 0;
  std::array<usize, 2> host_roots{};
  MemoSI memo;
  SentSI sent;
  std::vector<usize> targets;
  usize depth = 0;
  u32 depth_state = 0;
  dr::Views uav_views;
  std::vector<dr::Root> graphics;
  std::vector<dr::Root> compute;
  bool masked_out() {
    say(" mo");
    return r(6) == 0;
  }
  bool prepare(const dr::HostList*, bool indexed) {
    say(" pp{}", b(indexed));
    return r(4) != 0;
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
  if (const auto* p = std::get_if<desc::Placed>(&v)) {
    return std::format("P{}.{:x}.{:x}", b(p->unordered), p->desc[10], p->desc[11]);
  }
  return "?";
}

struct AskSI {
  using Token = std::optional<u32>;

  // --- execute_indirect's ---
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
  static void once_made_rects() {
    say(" once<rectangles: indirect ones without vertex inputs drawn as their first triangle>");
  }
  static std::optional<u32> host_signature(u32 kind, u32 stride) {
    say(" hs{}.{}", kind, stride);
    if (r(6) == 0) return std::nullopt;
    return r(100);
  }
  static std::optional<std::pair<u32, u32>> group_base(const PipeSI&) {
    say(" gb");
    if (r(3) == 0) return std::nullopt;
    const u32 param = r(16);
    const u32 dword = r(8);
    return std::pair<u32, u32>{param, dword};
  }
  static std::optional<gpu::indirect::Bound> bounded(const std::string& hash) {
    say(" ib{}", hash);
    if (r(3) != 0) return std::nullopt;
    return static_cast<gpu::indirect::Bound>(r(4));
  }
  static void refresh(const std::shared_ptr<CopySI>& copy, const dr::HostList*, u64 address, u64 len) {
    say(" rf{}.{:x}.{}", copy->buffer, address, len);
  }
  static std::optional<std::pair<u32, u64>> bound_split(const dr::HostList*, u32 buffer, u64 offset) {
    say(" bs{}.{:x}", buffer, offset);
    if (r(5) == 0) return std::nullopt;
    const u32 nb = r(4);
    const u32 off = r(1000);
    return std::pair<u32, u64>{10 + nb, u64{off} * 4};
  }
  static bool bind(StSI&, const dr::HostList*, const PipeSI& p, bool compute) {
    say(" bd{}.{}", p.name, b(compute));
    return r(4) != 0;
  }
  template <class F>
  static void note_program(const dr::HostList*, F&&) {
    say(" np");
  }
  static void compute_root_constant(const dr::HostList*, u32 param, u32 value, u32 dword) {
    say(" RC{}.{:x}.{}", param, value, dword);
  }
  static void execute_indirect(const dr::HostList*, u32 sig, u32 max, u32 buffer, u64 at, const u32* count,
                               u64 count_at) {
    if (count != nullptr) {
      say(" EI{}.{}.b{}.{:x}.b{}.{:x}", sig, max, buffer, at, *count, count_at);
    } else {
      say(" EI{}.{}.b{}.{:x}.-.{:x}", sig, max, buffer, at, count_at);
    }
  }
  static void drawn() { say(" dn"); }
  static void dispatched() { say(" dd"); }

  // --- execute_indirect's diagnostics ---
  static void note_drop(usize p) { say(" nd{:x}", p); }
  static void note_why(const std::string& why) { say(" nw<{}>", why); }
  static bool record_check(const dr::HostList*, u32 buffer, u64 at, u32 tag) {
    say(" rc{}.{:x}.{:x}", buffer, at, tag);
    return r(2) == 0;
  }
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
  static u64 copy_id(const std::shared_ptr<CopySI>&) {
    say(" id");
    return r(1000);
  }
  static std::string_view placement(const std::shared_ptr<CopySI>&) {
    say(" pl");
    static constexpr std::array<std::string_view, 4> kPlaces = {"card", "pcb", "owned", "fed"};
    return kPlaces[r(4)];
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
    const u32 k = r(6);
    switch (k) {
      case 0:
        return std::nullopt;
      case 1: {
        const u64 a = 0x3'0000 + u64{r(16)} * 256;
        const u32 s = r(512);
        return desc::Constant{a, s};
      }
      case 2:
        return desc::Shader{0x600 + usize{r(4)}, std::nullopt};
      case 3:
      case 5: {
        const usize res = 0x700 + usize{r(4)};
        std::optional<std::array<u32, 10>> d;
        if (r(2) != 0) d = std::array<u32, 10>{};
        return desc::Unordered{res, 0, d};
      }
      default: {
        const bool u = r(2) == 0;
        desc::Placed p;
        p.unordered = u;
        p.desc[10] = r(0x1'0000);
        p.desc[11] = r(4);
        return p;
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

constexpr std::array<std::string_view, 7> kHashes = {"1a2b3c4d5e6f7081",
                                                     "+fedcba98",
                                                     "ABCDEF0123456789",
                                                     "abc",
                                                     "12345g78aa",
                                                     "0011223\xc3\xa9"
                                                     "45",
                                                     "-1234567"};
constexpr std::array<std::string_view, 3> kStages = {"vertex", "pixel", "compute"};
constexpr std::array<std::string_view, 5> kPrefixes = {"", "1a2b", "abcdef", "+fed", "zz"};

std::vector<dr::Root> roots() {
  const u32 n = 1 + r(4);
  std::vector<dr::Root> out;
  for (u32 i = 0; i < n; ++i) {
    const u32 k = r(4);
    if (k == 0) {
      out.emplace_back(std::monostate{});
    } else if (k == 1) {
      const u32 t = r(64);
      out.emplace_back(dr::RootTable{0x4000 + u64{t} * 32});
    } else if (k == 2) {
      const u32 nw = r(3);
      dr::RootConstants c;
      for (u32 w = 0; w < nw; ++w) c.words.push_back(r(100));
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
  const u32 h = r(10);
  std::string hash;
  if (h < 7) {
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
    const u32 rc = r(3);
    const RootType root = rc == 2 ? RootType::Constants : RootType::Table;
    ResourceType kind = ResourceType::Uav;
    if (r(2) != 0) {
      constexpr std::array<ResourceType, 3> kOthers = {ResourceType::Srv, ResourceType::Sampler, ResourceType::Cbv};
      kind = kOthers[r(3)];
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
  if (r(3) == 0) {
    const u32 over = r(3);
    const u32 largest = r(0x2'0000);
    const u32 tag = r(0x7fff'ffff);
    g_exempt_asked[0].store(over);
    g_exempt_asked[1].store(largest);
    g_exempt_asked[2].store(tag);
  }
  const u32 np = 1 + r(3);
  g_pipes.clear();
  std::string text;
  for (u32 i = 0; i < np; ++i) {
    const u32 shape = r(4);
    const bool compute = shape == 0 || shape == 1;
    const bool mesh = shape == 2;
    const bool rects = r(3) == 0;
    const u32 ni = r(3);
    PipeSI p;
    for (u32 k = 0; k < ni; ++k) {
      const bool per_instance = r(2) == 1;
      p.inputs.push_back(InputSI{per_instance});
      text += per_instance ? "i" : "v";
    }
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
  st.pipeline = 0x1000 + usize{pc} * 0x40;
  st.host_pipeline = 0x77;
  st.host_roots = {0x55, 0x66};
  dr::detail::cells_read() = {0, 0, 0};
  say(" P[{}] S{:x} W{}", text, st.pipeline, g_wanted_on ? g_wanted.size() : 0);
  const std::array<ListSI, 2> lists = {ListSI{0x70}, ListSI{0x90}};
  const u32 calls = 1 + r(6);
  for (u32 c = 0; c < calls; ++c) {
    if (r(4) == 0) {
      const u32 pn = r(16);
      st.pipeline = 0x1000 + usize{pn} * 0x40;
      say(" sp{:x}", st.pipeline);
    }
    const u32 tc = r(3);
    st.topology = tc == 0 ? dr::kRectangles : tc + 3;
    if (r(3) == 0) {
      st.host_pipeline = 0x77;
      st.host_roots = {0x55, 0x66};
    }
    const u32 kc = r(8);
    u32 kind = 0;
    if (kc == 0 || kc == 1) {
      kind = 0;
    } else if (kc == 2) {
      kind = 1;
    } else if (kc <= 5) {
      kind = 2;
    } else if (kc == 6) {
      kind = 10;
    } else {
      kind = 3 + r(8);
    }
    const u32 sc = r(4);
    const u32 stride = sc == 0 ? 4 * r(16) : 12 + 4 * sc;
    const u32 mc = r(2);
    const u32 max = mc == 0 ? 1 : r(8);
    // (Often where root views and buffer views lie, for note_views.)
    u64 arguments = 0;
    if (r(2) == 0) {
      arguments = 0x2'0000 + u64{r(16)} * 16;
    } else {
      arguments = 0x1'0000 + u64{r(0x1'0000)} * 4;
    }
    const u32 cc = r(3);
    std::optional<u64> count;
    if (cc == 0) count = 0x8'0000 + u64{r(1000)} * 4;
    const u32 ln = r(4) == 0 ? 1 : 0;
    const dr::HostList* list = as_list(lists[ln]);
    // note_views of its own now and then (a draw or dispatch before).
    if (r(2) == 0) {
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
    if (count) {
      say(" |E{}.{}.{}.{:x}.{:x}.t{}.l{}", kind, stride, max, arguments, *count, st.topology, ln);
    } else {
      say(" |E{}.{}.{}.{:x}.-.t{}.l{}", kind, stride, max, arguments, st.topology, ln);
    }
    const bool ran = dr::execute_indirect_by(a, st, list, kind, stride, max, arguments, count);
    say(" ={} H{:x}.{:x}.{:x}", b(ran), st.host_pipeline, st.host_roots[0], st.host_roots[1]);
    g_said += views_text(st.uav_views);
  }
  // note_based of its own now and then, for the report's sums and order.
  if (r(2) == 0) {
    const u32 nb = r(6);
    for (u32 i = 0; i < nb; ++i) {
      const u32 e = r(5);
      std::optional<gpu::indirect::Bound> exempt;
      if (e != 4) exempt = static_cast<gpu::indirect::Bound>(e);
      const u32 sp = r(2 * np);
      const PipeSI* split = sp < np ? &g_pipes[sp] : nullptr;
      dr::note_based_by(exempt, split);
    }
  }
  // The report now and then: the counts run on over the cases between.
  if (r(8) == 0) {
    // Sometimes more programs split than the line names (16), some as often
    // as others.
    if (r(2) == 0) {
      const u32 n = 17 + r(4);
      for (u32 i = 0; i < n; ++i) {
        PipeSI one;
        one.compute = true;
        one.name = std::format("g{}", i);
        StageSI s;
        s.shader = std::make_shared<ShaderSI>(ShaderSI{std::format("e{:02x}", i), "compute"});
        one.stages.push_back(std::move(s));
        const u32 times = 1 + r(3);
        for (u32 t = 0; t < times; ++t) dr::note_based_by(std::nullopt, &one);
      }
    }
    const u32 frames = 1 + r(4);
    dr::split_report(static_cast<f64>(frames));
  }
}

void sink(std::string_view line) { say(" T<{}>", line); }

}  // namespace

int gpu_draw_indirect_diag_run(int argc, char** argv) {
  if (argc < 2 || std::string(argv[1]) != "gpu-draw-indirect-diag") return -1;
  const u64 n = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 3000;
  dr::detail::set_diagnostics(true);
  dr::detail::set_line_sink(&sink);
  dr::DrawHooks h = dr::draw_hooks();
  h.indirect_exempt_asked = [] { return &g_exempt_asked; };
  dr::set_draw_hooks(h);
  g_mix = Mix{0x9c73'e5a2};
  for (u64 c = 0; c < n; ++c) {
    g_said.clear();
    one_case();
    std::printf("%llu:%s\n", static_cast<unsigned long long>(c), g_said.c_str());
  }
  dr::detail::set_line_sink(nullptr);
  dr::detail::set_diagnostics(std::nullopt);
  return 0;
}
