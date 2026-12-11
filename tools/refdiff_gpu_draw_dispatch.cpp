// refdiff gpu-draw-dispatch <n>: draw.rs's State::dispatch, dispatch_mesh,
// program_text and queried (gpu/draw_dispatch.h, gpu-draw-8c) against the
// Rust's lines (refdiff-rs src/gpu_draw_dispatch.rs: the four verbatim).
// Both sides run the same stand-ins, each saying what it is asked and drawing
// its answer from the case's stream at the ask: pipeline::is_skipped " ks",
// is_builder " kb", host_pipeline " hp", the counters DROPPED " dr", DRAWN
// " dn" and DISPATCHED " dd", bind " bd", groups_of " go", group_base " gb",
// HostList::note_program " np" (its text "<…>" where asked), the commands
// SetComputeRoot32BitConstant " RC", Dispatch " D", the cast to
// ID3D12GraphicsCommandList6 " c6" and DispatchMesh " DM", Sent::forget
// " sf", masked_out " mo", prepare_for " pf", queries().open() " qo",
// query::drawn " qd", the once lines " once<…>" and the mesh cut's warning
// " warn<…>" (said once in the run, as the Rust's Once).
// A case: 1-3 pipelines (compute or not), the bound pipeline, then 1-4
// calls: a mesh dispatch or a dispatch (x over 65,535 at times, in threads
// or groups), the bound pipeline changed before some, queried and
// program_text called alone after some. No hash map. Never two draws in one
// expression.
#include <array>
#include <cstdio>
#include <cstdlib>
#include <format>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "larp/gpu/draw_dispatch.h"

using namespace larp;
namespace dr = larp::gpu::draw;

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

struct PipeSI {
  bool compute = false;
  std::string name;
  std::string state;
};
std::vector<PipeSI> g_pipes;

struct SentSI {
  void forget(bool compute, u32 param) { say(" sf{}.{}", b(compute), param); }
};

struct StSI {
  usize pipeline = 0;
  SentSI sent;
  bool masked_out() {
    say(" mo");
    return r(6) == 0;
  }
  bool prepare_for(const dr::HostList*, bool indexed, bool mesh) {
    say(" pf{}{}", b(indexed), b(mesh));
    return r(4) != 0;
  }
};

bool g_cut_said = false;

struct AskSI : dr::DrawDiagNone {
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
  static void once_no_pipeline(usize p) { say(" once<dispatch: dropped, no host pipeline|{:#x}>", p); }
  static void once_graphics() { say(" once<dispatch: dropped, with a graphics pipeline>"); }
  static void once_mesh_cut(u32 groups) {
    if (g_cut_said) return;
    g_cut_said = true;
    say(" warn<a mesh dispatch over 65,535 groups is cut to 65,535|{}>", groups);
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
  static void note_program(const dr::HostList*, F&& what) {
    say(" np");
    if (r(2) == 1) {
      const std::string t = what();
      say("<{}>", t);
    }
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
  static bool queries_open(const dr::HostList*) {
    say(" qo");
    return r(2) == 1;
  }
  static void query_drawn(const dr::HostList*, bool ran) { say(" qd{}", b(ran)); }
};

void one_case() {
  const u32 np = 1 + r(3);
  g_pipes.clear();
  std::string text;
  for (u32 i = 0; i < np; ++i) {
    const bool compute = r(4) != 0;
    text += std::format("{},", b(compute));
    g_pipes.push_back(PipeSI{compute, std::format("p{}", i), std::string()});
  }
  AskSI a;
  StSI st;
  const u32 pc = r(16);
  st.pipeline = 0x1000 + usize{pc} * 0x40;
  say(" P[{}] S{:x}", text, st.pipeline);
  const auto* list = reinterpret_cast<const dr::HostList*>(usize{0x10});
  const u32 calls = 1 + r(4);
  for (u32 c = 0; c < calls; ++c) {
    if (r(4) == 0) {
      const u32 pn = r(16);
      st.pipeline = 0x1000 + usize{pn} * 0x40;
      say(" sp{:x}", st.pipeline);
    }
    const u32 kind = r(3);
    if (kind == 0) {
      const u32 xc = r(4);
      const u32 x = xc == 0 ? 65'000 + r(10'000) : r(1000);
      say(" |M{}", x);
      dr::dispatch_mesh_by(a, st, list, x);
    } else {
      const u32 xc = r(4);
      const u32 x = xc == 0 ? 65'000 + r(400'000) : r(5000);
      const u32 y = 1 + r(8);
      const u32 z = 1 + r(4);
      const bool threads = r(2) == 1;
      say(" |D{}.{}.{}.{}", x, y, z, b(threads));
      dr::dispatch_by(a, st, list, x, y, z, threads);
    }
    if (r(8) == 0) {
      const bool ran = r(2) == 1;
      say(" |Q{}", b(ran));
      dr::queried_by(a, st, list, ran);
    }
    if (r(8) == 0) {
      say(" |T");
      const std::string t = dr::program_text_by(a, st, "draw");
      say("<{}>", t);
    }
  }
}

}  // namespace

int gpu_draw_dispatch_run(int argc, char** argv) {
  if (argc < 2 || std::string(argv[1]) != "gpu-draw-dispatch") return -1;
  const u64 n = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 30000;
  g_mix = Mix{0x8c37'a9f1};
  g_cut_said = false;
  for (u64 c = 0; c < n; ++c) {
    g_said.clear();
    one_case();
    std::printf("%llu:%s\n", static_cast<unsigned long long>(c), g_said.c_str());
  }
  return 0;
}
