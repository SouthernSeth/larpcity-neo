// refdiff gpu-indirect-diag <n>: indirect.rs's diagnostics (gpu/indirect.h:
// record_check, record_passes' copystat count) against the release's
// indirect.rs as it is, built with its diagnostics feature
// (refdiff-rs-indirect). A case: 1-3 operations, each record_check (an offset
// small, about u32's end, near u64's end, misaligned or past u32; a tag of all
// ones, zero or any) or bound_split (the same offsets), on one host list and
// one title buffer. The stand-ins say what they are asked and draw their
// answer from the case's stream at the ask: a buffer's GPU address " ga<n>"
// (misaligned, near the top of u64, or plain), the list's budget " bu" (none,
// misaligned or aligned) and indirect slot " is<bytes>" (none, misaligned or
// aligned); barriers::wait " W", copystat::add " Cib<n>", the list's ops line
// " op:<line>", and the commands: root signature " RS", pipeline " PS", root
// UAV " U", root SRV " S", the constants " K", Dispatch " D". The clamp is
// there (the Rust's is made once, by the system's compiler, on a stand-in
// device). Never two draws in one expression.
#include <cstdio>
#include <cstdlib>
#include <format>
#include <functional>
#include <optional>
#include <string>
#include <utility>

#include "larp/gpu/indirect.h"

using namespace larp;
namespace in = larp::gpu::indirect;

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

u64 address() {
  const u32 k = r(6);
  if (k == 0) {
    const u32 x = r(1 << 20);
    return 4 * u64{x} + 1;
  }
  if (k == 1) {
    const u32 x = r(1 << 16);
    return ~u64{0} - 3 - 4 * u64{x};
  }
  const u32 x = r(1 << 24);
  return 0x10'0000'0000ull + 4 * u64{x};
}

// The clamp's root signature and pipeline, by the Rust's stand-ins' numbers.
struct ClampSI {
  u32 root = 7;
  u32 pso = 9;
};
const ClampSI kClamp{};

struct ListSI {};

// A buffer, by number.
using Res = u32;

struct Asks {
  u64 gpu(Res id) {
    say(" ga{}", id);
    return address();
  }
  const ListSI* commands(const ListSI* list) { return list; }
  void set_root_signature(const ListSI*, const ClampSI& c) { say(" RS{}", c.root); }
  void set_pipeline(const ListSI*, const ClampSI& c) { say(" PS{}", c.pso); }
  void root_uav(const ListSI*, u32 index, u64 at) { say(" U{}.{:x}", index, at); }
  void root_srv(const ListSI*, u32 index, u64 at) { say(" S{}.{:x}", index, at); }
  void root_constants(const ListSI*, const in::Constants& k) {
    say(" K0.0:{:x}.{:x}.{:x}.{:x}.{:x}.{:x}", k[0], k[1], k[2], k[3], k[4], k[5]);
  }
  void dispatch(const ListSI*, u32 x) { say(" D{}.1.1", x); }
  const ClampSI* clamp() { return &kClamp; }
  std::optional<u64> budget(const ListSI*) {
    say(" bu");
    const u32 k = r(5);
    if (k == 0) return std::nullopt;
    const u32 x = r(1 << 16);
    if (k == 1) return 0x2000'0000ull + 4 * u64{x} + 2;
    return 0x2000'0000ull + 8 * u64{x};
  }
  std::optional<std::pair<Res, u64>> indirect_slot(const ListSI*, u64 bytes) {
    say(" is{}", bytes);
    const u32 k = r(5);
    if (k == 0) return std::nullopt;
    const u32 x = r(256);
    const u64 at = k == 1 ? 4 * u64{x} + 2 : 24 * u64{x};
    return std::pair<Res, u64>{5, at};
  }
  void wait_clamp_after(const ListSI*) { say(" W"); }
  void note_op(const ListSI*, const std::function<std::string()>& line) { say(" op:{}", line()); }
};

u64 offset() {
  const u32 k = r(6);
  const u32 x = r(1 << 20);
  switch (k) {
    case 0:
      return 4 * u64{x & 1023};
    case 1:
      return 0xFFFF'F000ull + 4 * u64{x & 1023};
    case 2:
      return ~u64{0} - 3 - 4 * u64{x};
    case 3:
      return 4 * u64{x & 1023} + 1 + u64{x % 3};
    case 4:
      return 0x1'0000'0000ull + 4 * u64{x};
    default:
      return 4 * u64{x};
  }
}

u32 tag() {
  const u32 k = r(4);
  if (k == 0) return 0xFFFF'FFFFu;
  if (k == 1) return 0;
  const u32 a = r(1 << 16);
  const u32 b = r(1 << 16);
  return (a << 16) | b;
}

void one_case() {
  Asks a;
  const ListSI list;
  const u32 ops = 1 + r(3);
  for (u32 o = 0; o < ops; ++o) {
    if (r(3) < 2) {
      const u64 so = offset();
      const u32 t = tag();
      say(" |C{:x}.{:x}", so, t);
      const bool done = in::record_check_by(a, &list, Res{2}, so, t);
      say(" ={}", done ? 1 : 0);
    } else {
      const u64 so = offset();
      say(" |X{:x}", so);
      const auto split = in::bound_split_by(a, &list, Res{2}, so);
      if (split)
        say(" =b{}.{:x}", split->first, split->second);
      else
        say(" =-");
    }
  }
}

}  // namespace

int gpu_indirect_diag_run(int argc, char** argv) {
  if (argc < 2 || std::string(argv[1]) != "gpu-indirect-diag") return -1;
  const u64 n = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 30000;
  in::detail::set_diagnostics(true);
  const in::IndirectHooks before = in::indirect_hooks();
  in::IndirectHooks hooks = before;
  hooks.copystat_indirect_bounded = [](u64 count) { say(" Cib{}", count); };
  in::set_indirect_hooks(hooks);
  g_mix = Mix{0x1d1e'c7a2};
  for (u64 c = 0; c < n; ++c) {
    g_said.clear();
    one_case();
    std::printf("%llu:%s\n", static_cast<unsigned long long>(c), g_said.c_str());
  }
  in::set_indirect_hooks(before);
  in::detail::set_diagnostics(std::nullopt);
  return 0;
}
