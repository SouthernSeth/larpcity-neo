// refdiff gpu-safecopy-diag <n>: safecopy.rs's diagnostics (gpu/safecopy.h)
// against the Rust's (refdiff-rs-safecopy: the release's safecopy.rs as it is,
// built with its diagnostics feature, host.rs's StepFrom copied whole, the
// modules it asks stand-ins). Both sides read real memory of their own with
// the real routine and handler: window A, 64 KiB the title's heap committed at
// its reservation (here regions::reserved, there regions::in_committed_heap
// over the same window), window B, 64 KiB of plain memory, window C, a page
// reserved and not committed (the copy faults). What read asks says itself
// and draws its answer from the case's stream at the ask: watch's
// title_memory_reading_now " rn" (none one time in four) and its end " rd",
// titleviews::shown " sh", watch::read_only_why " ro" (0-3), and
// vmcalls::timed " vtReadInPlace" after the copy it times (here the
// SafecopyHooks entry).
// A case: 1-6 operations of a step opened (where none is) or ended (counted,
// as host.rs counts a step, by a producer with how its first read went), a
// read or a copy_known of a window, a step done on the card counted, a count
// of any how (past kNone, kNotStep), a read noted directly, or the steps'
// lines for one of eight frame counts (printed as they come); after each the
// step's how " t" ("-" where none is), at the case's end the kernel's counts
// " N". Never two draws in one expression.
#include <windows.h>

#include <array>
#include <cstdio>
#include <cstdlib>
#include <format>
#include <memory>
#include <string>
#include <string_view>
#include <utility>

#include "larp/gpu/list.h"
#include "larp/gpu/regions.h"
#include "larp/gpu/safecopy.h"

using namespace larp;
namespace sc = larp::gpu::safecopy;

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

constexpr usize kWindow = 0x1'0000;
constexpr std::array<f64, 8> kFrames = {1.0, 2.0, 4.0, 0.5, 3.0, 60.0, 0.25, 7.0};

u8* g_heap = nullptr;
u8* g_plain = nullptr;
u8* g_gone = nullptr;
u8* g_dst = nullptr;

void print_line(std::string_view line) { std::printf("%.*s\n", static_cast<int>(line.size()), line.data()); }

bool reading_now(usize, usize) {
  say(" rn");
  return r(4) != 0;
}
void read_done(usize, usize) { say(" rd"); }
u8 read_only_why(usize, usize) {
  say(" ro");
  return static_cast<u8>(r(4));
}
bool shown(usize, usize) {
  say(" sh");
  return r(3) == 0;
}
bool timed(bool (*copy)(u8*, const u8*, usize), u8* dst, const u8* src, usize len) {
  const bool done = copy(dst, src, len);
  say(" vt{}", "ReadInPlace");
  return done;
}

// A window and a range in it.
std::pair<const u8*, usize> place(u32& window) {
  window = r(3);
  if (window == 2) {
    const usize len = 1 + usize{r(4096)};
    return {g_gone, len};
  }
  const u32 k = r(4);
  const usize len = k == 0 ? usize{r(16)} : 1 + usize{r(static_cast<u32>(kWindow))};
  const usize off = r(static_cast<u32>(kWindow - len + 1));
  return {(window == 0 ? g_heap : g_plain) + off, len};
}

// A step's bytes: a few, up to 1 MiB, or up to 1 TiB.
usize bytes() {
  const u32 k = r(3);
  if (k == 0) return r(4096);
  if (k == 1) return r(1 << 20);
  const usize hi = r(1 << 20);
  const usize lo = r(1 << 20);
  return (hi << 20) + lo;
}

gpu::list::StepFrom producer() { return static_cast<gpu::list::StepFrom>(r(6)); }

std::unique_ptr<sc::Step> g_held;

void one_case() {
  const u32 ops = 1 + r(6);
  for (u32 o = 0; o < ops; ++o) {
    switch (r(10)) {
      case 0:
        if (!g_held) {
          say(" |+s");
          g_held.reset(new sc::Step(sc::step()));
        }
        break;
      case 1:
        say(" |-s");
        if (g_held) {
          const gpu::list::StepFrom from = producer();
          const usize len = bytes();
          say("{}.{}", static_cast<unsigned>(from), len);
          sc::count_step(from, g_held->how(), len);
          g_held.reset();
        }
        break;
      case 2:
      case 3:
      case 4: {
        u32 window = 0;
        const auto [src, len] = place(window);
        say(" |R{}.{}", window, len);
        const bool done = sc::read(src, g_dst, len);
        say(" ={}", done ? 1 : 0);
        break;
      }
      case 5: {
        u32 window = 0;
        const auto [src, len] = place(window);
        say(" |K{}.{}", window, len);
        const bool done = sc::copy_known(src, g_dst, len);
        say(" ={}", done ? 1 : 0);
        break;
      }
      case 6: {
        const gpu::list::StepFrom from = producer();
        const usize len = bytes();
        say(" |C{}.{}", static_cast<unsigned>(from), len);
        sc::count_step(from, sc::how::kCard, len);
        break;
      }
      case 7: {
        const gpu::list::StepFrom from = producer();
        const u32 k = r(12);
        const u8 how = k < 11 ? static_cast<u8>(k) : sc::kNotStep;
        const usize len = bytes();
        say(" |X{}.{}.{}", static_cast<unsigned>(from), static_cast<unsigned>(how), len);
        sc::count_step(from, how, len);
        break;
      }
      case 8: {
        const u32 f = r(static_cast<u32>(kFrames.size()));
        say(" |L{}", f);
        sc::steps_line(kFrames[f]);
        break;
      }
      default: {
        const u8 how = static_cast<u8>(r(9));
        say(" |S{}", static_cast<unsigned>(how));
        sc::step_read(how);
        break;
      }
    }
    if (g_held)
      say(" t{}", static_cast<unsigned>(g_held->how()));
    else
      say(" t-");
  }
  say(" N");
  for (const auto& row : sc::not_in_place_counts())
    say(" {}.{}", row[0].load(std::memory_order_relaxed), row[1].load(std::memory_order_relaxed));
}

}  // namespace

int gpu_safecopy_diag_run(int argc, char** argv) {
  if (argc < 2 || std::string(argv[1]) != "gpu-safecopy-diag") return -1;
  const u64 n = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 3000;
  g_heap = static_cast<u8*>(VirtualAlloc(nullptr, kWindow, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE));
  g_plain = static_cast<u8*>(VirtualAlloc(nullptr, kWindow, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE));
  g_gone = static_cast<u8*>(VirtualAlloc(nullptr, 4096, MEM_RESERVE, PAGE_NOACCESS));
  g_dst = static_cast<u8*>(VirtualAlloc(nullptr, kWindow, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE));
  if (g_heap == nullptr || g_plain == nullptr || g_gone == nullptr || g_dst == nullptr) return 1;
  // A heap of the title's committed at its reservation (GPU coherent, read-write, committed; placed by the title).
  gpu::regions::reserved(reinterpret_cast<usize>(g_heap), kWindow, 0x3000, 0, 0x2'0004, true);
  sc::SafecopyHooks h;
  h.title_memory_reading_now = &reading_now;
  h.title_memory_read_done = &read_done;
  h.read_only_why = &read_only_why;
  h.titleviews_shown = &shown;
  h.vmcalls_timed_read_in_place = &timed;
  sc::set_safecopy_hooks(h);
  sc::detail::set_diagnostics(true);
  sc::detail::set_line_sink(&print_line);
  g_mix = Mix{0x5afe'd1a9};
  for (u64 c = 0; c < n; ++c) {
    g_said.clear();
    one_case();
    std::printf("%llu:%s\n", static_cast<unsigned long long>(c), g_said.c_str());
  }
  g_held.reset();
  sc::detail::set_line_sink(nullptr);
  sc::detail::set_diagnostics(std::nullopt);
  sc::set_safecopy_hooks({});
  return 0;
}
