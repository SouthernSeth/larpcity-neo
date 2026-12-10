// `refdiff gpu-vmcalls <n>` (refdiff-rs gpu_vmcalls, vmcalls.rs built with its
// `diagnostics` feature on a clock of the harness's): the counts of our
// memory-map calls by phase and kind and the report's lines. Each case draws
// calls, phases entered, left and set, spared askings, remappings, mapping
// notes and changes and released aliases from a splitmix64 stream the Rust
// harness draws the same way, the clock moving by drawn nanoseconds; then all
// phases are left and the report is printed. The counts the report keeps
// across reports (the callers' slots, the image, the longest call's kind) run
// on from case to case on both sides.
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <string>
#include <vector>

#include "larp/gpu/vmcalls.h"

using namespace larp;

namespace {

namespace vm = gpu::vmcalls;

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

u64 g_ns = 0;
u64 clock() noexcept { return g_ns; }

// How long a call or bookkeeping takes: nothing, under a microsecond, under a
// millisecond, a millisecond or more.
u64 duration(Mix& m) {
  switch (m.below(4)) {
    case 0:
      return 0;
    case 1:
      return m.below(1000);
    case 2:
      return m.below(900'000);
    default:
      return 1'000'000 + u64{m.below(5'000'000)};
  }
}

constexpr std::array<uptr, 7> kAt = {
    0, 0x1'4000'1000, 0x1'4000'2000, 0x1'4000'3000, 0x1'4000'4000, 0x1'4000'5000, 0x7ff6'0000'1000};
constexpr std::array<uptr, 2> kImage = {0, 0x1'4000'0000};
constexpr std::array<f64, 4> kFrames = {1.0, 2.0, 3.0, 7.5};

void watch_calls_report(f64 frames) { std::printf("  (watch::calls::report %s)\n", std::format("{}", frames).c_str()); }

int gpu_vmcalls_cases(u64 n) {
  vm::detail::set_clock(&clock);
  vm::set_vmcalls_hooks({.watch_calls_report = &watch_calls_report});
  Mix m{5251};
  for (u64 c = 0; c < n; ++c) {
    std::vector<vm::Entered> stack;
    stack.reserve(8);
    const u32 ops = 6 + m.below(40);
    for (u32 op = 0; op < ops; ++op) {
      g_ns += u64{m.below(3)} * 1000 + m.below(1000);
      switch (m.below(10)) {
        case 0:
        case 1:
        case 2:
        case 3: {
          const u32 k = m.below(static_cast<u32>(vm::kKinds));
          const u64 d = duration(m);
          const u32 r = vm::detail::timed(
              [&] {
                g_ns += d;
                return k;
              },
              [](const u32& k) { return static_cast<vm::Vm>(k); });
          (void)r;
          break;
        }
        case 4:
          vm::detail::count_spared();
          break;
        case 5: {
          const u32 p = m.below(static_cast<u32>(vm::kPhases));
          if (stack.size() < 6) stack.push_back(vm::detail::enter(static_cast<vm::Phase>(p)));
          break;
        }
        case 6:
          if (!stack.empty()) stack.pop_back();
          break;
        case 7: {
          const u32 p = m.below(static_cast<u32>(vm::kPhases));
          if (!stack.empty()) vm::detail::set(static_cast<vm::Phase>(p));
          break;
        }
        case 8: {
          const u64 len = u64{m.below(64)} << 16;
          const u64 d = duration(m);
          const vm::Remapped g = vm::detail::count_remapped(len);
          g_ns += d;
          break;
        }
        default:
          switch (m.below(3)) {
            case 0: {
              const u32 what = m.below(7);
              const u32 count = m.below(5000);
              vm::detail::count_mapping_note(what, count);
              break;
            }
            case 1: {
              vm::MappingOrigin origin = vm::MappingOrigin::scatter();
              if (m.below(3) != 0) {
                const uptr at = kAt[m.below(7)];
                const uptr image = kImage[m.below(2)];
                origin = vm::MappingOrigin::from_title(at, image);
              }
              const bool map = m.below(2) == 0;
              const u32 pages = m.below(300);
              vm::detail::count_mapping_change(origin, map, pages);
              break;
            }
            default:
              vm::detail::count_aliases_released(m.below(9));
              break;
          }
          break;
      }
    }
    while (!stack.empty()) {
      g_ns += m.below(2000);
      stack.pop_back();
    }
    const f64 frames = kFrames[m.below(4)];
    std::printf("case %llu frames %s\n", static_cast<unsigned long long>(c), std::format("{}", frames).c_str());
    for (const std::string& line : vm::detail::report_lines(frames)) std::printf("%s\n", line.c_str());
  }
  vm::detail::set_clock(nullptr);
  vm::set_vmcalls_hooks({});
  return 0;
}

}  // namespace

// The modes of this file; -1 where `argv[1]` is none of them.
int gpu_vmcalls_run(int argc, char** argv) {
  if (argc < 3) return -1;
  if (std::strcmp(argv[1], "gpu-vmcalls") == 0) return gpu_vmcalls_cases(std::strtoull(argv[2], nullptr, 10));
  return -1;
}
