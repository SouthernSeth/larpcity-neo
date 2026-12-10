// refdiff gpu-shader-replace-diag <n>: shader_replace.rs's diagnostics report (gpu/shader_replace.h, report())
// against refdiff-rs gpu_shader_replace_diag (shader_replace.rs's counters, counts() and report() verbatim, built with
// its diagnostics feature; its src/driver.rs draws the same). One to eight steps a case, each drawn from: a program
// replaced (" A", twice as likely: apply of a stand-in folder's file), a replacement refused at its use (" B": apply
// of a file that binds what the host does not declare), a file for a program that does not translate (" U":
// untranslated), a program replaced without a translation (" T": without_translation), the folder read with 0 to 40
// files refused (" r<n>": the folder's count), and the report (the case's steps so far, then its line). Every case
// ends with the report. The counters are never reset, as in a run; each step is checked to count what it says. Never
// two draws in one expression.
#include <array>
#include <cstdio>
#include <cstdlib>
#include <format>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

#include "larp/gpu/descriptor.h"
#include "larp/gpu/shader_replace.h"

using namespace larp;
namespace sr = larp::gpu::shader_replace;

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

// The stand-in folder's programs: replaced, refused at use (it binds b0 space0), not translated (no interface),
// replaced without a translation (an empty interface).
constexpr std::string_view kReplaced = "00000000000000a1";
constexpr std::string_view kRefused = "00000000000000b2";
constexpr std::string_view kUntranslated = "00000000000000c3";
constexpr std::string_view kWithout = "00000000000000d4";

sr::Files stand_in_folder() {
  sr::Files files;
  const auto add = [&](std::string_view hash, usize stage, sr::File f) {
    f.path = std::format("C:\\sr\\{}.{}.dxil", hash, sr::kStages[stage].name);
    f.bytes = {1, 2, 3, 4};
    files.emplace(std::pair{*sr::parse_hash(hash), sr::kStages[stage].name}, std::move(f));
  };
  add(kReplaced, 1, sr::File{});
  sr::File bad;
  bad.bindings.push_back(sr::Binding{2, 0, 0, 0, false});
  add(kRefused, 1, std::move(bad));
  add(kUntranslated, 2, sr::File{});
  sr::File without;
  without.interface = sr::Interface{};
  add(kWithout, 2, std::move(without));
  return files;
}

void drop_log(bool, std::string_view) {}
void drop_debug(std::string_view) {}
std::optional<std::string> no_env(std::string_view) { return std::nullopt; }
std::pair<std::optional<u32>, bool> no_host() { return {std::nullopt, false}; }
void print_line(std::string_view line) {
  std::fwrite(line.data(), 1, line.size(), stdout);
  std::fputc('\n', stdout);
}

// The four counters: replaced, refused, untranslated, without a translation.
std::array<u64, 4> now() {
  const std::array<u64, 3> c = sr::counts();
  return {c[0], c[1], c[2], sr::without_count()};
}

}  // namespace

int gpu_shader_replace_diag_run(int argc, char** argv) {
  if (argc < 2 || std::string_view(argv[1]) != "gpu-shader-replace-diag") return -1;
  const u64 n = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 1000;
  const sr::ReplaceCalls saved = sr::replace_calls();
  const u32 limit = gpu::descriptor::view_heap_limit();
  sr::ReplaceCalls c = saved;
  c.env = &no_env;
  c.log = &drop_log;
  c.log_debug = &drop_debug;
  c.nvidia_shadow_info = &no_host;
  sr::set_replace_calls(c);
  gpu::descriptor::set_view_heap_limit(0);
  sr::detail::forget_heap_for_tests();
  sr::detail::set_files_for_tests(stand_in_folder());
  sr::detail::set_diagnostics(true);
  sr::detail::set_line_sink(&print_line);
  // The counters start where this process left them (nothing else here counts): the lines say them from zero.
  const std::array<u64, 4> start = now();
  int failed = 0;
  if (start != std::array<u64, 4>{}) {
    std::fprintf(stderr, "the counters do not start at zero\n");
    failed = 1;
  }
  Mix m{0x5352'4449};
  std::array<u64, 7> kinds{};
  std::string said;
  for (u64 i = 0; i < n && failed == 0; ++i) {
    said.clear();
    const u32 steps = 1 + m.below(8);
    for (u32 s = 0; s < steps; ++s) {
      const u32 op = m.below(7);
      ++kinds[op];
      const std::array<u64, 4> before = now();
      std::array<u64, 4> want = before;
      if (op <= 1) {
        gpu::HostShader host;
        const bool used = sr::apply(kReplaced, "pixel", host) != nullptr;
        if (!used) failed = 1;
        ++want[0];
        said += " A";
      } else if (op == 2) {
        gpu::HostShader host;
        if (sr::apply(kRefused, "pixel", host) != nullptr) failed = 1;
        ++want[1];
        said += " B";
      } else if (op == 3) {
        sr::untranslated(kUntranslated, "compute");
        ++want[2];
        said += " U";
      } else if (op == 4) {
        const shader::NativeProgram native{};
        if (!sr::without_translation(kWithout, "compute", native)) failed = 1;
        ++want[3];
        said += " T";
      } else if (op == 5) {
        const u32 k = m.below(41);
        for (u32 j = 0; j < k; ++j) sr::detail::count_refused();
        want[1] += k;
        said += std::format(" r{}", k);
      } else {
        std::printf("%llu:%s\n", static_cast<unsigned long long>(i), said.c_str());
        said.clear();
        sr::report();
      }
      if (now() != want) {
        std::fprintf(stderr, "case %llu: step %u did not count what it says\n", static_cast<unsigned long long>(i), op);
        failed = 1;
      }
    }
    std::printf("%llu:%s\n", static_cast<unsigned long long>(i), said.c_str());
    sr::report();
  }
  sr::detail::set_line_sink(nullptr);
  sr::detail::set_diagnostics(std::nullopt);
  sr::set_replace_calls(saved);
  sr::detail::forget_folder_for_tests();
  sr::detail::forget_heap_for_tests();
  gpu::descriptor::set_view_heap_limit(limit);
  std::fprintf(stderr, "case mix (replaced x2, refused at use, untranslated, without, read's refusals, report): [");
  for (usize i = 0; i < kinds.size(); ++i) {
    std::fprintf(stderr, "%s%llu", i > 0 ? ", " : "", static_cast<unsigned long long>(kinds[i]));
  }
  std::fprintf(stderr, "]\n");
  return failed;
}
