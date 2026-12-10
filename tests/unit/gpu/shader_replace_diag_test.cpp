// shader_replace.rs's diagnostics (gpu/shader_replace.h): report() with the diagnostics off and on, where its line
// goes (the line sink, else ReplaceCalls::log_debug), and the build's choice. The refdiff mode
// gpu-shader-replace-diag runs the line against the Rust's; the calls table and the settings are put back.
#include <format>
#include <string>
#include <vector>

#include "check.h"
#include "larp/gpu/shader_replace.h"

using namespace larp;
namespace sr = larp::gpu::shader_replace;

#define CK(...) CHECK((__VA_ARGS__))

namespace {

std::vector<std::string> g_sunk;
std::vector<std::string> g_debug;

void sink_of(std::string_view line) { g_sunk.emplace_back(line); }
void debug_of(std::string_view line) { g_debug.emplace_back(line); }

std::string expected() {
  const auto [replaced, refused, untranslated] = sr::counts();
  return std::format(
      "shader replacements since the start: programs replaced, of which without a translation (an interface from the "
      "layout), files refused (when the folder was read or at the program's first use), files for programs that do "
      "not translate replaced={} without_translation={} refused={} untranslated={}",
      replaced, sr::without_count(), refused, untranslated);
}

}  // namespace

TEST(gpu_shader_replace_diag) {
  const sr::ReplaceCalls saved = sr::replace_calls();
  sr::ReplaceCalls c = saved;
  c.log_debug = &debug_of;
  sr::set_replace_calls(c);
  g_sunk.clear();
  g_debug.clear();

  // The build decides when the tests do not.
  sr::detail::set_diagnostics(std::nullopt);
#if defined(LARP_DIAGNOSTICS)
  CK(sr::diagnostics());
#else
  CK(!sr::diagnostics());
#endif

  // Off: nothing kept, nothing said, wherever the line would go.
  sr::detail::set_diagnostics(false);
  CK(!sr::diagnostics());
  sr::detail::set_line_sink(&sink_of);
  sr::report();
  sr::detail::set_line_sink(nullptr);
  sr::report();
  CK(g_sunk.empty() && g_debug.empty());

  // On, with a sink: the line there alone, with the counters as they are.
  sr::detail::set_diagnostics(true);
  CK(sr::diagnostics());
  sr::detail::set_line_sink(&sink_of);
  sr::report();
  CK(g_sunk.size() == 1 && g_sunk[0] == expected() && g_debug.empty());

  // A file refused more: the next line says it.
  const u64 refused = sr::counts()[1];
  sr::detail::count_refused();
  sr::report();
  CK(g_sunk.size() == 2 && g_sunk[1] == expected() && g_sunk[1] != g_sunk[0]);
  CK(g_sunk[1].ends_with(std::format(" refused={} untranslated={}", refused + 1, sr::counts()[2])));

  // Without a sink: the module's debug line (the log at debug in a run).
  sr::detail::set_line_sink(nullptr);
  sr::report();
  CK(g_sunk.size() == 2 && g_debug.size() == 1 && g_debug[0] == expected());

  sr::detail::set_diagnostics(std::nullopt);
  sr::set_replace_calls(saved);
}
