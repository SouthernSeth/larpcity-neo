// The diagnostics of pipeline.rs, pipeline/make.rs and pipeline/blobs.rs: what
// refdiff_gpu_pipeline_diag does not reach. Off (a release build's default)
// nothing is counted, noted or said; a pipeline with its host pipeline drops
// nothing; the dropped-while-made note is said once, then counted, and its
// count said and forgotten once made; the title's names of shaders, found or
// not. The rest against the Rust is the refdiff's.
#include <string>
#include <vector>

#include "check.h"
#include "larp/gpu/pipeline_parts.h"

using namespace larp;
namespace pl = larp::gpu::pipeline;

namespace {

std::vector<std::string> g_lines;
void keep(std::string_view line) { g_lines.emplace_back(line); }

u64 g_frame = 0;
std::vector<std::string> g_captured;

std::span<const u8> bytes(std::string_view text) { return {reinterpret_cast<const u8*>(text.data()), text.size()}; }

std::shared_ptr<pl::Shader> named_shader(std::string_view stage, std::string hash, std::string_view container) {
  return std::make_shared<pl::Shader>(stage, std::move(hash), std::vector<u8>(container.begin(), container.end()));
}

void let_go(pl::This o) { reinterpret_cast<u32 (*)(pl::This)>(o->table()[2])(o); }

// The diagnostics on, their lines kept, the capture's lines kept, the frame
// the test's; put back as they were when it ends.
struct Scope {
  pl::PipelineHooks before = pl::pipeline_hooks();
  Scope() {
    pl::detail::reset_diagnostics();
    pl::detail::set_diagnostics(true);
    pl::detail::set_line_sink(&keep);
    g_lines.clear();
    g_captured.clear();
    pl::PipelineHooks hooks = before;
    hooks.capture_op = [](usize, const std::function<std::string()>& what) { g_captured.push_back(what()); };
    hooks.frame_current = [] { return g_frame; };
    pl::set_pipeline_hooks(hooks);
  }
  ~Scope() {
    pl::set_pipeline_hooks(before);
    pl::detail::set_line_sink(nullptr);
    pl::detail::set_diagnostics(std::nullopt);
    pl::detail::reset_diagnostics();
  }
};

}  // namespace

TEST(gpu_pipeline_diagnostics_off_keep_nothing) {
  Scope scope;
  pl::detail::set_diagnostics(false);
  auto host = pl::make::Pending::described({named_shader("compute", "00000000000000aa", "")}, nullptr, "");
  const pl::This p = pl::detail::new_pipeline(host->shaders, host, false);
  pl::note_drop(p);
  pl::note_drop(nullptr);
  pl::note_why("off");
  pl::note_why_of(p, "off");
  pl::make::note_dropped(*host);
  CHECK(!host->dropped.has_value());
  pl::lds_meetings_report();
  pl::lane_reads_report();
  pl::live_quads_report();
  pl::blobs_report();
  CHECK(g_lines.empty() && g_captured.empty());
  CHECK(pl::take_drops().empty());
  let_go(p);
}

TEST(gpu_pipeline_diagnostics_drops_by_reason) {
  Scope scope;
  const auto vs = named_shader("vertex", "00000000000000b1", "VS_Main_Wrapped");
  const auto ps = named_shader("pixel", "00000000000000b2", "x");
  auto host = pl::make::Pending::described({vs, ps}, nullptr, "");
  const pl::This p = pl::detail::new_pipeline(host->shaders, host, false);

  // Being made: the first drop is said with the shaders' names, the next only counted.
  g_frame = 7;
  pl::note_drop(p);
  g_frame = 9;
  pl::note_drop(p);
  REQUIRE(g_lines.size() == 1);
  CHECK(g_lines[0] ==
        "pipeline: a draw or dispatch dropped while it is being made (the first with this pipeline) frame=7 "
        "lasting=false shaders=vertex 00000000000000b1 VS_Main_Wrapped, pixel 00000000000000b2 ?");
  CHECK((host->dropped == std::array<u64, 3>{2, 7, 9}));
  CHECK((g_captured == std::vector<std::string>{"DROPPED being made | 00000000000000b1 | 00000000000000b2",
                                                "DROPPED being made | 00000000000000b1 | 00000000000000b2"}));

  // Made without a host pipeline: the count said and forgotten; then refused.
  (void)host->made.set(nullptr);
  pl::make::made_after_drops(*host);
  pl::make::made_after_drops(*host);
  REQUIRE(g_lines.size() == 2);
  CHECK(g_lines[1] ==
        "pipeline: made after draws or dispatches with it were dropped while it was being made count=2 first=7 last=9 "
        "shaders=vertex 00000000000000b1 VS_Main_Wrapped, pixel 00000000000000b2 ?");
  CHECK(pl::make::missing(*host) == "refused [vertex 00000000000000b1, pixel 00000000000000b2]");
  pl::note_drop(p);

  // A pipeline with its host pipeline drops nothing for want of one.
  auto made = pl::make::Pending::described({vs}, nullptr, "");
  (void)made->made.set(std::make_unique<pl::HostPipeline>());
  const pl::This q = pl::detail::new_pipeline(made->shaders, made, true);
  pl::note_drop(q);
  CHECK(!pl::make::missing(*made));
  pl::note_why_of(q, "a builder's");
  CHECK(g_captured.back() == "DROPPED a builder's | 00000000000000b1 (the structure builder's)");

  pl::note_why("b");
  pl::note_why("a");
  const auto drops = pl::take_drops();
  CHECK((drops ==
         std::vector<std::pair<std::string, u64>>{{"being made", 2},
                                                  {"a", 1},
                                                  {"a builder's", 1},
                                                  {"b", 1},
                                                  {"refused [vertex 00000000000000b1, pixel 00000000000000b2]", 1}}));
  CHECK(pl::take_drops().empty());
  let_go(p);
  let_go(q);
}

TEST(gpu_pipeline_diagnostics_entry_names) {
  CHECK(!pl::make::entry_name(bytes("")));
  CHECK(!pl::make::entry_name(bytes("_Wrappe")));
  CHECK(!pl::make::entry_name(bytes("PS_x_wrapped")));
  CHECK(pl::make::entry_name(bytes("_Wrapped")) == "_Wrapped");
  CHECK(pl::make::entry_name(bytes("\x01PS_A_1f_Wrapped_Wrapped")) == "PS_A_1f_Wrapped");
  CHECK(pl::make::entry_name(bytes("..PS-B_Wrapped")) == "B_Wrapped");
  CHECK(pl::make::entry_name(bytes("\xc3\x84PS_Wrapped")) == "PS_Wrapped");
}
