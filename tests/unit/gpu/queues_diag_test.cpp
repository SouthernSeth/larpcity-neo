// queues.rs's diagnostics (gpu/queues.h): off, the functions that count keep nothing and line() says nothing; on,
// every count lands in its place of the report's two lines, per frame, the waits summed by host queue, untold
// textures only for a submission told to wait by them, and the counts start again after each line. The refdiff mode
// gpu-queues-fillclose-diag runs them against the Rust's.
#include <string>
#include <vector>

#include "check.h"
#include "larp/gpu/queues.h"

using namespace larp;
namespace qs = larp::gpu::queues;

#define CK(...) CHECK((__VA_ARGS__))

namespace {

std::vector<std::string> g_lines;

void sink(std::string_view line) { g_lines.emplace_back(line); }

struct Diag {
  explicit Diag(bool on) {
    g_lines.clear();
    qs::detail::set_diagnostics(on);
    qs::detail::set_line_sink(sink);
    qs::detail::reset_diagnostics();
  }
  ~Diag() {
    qs::detail::reset_diagnostics();
    qs::detail::set_diagnostics(std::nullopt);
    qs::detail::set_line_sink(nullptr);
  }
  Diag(const Diag&) = delete;
  Diag& operator=(const Diag&) = delete;
};

bool has(const std::string& line, std::string_view part) { return line.find(part) != std::string::npos; }

void count_everything() {
  qs::repeated(qs::kGraphics, true, true);
  qs::submitted(qs::kCompute);
  qs::sent(qs::kGraphics, true);
  qs::waited(qs::kCompute, qs::kWhyFetch);
  qs::untold_textures(qs::kGraphics, {3, 4}, true);
  qs::untold_send(qs::kSendTiles);
  qs::settled();
  qs::unordered(qs::kCompute, {1, 2, 3});
  qs::write(qs::kWriteValue64);
  qs::marked(qs::kCompute);
  qs::met_at(true);
}

}  // namespace

TEST(gpu_queues_diag_off_keeps_nothing) {
  {
    const Diag diag(false);
    CK(!qs::diagnostics());
    count_everything();
    qs::line(1.0);
    CK(g_lines.empty());
  }
  const Diag diag(true);
  CK(qs::diagnostics());
  qs::line(1.0);
  CK(g_lines.size() == 2 && !has(g_lines[0], "1.0") && !has(g_lines[1], "1.0") && !has(g_lines[1], "3.0") &&
     has(g_lines[1], "compute 0.0 prepared"));
}

TEST(gpu_queues_diag_counts_land_in_the_lines) {
  const Diag diag(true);
  for (int i = 0; i < 3; ++i) qs::write(qs::kWriteValue32);
  qs::write(qs::kWriteNoList);
  qs::marked(qs::kGraphics);
  qs::met_at(false);
  qs::submitted(qs::kGraphics);
  qs::submitted(qs::kGraphics);
  qs::sent(qs::kGraphics, false);
  qs::sent(qs::kCompute, true);
  qs::waited(qs::kGraphics, qs::kWhyTitle);
  qs::waited(qs::kGraphics, qs::kWhyUntold);
  qs::waited(qs::kGraphics, qs::kWhyUntold);
  qs::waited(qs::kCompute, qs::kWhySend);
  qs::untold_textures(qs::kGraphics, {6, 2}, true);
  qs::untold_textures(qs::kGraphics, {100, 100}, false);
  qs::untold_send(qs::kSendMipHandles);
  qs::settled();
  qs::repeated(qs::kCompute, false, true);
  qs::unordered(qs::kGraphics, {4, 0, 2});
  qs::line(2.0);
  CK(g_lines.size() == 2);
  CK(g_lines[0] ==
     "  bottom-of-pipe writes of the title per frame: values of 32 bits 1.5, of 64 bits 0.0, the GPU clock 0.0, the "
     "system clock 0.0; of the values, 0.0 at memory a value wait has named: their host list ended there 0.0, joined "
     "to the host list before with nothing between 0.0, left to their flight's end for want of a host list 0.5; "
     "groups the submissions were sent in beyond one each (an ExecuteCommandLists and a fence signal each): graphics "
     "0.5, compute 0.0; waits for memory values met by a flight's write: from a mark before the flight's end 0.0, "
     "from its end 0.5");
  const std::string& q = g_lines[1];
  CK(has(q, "graphics 1.0 submissions prepared, 0.5 sent with their lists, 0.0 of them with compute work"));
  CK(has(q,
         "; 1.5 waits for compute flights (the title's value waits 0.5, a texture or range both touch 0.0, a send "
         "touching what a flight names 0.0, could not tell 1.0 (3.0 textures of the submissions told to wait"));
  CK(has(q, "written, 1.0 of the flights they were told to wait for"));
  CK(has(q, "0.0 readback objects' bytes, 0.0 the texture events' uploads, 0.5 the mip handles' copies"));
  CK(has(q, "); 0.5 settles with compute flights in the air; compute 0.0 prepared, 0.5 sent, 0.5 of them"));
  CK(has(q,
         "; 0.5 waits for the graphics queue, each by what asked the furthest (the title's value waits 0.0, the "
         "sends ahead of them 0.5,"));
  CK(has(q, "could not tell 0.0 (0.0 textures"));
  CK(has(q,
         "graphics 0.0 (0.0 with a wait for earlier work, 0.0 whose first submission did other work, not run "
         "again), compute 0.5 (0.0, 0.5)"));
  CK(has(q,
         "a graphics submission against compute flights 2.0 by textures, 0.0 by ranges of host copies, a compute "
         "submission against graphics flights 0.0, 0.0;"));
  CK(q.ends_with("leaves them to the title's fences): 1.0, 0.0"));
  // The counts start again.
  g_lines.clear();
  qs::line(2.0);
  CK(g_lines.size() == 2 && has(g_lines[0], "values of 32 bits 0.0") && has(g_lines[1], "graphics 0.0 submissions") &&
     has(g_lines[1], "; 0.0 waits for compute flights") && has(g_lines[1], "): 0.0, 0.0"));
}

TEST(gpu_queues_diag_reset_and_off_lines) {
  const Diag diag(true);
  count_everything();
  qs::detail::reset_diagnostics();
  qs::line(1.0);
  CK(g_lines.size() == 2 && has(g_lines[1], "; 0.0 waits for the graphics queue") && has(g_lines[0], "of 64 bits 0.0"));
  g_lines.clear();
  count_everything();
  qs::detail::set_diagnostics(false);
  qs::line(1.0);
  CK(g_lines.empty());
  qs::detail::set_diagnostics(true);
  qs::line(1.0);
  CK(g_lines.size() == 2 && has(g_lines[0], "of 64 bits 1.0") &&
     has(g_lines[1],
         "the relay's fetch of card copies' "
         "pieces 1.0"));
}
