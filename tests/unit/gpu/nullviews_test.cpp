// nullviews.rs: the two limits refdiff_gpu_nullviews does not reach (its 18
// programs log at most 54 views): a stage bind keeps 64 null texture entries,
// and 64 views are logged in full in a run, three a program. The counts and
// lines against the Rust are the refdiff's.
#include "larp/gpu/nullviews.h"

#include <format>
#include <string>
#include <vector>

#include "check.h"

using namespace larp;
namespace nv = larp::gpu::nullviews;

namespace {

std::vector<std::string> g_lines;
usize g_warns = 0;
void sink(bool warn, std::string_view line) {
  if (warn)
    ++g_warns;
  else
    g_lines.emplace_back(line);
}

gpu::descriptor::View texture() {
  gpu::descriptor::Placed p;
  p.resource[0] = 3;  // a 2D texture
  return p;
}

struct Scope {
  Scope() {
    nv::detail::set_line_sink(&sink);
    nv::line(1.0);
    g_lines.clear();
  }
  ~Scope() {
    nv::line(1.0);
    nv::detail::set_line_sink(nullptr);
  }
};

bool has(const std::string& line, const std::string& part) { return line.find(part) != std::string::npos; }

}  // namespace

// A stage bind keeps the first 64 null texture entries it reads.
TEST(nullviews_a_stage_bind_keeps_64_entries) {
  Scope scope;
  const auto v = texture();
  nv::begin();
  for (u32 i = 0; i < 70; ++i) nv::note(nv::kNoEntry, 1, i, v);
  nv::end("ps", "full-bind");
  nv::line(1.0);
  REQUIRE(g_lines.size() == 4);
  CHECK(
      has(g_lines[0], "(1 stage binds): entries by why [no entry 64.0]; stage binds with one, by why [no entry 1.0]"));
  CHECK(has(g_lines[0], "by program, most first (1 programs) [ps full-bind: no entry 64.0]"));
}

// Three views a program are logged in full, and 64 in all in a run (the
// counts go on).
TEST(nullviews_views_logged_in_full_three_a_program_64_in_all) {
  Scope scope;
  const auto v = texture();
  const usize before = g_warns;
  for (int p = 0; p < 40; ++p) {
    nv::begin();
    for (u32 i = 0; i < 5; ++i) nv::note(nv::kRefused, 0, i, v);
    nv::end("cs", std::format("logged-{}", p));
  }
  CHECK(g_warns - before <= 40 * 3);
  // 64 in all in this run, with or without the test before (which logs three).
  CHECK(g_warns == 64);
  nv::line(1.0);
  REQUIRE(!g_lines.empty());
  CHECK(has(g_lines[0], "(40 stage binds): entries by why [refused by the host 200.0]"));
}
