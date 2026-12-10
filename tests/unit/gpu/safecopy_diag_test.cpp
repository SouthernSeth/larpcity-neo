// safecopy.rs's diagnostics: what refdiff_gpu_safecopy_diag does not reach.
// Off (a release build's default) a step counts nothing and the lines say
// nothing; a how past kNone (kNotStep among them) counts as kNone; a line's
// text whole, and the counts gone after it; Step::how; read's copies through
// the vmcalls timing entry, copy_known's not, and read without one. The rest
// against the Rust is the refdiff's.
#include <array>
#include <string>
#include <vector>

#include "check.h"
#include "larp/gpu/list.h"
#include "larp/gpu/safecopy.h"

using namespace larp;
namespace sc = larp::gpu::safecopy;
namespace sd = larp::gpu::safecopy::detail;
using From = larp::gpu::list::StepFrom;

#define CK(...) CHECK((__VA_ARGS__))

namespace {

std::vector<std::string> g_lines;
void sink(std::string_view line) { g_lines.emplace_back(line); }

u64 total() {
  u64 n = 0;
  for (const auto& from : sd::step_counts())
    for (const auto& row : from) n += row[0].load() + row[1].load();
  return n;
}

int g_timed = 0;
bool timed(bool (*copy)(u8*, const u8*, usize), u8* dst, const u8* src, usize len) {
  g_timed += 1;
  return copy(dst, src, len);
}

}  // namespace

TEST(safecopy_diag_off_keeps_nothing) {
  sd::reset_diagnostics();
  sd::set_diagnostics(false);
  sd::set_line_sink(&sink);
  g_lines.clear();
  sc::count_step(From::CopyRegion, sc::how::kViews, 64);
  sc::count_step(From::FillTable, sc::how::kCard, 4096);
  CK(total() == 0);
  sc::steps_line(1.0);
  CK(g_lines.empty());
  sd::set_diagnostics(true);
  sc::count_step(From::CopyRegion, sc::how::kViews, 64);
  CK(sd::step_counts()[0][sc::how::kViews][0].load() == 1 && sd::step_counts()[0][sc::how::kViews][1].load() == 64);
  // Turned off again, the line says nothing and leaves the counts.
  sd::set_diagnostics(false);
  sc::steps_line(1.0);
  CK(g_lines.empty() && total() == 65);
  sd::reset_diagnostics();
  CK(total() == 0);
  sd::set_line_sink(nullptr);
  sd::set_diagnostics(std::nullopt);
}

TEST(safecopy_diag_line_and_clamp) {
  sd::reset_diagnostics();
  sd::set_diagnostics(true);
  sd::set_line_sink(&sink);
  g_lines.clear();
  sc::count_step(From::FillRoot, sc::kNotStep, 10);
  sc::count_step(From::FillRoot, 9, 20);
  CK(sd::step_counts()[3][sc::how::kNone][0].load() == 2 && sd::step_counts()[3][sc::how::kNone][1].load() == 30);
  sc::count_step(From::FillTable, sc::how::kCard, 3'000'000);
  sc::count_step(From::FillTable, sc::how::kCard, 3'000'000);
  sc::steps_line(2.0);
  CK(g_lines.size() == 2);
  CK(g_lines.size() == 2 &&
     g_lines[0] ==
         "  copy and fill steps per frame, fills for table constant views: 1 steps, 3.00 MB; in place by the "
         "runtime's views 0 (0.00 MB), by the guards' rule 0 (0.00 MB), in a heap committed at its reservation 0 "
         "(0.00 MB); on the card 1 (3.00 MB); through the kernel 0: the destination title memory 0 (0.00 MB), views "
         "not showing every byte 0 (0.00 MB), the runtime changing the mapping 0 (0.00 MB), the copy in place "
         "faulted 0 (0.00 MB); no read 0 (0.00 MB)");
  CK(g_lines.size() == 2 &&
     g_lines[1].starts_with("  copy and fill steps per frame, fills for root constant views "
                            "not on 256 bytes: 1 steps, 0.00 MB;") &&
     g_lines[1].ends_with("; no read 1 (0.00 MB)"));
  // The line takes the counts.
  CK(total() == 0);
  g_lines.clear();
  sc::steps_line(2.0);
  CK(g_lines.empty());
  sd::set_line_sink(nullptr);
  sd::set_diagnostics(std::nullopt);
}

TEST(safecopy_diag_step_how) {
  const sc::Step s = sc::step();
  CK(s.how() == sc::how::kNone);
  sc::step_read(sc::how::kHeaps);
  sc::step_read(sc::how::kFaulted);
  CK(s.how() == sc::how::kHeaps && s.how() == sd::step_now());
}

TEST(safecopy_diag_read_timed) {
  const sc::SafecopyHooks saved = sc::safecopy_hooks();
  sc::SafecopyHooks h;
  h.title_memory_reading_now = [](usize, usize) { return true; };
  h.titleviews_shown = [](usize, usize) { return true; };
  h.vmcalls_timed_read_in_place = &timed;
  sc::set_safecopy_hooks(h);
  std::array<u8, 32> from{};
  for (usize i = 0; i < from.size(); ++i) from[i] = static_cast<u8>(i + 1);
  std::array<u8, 32> to{};
  g_timed = 0;
  {
    const sc::Step s = sc::step();
    CK(sc::read(from.data(), to.data(), from.size()) && to == from && g_timed == 1);
    CK(s.how() == sc::how::kViews);
  }
  // copy_known's copy is not timed.
  to = {};
  CK(sc::copy_known(from.data(), to.data(), from.size()) && to == from && g_timed == 1);
  // No timing entry: the copy alone.
  h.vmcalls_timed_read_in_place = nullptr;
  sc::set_safecopy_hooks(h);
  to = {};
  CK(sc::read(from.data(), to.data(), from.size()) && to == from && g_timed == 1);
  sc::set_safecopy_hooks(saved);
}
