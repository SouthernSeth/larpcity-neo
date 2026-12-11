// fillclose.rs's diagnostics (gpu/fillclose.h): off, nothing is counted, no fill's bytes are kept, check() reads
// nothing and line() says nothing; on, the fills left elsewhere, done at a close and left to the submission are
// counted, each step counted as FillTable's with the step's how, the fills done at a close checked against their
// source (a differing one counted and warned of, the first 16 only, the reservation named through the regions
// entries or as none), install()'s at_close_run(false) checks as host.rs's run_deferred does, and the line says the
// counts per frame and starts them again. On stand-ins; every table is put back. The refdiff mode
// gpu-queues-fillclose-diag runs them against the Rust's.
#include <cstring>
#include <format>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include "check.h"
#include "larp/gpu/fillclose.h"
#include "larp/gpu/host_batch.h"
#include "larp/gpu/host_list.h"

using namespace larp;
namespace fc = larp::gpu::fillclose;
namespace ho = larp::gpu::host;
namespace ls = larp::gpu::list;

#define CK(...) CHECK((__VA_ARGS__))

namespace {

std::string g_said;
std::vector<std::pair<Level, std::string>> g_lines;
usize g_pool_at = 0;
usize g_pool_len = 0;

void sink(Level level, std::string_view line) { g_lines.emplace_back(level, std::string(line)); }

fc::FillcloseCalls stand_ins(bool regions) {
  fc::FillcloseCalls c;
  c.in_execute_read = [](usize at, usize len) { return at >= g_pool_at && at + len <= g_pool_at + g_pool_len; };
  c.stepped = [](void (*body)(void*), void* context) {
    g_said += " (";
    body(context);
    g_said += " )";
  };
  c.copy_mapped = [](u8* dst, const u8* src, usize len, bool title_dst) {
    g_said += title_dst ? " t" : " c";
    std::memcpy(dst, src, len);
  };
  c.step_how = [] { return u8{5}; };
  c.count_step = [](ls::StepFrom from, u8 how, usize len) {
    g_said += std::format(" s{}.{}.{}", static_cast<u32>(from), how, len);
  };
  if (regions) {
    c.base_of = [](usize) { return usize{0x1000}; };
    c.describe = [](usize base) { return std::format("reservation {:#x}", base); };
  }
  return c;
}

struct Saved {
  fc::FillcloseCalls calls = fc::fillclose_calls();
  ho::BatchCalls batch = ho::batch_calls();
  ho::HostListCalls lists = ho::host_list_calls();
  Saved(bool on, bool regions = true) {
    g_said.clear();
    g_lines.clear();
    fc::set_fillclose_calls(stand_ins(regions));
    fc::detail::set_diagnostics(on);
    fc::detail::set_line_sink(sink);
    fc::detail::reset_diagnostics();
  }
  ~Saved() {
    fc::detail::reset_diagnostics();
    fc::detail::set_diagnostics(std::nullopt);
    fc::detail::set_line_sink(nullptr);
    fc::set_fillclose_calls(calls);
    ho::set_batch_calls(batch);
    ho::set_host_list_calls(lists);
  }
  Saved(const Saved&) = delete;
  Saved& operator=(const Saved&) = delete;
};

usize at(const void* p) { return reinterpret_cast<usize>(p); }

bool counts_zero() {
  for (const auto& c : fc::detail::counts())
    if (c.load() != 0) return false;
  return true;
}

}  // namespace

TEST(gpu_fillclose_diag_off_keeps_nothing) {
  const Saved saved(false);
  CK(!fc::diagnostics());
  u8 pool[32];
  u8 other[8] = {};
  u8 scratch[32] = {};
  for (int i = 0; i < 32; ++i) pool[i] = static_cast<u8>(i + 1);
  g_pool_at = at(pool);
  g_pool_len = sizeof(pool);
  fc::AtClose a;
  CK(!a.hold(at(scratch), at(other), 8, ls::StepFrom::FillTable));
  CK(a.hold(at(scratch), at(pool), 16, ls::StepFrom::FillTable));
  a.run(true);
  CK(g_said == " ( c )" && scratch[15] == 16 && counts_zero());
  // Nothing was kept, so the check reads nothing, even with the diagnostics on now.
  pool[0] = 0xEE;
  fc::detail::set_diagnostics(true);
  g_said.clear();
  a.check();
  CK(g_said.empty() && counts_zero());
  fc::line(1.0);
  CK(g_lines.empty());
  // Off, the line says nothing even with counts.
  fc::detail::counts()[fc::at::kDone].store(4);
  fc::detail::set_diagnostics(false);
  fc::line(1.0);
  CK(g_lines.empty() && fc::detail::counts()[fc::at::kDone].load() == 4);
}

TEST(gpu_fillclose_diag_counts_checks_and_says) {
  const Saved saved(true);
  CK(fc::diagnostics());
  u8 pool[64];
  u8 other[8] = {};
  u8 scratch[64] = {};
  for (int i = 0; i < 64; ++i) pool[i] = static_cast<u8>(i + 1);
  g_pool_at = at(pool);
  g_pool_len = sizeof(pool);
  fc::AtClose a;
  CK(!a.hold(at(scratch), at(other), 8, ls::StepFrom::FillTable));
  CK(!a.hold(at(scratch), at(pool), 8, ls::StepFrom::FillRoot));
  CK(a.hold(at(scratch), at(pool), 16, ls::StepFrom::FillTable));
  CK(a.hold(at(scratch) + 32, at(pool) + 32, 4, ls::StepFrom::FillTable));
  a.run(true);
  CK(g_said == " ( c s2.5.16 ) ( c s2.5.4 )");
  CK(a.is_empty() && scratch[0] == 1 && scratch[15] == 16 && scratch[16] == 0 && scratch[32] == 33 &&
     scratch[35] == 36 && scratch[36] == 0);
  // Two bytes of the first fill's source change before the submission.
  pool[3] = 0xAA;
  pool[9] = 0xBB;
  g_said.clear();
  a.check();
  CK(g_said == " ( c ) ( c )");
  CK(g_lines.size() == 1 && g_lines[0].first == Level::Warn &&
     g_lines[0].second == std::format("fills of table constant views: one filled at its list's close differs from its "
                                      "source at submission: {:#x}+0x10, 2 bytes, the first at +0x3 (reservation "
                                      "0x1000) (the first 16)",
                                      at(pool)));
  // Checked once: the kept bytes are gone.
  g_said.clear();
  a.check();
  CK(g_said.empty());
  // Left to the submission: one held for a close that did not come.
  CK(a.hold(at(scratch), at(pool), 10, ls::StepFrom::FillTable));
  a.run(false);
  auto& c = fc::detail::counts();
  CK(c[fc::at::kDone].load() == 2 && c[fc::at::kDoneBytes].load() == 20 && c[fc::at::kCloses].load() == 1 &&
     c[fc::at::kLeftElsewhere].load() == 1 && c[fc::at::kLeft].load() == 2 && c[fc::at::kLeftBytes].load() == 18 &&
     c[fc::at::kUnclosed].load() == 1 && c[fc::at::kCompared].load() == 2 && c[fc::at::kDifferent].load() == 1 &&
     c[fc::at::kDifferentBytes].load() == 2);
  c[fc::at::kDoneUs].store(1500);
  g_lines.clear();
  fc::line(2.0);
  CK(g_lines.size() == 1 && g_lines[0].first == Level::Debug &&
     g_lines[0].second ==
         "  fills of table constant views per frame: 1 done at their list's close (0.00 MB, 0.75 ms summed over the "
         "recording threads, at 0 closes); 1 left to the submission (0.00 MB): 0 with the source outside the "
         "transient pool, 0 held for a close that did not come; check: 1 compared with their source at submission, "
         "0.5 different (1 bytes)");
  // The counts start again: nothing done or left, nothing said.
  CK(counts_zero());
  g_lines.clear();
  fc::line(2.0);
  CK(g_lines.empty());
}

TEST(gpu_fillclose_diag_warns_of_the_first_16_without_regions) {
  const Saved saved(true, false);
  u8 pool[16] = {};
  u8 scratch[16] = {};
  g_pool_at = at(pool);
  g_pool_len = sizeof(pool);
  fc::AtClose a;
  for (int i = 0; i < 20; ++i) {
    CK(a.hold(at(scratch), at(pool), 16, ls::StepFrom::FillTable));
    a.run(true);
    pool[15] = static_cast<u8>(pool[15] + 1);
    a.check();
  }
  CK(g_lines.size() == 16 && fc::detail::counts()[fc::at::kDifferent].load() == 20);
  CK(g_lines[0].second.ends_with(", 1 bytes, the first at +0xf (memory in no reservation) (the first 16)"));
  fc::detail::reset_diagnostics();
  g_lines.clear();
  CK(a.hold(at(scratch), at(pool), 16, ls::StepFrom::FillTable));
  a.run(true);
  pool[0] = static_cast<u8>(pool[0] + 1);
  a.check();
  CK(g_lines.size() == 1);
}

TEST(gpu_fillclose_diag_install_checks_at_the_submission) {
  const Saved saved(true);
  fc::install();
  u8 pool[32];
  u8 scratch[32] = {};
  for (int i = 0; i < 32; ++i) pool[i] = static_cast<u8>(0x40 + i);
  g_pool_at = at(pool);
  g_pool_len = sizeof(pool);
  ls::HostList list;
  {
    const std::lock_guard lock(list.deferred_mu);
    CK(list.deferred.at_close.hold(at(scratch), at(pool), 4, ls::StepFrom::FillTable));
    ho::host_list_calls().deferred_at_close(list);
    CK(scratch[0] == 0x40 && scratch[3] == 0x43);
    pool[1] = 0;
    // A second fill held, left to the submission: run(false) does it, then the check reads both.
    CK(list.deferred.at_close.hold(at(scratch) + 8, at(pool) + 8, 4, ls::StepFrom::FillTable));
    g_said.clear();
    ho::batch_calls().at_close_run(list, false);
    CK(g_said == " ( c s2.5.4 ) ( c ) ( c )" && scratch[8] == 0x48);
    CK(g_lines.size() == 1 && g_lines[0].first == Level::Warn &&
       g_lines[0].second.find("+0x4, 1 bytes, the first "
                              "at +0x1") != std::string::npos);
    // At a close (at_close true), no check.
    CK(list.deferred.at_close.hold(at(scratch), at(pool), 4, ls::StepFrom::FillTable));
    g_said.clear();
    ho::batch_calls().at_close_run(list, true);
    CK(g_said == " ( c s2.5.4 )");
    list.deferred.clear();
  }
  CK(fc::detail::counts()[fc::at::kCompared].load() == 2);
}
