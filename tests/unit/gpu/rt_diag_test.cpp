// rt.rs's diagnostics (gpu/rt_diag.h): what refdiff_gpu_rt_diag does not reach. Off (a release build's default)
// nothing is recorded, counted or said; the release code's calls into them (rt_show's count, structure and
// walks_unbuilt, rt_map's put, ended and released, rt_jobs' job and place_transforms) feed the records; a top
// level keeps its last 192 builds; Refusal's names; Rust's Display of an f32. On stand-ins; every table, the map
// and the records are put back. The rest against the Rust is the refdiff's.
#include "larp/gpu/rt_diag.h"

#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <string>
#include <vector>

#include "check.h"
#include "larp/gpu/rt_map.h"
#include "larp/gpu/rt_show.h"

using namespace larp;
namespace rt = larp::gpu::rt;
namespace rd = larp::gpu::rt::diag;
namespace ls = larp::gpu::list;

#define CK(...) CHECK((__VA_ARGS__))

namespace {

std::map<u64, u8> g_mem;
void put_bytes(u64 at, u64 v, int bytes) {
  for (int k = 0; k < bytes; ++k) g_mem[at + static_cast<u64>(k)] = static_cast<u8>(v >> (8 * k));
}
bool mem_read(u64 at, std::span<u8> dst) {
  for (usize k = 0; k < dst.size(); ++k) {
    const auto it = g_mem.find(at + k);
    if (it == g_mem.end()) return false;
    dst[k] = it->second;
  }
  return true;
}

std::vector<std::string> g_lines;
void sink(std::string_view line) { g_lines.emplace_back(line); }
bool said(std::string_view part) {
  for (const std::string& l : g_lines)
    if (l.find(part) != std::string::npos) return true;
  return false;
}

rt::Ready g_ready;
bool g_made = false;
std::vector<std::move_only_function<void()>> g_later;
std::vector<u8> g_scratch;
std::vector<u32> g_counts;

struct Fresh {
  rt::RtCalls saved_rt = rt::rt_calls();
  rt::MapCalls saved_map = rt::map_calls();
  rt::ShowCalls saved_show = rt::show_calls();
  rt::JobCalls saved_jobs = rt::job_calls();
  rd::DiagCalls saved_diag = rd::diag_calls();
  explicit Fresh(bool on) {
    rt::RtCalls r = saved_rt;
    r.read_into = [](u64 at, std::span<u8> dst) { return mem_read(at, dst); };
    rt::set_rt_calls(r);
    rt::MapCalls m;
    m.made = []() -> const rt::Ready* { return g_made ? &g_ready : nullptr; };
    rt::set_map_calls(m);
    rt::ShowCalls s;
    s.program = [](u64 hash) -> std::optional<usize> { return hash == 0x1a ? std::optional<usize>(3) : std::nullopt; };
    rt::set_show_calls(s);
    rt::JobCalls j;
    j.find = [](u64 at, u64) -> std::optional<rt::Copy> {
      if (at < 0x1000 || at >= 0x2000) return std::nullopt;
      rt::Copy c;
      c.owned = true;
      c.start = 0x1000;
      c.len = 0x1000;
      c.gpu_base = 0x8000;
      return c;
    };
    j.scratch = [](const ls::HostList*, u64 len) -> std::optional<std::pair<u64, u8*>> {
      g_scratch.assign(len, 0);
      return std::pair<u64, u8*>(0x9000, g_scratch.data());
    };
    j.defer_host = [](const ls::HostList*, std::move_only_function<void()> w) { g_later.push_back(std::move(w)); };
    rt::set_job_calls(j);
    rd::DiagCalls d;
    d.read_title = [](u64 at, std::span<u8> dst) { return mem_read(at, dst); };
    rd::set_diag_calls(d);
    rd::detail::set_diagnostics(on);
    rd::detail::set_line_sink(&sink);
    clear();
  }
  ~Fresh() {
    clear();
    rd::detail::set_diagnostics(std::nullopt);
    rd::detail::set_line_sink(nullptr);
    rt::set_rt_calls(saved_rt);
    rt::set_map_calls(saved_map);
    rt::set_show_calls(saved_show);
    rt::set_job_calls(saved_jobs);
    rd::set_diag_calls(saved_diag);
  }
  static void clear() {
    rd::detail::reset_diagnostics();
    g_mem.clear();
    g_lines.clear();
    g_later.clear();
    g_made = false;
    g_ready = rt::Ready{};
    rt::copies_now().clear();
    rt::with_map([](std::optional<rt::Map>& m) { m.reset(); });
  }
};

bool none_kept() {
  const rd::detail::Sizes s = rd::detail::sizes();
  return s.made == 0 && s.tops == 0 && s.ended == 0 && s.bound == 0 && s.declared == 0 && s.unbuilt == 0 &&
         s.leaves_read == 0;
}

rt::Job bottom(u64 dest) {
  rt::Job j;
  j.dest = dest;
  j.geometries.resize(1);
  return j;
}

rt::Job top(u64 dest, u32 id) {
  rt::Job j;
  j.dest = dest;
  j.top = true;
  std::array<u32, 16> d{};
  d[12] = id;
  j.described.push_back(d);
  return j;
}

}  // namespace

TEST(gpu_rt_diag_off_keeps_nothing) {
  const Fresh f(false);
  rd::built(bottom(0x100), false, false);
  rd::built(top(0x200, 1), false, false);
  rd::copied(false, 0x300, 0x100);
  rd::ended_with_memory(0x400);
  rd::bound(0, 0, 0x200);
  rd::declared("ab", 0);
  rd::unbuilt("ab");
  rt::count("ab", 0);
  rt::walks_unbuilt("ab-off");
  // A rehydrated structure's header and leaves are there, but not read.
  put_bytes(0x520, 0x600, 8);
  for (u64 k = 0; k < 0x38; ++k) put_bytes(0x600 + k, k == 12 ? 1 : 0, 1);
  rd::leaf_flags(bottom(0x700), 0x500, 0, 0);
  const u64 with = rt::pos(rt::kXWith).load();
  const std::array<std::array<u32, 16>, 1> one{};
  const std::array<u64, 2> table{0, 0x10};
  const std::array<u32, 1> offsets{0};
  rd::count_instances(one, table, offsets);
  CK(rt::pos(rt::kXWith).load() == with);
  rd::transforms_checked(std::vector<std::pair<u64, std::array<u32, 12>>>{{0x800, {}}});
  CK(none_kept());
  // The report says nothing and takes no count.
  g_made = true;
  rt::c(rt::kCBuilds).fetch_add(1);
  const u64 builds = rt::c(rt::kCBuilds).load();
  rd::report(1.0);
  CK(g_lines.empty() && rt::c(rt::kCBuilds).load() == builds);
  // A top level's job reads no instance descriptions.
  put_bytes(0x100, 0, 4);
  put_bytes(0x104, 0, 4);
  put_bytes(0x108, 1, 4);
  put_bytes(0x10C, 0, 4);
  put_bytes(0x110, 0x1040, 8);
  for (u64 k = 0; k < 64; ++k) put_bytes(0x1040 + k, k, 1);
  const std::optional<rt::Job> j = rt::job(0x200, 0x100);
  CK(j.has_value() && j->described.empty());
}

TEST(gpu_rt_diag_release_code_feeds_the_records) {
  const Fresh f(true);
  // rt_show: a program outside the table is declared; one in it counted in P; a bound view; walks of nothing built.
  const u64 in_table = rt::p(3, rt::kPBoundHost).load();
  rt::count("1a", rt::kPBoundHost);
  rt::count("ab", rt::kPBoundHost);
  rt::count("ab", rt::kPWalksBound);
  CK(rt::p(3, rt::kPBoundHost).load() == in_table + 1 && rd::detail::sizes().declared == 1);
  CK(!rt::structure(nullptr, 0x300, "1a", 2).has_value() && rd::detail::sizes().bound == 1);
  CK(!rt::structure(nullptr, std::nullopt, "1a", 1).has_value() && rd::detail::sizes().bound == 1);
  rt::walks_unbuilt("cd");
  rt::walks_unbuilt("cd");
  CK(rd::detail::sizes().unbuilt == 1);
  // rt_map: a structure ended with its memory, then one put at the address again; a record ended.
  g_made = true;
  rt::with_map([](std::optional<rt::Map>& m) {
    m.emplace();
    rt::Structure s;
    s.top = true;
    rt::put(*m, 0x700, std::move(s));
  });
  rt::released(0x700, 0x10);
  CK(rd::detail::sizes().ended == 1);
  rt::with_map([](std::optional<rt::Map>& m) { rt::put(*m, 0x700, rt::Structure{}); });
  CK(rd::detail::sizes().ended == 0);
  rd::built(bottom(0x900), true, false);
  rd::built(top(0x900, 4), false, false);
  CK(rd::detail::sizes().made == 1 && rd::detail::sizes().tops == 1);
  rt::ended(0x900, std::nullopt);
  CK(rd::detail::sizes().made == 0 && rd::detail::sizes().tops == 0);
  // rt_jobs: a top level's job reads its instance descriptions for the report.
  put_bytes(0x100, 0, 4);
  put_bytes(0x104, 0, 4);
  put_bytes(0x108, 2, 4);
  put_bytes(0x10C, 0, 4);
  put_bytes(0x110, 0x1040, 8);
  for (u64 k = 0; k < 128; ++k) put_bytes(0x1040 + k, k, 1);
  const std::optional<rt::Job> j = rt::job(0x200, 0x100);
  CK(j.has_value() && j->described.size() == 2 && j->described[1][0] == 0x4342'4140u);
  // Unreadable descriptions: none kept.
  g_mem.erase(0x1040 + 100);
  const std::optional<rt::Job> lost = rt::job(0x200, 0x100);
  CK(lost.has_value() && lost->described.empty());
}

TEST(gpu_rt_diag_transforms_checked_at_the_submission) {
  const Fresh f(true);
  std::vector<rt::Job> jobs(1);
  jobs[0].dest = 0x300;
  jobs[0].geometries.resize(1);
  rt::Transform t;
  t.at = 0x500;
  t.bytes.fill(7);
  jobs[0].transforms.push_back(t);
  for (u64 k = 0; k < 48; k += 4) put_bytes(0x500 + k, 7, 4);
  rt::place_transforms(nullptr, jobs);
  CK(g_later.size() == 1);
  // The title wrote it again before the submission.
  put_bytes(0x500 + 20, 8, 4);
  g_later[0]();
  CK(said("a geometry transform changed in title memory") && said("at=0x500"));
  g_made = true;
  g_lines.clear();
  rd::report(1.0);
  CK(said("changed since the call 1.0 (must be 0)"));
}

TEST(gpu_rt_diag_a_top_level_keeps_its_last_builds) {
  const Fresh f(true);
  rd::DiagCalls d = rd::diag_calls();
  d.program_hash = [](usize k) -> std::optional<u64> { return k == 0 ? std::optional<u64>(0xab) : std::nullopt; };
  d.sites_listed = [] { return usize{1}; };
  d.counter_site = [](usize n) -> std::optional<larp::shader::emit::sites::CounterSite> {
    if (n != 0) return std::nullopt;
    return larp::shader::emit::sites::CounterSite{0xab, 0, 1, 0x40};
  };
  d.has_body = [](usize n) { return n == 0; };
  d.view_slot = [](u32) -> std::optional<u32> { return 0; };
  rd::set_diag_calls(d);
  for (int k = 0; k < 200; ++k) rd::built(top(0x900, 5), false, false);
  g_counts.assign(rt::kCountsDwords, 0);
  g_counts[0] = 1;
  const usize area = larp::shader::emit::sites::kSamplesAt;
  g_counts[area] = 1;
  g_counts[area + 1 + 10] = 5;  // instance index 0, ID 5
  g_ready.counts_data = g_counts.data();
  g_made = true;
  rd::report(2.0);
  CK(
      said("instance index 0 ID 5: the last build of top level 0x900, not the one last bound to this view (192 of its "
           "192 kept builds have that ID there, all with the same description)"));
  // The samples' count is cleared: the next lanes are kept.
  CK(g_counts[area] == 0);
}

TEST(gpu_rt_diag_names_and_display) {
  CK(rd::name(rt::Refusal::VertexFormat) == "vertex format" && rd::name(rt::Refusal::NoCopy) == "no host copy" &&
     rd::name(rt::Refusal::Layout) == "array of pointers" && rd::name(rt::Refusal::Header) == "format 16 header");
  CK(rd::detail::display(0.0f) == "0" && rd::detail::display(-0.0f) == "-0" && rd::detail::display(1.5f) == "1.5");
  CK(rd::detail::display(0.1f) == "0.1" && rd::detail::display(-2.0f) == "-2" &&
     rd::detail::display(1e-7f) == "0.0000001");
  CK(rd::detail::display(1e20f) == "100000000000000000000" && rd::detail::display(16777216.0f) == "16777216");
  CK(rd::detail::display(std::numeric_limits<f32>::quiet_NaN()) == "NaN" &&
     rd::detail::display(-std::numeric_limits<f32>::infinity()) == "-inf");
}
