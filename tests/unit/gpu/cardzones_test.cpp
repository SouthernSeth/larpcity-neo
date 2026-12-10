// cardzones.rs: what refdiff_gpu_cardzones does not reach. The timestamps a
// close records (EndQuery and ResolveQueryData, with and without the probe of
// the read-back), a list full at 4,095 marks, the switch off, a host that
// makes no stamps, the names without the sums, and install()'s hook entries.
// The sums, the time between lists and the report against the Rust are the
// refdiff's.
#include "larp/gpu/cardzones.h"

#include <string>
#include <vector>

#include "check.h"
#include "larp/gpu/descriptor_stage.h"
#include "larp/gpu/draw.h"
#include "larp/gpu/framewaits.h"
#include "larp/gpu/heapfeed.h"
#include "larp/gpu/pipeline.h"

using namespace larp;
namespace cz = larp::gpu::cardzones;

namespace {

struct Call {
  char what;  // 'e' EndQuery, 'r' ResolveQueryData
  u32 a, b;
  u64 offset;
};
std::vector<Call> g_calls;
std::vector<std::vector<u64>> g_backs;
bool g_make_fails = false;

bool make(u32 count, cz::Stamps* out) {
  if (g_make_fails) return false;
  g_backs.reserve(64);
  auto& back = g_backs.emplace_back(usize{count} * 2, 0);
  *out = cz::Stamps{&back, &back, back.data(), count};
  return true;
}
void release(const cz::Stamps&) {}
void end_query(void*, void*, u32 index) { g_calls.push_back({'e', index, 0, 0}); }
void resolve(void*, void*, u32 start, u32 count, void*, u64 offset) { g_calls.push_back({'r', start, count, offset}); }

std::vector<std::string> g_lines;
void sink(std::string_view line) { g_lines.emplace_back(line); }

bool clock(usize, u64* now, u64* hz) {
  *now = 1;
  *hz = 1'000'000;
  return true;
}

// The sums on, stand-in stamps, the report's lines caught; what was counted
// before taken by a report.
struct Scope {
  explicit Scope(bool times = true) {
    cz::detail::set_times(true);
    cz::set_stamp_calls({.make = &make, .release = &release, .end_query = &end_query, .resolve = &resolve});
    cz::set_cardzones_hooks({.host_queue_clock = &clock});
    cz::detail::set_line_sink(&sink);
    cz::report();
    g_lines.clear();
    g_calls.clear();
    g_make_fails = false;
    cz::detail::set_times(times);
  }
  ~Scope() {
    cz::detail::set_times(true);
    cz::report();
    cz::detail::set_times(std::nullopt);
    cz::detail::set_line_sink(nullptr);
    cz::set_cardzones_hooks({});
    cz::set_stamp_calls({});
    cz::detail::set_shader_names(std::nullopt);
  }
};

bool has(const std::string& line, const std::string& part) { return line.find(part) != std::string::npos; }

int g_list = 0;
void* const kList = &g_list;

}  // namespace

// A close takes the last timestamp behind the marks and resolves them all;
// one close in kProbeEvery resolves first into the buffer's second half, with
// a timestamp behind that read-back, and then resolves that one too.
TEST(cardzones_close_records_the_timestamps_and_probes_one_in_eight) {
  Scope scope;
  cz::OnList zones;
  int probed = 0, plain = 0;
  for (int round = 0; round < 8; ++round) {
    zones.reset();
    g_calls.clear();
    cz::own(zones, kList, cz::kStart);
    cz::mark(zones, kList, 7, [] { return std::string("draws: vs 1 + ps 2"); });
    cz::mark(zones, kList, 7, [] { return std::string("not asked: the same kind again"); });
    cz::close(zones, kList);
    const auto c = cz::detail::closed(zones);
    CHECK(c.closed == 3);
    CHECK(c.marks == 2);
    REQUIRE(g_calls.size() >= 4);
    CHECK(g_calls[0].what == 'e' && g_calls[0].a == 0);
    CHECK(g_calls[1].what == 'e' && g_calls[1].a == 1);
    CHECK(g_calls[2].what == 'e' && g_calls[2].a == 2);
    if (c.probed) {
      ++probed;
      REQUIRE(g_calls.size() == 6);
      // The heap holds 4,097 timestamps (4,095 marks, the close's, the probe's): half the buffer is 4,097 * 8.
      CHECK(g_calls[3].what == 'r' && g_calls[3].a == 0 && g_calls[3].b == 3 && g_calls[3].offset == 4097 * 8);
      CHECK(g_calls[4].what == 'e' && g_calls[4].a == 3);
      CHECK(g_calls[5].what == 'r' && g_calls[5].a == 0 && g_calls[5].b == 4 && g_calls[5].offset == 0);
    } else {
      ++plain;
      REQUIRE(g_calls.size() == 4);
      CHECK(g_calls[3].what == 'r' && g_calls[3].a == 0 && g_calls[3].b == 3 && g_calls[3].offset == 0);
    }
  }
  CHECK(probed == 1);
  CHECK(plain == 7);
}

// A list takes 4,095 marks; those past them are counted, not taken, and their
// work is in the last stretch.
TEST(cardzones_a_full_list_counts_the_marks_it_does_not_take) {
  Scope scope;
  cz::OnList zones;
  for (u64 what = 1; what <= 4097; ++what) cz::mark(zones, kList, what * 2, [] { return std::string("k"); });
  CHECK(cz::detail::closed(zones).marks == 4095);
  cz::report();
  REQUIRE(g_lines.size() == 1);
  CHECK(has(g_lines[0], "per frame over 1 frames:"));
  CHECK(has(g_lines[0], "2.0 marks not taken (list full)"));
}

// With the switch off nothing is taken: no stamps made, no timestamps, no
// sends noted, no report; a program is named without its stage and hash.
TEST(cardzones_with_the_switch_off_nothing_is_taken) {
  Scope scope(false);
  cz::OnList zones;
  cz::own(zones, kList, cz::kStart);
  cz::close(zones, kList);
  CHECK(g_calls.empty());
  CHECK(cz::detail::closed(zones).at == nullptr);
  cz::behind(0, cz::kWaitCopy);
  cz::sending(0);
  CHECK(cz::sent_at().submission == 0);
  cz::layer(kList, true, "layer: x");
  CHECK(cz::detail::layers_pending() == 0);
  cz::OwnerLanded owner;
  owner.begin(kList, "owner: x");
  CHECK(cz::detail::closed(owner).marks == 0);
  cz::frame();
  cz::report();
  CHECK(g_lines.empty());
  cz::detail::set_shader_names(std::string("abc\tName\n"));
  CHECK(cz::program("ps", "abc") == "Name");
  CHECK(cz::program("ps", "abd") == "ps abd");
  CHECK(!cz::draws_by_pipeline());
}

// Where the host makes no stamps a list takes no marks, and a list of the
// layer's own or its owner's is not begun.
TEST(cardzones_no_stamps_no_marks) {
  Scope scope;
  g_make_fails = true;
  cz::OnList zones;
  cz::own(zones, kList, cz::kStart);
  cz::close(zones, kList);
  CHECK(g_calls.empty());
  CHECK(cz::detail::closed(zones).marks == 0);
  cz::layer(kList, false, "layer: y");
  CHECK(cz::detail::layers_pending() == 0);
  cz::OwnerLanded owner;
  owner.begin(kList, "owner: y");
  owner.close(kList);
  CHECK(cz::detail::closed(owner).closed == 0);
}

// install() fills the entries that need no HostList, and keeps the others.
TEST(cardzones_install_fills_the_hooks_that_need_no_host_list) {
  Scope scope;
  const auto draw_before = gpu::draw::draw_hooks();
  const auto heapfeed_before = gpu::heapfeed::heapfeed_hooks();
  const auto stage_before = gpu::descriptor::stage::stage_hooks();
  cz::install();
  const auto& d = gpu::draw::draw_hooks();
  CHECK(d.cardzones_draws_by_pipeline != nullptr && d.cardzones_draws_by_pipeline());
  CHECK(d.cardzones_pipeline != nullptr);
  CHECK(d.cardzones_mark == draw_before.cardzones_mark);
  CHECK(d.host_list_id == draw_before.host_list_id);
  CHECK(gpu::heapfeed::heapfeed_hooks().cardzones_times != nullptr);
  CHECK(gpu::descriptor::stage::stage_hooks().cardzones_times != nullptr);
  gpu::pipeline::HostPipeline p;
  p.compute = true;
  CHECK(d.cardzones_pipeline(p) == "dispatches");
  gpu::draw::set_draw_hooks(draw_before);
  gpu::heapfeed::set_heapfeed_hooks(heapfeed_before);
  gpu::descriptor::stage::set_stage_hooks(stage_before);
  gpu::framewaits::set_framewaits_hooks({});
  cz::set_cardzones_hooks({.host_queue_clock = &clock});
}
