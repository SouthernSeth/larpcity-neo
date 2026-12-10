// host.rs's frame meter's diagnostics (host_meter.cpp): what refdiff_gpu_host_meter_diag does not reach. Off (a
// release build's default) the meter asks no diagnostics entry and says no diagnostics line; on with every entry
// null it says its own lines with zeros; the drops past the 40th are not said; the slow askings and the drops are
// taken every second though said only by the report; copystat's counts are plotted and taken by the report. The
// MeterCalls table and the switch are saved first and put back.
#include <array>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "check.h"
#include "larp/gpu/host_meter.h"

using namespace larp;
namespace ho = larp::gpu::host;

#define CK(...) CHECK((__VA_ARGS__))

namespace {

i64 g_now = 0;
bool g_tracy = false;
std::vector<std::string> g_lines;
std::vector<std::string> g_plots;
int g_asked = 0;  // diagnostics entries asked
std::vector<std::pair<std::string, u64>> g_drops;
std::array<u64, 3> g_slow{};
std::array<u64, ho::kCopyStats> g_copystat{};

ho::MeterCalls base() {
  ho::MeterCalls c;
  c.now_ns = [] { return g_now; };
  c.tracy_on = [] { return g_tracy; };
  c.plot = [](std::string_view name, f64 v) { g_plots.push_back(std::string(name) + " " + std::to_string(v)); };
  c.load = [](ho::Gauge) { return u64{0}; };
  c.take = [](ho::Gauge) { return u64{0}; };
  c.side = [](ho::Side, f64) {};
  c.card_clock_line = [](f64, f64) -> std::optional<f64> { return std::nullopt; };
  c.overlay_second = [](std::optional<f64>, f64) {};
  c.video_memory_groups = []() -> std::optional<std::array<std::array<u64, 4>, 2>> { return std::nullopt; };
  c.log = [](Level, std::string_view text) { g_lines.emplace_back(text); };
  c.window_text = [](void*, char16_t*, int) { return 0; };
  c.set_caption = [](void*, std::vector<char16_t>) {};
  c.build_name = []() -> std::string_view { return "dev"; };
  return c;
}

// Every diagnostics entry set, counting what it is asked.
ho::MeterCalls counted() {
  ho::MeterCalls c = base();
  c.frame_current = [] { return u64{7}; };
  c.frame_trace = [](std::string_view text) {
    g_asked += 1;
    g_lines.emplace_back(text);
  };
  c.copystat_count = [](ho::CopyStat w) {
    g_asked += 1;
    return g_copystat[static_cast<usize>(w)];
  };
  c.copystat_presented = [] { g_asked += 1; };
  c.copystat_log = [](f64) { g_asked += 1; };
  c.queues_line = [](f64) { g_asked += 1; };
  c.safecopy_steps_line = [](f64) { g_asked += 1; };
  c.fillclose_line = [](f64) { g_asked += 1; };
  c.constcheck_line = [](f64) { g_asked += 1; };
  c.passrec_line = [](f64) { g_asked += 1; };
  c.drawstat_line = [](f64) { g_asked += 1; };
  c.descriptor_stage_line = [](f64) { g_asked += 1; };
  c.list_dispatch_x_line = [](f64) { g_asked += 1; };
  c.skinstat_line = [](f64) { g_asked += 1; };
  c.nullviews_line = [](f64) { g_asked += 1; };
  c.texture_unfed_line = [](f64) { g_asked += 1; };
  c.shows_line = [] { g_asked += 1; };
  c.tableslots_line = [](f64) { g_asked += 1; };
  c.descriptor_makings_line = [] { g_asked += 1; };
  c.reports = [] {
    g_asked += 1;
    return std::vector<void (*)()>{};
  };
  c.watch_slow_asks = [] {
    g_asked += 1;
    return std::exchange(g_slow, {});
  };
  c.pipeline_take_drops = [] {
    g_asked += 1;
    return std::exchange(g_drops, {});
  };
  c.draw_heap_sweep_found = [](usize i) {
    g_asked += 1;
    return u64{i + 1};
  };
  return c;
}

void reset() {
  g_now = 1'000'000'000'000;
  g_tracy = false;
  g_lines.clear();
  g_plots.clear();
  g_asked = 0;
  g_drops.clear();
  g_slow = {};
  g_copystat = {};
}

// Ten frames 100 ms apart: one second; said in the report when `report`.
void second(ho::Meter& meter, bool report) {
  for (int f = 0; f < 10; ++f) {
    g_now += 100'000'000;
    if (report && f == 9) meter.logged = g_now - 5'000'000'000;
    meter.frame_at(nullptr, g_now);
  }
}

usize count_with(std::string_view part) {
  usize n = 0;
  for (const std::string& l : g_lines) n += l.find(part) != std::string::npos ? 1 : 0;
  return n;
}

// Saves the table and the switch, sets `calls` and `on`; puts them back when it ends.
struct Scope {
  ho::MeterCalls saved = ho::meter_calls();
  Scope(const ho::MeterCalls& calls, std::optional<bool> on) {
    ho::set_meter_calls(calls);
    ho::detail::set_diagnostics(on);
    reset();
  }
  ~Scope() {
    ho::detail::set_diagnostics(std::nullopt);
    ho::set_meter_calls(saved);
  }
};

}  // namespace

TEST(host_meter_diag_off_keeps_nothing) {
  const Scope scope(counted(), false);
  CK(!ho::diagnostics());
  g_tracy = true;
  g_drops = {{"why", 10}};
  ho::Meter meter = ho::Meter::make();
  second(meter, false);
  second(meter, true);
  CK(g_asked == 0);
  CK(count_with("present: counted") == 0);
  CK(count_with("write-watch askings") == 0);
  CK(count_with("draws dropped without a host pipeline") == 0);
  CK(count_with("no sweep in this build") == 1);
  for (const std::string& p : g_plots) CK(p.rfind("title copies", 0) != 0 && p.rfind("list calls", 0) != 0);
}

TEST(host_meter_diag_on_with_nothing_there) {
  const Scope scope(base(), true);
  CK(ho::diagnostics());
  ho::Meter meter = ho::Meter::make();
  second(meter, true);
  CK(count_with("present: counted") == 0);  // no trace entry: not said
  CK(count_with("write-watch askings of a millisecond or more: 0.0 a frame, 0.0 ms a frame; the longest asking "
                "0.0 ms") == 1);
  CK(count_with("all of them, 0 as the sweep's share; slots the sweep found changed that none of those had named, so "
                "far: 0 whose view had ended, 0 whose memory has no copy any more, 0 with a copy where there was "
                "none, 0 with another copy, 0 reading another range of the same copy; view slots") == 1);
  CK(count_with("draws dropped") == 0);
}

TEST(host_meter_diag_trace_and_sweep) {
  const Scope scope(counted(), true);
  ho::Meter meter = ho::Meter::make();
  second(meter, true);
  CK(count_with("present: counted token=7") == 10);
  CK(count_with("so far: 1 whose view had ended, 2 whose memory has no copy any more, 3 with a copy where there was "
                "none, 4 with another copy, 5 reading another range of the same copy") == 1);
}

TEST(host_meter_diag_drops_past_forty_not_said) {
  const Scope scope(counted(), true);
  for (u64 k = 0; k < 45; ++k) g_drops.emplace_back("why " + std::to_string(k), 100 - k);
  ho::Meter meter = ho::Meter::make();
  second(meter, true);
  CK(count_with("draws dropped without a host pipeline: ") == 40);
  CK(count_with("draws dropped without a host pipeline: 10.0 a frame, why 0") == 1);
  CK(count_with(", why 39") == 1);
  CK(count_with(", why 40") == 0);
}

TEST(host_meter_diag_taken_each_second_said_by_report) {
  const Scope scope(counted(), true);
  ho::Meter meter = ho::Meter::make();
  g_drops = {{"early", 50}};
  g_slow = {20, 30'000, 4'000};
  second(meter, false);  // taken, not said
  CK(g_drops.empty() && g_slow == (std::array<u64, 3>{}));
  g_drops = {{"late", 20}};
  g_slow = {10, 20'000, 5'000};
  second(meter, true);
  CK(count_with("early") == 0);
  CK(count_with("draws dropped without a host pipeline: 2.0 a frame, late") == 1);
  CK(count_with("write-watch askings of a millisecond or more: 1.0 a frame, 2.0 ms a frame; the longest asking 5.0 "
                "ms") == 1);
}

TEST(host_meter_diag_copystat_plotted_and_taken) {
  const Scope scope(counted(), true);
  g_tracy = true;
  ho::Meter meter = ho::Meter::make();
  CK(meter.plots.last[10] == 0);
  g_copystat = {5, 2'000'000, 3, 4, 6, 7'000'000, 8'000};
  g_now += 10'000'000;
  meter.frame_at(nullptr, g_now);
  CK(meter.plots.last[10] == 5 && meter.plots.last[16] == 8'000);
  bool title = false, watch = false;
  for (const std::string& p : g_plots) {
    title = title || p == "title copies MB 2.000000";
    watch = watch || p == "write-watch askings ms 8.000000";
  }
  CK(title && watch);
  meter.logged = g_now - 5'000'000'000;
  g_now += 1'000'000'000;
  meter.frame_at(nullptr, g_now);
  for (const usize i : ho::kTakenByLines) CK(meter.plots.last[i] == 0);
}
