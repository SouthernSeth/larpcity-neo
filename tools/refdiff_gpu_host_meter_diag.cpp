// `refdiff gpu-host-meter-diag <n>` (the Rust side: refdiff-rs host-meter, host.rs's Plots, Headline and Meter and
// the frame line's card_memory_line and busy_text copied verbatim, with the diagnostics feature, on stand-ins, with
// the same driver): host_meter.cpp with diagnostics(). Per case the profiler on in one of four, the card's memory
// groups known in two of three, 64 answers of the card's clock (none in one of four), none, one or two reports added
// by on_report, every counter, copystat's seven counts, the sweep's five, the slow askings and the drops (40-49
// reasons in one of four, else 0-3) drawn; then 1-12 frames, each moving the clock by 0, up to 7,000 s, up to 0.6 s
// or up to 60 ms, adding to the draws and the frame's token (all counters and the diagnostics' answers drawn again
// in one of four). At the case's end every counter, the Meter's fields, the headline's sums and the plots' last
// values. The stand-in calls say what they are asked; the window's caption (the existing gpu-host-meter's) reads
// nothing and is not said. Never two draws of the Mix in one expression.
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <format>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "larp/gpu/host_meter.h"

using namespace larp;

namespace {

namespace ho = larp::gpu::host;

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

std::string g_out;
void say(std::string s) {
  g_out += s;
  g_out += '\n';
}

constexpr usize kGauges = static_cast<usize>(ho::Gauge::Count);
std::array<u64, kGauges> g_gauges{};
u64 g_now = 0;
bool g_tracy = false;
std::vector<std::optional<u32>> g_clock;
std::optional<std::array<std::array<u64, 4>, 2>> g_groups;
u64 g_frame = 0;
std::array<u64, ho::kCopyStats> g_copystat{};
std::array<u64, 5> g_sweep{};
std::array<u64, 3> g_slow{};
std::vector<std::pair<std::string, u64>> g_drops;
usize g_reports = 0;

constexpr std::array<std::string_view, 17> kSides{
    "OverlayFrame",      "CardzonesFrame", "LateLine",        "HostmemSecond", "HeapfeedLine", "CopyLine",
    "PresentsAheadLine", "BackLine",       "PagerLine",       "MipsLine",      "SlotfreeLine", "MadeLog",
    "AllocatorsLog",     "ReflexLine",     "CardzonesReport", "MemoryLine",    "EveryReport"};

std::string f6(f64 v) { return std::format("{:.6f}", v); }

void diag(std::string_view name, f64 frames) { say(std::format("diag {} {}", name, f6(frames))); }

void report_a() { say("report a"); }
void report_b() { say("report b"); }

ho::MeterCalls stand_ins() {
  ho::MeterCalls c;
  c.now_ns = [] { return static_cast<i64>(g_now); };
  c.tracy_on = [] { return g_tracy; };
  c.plot = [](std::string_view name, f64 v) { say(std::format("plot {} {}", name, f6(v))); };
  c.load = [](ho::Gauge w) { return g_gauges[static_cast<usize>(w)]; };
  c.take = [](ho::Gauge w) { return std::exchange(g_gauges[static_cast<usize>(w)], u64{0}); };
  c.side = [](ho::Side w, f64 frames) { say(std::format("side {} {}", kSides[static_cast<usize>(w)], f6(frames))); };
  c.card_clock_line = [](f64 frames, f64 ms) -> std::optional<f64> {
    say(std::format("clock {} {}", f6(frames), f6(ms)));
    if (g_clock.empty()) return std::nullopt;
    const std::optional<u32> v = g_clock.back();
    g_clock.pop_back();
    if (!v) return std::nullopt;
    return static_cast<f64>(*v) / 100.0;
  };
  c.overlay_second = [](std::optional<f64> busy, f64 copy_mb) {
    say(std::format("second {} {}", busy ? f6(*busy) : std::string("-"), f6(copy_mb)));
  };
  c.video_memory_groups = [] { return g_groups; };
  c.log = [](Level level, std::string_view text) { say(std::format("{} {}", level == Level::Info ? "I" : "D", text)); };
  c.window_text = [](void*, char16_t*, int) { return 0; };
  c.set_caption = [](void*, std::vector<char16_t>) {};
  c.build_name = [] { return std::string_view{"dev"}; };
  c.frame_current = [] { return g_frame; };
  c.frame_trace = [](std::string_view text) { say(std::format("T larp_gpu::frame {}", text)); };
  c.copystat_count = [](ho::CopyStat w) { return g_copystat[static_cast<usize>(w)]; };
  c.copystat_presented = [] { say("diag copystat_presented"); };
  c.copystat_log = [](f64 f) { diag("copystat_log", f); };
  c.queues_line = [](f64 f) { diag("queues_line", f); };
  c.safecopy_steps_line = [](f64 f) { diag("safecopy_steps_line", f); };
  c.fillclose_line = [](f64 f) { diag("fillclose_line", f); };
  c.constcheck_line = [](f64 f) { diag("constcheck_line", f); };
  c.passrec_line = [](f64 f) { diag("passrec_line", f); };
  c.drawstat_line = [](f64 f) { diag("drawstat_line", f); };
  c.descriptor_stage_line = [](f64 f) { diag("descriptor_stage_line", f); };
  c.list_dispatch_x_line = [](f64 f) { diag("list_dispatch_x_line", f); };
  c.skinstat_line = [](f64 f) { diag("skinstat_line", f); };
  c.nullviews_line = [](f64 f) { diag("nullviews_line", f); };
  c.texture_unfed_line = [](f64 f) { diag("texture_unfed_line", f); };
  c.shows_line = [] { say("diag shows_line"); };
  c.tableslots_line = [](f64 f) { diag("tableslots_line", f); };
  c.descriptor_makings_line = [] { say("diag descriptor_makings_line"); };
  c.reports = [] {
    std::vector<void (*)()> v{&report_a, &report_b};
    v.resize(g_reports);
    return v;
  };
  c.watch_slow_asks = [] { return std::exchange(g_slow, {}); };
  c.pipeline_take_drops = [] { return std::exchange(g_drops, {}); };
  c.draw_heap_sweep_found = [](usize i) { return g_sweep[i]; };
  return c;
}

u64 gauge(Mix& m) {
  const u32 a = m.below(6);
  if (a == 0) return 0;
  if (a < 4) return u64{m.below(1000)};
  const u64 hi = m.below(1u << 20);
  const u64 lo = m.below(1u << 30);
  return (hi << 30) | lo;
}

void set_gauges(Mix& m) {
  for (usize i = 1; i < kGauges; ++i) {
    const u64 v = gauge(m);
    g_gauges[i] = v;
  }
}

void set_diag(Mix& m) {
  for (u64& c : g_copystat) {
    const u64 v = gauge(m);
    c = v;
  }
  for (u64& c : g_sweep) {
    const u64 v = gauge(m);
    c = v;
  }
  for (u64& c : g_slow) {
    const u64 v = gauge(m);
    c = v;
  }
  const u32 a = m.below(4);
  u32 n = 0;
  if (a == 0) {
    const u32 more = m.below(10);
    n = 40 + more;
  } else {
    n = m.below(4);
  }
  g_drops.clear();
  for (u32 k = 0; k < n; ++k) {
    const u32 why = m.below(1000);
    const u32 count = m.below(100'000);
    g_drops.emplace_back(std::format("why {}", why), u64{count});
  }
}

}  // namespace

int gpu_host_meter_diag_run(int argc, char** argv) {
  if (argc < 2 || std::string_view(argv[1]) != "gpu-host-meter-diag") return -1;
  const u64 n = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 30'000;
  const ho::MeterCalls saved = ho::meter_calls();
  ho::set_meter_calls(stand_ins());
  ho::detail::set_diagnostics(true);
  Mix m{0x4d65'7465'7244'6961};
  std::string all;
  for (u64 kase = 0; kase < n; ++kase) {
    say(std::format("case {}", kase));
    const u32 t = m.below(4);
    g_tracy = t == 0;
    const u32 g = m.below(3);
    if (g == 0) {
      g_groups.reset();
    } else {
      std::array<std::array<u64, 4>, 2> v{};
      for (usize k = 0; k < 8; ++k) {
        const u64 x = m.below(1u << 30);
        v[k / 4][k % 4] = x << 4;
      }
      g_groups = v;
    }
    g_clock.clear();
    for (usize k = 0; k < 64; ++k) {
      const u32 c = m.below(4);
      if (c == 0) {
        g_clock.push_back(std::nullopt);
      } else {
        const u32 v = m.below(10001);
        g_clock.push_back(v);
      }
    }
    const u32 r = m.below(3);
    g_reports = r;
    g_now = 1'000'000'000'000ull + kase * 10'000'000'000ull;
    g_frame = kase * 1000;
    const u64 d0 = m.below(1000);
    g_gauges[0] = d0;
    set_gauges(m);
    set_diag(m);
    ho::Meter meter = ho::Meter::make();
    const u32 frames = 1 + m.below(12);
    for (u32 f = 0; f < frames; ++f) {
      const u32 rr = m.below(10);
      u64 step = 0;
      if (rr == 1) {
        const u64 s = m.below(7'000'000);
        step = s * 1000;
      } else if (rr > 1 && rr < 5) {
        step = m.below(600'000'000);
      } else if (rr >= 5) {
        step = m.below(60'000'000);
      }
      g_now += step;
      const u64 d = m.below(5000);
      g_gauges[0] += d;
      const u32 again = m.below(4);
      if (again == 0) {
        set_gauges(m);
        set_diag(m);
      }
      g_frame += 1;
      meter.frame_at(nullptr, static_cast<i64>(g_now));
    }
    std::string line = "g";
    for (const u64 v : g_gauges) line += std::format(" {}", v);
    say(std::move(line));
    const ho::Headline& h = meter.headline;
    say(std::format("m {} {} {} {} {} {} {} {} {} {} {}", meter.since, meter.frames, meter.line_frames, meter.drawn,
                    meter.logged, meter.presented.value_or(0), meter.intervals.size(),
                    meter.caption ? meter.caption->size() : usize{0}, f6(h.secs), f6(h.frames), f6(h.busy)));
    line = std::format("h {}", f6(h.busy_secs));
    for (const f64 s : h.sums) line += std::format(" {}", f6(s));
    say(std::move(line));
    line = "p";
    for (const u64 v : meter.plots.last) line += std::format(" {}", v);
    say(std::move(line));
    all += g_out;
    g_out.clear();
    if (all.size() > (usize{1} << 20)) {
      std::fwrite(all.data(), 1, all.size(), stdout);
      all.clear();
    }
  }
  std::fwrite(all.data(), 1, all.size(), stdout);
  ho::detail::set_diagnostics(std::nullopt);
  ho::set_meter_calls(saved);
  return 0;
}
