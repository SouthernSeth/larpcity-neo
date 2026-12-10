// `refdiff gpu-copystat-diag <n>` (refdiff-rs gpu_copystat_diag: copystat.rs
// without its memory line and allocation counting, its hash maps
// insertion-ordered there as the report's ties are here, its clock and its
// Windows calls stand-ins the driver sets; its src/driver.rs draws the same):
// counters added, ranges copied whole, refreshed and compared, waits for the
// card named by what ran, the timing run's commands and the bindings of the
// slowest, list calls, submissions and presents on four threads (a clock,
// thread ids and processor times the driver sets), the title's fence events,
// and the log. The other modules' reports and regions' counts are printed
// where the log calls them.
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <optional>
#include <span>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "larp/gpu/copystat.h"
#include "larp/gpu/watch.h"

using namespace larp;

namespace {

namespace cs = gpu::copystat;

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

constexpr u32 kCountersNamed = 71;
constexpr std::array<u64, 7> kCounts = {0, 1, 3, 1000, 123'457, 2'000'000, 7'654'321};
constexpr std::array<usize, 5> kSrcs = {0x1'0000, 0x2'0000, 0x7'0000'0000, 0x7'0005'0000, 0x40'1234'5000};
constexpr std::array<usize, 4> kLens = {0x1000, 0x1'0000, 0x40'0000, 0x123};
constexpr std::array<u64, 7> kUss = {0, 1, 999, 1000, 1500, 25'000, 1'000'000};
constexpr std::array<u64, 8> kWaits = {0, 1999, 2000, 7999, 8000, 31'999, 32'000, 250'000};
constexpr std::array<usize, 4> kWritten = {0, 1, 0x800, 0x1'0000};
constexpr std::array<std::string_view, 14> kOps = {
    "draw 3x1 [mesh 0xab, pixel 0xcd] {mem pcw,card} | binds a",
    "dispatch 8x8x1 [compute 0x12] {mem pcb,dir-pc}",
    "copy 4096 bytes",
    "clear rt",
    "dispatch 1x1x1 [compute 0x34] {mem mapped,up,faults-pc,strides-pc,dir-card}",
    "draw ] odd [ brackets {mem other}",
    "resolve",
    " leading space",
    "draw 2x2 [mesh 0x1, pixel 0x2] | x {mem pcw}",
    "execute 5 {mem pcw",
    "barrier  double space",
    "dispatch 2x1x1 [compute 0x12] {mem card} {mem pcb}",
    "draw 9x1 [mesh 0x3, pixel 0x4] {mem }",
    "",
};
constexpr std::array<f64, 9> kMs = {0.0, 0.0005, 0.25, 1.5, 3.75, -1.0, 12.3456, 0.0019999, 125.0};
constexpr std::array<std::string_view, 4> kKeys = {"draw [mesh 0xab, pixel 0xcd]", "dispatch [compute 0x12]",
                                                   "copy 4096", "nothing"};
constexpr std::array<usize, 5> kEvents = {0x10, 0x20, 0x30, 0x40, 0x50};
constexpr std::array<u32, 4> kThreads = {0x1a4, 0x2b8, 0x3cc, 0x4e0};
constexpr std::array<u64, 7> kSteps = {1, 999, 1000, 1500, 250'000, 3'000'000, 17'000'000};
constexpr std::array<u64, 6> kAgo = {0, 500, 999'999, 1'000'000, 1'500'000, 2'500'000};
constexpr std::array<u64, 4> kTimes = {0, 10, 9999, 150'000};
constexpr std::array<f64, 5> kFrames = {1.0, 2.0, 0.5, 3.0, 60.0};

// What ran, for the waits for the card: some long, one of characters of two
// bytes (the line keeps 700 characters).
std::string what(u32 i) {
  std::string s;
  switch (i) {
    case 0:
      return "list 3 [compute 0x1]";
    case 1:
      return "lists 1,2 [mesh 0xa, pixel 0xb]";
    case 2:
      return "copies";
    case 3:
      for (int k = 0; k < 400; ++k) s += "\xc3\xa9-";
      return s;
    case 4:
      return s;
    default:
      return std::string(750, 'x');
  }
}

// The stand-ins of the platform: a clock, the calling thread, the threads'
// and the process's processor times (100 ns units), the page faults.
u64 g_now = 0;
u32 g_thread = 0;
std::vector<std::tuple<u32, u64, u64>> g_thread_times;
std::pair<u64, u64> g_process_times{0, 0};
u64 g_page_faults = 0;

void add_times(u64 user, u64 kernel) {
  for (auto& [id, u, k] : g_thread_times)
    if (id == g_thread) {
      u += user;
      k += kernel;
      return;
    }
  g_thread_times.emplace_back(g_thread, user, kernel);
}

void line(std::string_view text) { std::printf("%.*s\n", static_cast<int>(text.size()), text.data()); }
void say(const std::string& text) { line(text); }

cs::CopystatHooks hooks() {
  cs::CopystatHooks h;
  h.now_ns = [] { return static_cast<i64>(g_now); };
  h.thread_id = [] { return g_thread; };
  h.thread_times = [] {
    for (const auto& [id, u, k] : g_thread_times)
      if (id == g_thread) return std::array<u64, 2>{u, k};
    return std::array<u64, 2>{0, 0};
  };
  h.process_times = [] { return std::array<u64, 2>{g_process_times.first, g_process_times.second}; };
  // The stand-in reads a 32-bit count, as PageFaultCount is.
  h.page_faults = [] { return u64{static_cast<u32>(g_page_faults)}; };
  h.memory_type = [](usize at) { return std::array<u32, 4>{0, 0x2'0000, 0x4'0000, 0x100'0000}[(at >> 16) % 4]; };
  h.regions_refreshed = [](usize src, usize len, u64 us) {
    say(std::format("<- regions::refreshed {:#x} {:#x} {}", src, len, us));
  };
  h.regions_compared = [](usize src, usize len, usize written) {
    say(std::format("<- regions::compared {:#x} {:#x} {}", src, len, written));
  };
  h.regions_log = [](f64 f) { say(std::format("<- regions::log {:.3f}", f)); };
  h.bvh_timing_line = [](std::span<const cs::CommandTimes> by, f64 f) {
    say(std::format("<- bvh::timing_line {} {:.3f}", by.size(), f));
    for (const auto& [w, v] : by) say(std::format("<-   {} {} {} {}", w, v[0], v[1], v[2]));
  };
  h.draw_window_report = [](f64 f) { say(std::format("<- draw::window_report {:.3f}", f)); };
  h.barriers_stats_report = [](f64 f) { say(std::format("<- barriers::stats::report {:.3f}", f)); };
  h.passes_report = [](f64 f) { say(std::format("<- passes::report {:.3f}", f)); };
  h.rootsize_report = [](f64 f) { say(std::format("<- rootsize::report {:.3f}", f)); };
  h.pipeline_blobs_report = [] { say("<- pipeline::blobs_report"); };
  h.pipeline_live_quads_report = [] { say("<- pipeline::live_quads_report"); };
  h.draw_input_report = [](f64 f) { say(std::format("<- draw::input_report {:.3f}", f)); };
  h.shadow_kept_report = [](f64 f) { say(std::format("<- shadow::kept_report {:.3f}", f)); };
  h.heapfeed_report = [](f64 f) { say(std::format("<- heapfeed::report {:.3f}", f)); };
  h.pipeline_lane_reads_report = [] { say("<- pipeline::lane_reads_report"); };
  h.pipeline_lds_meetings_report = [] { say("<- pipeline::lds_meetings_report"); };
  h.shader_replace_report = [] { say("<- shader_replace::report"); };
  h.writers_report = [] { say("<- writers::report"); };
  h.vmcalls_report = [](f64 f) { say(std::format("<- vmcalls::report {:.3f}", f)); };
  h.pieces_report = [](f64 f) { say(std::format("<- pieces::report {:.3f}", f)); };
  h.bvh_report = [](f64 f) { say(std::format("<- bvh::report {:.3f}", f)); };
  h.dlss_report = [](f64 f) { say(std::format("<- dlss::report {:.3f}", f)); };
  h.sharpen_report = [](f64 f) { say(std::format("<- sharpen::report {:.3f}", f)); };
  h.dlssfg_report = [](f64 f) { say(std::format("<- dlssfg::report {:.3f}", f)); };
  h.slfg_line = [](f64 f) { say(std::format("<- slfg::line {:.3f}", f)); };
  h.rt_report = [](f64 f) { say(std::format("<- rt::report {:.3f}", f)); };
  h.loopreport_report = [] { say("<- loopreport::report"); };
  h.query_report = [](f64 f) { say(std::format("<- query::report {:.3f}", f)); };
  h.texevents_report = [](f64 f) { say(std::format("<- texevents::report {:.3f}", f)); };
  h.formatviews_report = [](f64 f) { say(std::format("<- formatviews::report {:.3f}", f)); };
  h.halves_report = [](f64 f) { say(std::format("<- halves::report {:.3f}", f)); };
  h.copyback_report = [](f64 f) { say(std::format("<- copyback::report {:.3f}", f)); };
  h.log_memory = [] { say("<- copystat::log_memory"); };
  h.finals_report = [](f64 f) { say(std::format("<- finals::report {:.3f}", f)); };
  h.shadow_padded_report = [](f64 f) { say(std::format("<- shadow::padded_report {:.3f}", f)); };
  h.askwhy_report = [](f64 f) { say(std::format("<- askwhy::report {:.3f}", f)); };
  return h;
}

cs::C c_of(u32 i) { return static_cast<cs::C>(i < kCountersNamed ? i : kCountersNamed - 1); }

int cases(u64 n) {
  const cs::CopystatHooks saved = cs::copystat_hooks();
  cs::set_copystat_hooks(hooks());
  cs::detail::reset_diagnostics();
  cs::detail::set_diagnostics(true);
  cs::detail::set_line_sink(&line);
  g_thread = kThreads[0];
  g_now = 1'000'000'000;
  Mix m{0xc0'9157};
  u64 tick = 0;
  for (u64 c = 0; c < n; ++c) {
    std::printf("case %llu\n", static_cast<unsigned long long>(c));
    if (c == n / 2) {
      std::printf("own_thread\n");
      cs::own_thread();
    }
    const u32 ops = 10 + m.below(50);
    for (u32 o = 0; o < ops; ++o) {
      const u32 op = m.below(22);
      switch (op) {
        case 0: {
          const u32 which = m.below(kCountersNamed);
          const u64 k = kCounts[m.below(7)];
          cs::add(c_of(which), k);
          break;
        }
        case 1: {
          const usize src = kSrcs[m.below(5)];
          const usize len = kLens[m.below(4)];
          const u64 us = kUss[m.below(7)];
          cs::whole(src, len, us);
          break;
        }
        case 2: {
          const u64 us = kWaits[m.below(8)];
          const u32 w = m.below(6);
          cs::card_waited(us, [w] { return what(w); });
          break;
        }
        case 3: {
          const std::string_view note = kOps[m.below(14)];
          const f64 ms = kMs[m.below(9)];
          cs::command_took(note, ms);
          break;
        }
        case 4: {
          const std::string_view note = kOps[m.below(14)];
          if (auto key = cs::where_wanted(note)) {
            std::printf("where_wanted -> %s\n", key->c_str());
            tick += 1;
            cs::where_note(std::move(*key), std::format("binds t{}", tick));
          } else {
            std::printf("where_wanted -> none\n");
          }
          break;
        }
        case 5: {
          const std::string_view key = kKeys[m.below(4)];
          tick += 1;
          cs::where_note(std::string(key), std::format("noted t{}", tick));
          break;
        }
        case 6: {
          const usize src = kSrcs[m.below(5)];
          const usize len = kLens[m.below(4)];
          const usize written = kWritten[m.below(4)];
          cs::compared(src, len, written);
          break;
        }
        case 7: {
          const usize src = kSrcs[m.below(5)];
          const usize len = kLens[m.below(4)];
          const u64 us = kUss[m.below(7)];
          const u32 kind = m.below(3);
          cs::range(src, len, us, kind);
          break;
        }
        case 8: {
          u64 started = 0;
          if (m.below(8) == 0) {
            started = g_now + 5000;
          } else {
            const u64 ago = kAgo[m.below(6)];
            started = g_now > ago ? g_now - ago : 0;
          }
          cs::recorded(std::chrono::steady_clock::time_point(std::chrono::nanoseconds(started)));
          break;
        }
        case 9:
          cs::submission_begins();
          break;
        case 10: {
          const u64 lock = kUss[m.below(7)];
          const u64 before = kUss[m.below(7)];
          cs::submission_ends(lock, before);
          break;
        }
        case 11:
          cs::present_begins();
          break;
        case 12:
          cs::presented();
          break;
        case 13: {
          const usize event = kEvents[m.below(5)];
          cs::fence_asked(event);
          break;
        }
        case 14: {
          const usize event = kEvents[m.below(5)];
          cs::fence_set(event);
          break;
        }
        case 15: {
          const u64 step = kSteps[m.below(7)];
          g_now += step;
          break;
        }
        case 16:
          g_thread = kThreads[m.below(4)];
          break;
        case 17: {
          const u64 user = kTimes[m.below(4)];
          const u64 kernel = kTimes[m.below(4)];
          add_times(user, kernel);
          break;
        }
        case 18: {
          const u64 user = kTimes[m.below(4)];
          const u64 kernel = kTimes[m.below(4)];
          const u64 faults = kCounts[m.below(4)];
          g_process_times = {g_process_times.first + user * 100, g_process_times.second + kernel * 100};
          g_page_faults += faults;
          break;
        }
        case 19: {
          const u32 which = m.below(3);
          const u64 k = 1 + u64{m.below(3)};
          gpu::watch::g_aliases[which].fetch_add(k, std::memory_order_relaxed);
          break;
        }
        case 20: {
          const u32 which = m.below(kCountersNamed);
          std::printf("count %u = %llu\n", which, static_cast<unsigned long long>(cs::count(c_of(which))));
          break;
        }
        default: {
          const f64 frames = kFrames[m.below(5)];
          cs::log(frames);
          break;
        }
      }
    }
    const f64 frames = kFrames[m.below(5)];
    cs::log(frames);
  }
  cs::detail::set_line_sink(nullptr);
  cs::detail::set_diagnostics(std::nullopt);
  cs::detail::reset_diagnostics();
  cs::set_copystat_hooks(saved);
  return 0;
}

}  // namespace

// The mode of this file; -1 where `argv[1]` is not it.
int gpu_copystat_diag_run(int argc, char** argv) {
  if (argc >= 3 && std::strcmp(argv[1], "gpu-copystat-diag") == 0) return cases(std::strtoull(argv[2], nullptr, 10));
  return -1;
}
