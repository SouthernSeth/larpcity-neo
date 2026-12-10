// host.rs's frame meter (larp-gpu at 06c7b857, host.rs 14549-15150): the profiler's plots at each present
// (Plots), the logged frame line's figures summed over every second since it was last said (Headline), and the
// Meter counting presented frames: the one-second figures, the lines of the five-second report, the window's
// caption. Pure text and arithmetic: every counter, other module's line, clock, log and window call is a
// `MeterCalls` entry, so the refdiff and the unit tests run on stand-ins.
//
// What the Rust builds only with its `diagnostics` feature is built always and kept when diagnostics()
// (LARP_DIAGNOSTICS builds, or as the tests set it): copystat's seven plotted counts (TAKEN_BY_LINES, taken by the
// report), the present's trace line with the frame's token, the write-watch's slow askings line, the heap sweep's
// words in the buffer views' line, the draws dropped without a host pipeline (the first 40 reasons), and the other
// modules' diagnostics lines and calls, each a MeterCalls entry (null: not there). copystat itself (copystat.rs,
// 1,703 lines: its counts, presented and log, whose report calls barriers', pieces', rt's, finals' and the other
// modules' reports) is not ported here: it is reached through the copystat_* entries.
#pragma once

#include <array>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "larp/core/base.h"
#include "larp/core/log.h"

namespace larp::gpu::host {

// Every counter the meter reads (load) or takes (swap to 0), one id per element of the Rust's arrays.
enum class Gauge : u16 {
  Drawn, Dispatched, DroppedNow, TakeDropped, TakeIndirect, Started, Making, ViewsAlive, PlacedTextureSlots,
  ObjectTextureSlots, RefusedViews, HeapBufferPasses, HeapBufferMicros,
  SubmissionUs0, SubmissionUs1, Preparing0, Preparing1, CopyBack0, CopyBack1, MeshGroups0, MeshGroups1,
  BudgetSpent0, BudgetSpent1, ClampNotes0, ClampNotes1,
  Mapped0, Mapped1, Mapped2, Mapped3, MappedRead0, MappedRead1, MappedRead2, MappedRead3, MappedRead4,
  Race0, Race1, Race2, Race3, Race4, Race5, Race6, Race7, ScratchOnCard0, ScratchOnCard1,
  CardPasses0, CardPasses1, CardPasses2, Remaps0, Remaps1, Remaps2,
  ViewCalls0, ViewCalls1, ViewCalls2, ViewCalls3, ViewCalls4, ViewCalls5, ViewCalls6, ViewCalls7, ViewCalls8,
  ViewCalls9, ViewCalls10, ViewCalls11, HeapPassViews0, HeapPassViews1,
  HeapPassWhy0, HeapPassWhy1, HeapPassWhy2, HeapPassWhy3, HeapPassWhy4, Twins0, Twins1, Twins2, Twins3,
  Planes0, Planes1, Small0, Small1, Small2, MergeSettles0, MergeSettles1, MergeSettles2, MergeSettles3,
  FreedSlots0, FreedSlots1, DepthUnordered0, DepthUnordered1, DepthUnordered2, DepthUnordered3,
  CardStats0, CardStats1, CardStats2, CardStats3, CardStats4, CardStats5, CardStats6, CardStats7, CardStats8,
  CardStats9,
  Count
};
[[nodiscard]] constexpr Gauge gauge_at(Gauge first, usize i) { return static_cast<Gauge>(static_cast<usize>(first) + i); }

// The other modules' lines and per-frame calls the meter makes, in no order of their own.
enum class Side : u8 {
  OverlayFrame, CardzonesFrame, LateLine, HostmemSecond, HeapfeedLine, CopyLine, PresentsAheadLine, BackLine,
  PagerLine, MipsLine, SlotfreeLine, MadeLog, AllocatorsLog, ReflexLine, CardzonesReport, MemoryLine, EveryReport
};

// copystat.rs's counts Plots reads in a diagnostics build (copystat::C), in that order.
enum class CopyStat : u8 { Copies, CopyBytes, Refreshes, RefreshBytes, RecordCalls, RecordNs, WatchUs };
inline constexpr usize kCopyStats = 7;

// Times as nanoseconds of one monotonic clock (the Rust's Instant).
struct MeterCalls {
  i64 (*now_ns)() = nullptr;
  bool (*tracy_on)() = nullptr;                              // larp_tracy::ON
  void (*plot)(std::string_view name, f64 value) = nullptr;  // larp_tracy::plot!
  u64 (*load)(Gauge which) = nullptr;
  u64 (*take)(Gauge which) = nullptr;                        // swap(0) (card_stats, take_dropped/indirect too)
  void (*side)(Side which, f64 frames) = nullptr;            // frames: 0 where the Rust passes none
  std::optional<f64> (*card_clock_line)(f64 frames, f64 ms) = nullptr;
  void (*overlay_second)(std::optional<f64> busy, f64 copy_mb) = nullptr;
  std::optional<std::array<std::array<u64, 4>, 2>> (*video_memory_groups)() = nullptr;  // host_if_initialized()?
  void (*log)(Level level, std::string_view text) = nullptr;
  int (*window_text)(void* hwnd, char16_t* buffer, int len) = nullptr;  // InternalGetWindowText
  void (*set_caption)(void* hwnd, std::vector<char16_t> text) = nullptr;  // the larp-caption thread's SetWindowTextW
  std::string_view (*build_name)() = nullptr;

  // ---- Diagnostics: asked only when diagnostics(); null is "not there" (no line, 0, nothing). ----
  u64 (*frame_current)() = nullptr;                      // crate::frame::current
  void (*frame_trace)(std::string_view text) = nullptr;  // tracing::trace! (target larp_gpu::frame)
  u64 (*copystat_count)(CopyStat which) = nullptr;       // copystat::count
  void (*copystat_presented)() = nullptr;                // copystat::presented
  void (*copystat_log)(f64 frames) = nullptr;            // copystat::log (the report's frames)
  // The second's lines, in the Rust's order: queues::line, safecopy::steps_line, fillclose::line,
  // constcheck::line, passrec::line, descriptor::host::drawstat::line, descriptor::stage::line,
  // list::dispatch_x_line, skinstat::line, nullviews::line; then texture::unfed_line before the mapping's line,
  // and shows::line, tableslots::line after slotfree's.
  void (*queues_line)(f64 frames) = nullptr;
  void (*safecopy_steps_line)(f64 frames) = nullptr;
  void (*fillclose_line)(f64 frames) = nullptr;
  void (*constcheck_line)(f64 frames) = nullptr;
  void (*passrec_line)(f64 frames) = nullptr;
  void (*drawstat_line)(f64 frames) = nullptr;
  void (*descriptor_stage_line)(f64 frames) = nullptr;
  void (*list_dispatch_x_line)(f64 frames) = nullptr;
  void (*skinstat_line)(f64 frames) = nullptr;
  void (*nullviews_line)(f64 frames) = nullptr;
  void (*texture_unfed_line)(f64 frames) = nullptr;
  void (*shows_line)() = nullptr;
  void (*tableslots_line)(f64 frames) = nullptr;
  // The report's: descriptor::makings_line (descriptor::makings::line), what on_report added (in order).
  void (*descriptor_makings_line)() = nullptr;
  std::vector<void (*)()> (*reports)() = nullptr;
  // Taken every second, said by the report: watch::slow_asks ([count, us, longest us]) and pipeline::take_drops
  // (the drops since the last call, most first).
  std::array<u64, 3> (*watch_slow_asks)() = nullptr;
  std::vector<std::pair<std::string, u64>> (*pipeline_take_drops)() = nullptr;
  u64 (*draw_heap_sweep_found)(usize which) = nullptr;  // draw::HEAP_SWEEP_FOUND[which] (0-4), read
};
// Unset entries of `calls` keep the real ones.
void set_meter_calls(const MeterCalls& calls);
[[nodiscard]] const MeterCalls& meter_calls();

[[nodiscard]] f64 secs_f64(i64 ns);  // Duration::as_secs_f64

// Whether host.rs's diagnostics are kept (LARP_DIAGNOSTICS builds, or as the tests set it).
[[nodiscard]] bool diagnostics() noexcept;
namespace detail {
// Tests and refdiff: keep the diagnostics or not (none: LARP_DIAGNOSTICS decides). The meter's lines go to the
// `log` entry.
void set_diagnostics(std::optional<bool> on) noexcept;
}  // namespace detail

inline constexpr usize kPlotted = 17;
inline constexpr std::array<usize, 7> kTakenEachSecond{2, 4, 5, 6, 7, 8, 9};
inline constexpr std::array<usize, 7> kTakenByLines{10, 11, 12, 13, 14, 15, 16};  // diagnostics
inline constexpr usize kDropsSaid = 40;  // the report's lines of draws dropped, at most
inline constexpr usize kHeadlineFigures = 9;

struct Plots {
  std::optional<i64> at;
  std::array<u64, kPlotted> last{};
  static Plots make();
  [[nodiscard]] static std::array<u64, kPlotted> read();
  void frame();
  void taken(const usize* which, usize n);
};

struct HeadlineFigures {
  f64 fps = 0, ms = 0;
  std::array<f64, kHeadlineFigures> per_frame{};
  std::optional<f64> busy;
};

struct Headline {
  f64 secs = 0, frames = 0;
  std::array<f64, kHeadlineFigures> sums{};
  f64 busy = 0, busy_secs = 0;
  void add(f64 secs, f64 frames, const std::array<f64, kHeadlineFigures>& per_frame, std::optional<f64> busy);
  [[nodiscard]] HeadlineFigures figures() const;
  bool operator==(const Headline&) const = default;
};

struct Meter {
  i64 since = 0;
  u32 frames = 0;
  u64 line_frames = 0;
  Headline headline;
  u64 drawn = 0;
  i64 logged = 0;
  std::optional<i64> presented;
  std::vector<u32> intervals;
  std::optional<std::vector<char16_t>> caption;
  Plots plots;

  static Meter make();
  void intervals_line();
  void frame(void* hwnd);
  void frame_at(void* hwnd, i64 now);
};

}  // namespace larp::gpu::host
