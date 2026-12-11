// fillclose.rs (gpu-mods-a-5): fills of table constant views done at the list's close, on the thread that records
// it, instead of by the submitting thread at submission. A fill the close does not take stays a step of the
// submission.
//
// A table's constant view reads its bytes from the list's scratch memory, filled from title memory (draw.rs's
// table_constants). A fill whose source lies in the transient pool, the one reservation labelled GPU execute-read
// (regions::in_execute_read), is done when the title closes the list (HostList::close, at the title's Close or at a
// cut): the GPU never writes that memory, so no title copy, shader or flight changes it and no step of a submission
// orders against it; its pages are reused only once the GPU passed the submission that released them; the title's
// upload functions write a range before they bind it; and what the title hands its callers to write is written by
// the recording context before it closes the list.
//
// The Deferred (host_defer.h) holds a list's AtClose as `at_close`. install() fills BatchCalls at_close_empty/
// at_close_run and HostListCalls::deferred_at_close from it.
//
// Differences from the Rust: what it asks outside (regions::in_execute_read, safecopy::step's scope,
// host::copy_mapped) are `FillcloseCalls` entries; the profiler zone is not here (a no-op in the release build).
//
// What the Rust builds only with its `diagnostics` feature (COUNTS, the check's kept bytes, check(), line()) is built
// always and kept when diagnostics() (LARP_DIAGNOSTICS builds, or as the tests set it): the fills counted at the
// close and at the submission, each fill done at a close kept and checked at the list's submission against its
// source then (install()'s at_close_run(false), where host.rs's run_deferred checks), and the report's line, per
// frame (host.rs's per-second line's, MeterCalls::fillclose_line). What they ask of modules main lacks
// (safecopy::count_step and Step::how, regions::base_of and describe) are FillcloseCalls entries, null meaning "not
// there".
#pragma once

#include <array>
#include <atomic>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "larp/core/base.h"
#include "larp/core/log.h"
#include "larp/gpu/list.h"

namespace larp::gpu::fillclose {

// A fill held for the close: destination in the list's scratch memory, source in title memory, bytes.
struct Fill {
  usize dst = 0;
  usize src = 0;
  usize len = 0;
};

// What AtClose asks outside this file.
struct FillcloseCalls {
  // regions::in_execute_read.
  bool (*in_execute_read)(usize at, usize len) = nullptr;
  // `body(context)` run while a safecopy::step() lives.
  void (*stepped)(void (*body)(void*), void* context) = nullptr;
  // host::copy_mapped.
  void (*copy_mapped)(u8* dst, const u8* src, usize len, bool title_dst) = nullptr;

  // ---- Diagnostics: asked only when diagnostics(); null is "not there". ----
  // The live safecopy::step's how (Step::how), asked inside `stepped`'s body; null: 0.
  u8 (*step_how)() = nullptr;
  // safecopy::count_step: a step of `from` of `len` bytes that went `how`; null: not counted (nor `how` asked).
  void (*count_step)(list::StepFrom from, u8 how, usize len) = nullptr;
  // regions::base_of (null: 0) and regions::describe (null: "memory in no reservation", what the Rust's says where it
  // knows no reservation), for the check's warning.
  usize (*base_of)(usize address) = nullptr;
  std::string (*describe)(usize base) = nullptr;
};
[[nodiscard]] const FillcloseCalls& fillclose_calls() noexcept;
// Sets the table: the entries given over the real ones (an unset entry: the real one).
void set_fillclose_calls(const FillcloseCalls& calls) noexcept;
[[nodiscard]] FillcloseCalls real_fillclose_calls() noexcept;

// The most bytes of capacity the fills keep across a reset (host.rs's KEEP_BYTES).
inline constexpr usize kKeepBytes = usize{256} << 10;

// A list's fills held for its close.
class AtClose {
 public:
  // Whether a fill of `len` bytes from `src` (made by `from`) is held for the close, then held; else it stays a
  // step of the submission.
  bool hold(usize dst, usize src, usize len, list::StepFrom from);
  // The held fills, done now on this thread: at the list's close, or (`closed` false) by the submission for a list
  // that came to it without one.
  void run(bool closed);
  // Whether no fill is held.
  [[nodiscard]] bool is_empty() const noexcept { return fills_.empty(); }
  // At the list's reset: emptied, the capacity kept up to kKeepBytes.
  void reuse();
  // The fills held, in their order (tests, refdiff).
  [[nodiscard]] const std::vector<Fill>& fills() const noexcept { return fills_; }
  // Diagnostics, at the list's submission: each fill's bytes, kept at the close, against its source now, which the
  // fill at submission would copy; a fill that differs is counted and warned of (the first 16 of the run).
  void check();

 private:
  // A fill done at a close (diagnostics): its source, bytes, and offset in kept_.
  struct Copied {
    usize src = 0;
    usize len = 0;
    usize offset = 0;
  };
  std::vector<Fill> fills_;
  std::vector<u8> kept_;
  std::vector<Copied> copied_;
};

// Fills BatchCalls at_close_empty/at_close_run and HostListCalls::deferred_at_close (the Deferred's at_close, with
// the list's deferred_mu held); every other entry of those tables is kept.
void install() noexcept;

// ---- Diagnostics ----

// Whether they are kept.
[[nodiscard]] bool diagnostics() noexcept;

// The places of the counts (COUNTS, fillclose.rs's `at`): fills done at a close and their bytes, their microseconds
// summed over threads, the closes that did any; fills left to the submission with the source outside the transient
// pool, fills left and their bytes; fills held for a close that the submission did (no close came); the check's fills
// compared, different and their bytes that differ.
namespace at {
inline constexpr usize kDone = 0;
inline constexpr usize kDoneBytes = 1;
inline constexpr usize kDoneUs = 2;
inline constexpr usize kCloses = 3;
inline constexpr usize kLeftElsewhere = 4;
inline constexpr usize kLeft = 5;
inline constexpr usize kLeftBytes = 6;
inline constexpr usize kUnclosed = 7;
inline constexpr usize kCompared = 8;
inline constexpr usize kDifferent = 9;
inline constexpr usize kDifferentBytes = 10;
inline constexpr usize kCounts = 11;
}  // namespace at

// The report's line, per frame; nothing where no fill was done or left. The counts start again.
void line(f64 frames);

namespace detail {
// Tests and refdiff: keep the diagnostics or not (none: LARP_DIAGNOSTICS decides), where the lines go (null: the log,
// the check's warnings at warn level and the line at debug level, as the Rust's tracing), the counts (COUNTS), and
// the counts and the check's warnings said back to nothing.
void set_diagnostics(std::optional<bool> on) noexcept;
void set_line_sink(void (*sink)(Level level, std::string_view line)) noexcept;
[[nodiscard]] std::array<std::atomic<u64>, at::kCounts>& counts() noexcept;
void reset_diagnostics() noexcept;
}  // namespace detail

}  // namespace larp::gpu::fillclose
