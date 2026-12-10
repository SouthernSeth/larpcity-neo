// safecopy.rs (gpu-mods-a-2): reads of title memory in place, without a call
// into the system, where the pages are known readable before they are
// touched; anything else goes through the kernel (host::copy_mapped).
//
// The bytes are copied by one `rep movsb` (safecopy_read.asm, the Rust's
// global_asm routine under names of its own), only where the source is known
// readable, decided before the copy (read): a range that lies whole in one of
// the title's heaps committed at their reservation (regions::
// in_committed_heap), with nothing asked; else, while the runtime cannot
// change the range's mapping (watch's title_memory_reading_now), a range that
// views the runtime mapped show whole (titleviews::shown) or one every 64 KiB
// block of which the guards made read-only themselves (watch's
// read_only_why). A vectored handler, installed first, sends an access
// violation or in-page error at the routine's one copy instruction to its
// failure return; copy_known relies on it for memory that may be gone.
//
// A copy or fill step (step(), while the Step lives) notes how its first read
// of title memory went (step_read, `how`); reads through the kernel are
// counted by why (not_in_place).
//
// read runs as a template over what it asks (`A`), so the refdiff runs the
// same code with stand-ins. watch.rs's and titleviews.rs's questions are
// SafecopyHooks (null: see there), and so is vmcalls::timed around read's
// copies (vmcalls.rs is not on main; null: the copy alone).
//
// What the Rust's `diagnostics` feature builds (how::CARD, STEPS, count_step,
// steps_line, Step::how) is built always and kept when diagnostics()
// (LARP_DIAGNOSTICS builds, or as the tests set it): the copy and fill steps
// counted by producer (host.rs's StepFrom, list::StepFrom here) and by how
// their first read went, and their lines per frame. Their callers (host.rs's
// run of a submission's steps and its frame-rate line, fillclose.rs's fills
// at a list's close) count and print only in their own diagnostics, not
// ported.
#pragma once

#include <array>
#include <atomic>
#include <optional>
#include <string_view>

#include "larp/core/base.h"

namespace larp::gpu::list {
enum class StepFrom : u8;
}  // namespace larp::gpu::list

namespace larp::gpu::safecopy {

// How a copy or fill step's first read of title memory went (step_read).
namespace how {
// In place: views the runtime mapped show every byte.
inline constexpr u8 kViews = 0;
// In place by the guards' rule (blocks read-only by our hand).
inline constexpr u8 kGuards = 1;
// Diagnostics: done on the card (host::copy_late, host::fill_late), no read on
// the CPU.
inline constexpr u8 kCard = 2;
// Through the kernel: the destination is title memory.
inline constexpr u8 kTitleDst = 3;
// Through the kernel: views do not show every byte and the guards' rule says no.
inline constexpr u8 kNotShown = 4;
// Through the kernel: the runtime was changing the range's mapping.
inline constexpr u8 kChanging = 5;
// Through the kernel: the copy in place faulted (expected never).
inline constexpr u8 kFaulted = 6;
// In place: the source lies whole in a heap of the title's committed at its reservation.
inline constexpr u8 kHeaps = 7;
// No read of title memory.
inline constexpr u8 kNone = 8;
// Diagnostics: the rows of the steps' counts (a how past kNone counts as it).
inline constexpr usize kN = 9;
}  // namespace how

// Outside a step.
inline constexpr u8 kNotStep = 0xFF;

// Since the last frame-rate line, reads of title memory that went through the
// kernel, by why, as (reads, bytes): 0 into title memory, 1 unused, 2 the
// runtime was changing the range's mapping, 3 the guards' lock was held, 4
// view memory the guards know but do not hold read-only now, 5 memory the
// guards do not keep (NOT_IN_PLACE).
using Counts = std::array<std::array<std::atomic<u64>, 2>, 6>;
[[nodiscard]] Counts& not_in_place_counts() noexcept;
// Counts a read the kernel does, `why` as above.
void not_in_place(usize why, usize len) noexcept;

// While it lives, reads of title memory on this thread are a copy or fill
// step's.
class Step {
 public:
  Step(const Step&) = delete;
  Step& operator=(const Step&) = delete;
  ~Step();
  // Diagnostics: how the step's first read went (`how`).
  [[nodiscard]] u8 how() const noexcept;

 private:
  friend Step step() noexcept;
  Step() = default;
};
// Reads of title memory on this thread are a copy or fill step's until what
// it returns is gone.
[[nodiscard]] Step step() noexcept;
// Notes how a read went, if it is a step's first.
void step_read(u8 how) noexcept;

// ---- Diagnostics ----

// Whether they are kept.
[[nodiscard]] bool diagnostics() noexcept;
// host.rs's StepFrom::N: the producers of steps.
inline constexpr usize kStepFroms = 6;
// Copy and fill steps since the last line, by producer and how their first
// read went, as (steps, bytes) (STEPS).
using StepCounts = std::array<std::array<std::array<std::atomic<u64>, 2>, how::kN>, kStepFroms>;
// Counts a step of `from` of `len` bytes that went `how`.
void count_step(list::StepFrom from, u8 how, usize len) noexcept;
// The steps' lines, one per producer that made steps since the last, per
// frame; the counts start again.
void steps_line(f64 frames);

namespace detail {
// This thread's step state: how::kNone until a step's first read says how it
// went, kNotStep outside one (the tests' and the refdiff's look at it).
[[nodiscard]] u8 step_now() noexcept;
// host.rs's StepFrom::name.
[[nodiscard]] std::string_view step_from_name(list::StepFrom from) noexcept;
[[nodiscard]] StepCounts& step_counts() noexcept;
// Tests and refdiff: keep the diagnostics or not (none: LARP_DIAGNOSTICS
// decides), where the steps' lines go (null: the log), and the steps' counts
// back to nothing.
void set_diagnostics(std::optional<bool> on) noexcept;
void set_line_sink(void (*sink)(std::string_view line)) noexcept;
void reset_diagnostics() noexcept;
}  // namespace detail

// What read asks of watch.rs and titleviews.rs.
struct SafecopyHooks {
  // watch::title_memory_reading_now(at, len): true if the runtime is not
  // changing a mapping of those bytes, which then holds until
  // title_memory_read_done(at, len). Null: never had (the kernel reads,
  // counted as a changing mapping).
  bool (*title_memory_reading_now)(usize at, usize len) = nullptr;
  void (*title_memory_read_done)(usize at, usize len) = nullptr;
  // watch::read_only_why(at, len): 0 if every block is read-only by the
  // guards' hand; 1 their lock was held; 2 view memory not held read-only
  // now; 3 memory they do not keep. Null: 3.
  u8 (*read_only_why)(usize at, usize len) = nullptr;
  // titleviews::shown(at, len): views the runtime mapped show the range
  // whole. Null: false.
  bool (*titleviews_shown)(usize at, usize len) = nullptr;
  // vmcalls::timed(|| copy(dst, src, len), Vm::ReadInPlace): read's copy in
  // place, timed and counted as vmcalls times its calls (in a diagnostics
  // build). Null: the copy alone. copy_known's copy is not timed.
  bool (*vmcalls_timed_read_in_place)(bool (*copy)(u8* dst, const u8* src, usize len), u8* dst, const u8* src,
                                      usize len) = nullptr;
};
void set_safecopy_hooks(const SafecopyHooks& hooks) noexcept;
[[nodiscard]] SafecopyHooks safecopy_hooks() noexcept;

// read. `a`: install, in_committed_heap, copy (the routine: true if done),
// reading_now, read_done, shown, read_only_why.
template <class A>
[[nodiscard]] bool read_by(A& a, const u8* src, u8* dst, usize len) {
  a.install();
  const usize at = reinterpret_cast<usize>(src);
  // A heap the title committed at its reservation: nothing there is remapped
  // or guarded, and neither is asked.
  if (a.in_committed_heap(at, len)) {
    const bool done = a.copy(dst, src, len);
    step_read(done ? how::kHeaps : how::kFaulted);
    return done;
  }
  // While the runtime cannot change what the range shows; if it is changing
  // it now, the kernel reads it.
  if (!a.reading_now(at, len)) {
    not_in_place(2, len);
    step_read(how::kChanging);
    return false;
  }
  u8 taken = how::kViews;
  if (!a.shown(at, len)) {
    const u8 why = a.read_only_why(at, len);
    if (why != 0) {
      not_in_place(2 + usize{why}, len);
      step_read(how::kNotShown);
      a.read_done(at, len);
      return false;
    }
    taken = how::kGuards;
  }
  const bool done = a.copy(dst, src, len);
  step_read(done ? taken : how::kFaulted);
  a.read_done(at, len);
  return done;
}

// copy_known. `a`: install, copy.
template <class A>
[[nodiscard]] bool copy_known_by(A& a, const u8* src, u8* dst, usize len) {
  a.install();
  return a.copy(dst, src, len);
}

// Copies `len` bytes of title memory at `src` to `dst` with the routine's one
// instruction and nothing asked first; false if a page faulted (part of `dst`
// may be written). `dst` is mapped writable memory of ours of `len` bytes.
[[nodiscard]] bool copy_known(const u8* src, u8* dst, usize len) noexcept;
// Copies `len` bytes of title memory at `src` to `dst` in place; false if it
// did not (the caller then reads through the kernel).
[[nodiscard]] bool read(const u8* src, u8* dst, usize len) noexcept;

// safecopy.rs in the tables that ask it: DrawHooks::safecopy_copy_known,
// HeapfeedHooks::safecopy_copy_known, MemoryCalls safecopy_read,
// safecopy_not_in_place and safecopy_step_read. Each table read first, its
// other entries kept.
void install() noexcept;

}  // namespace larp::gpu::safecopy
