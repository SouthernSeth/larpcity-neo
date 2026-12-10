// larp-gpu vmcalls.rs (and lib.rs's mapping_call, mapping_call_of,
// mapping_note, mapping_change, MappingOrigin): our calls into the system's
// virtual-memory functions (the write watch, protection changes, queries,
// reads and writes of our own process, the runtime's changes of mapping) and
// the phases of a submission they are made in, counted for the frame report.
//
// Under Wine every one of these calls takes the process's one lock over its
// memory map, which the title's changes of mapping hold across their
// wineserver requests: what a submission costs is then the number of such
// calls rather than the bytes copied. The counters say how much of each phase
// of a submission is spent in those calls, and how many there are.
//
// As in the Rust, only diagnostics builds count (LARP_DIAGNOSTICS here, the
// Rust's `diagnostics` feature): elsewhere `timed` is the call alone and the
// phases, notes and report are nothing. The counting itself is in `detail`,
// built in every build so that tests and refdiff can drive it.
//
// What the report asks of `watch` (its own call counts, `watch::calls::report`,
// printed first) goes through VmcallsHooks until watch.rs is ported.
#pragma once

#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "larp/core/base.h"

namespace larp::gpu::vmcalls {

#if defined(LARP_DIAGNOSTICS)
inline constexpr bool kCounting = true;
#else
inline constexpr bool kCounting = false;
#endif

// The calls counted.
enum class Vm : u8 {
  Watch,        // GetWriteWatch that answered (with or without reset)
  WatchFailed,  // GetWriteWatch that failed: not write-watched memory of one reservation
  Protect,      // VirtualProtect (guarding, opening)
  Query,        // VirtualQuery
  Read,         // ReadProcessMemory of our own process
  Write,        // NtWriteVirtualMemory / WriteProcessMemory
  Map,          // the runtime mapping a view into a placeholder (hle xmem)
  Unmap,        // the runtime taking a view away (back to a placeholder)
  Split,        // splitting a placeholder around a view's range, that succeeded
  SplitFailed,  // a split that failed (one placeholder already, or over several)
  ReadInPlace,  // a read of title memory in place (safecopy): no call, counted beside the reads it spares
};
inline constexpr usize kKinds = 11;

// Where a call is made: the phase of a submission on the submitting thread,
// or anything else (Outside, where a thread stands at first).
enum class Phase : u8 {
  Outside,       // not in a submission
  Begin,         // a submission before its preparing: flights settled, the sweep, slots made
  AskOnce,       // the one write-watch asking for the submission (watch::ask_once)
  Refresh,       // the lists' deferred steps and the refreshes of host copies
  Snapshot,      // snapshots of ranges shaders may write
  CardBefore,    // sending changed ranges of card copies up, and settles for it
  Card,          // waiting for the card
  Back,          // copying back what shaders wrote, read backs, bottom-of-pipe writes
  HeapPass,      // the pass over the view heap's buffers and textures (a recording thread)
  RelayWait,     // a submission waiting for the relay thread to land what is in the air
  RelayLand,     // the relay thread landing flights
  RefreshOne,    // in Refresh: one copy refreshed before shader-written ranges of it are declared
  RefreshSmall,  // in Refresh: flushes of fewer than four copies' refreshes
  RefreshWide,   // in Refresh: flushes spread over the kept threads (wall time)
  Steps,         // in Refresh: steps of ours, the title's buffer copies and fills on the CPU
  Declare,       // in Snapshot: ranges declared written by shaders
};
inline constexpr usize kPhases = 16;

// How many return addresses of the title's direct XMemMapPhysicalPages calls
// are counted apart; the others are counted together.
inline constexpr usize kCallers = 4;

// lib.rs's MappingOrigin: where a change of title memory's mapping comes from.
// XMemMapPhysicalPages called by XMemMapPhysicalPagesScatter page by page
// (`title` false), or by the title returning to `at`, its image at `image`
// (0 unknown).
struct MappingOrigin {
  bool title = false;
  uptr at = 0;
  uptr image = 0;
  [[nodiscard]] static constexpr MappingOrigin scatter() noexcept { return {}; }
  [[nodiscard]] static constexpr MappingOrigin from_title(uptr at, uptr image) noexcept { return {true, at, image}; }
};

struct VmcallsHooks {
  void (*watch_calls_report)(f64 frames) = nullptr;  // larp_gpu::watch::calls::report
};
void set_vmcalls_hooks(const VmcallsHooks& hooks) noexcept;

// The phase entered by `enter`; the one before it again when it ends.
class Entered {
 public:
  Entered() noexcept = default;
  explicit Entered(u8 was) noexcept : was_(was), live_(true) {}
  Entered(Entered&& o) noexcept : was_(o.was_), live_(std::exchange(o.live_, false)) {}
  Entered& operator=(Entered&&) = delete;
  Entered(const Entered&) = delete;
  Entered& operator=(const Entered&) = delete;
  ~Entered();

 private:
  u8 was_ = 0;
  bool live_ = false;
};

// Counts a view mapped or unmapped by the runtime, and the time of our
// bookkeeping for it until it ends.
class Remapped {
 public:
  Remapped() noexcept = default;
  explicit Remapped(u64 started_ns) noexcept : started_(started_ns), live_(true) {}
  Remapped(Remapped&& o) noexcept : started_(o.started_), live_(std::exchange(o.live_, false)) {}
  Remapped& operator=(Remapped&&) = delete;
  Remapped(const Remapped&) = delete;
  Remapped& operator=(const Remapped&) = delete;
  ~Remapped();

 private:
  u64 started_ = 0;
  bool live_ = false;
};

namespace detail {

// The clock the counts are taken by, in nanoseconds (a steady clock; tests
// put in their own, nullptr puts the steady clock back).
using Clock = u64 (*)() noexcept;
void set_clock(Clock clock) noexcept;
[[nodiscard]] u64 now_ns() noexcept;

// timed's bookkeeping: a call of `kind` that took `ns`, in the thread's phase.
void count(Vm kind, u64 ns) noexcept;
// The thread goes to phase `p`; the wall time of the phase it was in is added
// to that phase (never to Outside). Returns the phase it was in.
u8 switch_to(u8 p) noexcept;
void count_spared() noexcept;
[[nodiscard]] Remapped count_remapped(usize len) noexcept;
void count_mapping_note(usize what, u64 n) noexcept;
void count_mapping_change(MappingOrigin origin, bool map, u64 pages) noexcept;
void count_aliases_released(usize opened) noexcept;

// `timed`, `enter` and `set` as a diagnostics build makes them, in any build.
template <class F, class K>
decltype(auto) timed(F&& f, K&& kind) {
  using T = std::invoke_result_t<F&>;
  const u64 started = now_ns();
  // The time is taken before `kind` runs, as the Rust takes it.
  if constexpr (std::is_void_v<T>) {
    f();
    const u64 ns = now_ns() - started;
    count(kind(), ns);
  } else {
    T r = f();
    const u64 ns = now_ns() - started;
    count(kind(std::as_const(r)), ns);
    return r;
  }
}
[[nodiscard]] inline Entered enter(Phase p) noexcept { return Entered(switch_to(static_cast<u8>(p))); }
inline void set(Phase p) noexcept { switch_to(static_cast<u8>(p)); }

// The report's lines, the counts since the last report taken (zeroed) as
// vmcalls.rs's `report` takes them; per frame over `frames`. The
// `watch::calls::report` hook is called first.
[[nodiscard]] std::vector<std::string> report_lines(f64 frames);

}  // namespace detail

// `f`, a call of kind `kind(result)` (`kind()` for a void call), timed and
// counted in the thread's phase in diagnostics builds.
template <class F, class K>
decltype(auto) timed(F&& f, K&& kind) {
  if constexpr (kCounting)
    return detail::timed(std::forward<F>(f), std::forward<K>(kind));
  else
    return f();
}

// A write-watch asking was not made: the memory is a known view
// (watch::known_view).
inline void spared() noexcept {
  if constexpr (kCounting) detail::count_spared();
}

// The submitting thread enters phase `p` until the result ends.
[[nodiscard]] inline Entered enter(Phase p) noexcept {
  if constexpr (kCounting)
    return detail::enter(p);
  else
    return Entered{};
}

// The submitting thread goes on to phase `p` (in place of the one it is in).
inline void set(Phase p) noexcept {
  if constexpr (kCounting) detail::set(p);
}

// A view of `len` bytes mapped or unmapped by the runtime
// (watch::title_memory_remapped), and our bookkeeping's time for it.
[[nodiscard]] inline Remapped remapped(usize len) noexcept {
  if constexpr (kCounting)
    return detail::count_remapped(len);
  else
    return Remapped{};
}

// In watch::title_memory_remapped: a guarded block's aliases released,
// `opened` of them given write access back.
inline void aliases_released(usize opened) noexcept {
  if constexpr (kCounting) detail::count_aliases_released(opened);
}

// lib.rs mapping_note, for the runtime's changes of mapping: counts `n` under
// `what` (0 scattered mappings, 1 their pages, 2 their runs of addresses that
// follow one another, 3 pages mapped where they are shown already, 4
// placeholder splits not made as the range was known to be one placeholder,
// 5 of those mappings failing all the same).
inline void mapping_note(usize what, u64 n) noexcept {
  if constexpr (kCounting) detail::count_mapping_note(what, n);
}

// lib.rs mapping_change: one change of title memory's mapping from `origin`,
// mapping (`map`) or clearing `pages` pages.
inline void mapping_change(MappingOrigin origin, bool map, u64 pages) noexcept {
  if constexpr (kCounting) detail::count_mapping_change(origin, map, pages);
}

// lib.rs mapping_call: `f`, a call that maps (`unmap` false) or takes away
// (true) a view of title memory, timed with our own memory-map calls. (The
// Rust's profiler zone around it is not here: Tracy is not vendored.)
template <class F>
decltype(auto) mapping_call(bool unmap, F&& f) {
  if constexpr (std::is_void_v<std::invoke_result_t<F&>>)
    return timed(std::forward<F>(f), [unmap] { return unmap ? Vm::Unmap : Vm::Map; });
  else
    return timed(std::forward<F>(f), [unmap](const auto&) { return unmap ? Vm::Unmap : Vm::Map; });
}

// lib.rs mapping_call_of with MappingCall::Split (its one kind): `f` splits a
// placeholder around a range before mapping a view there, or joins the
// placeholders a range lies over; `ok(result)` says whether it did (a split
// that failed is counted apart).
template <class F, class Ok>
decltype(auto) mapping_call_split(F&& f, Ok&& ok) {
  return timed(std::forward<F>(f), [&ok](const auto& r) { return ok(r) ? Vm::Split : Vm::SplitFailed; });
}

// The report, with the watch's call counts (the hook) first: nothing outside
// diagnostics builds.
void report(f64 frames);

}  // namespace larp::gpu::vmcalls
