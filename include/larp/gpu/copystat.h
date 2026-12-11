// Diagnostics: where the submission copies of title memory go (which ranges,
// how often, of what memory) and what limits their rate, logged with the
// frame-rate line (port of larp-gpu copystat.rs).
//
// The Rust builds the whole module only with its `diagnostics` feature. Here
// it is built always and kept when diagnostics() (LARP_DIAGNOSTICS builds, or
// as the tests set it): with them off every call below counts and keeps
// nothing, and log() says nothing.
//
// What is here: the counters since the last line (C, add, count), the ranges
// copied whole, refreshed and compared after submissions, the waits for the
// card by what ran and the longest, the timing run's commands by what they
// ran and by where what they read lives, the bindings of the slowest
// programs (where_wanted, where_note), the frame account (list calls,
// submissions and presents by thread, the processor time), the title's fence
// events, and log(): the copies line, the recording line, the frame account,
// and their lists, with the other modules' reports in the Rust's order.
//
// The memory line (log_memory, which log() calls through its `log_memory`
// entry, by default this one): the process's and the PC's memory
// (process_memory, system_memory), what the other modules hold, the title
// textures' kinds (log_texture_kinds), with every sixth line the walk of the
// address space on a thread of its own (log_memory_map, in_memory), and our
// own allocations by size of block and our big blocks (the allocation
// counting: OWN, block_class, own, BIG_AT, BIG_BYTES, kBig, big, big_blocks,
// and Counting, the Rust's counting allocator as a wrapper of one).
//
// What log() and log_memory ask of others goes through CopystatHooks: the
// platform (the clock, the thread's id, the thread's and the process's
// processor times, the page faults, a region's memory type, the process's and
// the PC's memory, the address space and the working set; null: the real
// one), regions.rs's counts and log (by default regions::), the figures the
// memory line reads from shadow, resource, host, pipeline, descriptor and
// draw (by default resource's and pipeline's own where Neo has them), and the
// other modules' reports, each an entry named after the function it stands
// for (null: not there; a figure not there is 0).
#pragma once

#include <array>
#include <chrono>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include "larp/core/base.h"

namespace larp::gpu::copystat {

// Counters since the last line (copystat.rs's C, in its order).
enum class C : u8 {
  Submissions,
  Copies,
  CopyBytes,
  Refreshes,
  RefreshBytes,
  Skipped,
  SkippedBytes,
  Runs,
  RunUs,
  Queries,
  QueryUs,
  MoveUs,
  Unmapped,
  // Write-watch askings and their time.
  Watches,
  WatchUs,
  // Bytes of watched ranges checked, and of those found unchanged.
  Checked,
  Unchanged,
  // Copies that met an unmapped page.
  Fallbacks,
  // Writes taken by the guard on view memory.
  GuardFaults,
  // Frames presented since the last line (what the line divides by).
  Frames,
  // Calls of list methods that record into a host list, and the nanoseconds
  // they took, summed over the title's recording threads.
  RecordCalls,
  RecordNs,
  // Waiting for host pipelines being made (`pipeline::make`).
  PipelineWaitUs,
  // Dynamic descriptor slots: runs asked for, refused (no free run), and the
  // nanoseconds of the searches.
  DynamicAsked,
  DynamicRefused,
  DynamicNs,
  // Marker texts for device-removed data (`HostList::note`).
  NoteNs,
  // Ranges given to shaders (steps), their snapshots, and the bytes compared
  // after the submission.
  GpuWrites,
  SnapshotUs,
  BackCompared,
  // Reading around unmapped pages after a failed bulk read.
  SparseUs,
  // Guarding view memory (part of the write-watch askings' time).
  GuardUs,
  // Bytes copied whole because their memory is neither write-watched nor a
  // view (`Shadow::update_free`).
  WholeBytes,
  // Submissions with ranges shaders write (they need the GPU's results before
  // they return).
  BackSubmissions,
  // The title's frame waits (`frame::wait`) and the time slept in them, over
  // all its threads.
  PaceWaits,
  PaceUs,
  // After a present: until the title's first list call and until its first
  // submission; and from its last submission to its next present.
  UntilRecordUs,
  UntilSubmitUs,
  TailUs,
  // Resetting host lists (`HostList::reset`).
  ResetNs,
  // What shaders wrote: finding the 64 KiB pieces that differ, how many do,
  // and putting them into title memory.
  BackScanUs,
  BackDiffer,
  BackSyncUs,
  // Held submissions a present ran although their waits were not met.
  Forced,
  // Ranges named through unordered access views by shaders that cannot store
  // to buffers, not given to shaders as written, and their bytes.
  GpuWritesLeftOut,
  GpuWritesLeftOutBytes,
  // Waits for memory values looked at (`list::ValueWait::met`) and the
  // nanoseconds the looks took, on every thread.
  WaitChecks,
  WaitCheckNs,
  // Host lists made (`Host::new_list`: for the lists a queue holds and for the
  // parts of lists cut at waits) and the nanoseconds that took.
  HostLists,
  HostListNs,
  // Host lists that ran and were dropped, not kept for another recording
  // (`list::recycle`): ones their submission did not run, and ones over the
  // pool's count or bytes.
  HostListsNotRun,
  HostListsOver,
  // Parts of held submissions that ran while the part behind them could have
  // run with them (its waits were met already).
  PartsTogether,
  // Microseconds of the copies counted in `WholeBytes`.
  WholeUs,
  // Submissions by how long the card was waited for (under 2 ms, 2-8, 8-32,
  // longer), and the microseconds waited in each class.
  CardUnder2,
  Card2To8,
  Card8To32,
  CardOver32,
  CardUnder2Us,
  Card2To8Us,
  Card8To32Us,
  CardOver32Us,
  // Submissions that hand nothing back to the title (no range shaders write,
  // no value written when done), and the microseconds the card was waited for
  // them.
  NothingBack,
  NothingBackUs,
  // Waits for every earlier shader write recorded into host lists: for the
  // title's barrier groups, for its barriers on buffers, and the indirect
  // commands bounded (each a dispatch of ours between two such waits).
  WaitsForGroups,
  WaitsForBuffers,
  IndirectBounded,
  // Timing run: lists run and waited for on their own.
  TimedGroups,
  // Timing run: what the waits for them took past their timestamped commands
  // (µs): submission and wake-up, the list's start before its first command,
  // commands past the timestamps; the first list of a submission
  // (TimedOutsideFirstUs) also holds the card copies' list sent ahead of it.
  TimedOutsideUs,
  TimedOutsideFirstUs,
  // Timing run: commands past a list's timestamps (not timed).
  UntimedCommands,
};
inline constexpr usize kCounters = 80;  // the Rust's COUNTERS: room for every C

// The counts host.rs's profiler plots read each present (host::CopyStat of
// gpu/host_meter.h names the same, in this order).
inline constexpr std::array<C, 7> kPlotted = {C::Copies,      C::CopyBytes, C::Refreshes, C::RefreshBytes,
                                              C::RecordCalls, C::RecordNs,  C::WatchUs};

// What the timing run's commands read, as `State::placements` names it. The
// last four are the host's own buffers of programs that read title memory by
// address or pick buffers from the view heap: the directory of title memory
// by address in the PC's or the card's memory, the fault notes (PC memory),
// the element strides by heap slot in the PC's memory.
inline constexpr std::array<std::string_view, 9> kMemWords = {"pcw",    "pcb",      "mapped",    "card",      "up",
                                                              "dir-pc", "dir-card", "faults-pc", "strides-pc"};
// The words of kMemWords that a program reads in the PC's memory on its common
// path (every access, not only a miss): host copies there, and our directory
// or stride table there.
inline constexpr std::array<std::string_view, 4> kPcWords = {"pcw", "pcb", "dir-pc", "strides-pc"};
// How many of the timing run's slowest programs (by card time a frame, as the
// report ranks them) get their bindings said in the report.
inline constexpr usize kWhereCount = 24;

// Whether they are kept.
[[nodiscard]] bool diagnostics() noexcept;

void add(C c, u64 n) noexcept;
// Counter `c` since the last log() took it (for the profiler's plots).
[[nodiscard]] u64 count(C c) noexcept;

// `len` bytes at `src`, memory that is not watched, were copied whole in `us`.
void whole(usize src, usize len, u64 us);
// Whether the command whose note is `op` is one of the slowest programs of the
// last report: then the caller says what it binds (where_note), under the key
// given back.
[[nodiscard]] std::optional<std::string> where_wanted(std::string_view op);
// What a command of a slowest program binds (where_wanted).
void where_note(std::string key, std::string text);
// A command took `ms` on the card (timing run). `op` is its note: the kind and
// size first, then the pipeline in brackets, then what it binds.
void command_took(std::string_view op, f64 ms);
// The card was waited for `us` for a submission; `what` names it (asked every
// time: the waits are summed by it, and the longest since the last line is
// said).
void card_waited(u64 us, const std::function<std::string()>& what);
// `len` bytes at `src` were compared after a submission and `written` of them
// put back into title memory.
void compared(usize src, usize len, usize written);
// A copy of `len` bytes from `src` (memory type `kind`) took `us`.
void range(usize src, usize len, u64 us, u32 kind);

// A list call on this thread that began at `started` has returned.
void recorded(std::chrono::steady_clock::time_point started);
// A submission is called on this thread (before it waits for the submission
// lock).
void submission_begins();
// The submission returns; it waited `lock` microseconds for the submission
// lock, and `before` from then until its preparing began.
void submission_ends(u64 lock, u64 before);
// The title calls its present (before our own copy to the window runs).
void present_begins();
// A frame was presented.
void presented();

// The calling thread is one of ours (the relay): fence events it sets are
// counted as set by us, behind flights.
void own_thread();
// The title asked for `event` at a fence value not reached yet.
void fence_asked(usize event);
// The fence reached the value `event` waited for: it is set now.
void fence_set(usize event);

// Logs the counters per frame, and the ranges that took most bytes. The
// counters run from line to line, so they are divided by the frames presented
// since the last line, not by `frames` (the frames of the last second or more:
// a 4 s frame after an unlogged 4 s frame showed two frames' counts as one's).
void log(f64 frames);

// The timing run's commands by what they ran, as log() hands them to
// bvh::timing_line: (key, (commands, microseconds, the longest's)), most time
// first.
using CommandTimes = std::pair<std::string, std::array<u64, 3>>;

// ---- The memory line ----

// resource.rs's KINDS and SIZES, the rows of Census::by: the kinds of title
// textures by the bind flags the title gave them, and the size classes of
// host copies (resource::kKinds and kSizes with its diagnostics, PR #202).
inline constexpr std::array<std::string_view, 4> kKinds = {"depth", "render target", "unordered access only",
                                                           "none of these"};
inline constexpr std::array<std::string_view, 5> kSizes = {"under 1 MiB", "1 to 4 MiB", "4 to 16 MiB", "16 to 64 MiB",
                                                           "64 MiB and over"};

// What resource.rs's census finds, as the memory line reads it (the shape of
// resource::Census with its diagnostics, PR #202).
struct Census {
  // Title textures with a host copy the host renders to or writes and those
  // copies' bytes (colour twins included); title textures without a host copy
  // and the bytes of title memory they are; host copies of textures the title
  // fills and their bytes; of all title textures, the placed ones with a host
  // copy; the bytes of the colour twins alone; and, of the host copies of
  // placed textures the title fills, the bytes of those whose title memory is
  // not mapped any more and of those a descriptor slot still shows.
  std::array<u64, 10> counts{};
  // Title textures with a host copy, by where the title's object lies (0: in
  // the alias pool's reservation; 1: elsewhere), by kKinds and by the kSizes
  // of the host copy: how many, and the host copies' bytes.
  std::array<std::array<std::array<std::array<u64, 2>, kSizes.size()>, kKinds.size()>, 2> by{};
  // Title textures with no host copy yet, by the same place: how many, and the
  // bytes of title memory they are.
  std::array<std::array<u64, 2>, 2> unmade{};
  // The largest host copies, largest first: their bytes and what they are.
  std::vector<std::pair<u64, std::string>> largest;
  // Depth textures' twins: colour twins, depth plane twins and through
  // buffers, how many and their bytes (0 to 5); the colour and plane twins
  // ever asked for (6 to 9); the depth textures none of whose twins was ever
  // asked for, and the bytes of all their twins and through buffers (10, 11).
  std::array<u64, 12> twins{};
  // The textures with a host copy whose object lies in the alias pool: their
  // title memory (start, end) and their host copies' bytes.
  std::vector<std::tuple<usize, usize, u64>> in_pool;
  // Every texture whose object lies in the alias pool: its title memory
  // (start, end), its host copy's bytes (0: none yet) and its kind.
  std::vector<std::tuple<usize, usize, u64, usize>> pool_all;
};

// A region of the address space as VirtualQuery says it: the allocation it
// belongs to, its start and bytes, its state (MEM_COMMIT, MEM_RESERVE,
// MEM_FREE), type (MEM_IMAGE, MEM_MAPPED, MEM_PRIVATE) and protection.
struct MemoryRegion {
  usize allocation_base = 0;
  usize base = 0;
  usize size = 0;
  u32 state = 0;
  u32 type = 0;
  u32 protect = 0;
};

// Logs where the memory is: the process and the PC, then what the layer holds
// by kind (alive now), then the host buffers made since the start; with every
// sixth line, the walk of the address space (on a thread of its own). log()
// calls it through its `log_memory` entry.
void log_memory();

// ---- The allocation counting ----

// Blocks of this many bytes or more are said one by one (the memory line's
// "our own blocks of 32 MB and more").
inline constexpr usize kBig = usize{32} << 20;

// An allocation's size and alignment (the Rust's Layout).
struct Layout {
  usize size = 0;
  usize align = 1;
};

namespace detail {
// A block of `size` bytes was made (or released): counted in its class of
// size (OWN).
void own(usize size, bool made) noexcept;
// A block of kBig bytes or more was made at `at`, or released there (BIG_AT,
// BIG_BYTES; 64 entries, a block that finds none free is not said).
void big(const void* at, usize size, bool made) noexcept;
}  // namespace detail

// The Rust's Counting: an allocator with every block counted beside it (OWN,
// big), the inner allocator `A` asked unchanged. `A` has what is called of it:
// alloc(Layout), alloc_zeroed(Layout), dealloc(void*, Layout),
// realloc(void*, Layout, usize). The Rust makes it the larp binary's global
// allocator around mimalloc in diagnostics builds; here nothing installs it:
// a LARP_DIAGNOSTICS build's operator new and delete would call it (see
// design/GPU-PORT-ORDER.md). It counts whenever it is called, diagnostics() or
// not: a block counted made must be counted released.
template <class A>
struct Counting {
  A inner;

  void* alloc(Layout layout) {
    void* at = inner.alloc(layout);
    if (at != nullptr) {
      detail::own(layout.size, true);
      detail::big(at, layout.size, true);
    }
    return at;
  }

  void* alloc_zeroed(Layout layout) {
    void* at = inner.alloc_zeroed(layout);
    if (at != nullptr) {
      detail::own(layout.size, true);
      detail::big(at, layout.size, true);
    }
    return at;
  }

  void dealloc(void* at, Layout layout) {
    detail::own(layout.size, false);
    detail::big(at, layout.size, false);
    inner.dealloc(at, layout);
  }

  void* realloc(void* at, Layout layout, usize size) {
    // The old block's entry goes while `at` is still ours: once the inner
    // realloc moves the block, another thread may be given `at` and record its
    // own block there.
    detail::big(at, layout.size, false);
    void* moved = inner.realloc(at, layout, size);
    if (moved == nullptr) {
      detail::big(at, layout.size, true);
    } else {
      detail::own(layout.size, false);
      detail::own(size, true);
      detail::big(moved, size, true);
    }
    return moved;
  }
};

struct CopystatHooks {
  // ---- The platform (null: the real one) ----
  // A monotonic clock in nanoseconds, the one `recorded`'s time points are of
  // (the Rust's Instant): steady_clock.
  i64 (*now_ns)() = nullptr;
  // GetCurrentThreadId.
  u32 (*thread_id)() = nullptr;
  // GetThreadTimes of the calling thread and GetProcessTimes: user, kernel, in
  // 100 ns units (the FILETIMEs).
  std::array<u64, 2> (*thread_times)() = nullptr;
  std::array<u64, 2> (*process_times)() = nullptr;
  // K32GetProcessMemoryInfo's PageFaultCount.
  u64 (*page_faults)() = nullptr;
  // VirtualQuery's Type of the region at `at` (0 when the query fails).
  u32 (*memory_type)(usize at) = nullptr;
  // The memory line's: the process's memory in bytes, in physical memory and
  // committed (K32GetProcessMemoryInfo's WorkingSetSize and PagefileUsage);
  // the PC's, physical memory free and what is left to commit
  // (GlobalMemoryStatusEx's ullAvailPhys and ullAvailPageFile).
  std::array<u64, 2> (*process_memory)() = nullptr;
  std::array<u64, 2> (*system_memory)() = nullptr;
  // The walk's: VirtualQuery of the region at `at` (false: the query failed),
  // and K32QueryWorkingSetEx of the pages in `asked` (address, answer: bit 0
  // of the answer, the page is in the process's memory; false: it failed).
  bool (*query_region)(usize at, MemoryRegion& out) = nullptr;
  bool (*query_working_set)(std::span<std::array<usize, 2>> asked) = nullptr;

  // ---- Other modules (null: not there) ----
  // regions.rs's counts of a range refreshed and compared, and its log (by
  // default regions::refreshed, compared and log).
  void (*regions_refreshed)(usize src, usize len, u64 us) = nullptr;
  void (*regions_compared)(usize src, usize len, usize written) = nullptr;
  void (*regions_log)(f64 frames) = nullptr;
  // bvh::timing_line: the timing run's commands, most time first.
  void (*bvh_timing_line)(std::span<const CommandTimes> by, f64 frames) = nullptr;
  // The reports log() calls, in its order: these after the waits' lines,
  void (*draw_window_report)(f64 frames) = nullptr;
  void (*barriers_stats_report)(f64 frames) = nullptr;
  void (*passes_report)(f64 frames) = nullptr;
  void (*rootsize_report)(f64 frames) = nullptr;
  void (*pipeline_blobs_report)() = nullptr;
  void (*pipeline_live_quads_report)() = nullptr;
  void (*draw_input_report)(f64 frames) = nullptr;
  void (*shadow_kept_report)(f64 frames) = nullptr;
  void (*heapfeed_report)(f64 frames) = nullptr;
  void (*pipeline_lane_reads_report)() = nullptr;
  void (*pipeline_lds_meetings_report)() = nullptr;
  void (*shader_replace_report)() = nullptr;
  void (*writers_report)() = nullptr;
  void (*vmcalls_report)(f64 frames) = nullptr;
  void (*pieces_report)(f64 frames) = nullptr;
  void (*bvh_report)(f64 frames) = nullptr;
  void (*dlss_report)(f64 frames) = nullptr;
  void (*sharpen_report)(f64 frames) = nullptr;
  void (*dlssfg_report)(f64 frames) = nullptr;
  void (*slfg_line)(f64 frames) = nullptr;
  void (*rt_report)(f64 frames) = nullptr;
  void (*loopreport_report)() = nullptr;
  void (*query_report)(f64 frames) = nullptr;
  void (*texevents_report)(f64 frames) = nullptr;
  void (*formatviews_report)(f64 frames) = nullptr;
  void (*halves_report)(f64 frames) = nullptr;
  void (*copyback_report)(f64 frames) = nullptr;
  // copystat's own memory line (by default log_memory), between the threads'
  // lines and the refreshed ranges;
  void (*log_memory)() = nullptr;
  // and these after regions_log, last.
  void (*finals_report)(f64 frames) = nullptr;
  void (*shadow_padded_report)(f64 frames) = nullptr;
  void (*askwhy_report)(f64 frames) = nullptr;

  // ---- What the memory line reads (null: not there, its figures 0) ----
  // shadow::memory: host copies alive and their bytes, of them the windows
  // outside buffers and their bytes, the snapshot buffers kept and the bytes
  // they reserve; shadow::windows: windows let go since the start and their
  // bytes, and the bytes of the windows alive between the lowest and highest
  // address asked for in each; shadow::window_use: the bytes of the windows'
  // pages ever copied, the windows a slot shows and their bytes, those a list
  // or the pass over the heap holds and their bytes, those asked for without a
  // length and their bytes; shadow::window_cover: the bytes of title memory
  // the windows lie over.
  std::array<u64, 6> (*shadow_memory)() = nullptr;
  std::array<u64, 3> (*shadow_windows)() = nullptr;
  std::array<u64, 7> (*shadow_window_use)() = nullptr;
  u64 (*shadow_window_cover)() = nullptr;
  // resource::HOST_TEXTURES (host textures alive and their bytes),
  // COPIES_MADE, placed_textures (by default resource's own), and the
  // diagnostics' census and placed_filler_twins (PR #202).
  std::array<u64, 2> (*resource_host_textures)() = nullptr;
  u64 (*resource_copies_made)() = nullptr;
  u64 (*resource_placed_textures)() = nullptr;
  Census (*resource_census)() = nullptr;
  u64 (*resource_placed_filler_twins)() = nullptr;
  // host::MADE (upload, shared and card buffers made: count, bytes), ALIVE
  // (host lists; scratch chunks and bytes, of them spare, taken from the
  // spare; other upload buffers and bytes) and LISTS (lists made, preludes,
  // the private bytes' growth while lists were made, lists never reset).
  std::array<u64, 6> (*host_made)() = nullptr;
  std::array<u64, 8> (*host_alive)() = nullptr;
  std::array<u64, 4> (*host_lists)() = nullptr;
  // The host's Host::video_memory (the card's budget and use, then the PC's
  // memory shared with it; the Rust's none: 0s) and log_video_memory.
  std::array<u64, 4> (*host_video_memory)() = nullptr;
  void (*host_log_video_memory)(std::string_view when) = nullptr;
  // pipeline::kept (by default pipeline's own): shader containers and their
  // bytes, translations and their bytes.
  std::array<u64, 4> (*pipeline_kept)() = nullptr;
  // descriptor::views_kept, draw::HEAP_VIEWS_ELSEWHERE.
  std::array<u64, 8> (*descriptor_views_kept)() = nullptr;
  u64 (*draw_heap_views_elsewhere)() = nullptr;
  // What the memory line calls after the textures' kinds: regions::log_pool
  // with the census's in_pool and pool_all (PR #207), and poolheap::report.
  void (*regions_log_pool)(std::span<const std::tuple<usize, usize, u64>> textures,
                           std::span<const std::tuple<usize, usize, u64, usize>> all) = nullptr;
  void (*poolheap_report)() = nullptr;
};
// Replaces the hooks (the default table: the platform's, regions' refreshed,
// compared and log, log_memory, and resource's and pipeline's figures).
void set_copystat_hooks(const CopystatHooks& hooks) noexcept;
[[nodiscard]] CopystatHooks copystat_hooks() noexcept;

namespace detail {
// What a command's note is summed under: its pipeline (`[compute ...]`,
// `[mesh ..., pixel ...]`) with the command's first word, or without a
// pipeline its first two words.
[[nodiscard]] std::string command_key(std::string_view op);
// The real platform calls (copystat_win.cpp).
[[nodiscard]] i64 platform_now_ns() noexcept;
[[nodiscard]] u32 platform_thread_id() noexcept;
[[nodiscard]] std::array<u64, 2> platform_thread_times() noexcept;
[[nodiscard]] std::array<u64, 2> platform_process_times() noexcept;
[[nodiscard]] u64 platform_page_faults() noexcept;
[[nodiscard]] u32 platform_memory_type(usize at) noexcept;
[[nodiscard]] std::array<u64, 2> platform_process_memory() noexcept;
[[nodiscard]] std::array<u64, 2> platform_system_memory() noexcept;
[[nodiscard]] bool platform_query_region(usize at, MemoryRegion& out) noexcept;
[[nodiscard]] bool platform_query_working_set(std::span<std::array<usize, 2>> asked) noexcept;
// The class of OWN a block of `size` bytes counts in (under 4 KiB, to 64 KiB,
// to 1 MiB, larger).
[[nodiscard]] usize block_class(usize size) noexcept;
// OWN: our own allocations alive by class, bytes (0 to 3) then blocks (4 to 7).
[[nodiscard]] std::array<u64, 8> own_counts() noexcept;
// The big blocks' entries at `at`, in bytes (tests).
[[nodiscard]] std::vector<u64> big_at(const void* at);
// Empties the big blocks' entries at the addresses given (tests: theirs only).
void clear_big(std::span<const usize> at) noexcept;
// The sizes of our own big blocks alive, largest first, in MB ("none").
[[nodiscard]] std::string big_blocks();
// The walk of the address space and its two lines, on the calling thread
// (log_memory runs it on a thread of its own with every sixth line), and
// whether that thread is walking now.
void log_memory_map();
[[nodiscard]] bool memory_map_walking() noexcept;
// Tests and refdiff: keep the diagnostics or not (none: LARP_DIAGNOSTICS
// decides), where the lines go (null: the log, at debug), and everything back
// to the start (the clock's epoch, the calling thread's own state and the
// memory lines' count included; a walk of the address space under way is
// waited for; the allocation counts stay, as they count blocks still alive).
void set_diagnostics(std::optional<bool> on) noexcept;
void set_line_sink(void (*sink)(std::string_view line)) noexcept;
void reset_diagnostics();
}  // namespace detail

}  // namespace larp::gpu::copystat
