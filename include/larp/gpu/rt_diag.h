// rt.rs's diagnostics (port of larp-gpu rt.rs at 06c7b857, its `diagnostics` feature): the report's lines (report:
// what the hooks built, refused and bound, the positions, the prebuilt structures, the transforms, the heap slots,
// the title's calls and prebuilds, its structure memory, the reserved buffers, the opaque bits of rehydrated leaves,
// the query programs and their sites), Refusal's names, and the structure checks: the committed hits' samples of
// the sites with a candidate body, each with the instance it names found among the kept top-level builds and its
// triangle read again from title memory and intersected on the CPU (samples, find, check, triangle, packed,
// position, quantised). Beside them the records they read: how each bottom level was last made (MADE), the last
// builds' instance descriptions of each top level (TOPS), the structures ended with their memory (ENDED), the top
// level last bound to each structure view (BOUND_TOPS), the counts of programs outside the site table (DECLARED)
// and of programs that walk unbuilt structures (UNBUILT), the leaves' opaque bits (leaf_flags) and the transforms'
// check (transforms_checked).
//
// Built always and kept when diagnostics(): in LARP_DIAGNOSTICS builds, or as the tests set it. The release code
// feeds them where main has it (rt_map's put, ended and released; rt_show's count, structure and walks_unbuilt;
// rt_jobs' job, geometry, rehydrated, copied and place_transforms); built() and count_instances() are for rt-7's
// record, not ported yet (nothing calls them until it is). What they ask outside rt.rs (title memory read for the
// report, regions' taken buffers, bvh's hooked and its failed allocations, sparse's counts, the site table) is a
// `DiagCalls` entry; real_diag_calls() (rt_diag_win.cpp) are the real ones (alloc_failures, bvh's diagnostics, stays
// null: not known). The report's caller (copystat.rs's report) is not ported.
#pragma once

#include <array>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "larp/core/base.h"
#include "larp/gpu/rt.h"
#include "larp/gpu/rt_jobs.h"
#include "larp/gpu/sparse.h"
#include "larp/shader/emit/sites.h"

namespace larp::gpu::rt::diag {

// Whether they are kept.
[[nodiscard]] bool diagnostics() noexcept;

// Refusal::name: what the report calls a refusal.
[[nodiscard]] std::string_view name(Refusal r) noexcept;

// ---- the records ----

// rt-7's record: a top level built (its instance descriptions as the call read them, the last kKeptBuilds kept), or
// a bottom level built, updated or rehydrated (how, and its geometries as the host built them).
inline constexpr usize kKeptBuilds = 192;
void built(const Job& job, bool rehydrate, bool updating);
// A copy recorded at `dest` from `source`: a top level's kept builds, a bottom level's geometries, copied.
void copied(bool top, u64 dest, u64 source);
// The structure at `at` ended: its records go.
void ended(u64 at);
// The structure at `at` ended with the streamed memory it lies in; a structure was mapped at `at` again.
void ended_with_memory(u64 at);
void put(u64 at);
// The structure view `view` of program `program` (its place in the site table) was bound to the top level at
// `title`.
void bound(usize program, u32 view, u64 title);
// rt_show's count of a program outside the site table (`what` below 3), by hash.
void declared(std::string_view hash, usize what);
// rt_show's walks_unbuilt: a dispatch of the program, by hash.
void unbuilt(std::string_view hash);
// The instance descriptions of a top-level build's call (`count` of them at `at`, at most 65536) as read for the
// report; none where they cannot be read.
[[nodiscard]] std::vector<std::array<u32, 16>> described(u64 at, u32 count);
// rt-7's instance pass: the instances of a top-level build (as the call read them) whose bottom level has a copy, and
// those whose bottom level has a host structure without one (POS kXWith, kXWithout), by the pass's table of (title,
// host) pairs sorted by title address and the copies' offsets beside it; those that name no host structure at an
// address whose structure ended with its memory (C kCNamedEnded).
void count_instances(std::span<const std::array<u32, 16>> described, std::span<const u64> table,
                     std::span<const u32> offsets);
// Counts the opaque bits of the leaves of the dehydrated source of the rehydrate description at `desc` (the `i`th of
// its call; `cpu` the call's array of header CPU addresses, or 0) against `job`'s geometries' flags.
void leaf_flags(const Job& job, u64 desc, u64 cpu, u64 i);
// At the submission of a list a call's builds were recorded on: the title's 48 bytes at each transform's address
// against those read at the call.
void transforms_checked(std::span<const std::pair<u64, std::array<u32, 12>>> kept);

// The report's lines, per frame over `frames` frames (the counts since the last report are taken).
void report(f64 frames);

// ---- calls ----

// sparse.rs's counts of a class (sparse's diagnostics): the tier, the reserved buffers alive, their bytes reserved
// and with memory, chunks mapped, buffers made whole, spans refused, and the chunks mapped and unmapped since the last
// ask.
struct SparseCounts {
  i64 tier = 0;
  u64 buffers = 0;
  u64 reserved = 0;
  u64 held = 0;
  u64 mapped = 0;
  u64 whole = 0;
  u64 refused = 0;
  u64 maps = 0;
  u64 unmaps = 0;
};

struct DiagCalls {
  // host::read_title: title memory at `at` into `dst`, no read inside a buffer the card owns counted; false if not
  // readable.
  bool (*read_title)(u64 at, std::span<u8> dst) = nullptr;
  // regions::touches_taken(at, len).
  bool (*touches_taken)(u64 at, u64 len) = nullptr;
  // bvh::hooked().
  bool (*hooked)() = nullptr;
  // bvh::alloc_failures() (bvh's diagnostics; null: not known for this build).
  std::optional<u64> (*alloc_failures)() = nullptr;
  // sparse::counts(class).
  SparseCounts (*sparse_counts)(sparse::Class c) = nullptr;
  // larp_shader::emit::sites: program_hash(k), sites_listed(), counter_site(n), has_body(n), view_slot(n).
  std::optional<u64> (*program_hash)(usize k) = nullptr;
  usize (*sites_listed)() = nullptr;
  std::optional<shader::emit::sites::CounterSite> (*counter_site)(usize n) = nullptr;
  bool (*has_body)(usize n) = nullptr;
  std::optional<u32> (*view_slot)(u32 n) = nullptr;
};
[[nodiscard]] const DiagCalls& diag_calls() noexcept;
void set_diag_calls(const DiagCalls& calls) noexcept;
// The real calls (rt_diag_win.cpp).
[[nodiscard]] DiagCalls real_diag_calls() noexcept;

namespace detail {
// Tests and refdiff: keep the diagnostics or not (none: LARP_DIAGNOSTICS decides), where the lines go (null: the
// log, at the Rust's level), and the records and counts of this file back to the start.
void set_diagnostics(std::optional<bool> on) noexcept;
void set_line_sink(void (*sink)(std::string_view line)) noexcept;
void reset_diagnostics();
// What the records hold now: MADE's bottom levels, TOPS' top levels, ENDED's addresses, BOUND_TOPS' views,
// DECLARED's and UNBUILT's programs, LEAVES since the start (structures read).
struct Sizes {
  usize made = 0;
  usize tops = 0;
  usize ended = 0;
  usize bound = 0;
  usize declared = 0;
  usize unbuilt = 0;
  u64 leaves_read = 0;
};
[[nodiscard]] Sizes sizes();
// Rust's Display of an f32 (the shortest digits that read back, never an exponent).
[[nodiscard]] std::string display(f32 v);
}  // namespace detail

}  // namespace larp::gpu::rt::diag
