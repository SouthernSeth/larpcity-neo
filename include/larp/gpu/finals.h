// Final ranges of title memory (finals.rs): bytes the title said, through
// one of its own calls, it will not write until a later call of its own says
// otherwise. Host copies take them once per generation and then neither ask
// the write watch or the guards about them nor copy them again.
//
// Each class of final range has its own title events (the front end's
// detours); the mechanism is this one:
//
// - Class::Streamed (gpu/streamed.h): a streamed resource's physical chunks,
//   from their placement to their release.
// - Class::WcHeap (wcheap): a buffer of the title's write-combined heap, from
//   the end of a write lock (or its creation with initial data) to the next
//   lock, its release, or a fresh allocation over it.
//
// A final range has a generation no other range has had. A new event over a
// final range replaces it; the class's own ends end it. A host copy of title
// memory takes the bytes of a final range from title memory once per
// generation (refresh). The layer's own writes into title memory end what is
// final there before they are made (written).
//
// The release's diagnostics builds count all of it and check the title's
// statement (finals.rs's `view_bound`, `Reader`, `reading`, `read`, `counts`,
// `check`, `report`): here built always and kept when `diagnostics()` (in
// LARP_DIAGNOSTICS builds, or as the tests set it). What they ask of
// writers.rs, host.rs, frame.rs and wcheap.rs goes through `FinalsDiagHooks`.
#pragma once

#include <array>
#include <atomic>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

#include "larp/core/base.h"

namespace larp::gpu::finals {

// The classes of final ranges.
enum class Class : u8 {
  // A streamed resource's physical chunk (gpu/streamed.h).
  Streamed = 0,
  // A buffer of the write-combined heap.
  WcHeap = 1,
};

inline constexpr usize kClasses = 2;

// The title's frames above an event, nearest first (writers.rs's DEPTH).
using Chain = std::array<u64, 6>;

// Diagnostics: a final range's checksum and what the check did with it.
struct CheckState {
  std::mutex lock;
  // Taken at the range's first copy: none not yet, an empty one its bytes
  // could not be read.
  std::optional<std::optional<u64>> sum;
  // The frame (plus one) it was last checksummed again in.
  std::atomic<u64> frame{0};
  // Its difference was said.
  std::atomic<bool> said{false};
};

// A final range: title addresses [start, end) (for a streamed chunk the
// address the GPU is given).
struct Final {
  usize start = 0;
  usize end = 0;
  // No other range has had it.
  u64 generation = 0;
  Class cls = Class::Streamed;
  // Where the class's title calls name it: a streamed chunk's address in
  // window A; a write-combined buffer's memory (its allocation, which a
  // release names).
  usize origin = 0;
  // Diagnostics: which title event made it final, the title's frames above
  // that event (with the class's check switch), and the check's state (none
  // outside diagnostics).
  const char* how = "";
  Chain chain{};
  std::shared_ptr<CheckState> check;
};
using FinalRef = std::shared_ptr<const Final>;
using Range = std::pair<usize, usize>;

// Why final ranges stopped being final.
enum class Ended : u8 {
  // An event of the title's over them.
  Replaced,
  // The stream's free of a single chunk.
  Released,
  // A map's release: a tiny chunk, or a map going back whole.
  ReleasedInMap,
  // A write of ours that puts what shaders wrote back into title memory.
  CopiedBack,
  // Any other write of ours: a storage read, a title copy carried out in
  // title memory.
  Written,
  // A write lock of the title's opened over them.
  LockOpened,
  // The buffer's memory went back to the heap.
  BufferReleased,
  // A buffer's fresh allocation over them.
  Allocated,
};

// Whether [from, to) may share a byte with a final range. No lock.
[[nodiscard]] bool touches(usize from, usize to) noexcept;
// Whether the byte at `at` lies in a final range of `cls`.
[[nodiscard]] bool in_class(Class cls, usize at);
// Ends the final ranges sharing a byte with [from, to); the write lock only
// if there are any.
void end(usize from, usize to, Ended why);
// Ends the final ranges of `cls` whose origin is `origin`, from `origin` on
// in address order (a buffer's: they lie in its allocation, which starts at
// its origin and holds no other buffer's).
void end_origin(Class cls, usize origin, Ended why);
// [start, end) is final from now on, of `cls`, with a new generation, in
// place of any final range it overlaps. `how` names the title event. Returns
// the range's generation.
u64 make(Class cls, usize start, usize end, usize origin, const char* how);
// A write of ours into title memory [at, at + len) is about to be made;
// `copy_back`: it puts what shaders wrote back. What is final there stops
// being so. Addresses in the streaming pager's window A are found at their
// window-B address too.
void written(usize at, usize len, bool copy_back);
// The runtime changed what title memory [at, at + len) shows: nothing final
// changes (the pager unmaps a chunk's pages only after its release, and the
// runtime's own remapping maps the same pages again).
void remapped(usize at, usize len) noexcept;

// What a host copy holds of final ranges: per range (by start), its
// generation and the parts of it copied at that generation, in order and
// apart.
class Held {
 public:
  using Map = std::map<usize, std::pair<u64, std::vector<Range>>>;
  // [a, b) of `f` is in the copy now, at `f`'s generation.
  void mark(const Final& f, usize a, usize b);
  mutable std::mutex lock;
  Map map;
};

// Which reader brings a host copy up to date (refresh).
enum class Path : u8 {
  // A refresh of a buffer's host copy at submission.
  Refresh,
  // A root view taken by the engine's size.
  BySize,
};

// ---- Diagnostics ----

// What the diagnostics ask of modules not here; null: not there.
struct FinalsDiagHooks {
  // writers::title_chain (null: no frames).
  Chain (*title_chain)() = nullptr;
  // host::read_into: `into.size()` bytes of title memory at `from`, read as a
  // copy reads them (false: a page cannot be read; null: none can).
  bool (*read_into)(usize from, std::span<u8> into) = nullptr;
  // frame::current (null: it).
  u64 (*frame)() = nullptr;
  // wcheap::ended_by_us: a final range of the heap ended by a write of ours.
  void (*wcheap_ended_by_us)(const Final& f) = nullptr;
  // wcheap::report: the heap's frame lines.
  void (*wcheap_report)(f64 frames) = nullptr;
};
void set_finals_diag_hooks(const FinalsDiagHooks& hooks) noexcept;

// Whether the diagnostics are kept.
[[nodiscard]] bool diagnostics() noexcept;

// A root view bound with the engine's size, [at, at + len): counted as lying
// in one streamed chunk's final range, partly in such ranges, or in none.
void view_bound(usize at, usize len);

// Who reads title memory, as the reader says just before the read; the reads
// inside final ranges are counted by it.
enum class Reader : u8 {
  Other = 0,  // nothing said: fills of list memory, descriptors, compares and checks of ours
  Refresh,    // a buffer's refresh as before (pages never copied, said written, not watched)
  BySize,     // a root view taken by the engine's size
  Once,       // a final range's one copy
  Check,      // the check's checksums
};
inline constexpr usize kReaders = 5;
// The next read of title memory on this thread is made by `reader`.
void reading(Reader reader) noexcept;
// Title memory [from, from + len) was read (regions::read_any, which every
// read goes through): its bytes inside final ranges are counted by the reader,
// per class.
void read(usize from, usize len);

// The counts per class, taken by the classes' reports.
namespace counts {
inline constexpr usize kEnds = 8;
// Ranges made final, and their bytes.
inline constexpr usize MADE = 0;
inline constexpr usize MADE_BYTES = 1;
// By `Ended`.
inline constexpr usize ENDED = 2;
inline constexpr usize REMAPS = ENDED + kEnds;
// By `Path` (two): pieces passed over, their bytes, refreshes passed over
// whole (nothing asked, nothing copied); uploads and their bytes.
inline constexpr usize SKIPS = REMAPS + 1;
inline constexpr usize SKIP_BYTES = SKIPS + 2;
inline constexpr usize SKIPPED_WHOLE = SKIP_BYTES + 2;
inline constexpr usize UPLOADS = SKIPPED_WHOLE + 2;
inline constexpr usize UPLOAD_BYTES = UPLOADS + 2;
inline constexpr usize VIEWS_INSIDE = UPLOAD_BYTES + 2;
inline constexpr usize VIEWS_PARTLY = VIEWS_INSIDE + 1;
inline constexpr usize VIEWS_OUTSIDE = VIEWS_PARTLY + 1;
// Bytes read inside final ranges, by `Reader`.
inline constexpr usize READ_INSIDE = VIEWS_OUTSIDE + 1;
inline constexpr usize CHECKS = READ_INSIDE + kReaders;
inline constexpr usize CHECK_BYTES = CHECKS + 1;
inline constexpr usize N = CHECK_BYTES + 1;
// Since the start: ranges ended by copy-backs (final ranges shaders wrote),
// checked ranges whose title bytes differed, ranges whose bytes could not be
// read for a checksum.
inline constexpr usize EVER_COPIED_BACK = 0;
inline constexpr usize EVER_CHANGED = 1;
inline constexpr usize EVER_UNREADABLE = 2;

void add(Class cls, usize what, u64 n) noexcept;
// The counts since the last take.
[[nodiscard]] std::array<u64, N> take(Class cls) noexcept;
// Final ranges now and their bytes.
[[nodiscard]] std::pair<u64, u64> now(Class cls) noexcept;
[[nodiscard]] u64 ever(Class cls, usize what) noexcept;
void skipped(Class cls, Path path, usize bytes, bool whole) noexcept;
void uploaded(Class cls, Path path, usize bytes) noexcept;
}  // namespace counts

// The class's check switch (LARP_STREAMED_FINAL_CHECK=1,
// LARP_WCHEAP_FINAL_CHECK=1): whether the title's bytes of final ranges stay
// what their first copy took.
namespace check {
[[nodiscard]] bool on(Class cls);
// A copy took part of `f` from title memory: its checksum is taken if it has
// none.
void taken(const Final& f);
// A copy passed over part of `f`: once a frame, its title bytes are
// checksummed again and held against the first.
void passed(const Final& f);
// `f`'s title bytes are checksummed again and held against the first
// (`found`: at what).
void again(const Final& f, std::string_view found);
}  // namespace check

// The frame lines of each class (streamed's, then wcheap's).
void report(f64 frames);

namespace detail {

struct ClassBounds {
  usize count = 0;
  usize min = ~usize{0};
  usize max = 0;
};

using Map = std::map<usize, FinalRef>;

// Whether `map` holds a final range sharing a byte with [from, to).
[[nodiscard]] bool has_overlapping(const Map& map, usize from, usize to);
// The final ranges sharing a byte with [from, to), in address order.
[[nodiscard]] std::vector<FinalRef> overlapping(const Map& map, usize from, usize to);

// Final ranges by start (they never overlap), with each class's live
// [min, max) kept up in O(1) amortized.
struct FinalsTable {
  Map map;
  std::array<ClassBounds, 2> classes{};

  void recompute_bounds();
  // The bounds after `gone` left `map`: searches of the map from the removed
  // boundary on, so that one class's update never walks the other's entries
  // outside its span.
  void note_removed(const std::vector<FinalRef>& gone);
  std::vector<FinalRef> remove_overlapping(usize from, usize to);
  std::vector<FinalRef> insert_replacing(FinalRef entry);
  // Removes the ranges of `cls` with `origin` from `origin` on.
  std::vector<FinalRef> remove_origin(Class cls, usize origin);
};

// A seqlock's summary of the table's bounds by class: the streaming arena
// and the write-combined heap lie apart, so a question about the graphics
// heap, the coherent heap, the alias pool or the space between is answered
// with no lock.
struct alignas(64) FinalsFast {
  std::atomic<u64> seq{0};
  std::atomic<usize> streamed_count{0};
  std::atomic<usize> streamed_min{~usize{0}};
  std::atomic<usize> streamed_max{0};
  std::atomic<usize> wc_count{0};
  std::atomic<usize> wc_min{~usize{0}};
  std::atomic<usize> wc_max{0};

  // A write is in progress (odd seq) before any change of the table; the
  // caller holds the table's write lock.
  u64 begin_publish() noexcept;
  void end_publish(u64 s, const FinalsTable& table) noexcept;
  [[nodiscard]] std::optional<std::array<ClassBounds, 2>> snapshot() const noexcept;
};

struct FinalsIndex {
  mutable std::shared_mutex lock;
  FinalsTable table;
  FinalsFast fast;

  [[nodiscard]] bool may_meet(usize from, usize to) const noexcept;
  [[nodiscard]] bool may_meet_class(Class cls, usize from, usize to) const noexcept;
  [[nodiscard]] bool may_have_origin_at_or_after(Class cls, usize origin) const noexcept;
  [[nodiscard]] bool in_class(Class cls, usize at) const;
  std::vector<FinalRef> insert_replacing(FinalRef entry);
  std::vector<FinalRef> remove_overlapping(usize from, usize to);
  std::vector<FinalRef> remove_origin(Class cls, usize origin);
};

// Inserts [a, b) into a sorted list of ranges apart and joins what touches
// or overlaps, in place.
void merge_interval(std::vector<Range>& parts, usize a, usize b);
// [a, b) without `parts` (in order, apart).
[[nodiscard]] std::vector<Range> missing(const std::vector<Range>& parts, usize a, usize b);

struct Plan {
  // The parts outside final ranges, in order.
  std::vector<Range> plain;
  // The parts of final ranges the copy does not hold at their generation.
  std::vector<std::pair<Range, FinalRef>> upload;
  // Diagnostics: the bytes of each class passed over (held at their
  // generation), and the ranges passed over in part.
  std::array<usize, kClasses> skipped{};
  std::vector<FinalRef> passed;
};
// refresh's first half over the final ranges `finals` that meet [from, to)
// (in address order): `held` loses its entries of ranges no longer final
// inside what is asked, and says what is missing.
[[nodiscard]] Plan plan(Held& held, const std::vector<FinalRef>& finals, usize from, usize to);
// The final ranges meeting [from, to); none: no final range does.
[[nodiscard]] std::vector<FinalRef> meeting(usize from, usize to);
// refresh's diagnostics after its copies.
void refreshed(const Plan& p, const std::vector<FinalRef>& finals, Path path);

// Tests and refdiff: keep the diagnostics or not, a class's check switch (none:
// the environment decides), where their lines go (null: the log), and the
// counts back to the start.
void set_diagnostics(std::optional<bool> on) noexcept;
void set_check(Class cls, std::optional<bool> on) noexcept;
void set_line_sink(void (*sink)(std::string_view line)) noexcept;
void reset_diagnostics() noexcept;
// A line of the diagnostics (at Debug), to the sink if one is set (streamed's
// report says its lines through it).
void emit_line(std::string_view line);

}  // namespace detail

// Brings [from, to) of a host copy up to date as far as final ranges go: the
// parts of final ranges the copy does not hold at their current generation
// are copied with `copy(a, b)` (from title memory into the copy, returning
// the bytes it counts) and noted in `held`; the parts it holds are left
// alone, nothing asked. Returns the parts outside final ranges, in order,
// for the caller to bring up to date as before, and what `copy` returned in
// all. None if no final range meets [from, to): nothing was done.
template <class Copy>
[[nodiscard]] std::optional<std::pair<std::vector<Range>, usize>> refresh(Held& held, usize from, usize to, Path path,
                                                                          Copy&& copy) {
  if (!touches(from, to)) return std::nullopt;
  const std::vector<FinalRef> finals = detail::meeting(from, to);
  if (finals.empty()) return std::nullopt;
  detail::Plan p = detail::plan(held, finals, from, to);
  const bool diag = diagnostics();
  usize copied = 0;
  for (const auto& [part, f] : p.upload) {
    copied += copy(part.first, part.second);
    held.mark(*f, part.first, part.second);
    if (diag) {
      counts::uploaded(f->cls, path, part.second - part.first);
      check::taken(*f);
    }
  }
  if (diag) detail::refreshed(p, finals, path);
  return std::pair(std::move(p.plain), copied);
}

}  // namespace larp::gpu::finals
