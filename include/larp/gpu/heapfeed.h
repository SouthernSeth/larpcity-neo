// The title's graphics heap as one buffer in the card's memory, fed from
// title memory at the moments the title states a range of it written
// (heapfeed.rs).
//
// Title memory stays what the title reads and writes. The heap's title
// buffer (the title's resource over its transient pool, frame heaps and
// pools) gets one buffer in the card's memory, which shaders bind and which
// is the layer's only copy of it (shadow, the fed heap). Its whole range
// goes up once when it is made (fill). After that the title-side hooks call
// written with each range the title announces: the bytes are taken from
// title memory into upload memory at once, on the caller's thread, and a
// copy of them into the card buffer is queued. Ahead of every host
// submission the copies queued so far go to the copy queue (host,
// Host::copy_send), and the submission's queue waits for them
// (Host::behind_copies). Nothing comes back from the card and nothing is
// compared: the card's own writes live in the card buffer alone, and the
// ranges the card alone writes (the title's frame heaps 4 and 5, cards_own)
// are never a copy's destination.
//
// The feed knows nothing of the title's structures: the hooks turn the
// title's calls into byte ranges.
//
// The feed's lock protects what the feed holds; upload memory is made with
// no lock held, since every submission takes the lock, and the range it was
// made for is worked out again under the lock before it is cut.
//
// Diagnostics builds, LARP_HEAP_CHECK=1: the feed keeps a model in the PC's
// memory of every byte it queued, the first fill's included, and at each
// flip (flipped) compares title memory with it over the heap's range but the
// transient pool (transient_pool), whose pages of contexts still recording
// differ rightly. A difference is a CPU write no announcement carried; one in
// the card's own ranges is a CPU write where the design has the CPU write
// nothing. And at each list's submission (Reads) it compares title memory
// with the model over the ranges of the heap the list's binds read, the
// transient pool's included: a difference there is bytes a list is sent to
// read that had not gone up as they are. Each differing range is said with
// the list's host queue, whether it is a released part, how many frame-heap
// flips lie between the recording of its binds and its submission, the
// program whose bind asked and the runs of differing bytes in it; and it is
// followed to the announcements that cover its runs afterwards, for
// kFollowFlips flips. The release's `diagnostics` feature builds these; here
// they are built always and kept when diagnostics() (LARP_DIAGNOSTICS
// builds, or as the tests set it), their code in heapfeed_diag.cpp.
//
// host.rs, the fed copy of shadow.rs, titleviews.rs, safecopy.rs,
// cardzones.rs and, for the check, passrec.rs are reached through
// HeapfeedHooks until they are ported. Of the check's callers outside the
// feed, queue's release_held holds Released; the others (draw's State::bind
// for Binding, the fed copy's Shadow::refresh and host.rs's host lists for
// Reads, Host::submit for Submitting, copystat's report) are not ported yet.
#pragma once

#include <array>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

#include "larp/core/base.h"
#include "larp/gpu/descriptor_host.h"
#include "larp/gpu/staging.h"

namespace larp::gpu::heapfeed {

using descriptor::host::Kept;
using descriptor::host::Shadow;

// What the title's announcement was (for the counts only).
enum class Event : usize {
  WriteBack = 0,     // a cache write-back of cached heap memory
  Flip,              // the frame heaps' flip: what was allocated after the write-back job
  TransientRelease,  // a transient page released
  TransientKick,     // a kept transient page at a kick, up to its cursor
  TransientRetired,  // a transient page its context retired and still holds, at the enqueue of lists that read it
  Material,          // the material constants pool
  RecordPool,        // the record pool
  InstanceLists,     // the instance lists a view's finish job fills (frame heap 5)
  Layer,             // a write of the layer's own into title memory (layer_wrote)
};
// How many Events there are.
inline constexpr usize kEvents = 9;

// The title-side hooks are all in: announcements will come. Without this
// the heap is not fed.
void hooked() noexcept;
// Whether the heap is fed here (or is to be, once its title buffer is asked
// for): otherwise a hook has nothing to tell.
[[nodiscard]] bool on() noexcept;
// A title buffer [start, start + len) of the graphics heap is asked for a
// copy (shadow): whether the heap is fed. Says once why not.
[[nodiscard]] bool feeding(u64 start, u64 len);
// The heap is not fed from now on, for `why`: each title buffer in it has a
// host copy of its own, as other title memory (said once).
void refused(u64 start, u64 len, std::string_view why);
// Whether the card buffer is made (fill).
[[nodiscard]] bool made() noexcept;
// A title buffer [start, start + len) of the graphics heap that the fed
// heap does not hold has a host copy of its own beside it (said once).
void beside(u64 start, u64 len);

// A named part of the heap's title memory, [from, to), for the check's
// report (regions). Its name lives for the run.
struct Region {
  const char* name = "";
  usize from = 0;
  usize to = 0;
};

// A copy queued: `len` bytes from `offset` of upload buffer `buffer` (cut
// from arena `arena`, staging::Piece), to offset `at` of the card buffer.
struct Queued {
  Kept buffer;
  u64 offset = 0;
  std::optional<usize> arena;
  u64 at = 0;
  u64 len = 0;
  // Number of staging arena cuts coalesced into this copy, so
  // Staging::taken decrements `waiting` once per cut.
  u32 pieces = 1;
};

// The title's transient pool is [from, to) of title memory: the check
// leaves it out.
void transient_pool(usize from, usize to) noexcept;
// Idle spare upload arenas go back (not while the feed's lock is held
// elsewhere).
void trim_uploads(u64 finished, u64 now);

// The fed heap `shadow` (Shadow::fed, of title memory [start, start + len),
// its card buffer `buffer`) is made: it is registered, and its whole range
// goes up from title memory, under the feed's lock (an announcement is then
// either before it, and inside it, or after it, and queued). Its upload
// memory is made first with no lock held; the lock is then taken again, and
// if another fill came first what was made is dropped with the lock let go.
// False if no upload memory could be had for it (the heap is then not fed),
// or if another fill came first.
[[nodiscard]] bool fill(const Shadow& shadow, u64 start, u64 len, ID3D12Resource* buffer);
// The fed heap, if it holds title memory [start, start + len): another
// title buffer inside the heap's shares its copy. Takes no lock.
[[nodiscard]] Shadow holding(u64 start, u64 len);
// Whether title memory [at, at + len) lies in the fed heap (two loads).
[[nodiscard]] bool holds(u64 at, u64 len) noexcept;
// The fed heap's copy, if title memory [at, at + len) lies in the fed heap
// (null: not). It is made once and never let go (the feed holds it for the
// run), so what is made on its buffer or answers with it needs no count of
// its own.
[[nodiscard]] const Shadow* copy_holding(u64 at, u64 len) noexcept;
// The card buffer, with the title range it is of (start, bytes), once it is
// made. Takes no lock.
struct CardBuffer {
  Kept buffer;
  u64 start = 0;
  u64 len = 0;
};
[[nodiscard]] std::optional<CardBuffer> card_buffer();

// These bytes of title memory, [address, address + len), are final now
// (`event`: what the title's announcement was). Cut to the heap's range:
// their copy into the card buffer is queued, with the bytes as they are
// now, ahead of the next host submission; what lies in the card's own
// ranges (cards_own) is refused (counted). Before the card buffer is made
// they are dropped (counted): its first fill carries them. Called from any
// title thread.
//
// Where a range needs upload memory not yet made, the feed's lock is let go
// while it is made and the announcement goes on from that range with the
// lock taken again, the ranges worked out again with the card's own ranges
// as they are then. Each range's bytes are taken and its copy queued in one
// section of the lock, so a later copy of the same bytes holds later bytes.
void written(usize address, usize len, Event event);
// The layer itself wrote title memory [at, at + len) on the CPU: what of it
// lies in the fed heap goes up to the card buffer as an announcement does,
// since title memory is the truth of every byte the CPU writes there.
void layer_wrote(usize at, usize len);
// The set of title address ranges [from, to) the card alone writes (the
// title's frame heaps 4 and 5) is now `ranges`: what an announcement holds
// there is refused. The hooks tell it at each frame flip.
void cards_own(std::span<const std::pair<usize, usize>> ranges);
// The heap's named parts are now `named` (the title's frame heaps' buffers
// and pools, as the hooks know them): the check reports the bytes that
// differ by them. The hooks tell it at each frame flip.
void regions(std::span<const Region> named);
// The title's frame heaps flipped (after the flip's own written calls): with
// the check, title memory is compared with what went up, the flip is
// counted, and the differing ranges of lists' reads that are followed far
// enough are settled.
void flipped();

// For the frame line, when the heap is fed: per frame, the copies queued
// and their megabytes by Event, the ranges refused and dropped, and the
// microseconds announcements held the feed's lock.
void line(f64 frames);

// Whether copies wait for a submission (send).
[[nodiscard]] bool queued() noexcept;
// Drains queued fed-heap copies for submission `number` so Host::submit can
// batch them with its other copies in one copy_send call: the copies and
// the card buffer.
[[nodiscard]] std::optional<std::pair<std::vector<Queued>, Kept>> take_for_send(u64 number);
// Ahead of host submission `number`'s lists: every copy queued so far goes
// to the copy queue (Host::copy_send), in the order queued, the staging
// pieces taken by `number`. The submission's queue goes behind them where
// its lists are sent (Host::behind_copies).
void send(u64 number);

struct HeapfeedHooks {
  // titleviews::shown(at, len) (null: false).
  bool (*titleviews_shown)(usize at, usize len) = nullptr;
  // safecopy::copy_known(src, dst, len) (null: false, the read goes on to
  // host_read_title).
  bool (*safecopy_copy_known)(const u8* src, u8* dst, usize len) = nullptr;
  // host::read_title(src, into) (null: false, the bytes are zeros).
  bool (*host_read_title)(const u8* src, u8* into, usize len) = nullptr;
  // cardzones::times (null: false).
  bool (*cardzones_times)() = nullptr;
  // Host::copy_send_refs(number, copies): each of `copies` as a copy of
  // class CopyClass::Heap from its `buffer` at `offset` to `to` at `at`.
  void (*host_copy_send)(u64 number, ID3D12Resource* to, std::span<const Queued> copies) = nullptr;
  // host::retire: takes the reference (null: let go at once).
  void (*host_retire)(ID3D12Resource* buffer) = nullptr;
  // Diagnostics: frame::current (null: frame::current itself), and
  // passrec::flip, told at each flip (null: nothing).
  u64 (*frame_current)() = nullptr;
  void (*passrec_flip)() = nullptr;
};
void set_heapfeed_hooks(const HeapfeedHooks& hooks) noexcept;
[[nodiscard]] HeapfeedHooks heapfeed_hooks() noexcept;

// Fills the heapfeed entries other modules' tables wait for: HostHooks'
// heapfeed_card_buffer, heapfeed_copy_holding, heapfeed_copy and
// heapfeed_holds, ListHooks' heapfeed_holds and QueueHooks'
// heapfeed_layer_wrote.
void install();

// ---- Diagnostics ----

// Whether they are kept.
[[nodiscard]] bool diagnostics() noexcept;
// LARP_HEAP_CHECK=1 (read once), with diagnostics(): the check of what went
// up against title memory, at each flip and at each list's submission.
[[nodiscard]] bool check_on() noexcept;

// The announcement in words, for the check's lines.
[[nodiscard]] std::string_view words(Event event) noexcept;

// A program whose bind asked for a range: its stage (a name that lives for
// the run) and the first 8 bytes of its hash, as other lines print programs.
struct Program {
  std::string_view stage;
  u64 hash = 0;
  bool operator==(const Program&) const = default;
};

// With the check, while a stage of a draw or dispatch is bound (draw's
// State::bind): the asks of the fed heap this thread makes meanwhile are
// that stage's program's. Nothing without the check.
class [[nodiscard]] Binding {
 public:
  // The stage `stage` of the program whose hash is `hash` (as logged).
  static Binding stage(std::string_view stage, std::string_view hash);
  Binding(const Binding&) = delete;
  Binding& operator=(const Binding&) = delete;
  ~Binding();

 private:
  Binding(bool set, std::optional<Program> before) noexcept : set_(set), before_(before) {}
  bool set_ = false;
  std::optional<Program> before_;
};

// With the check, while Host::submit prepares a submission on this thread:
// the host queue its lists go to (queues.rs).
class [[nodiscard]] Submitting {
 public:
  static Submitting to(usize queue);
  Submitting(const Submitting&) = delete;
  Submitting& operator=(const Submitting&) = delete;
  ~Submitting();

 private:
  explicit Submitting(std::optional<usize> before) noexcept : before_(before) {}
  std::optional<usize> before_;
};

// With the check, while a part a queue held behind a wait is submitted
// (queue's release_held): its lists are such a part.
class [[nodiscard]] Released {
 public:
  static Released part();
  Released(const Released&) = delete;
  Released& operator=(const Released&) = delete;
  ~Released();

 private:
  explicit Released(std::optional<bool> before) noexcept : before_(before) {}
  std::optional<bool> before_;
};

// askwhy.rs's Ask as the check reads it (askwhy is not ported): who asked,
// in words (who_words); whether the ask is of what the card writes or of a
// whole copy (its Who is RootUav, TableUav, CopyDest, HeapViews or RtWhole);
// and the bytes the title's call declares (declared).
struct Asked {
  std::string_view who;
  bool card_writes_or_whole = false;
  std::optional<u64> declared;
};

// With the check: the ranges of the fed heap a list's binds read (each ask of
// the fed heap's copy, Shadow::refresh), each once, compared with the model
// at the list's submission (check). Left out: asks that declare no size, asks
// of what the card writes (unordered views, a copy's destination), asks
// spanning a whole copy, and asks of more than kWidest bytes (a view of a
// pool, a frame heap or the heap itself that its stage reads a part of by an
// index: most of it is other lists' memory, some still being written), each
// counted. A range asked for twice in a list is its first asker's.
class Reads {
 public:
  // A bind asks for `len` bytes at title address `address` of the fed heap
  // (cut to the heap's end), by `ask`, for the program this thread binds
  // (Binding).
  void note(u64 address, u64 len, const Asked& ask);
  // At the list's submission, before the copies queued are sent: each
  // range's bytes in title memory against the model, the submission as this
  // thread prepares it (Submitting, Released).
  void check();
  // At the list's reset.
  void reuse();
  // The ranges noted (for the tests).
  [[nodiscard]] usize noted() const noexcept { return ranges_.size(); }

  // The first address, the bytes, and who asked.
  struct Noted {
    u64 address = 0;
    u64 len = 0;
    std::string_view who;
    std::optional<Program> program;
  };

 private:
  struct PairHash {
    usize operator()(const std::pair<u64, u64>& p) const noexcept {
      return static_cast<usize>((p.first * 0x9e37'79b9'7f4a'7c15ull) ^ (p.second + (p.first >> 17)));
    }
  };
  std::vector<Noted> ranges_;
  std::unordered_set<std::pair<u64, u64>, PairHash> seen_;
  // The flips when the first range was noted: the frame the list's binds
  // were recorded in.
  u64 recorded_ = 0;
};

// The diagnostics report's lines of the check, per frame.
void report(f64 frames);

namespace detail {

// The reads' counts: ranges compared and their bytes; ranges that differed,
// their differing bytes, and of the ranges those in the transient pool; asks
// left out for no size, for their kind; ranges cut for the card's own memory;
// ranges that could not be read; asks left out for their width.
inline constexpr usize kReadsRanges = 0;
inline constexpr usize kReadsBytes = 1;
inline constexpr usize kReadsDiffer = 2;
inline constexpr usize kReadsDifferBytes = 3;
inline constexpr usize kReadsDifferTransient = 4;
inline constexpr usize kReadsNoSize = 5;
inline constexpr usize kReadsKind = 6;
inline constexpr usize kReadsOwn = 7;
inline constexpr usize kReadsUnread = 8;
inline constexpr usize kReadsWide = 9;
// The bytes of the widest ask compared.
inline constexpr u64 kWidest = u64{1} << 20;
// The differing ranges said in full between two reports, at most: this many
// for each part of the heap, none of them said before.
inline constexpr u32 kSaidMost = 8;
// And in a whole run, at most.
inline constexpr usize kSaidInAll = 1024;
// The readers the report names, the most differing ranges first.
inline constexpr usize kReadersSaid = 16;
// Differing bytes less than this far apart are one run.
inline constexpr usize kRunGap = 16;
// The runs of a differing range said and followed, at most: its first.
inline constexpr usize kRuns = 8;
// The bytes of title memory kept from a run's start at the submission.
inline constexpr usize kSample = 16;
// The flips after a submission over which its differing ranges are
// followed.
inline constexpr u64 kFollowFlips = 3;
// The differing ranges followed at once, at most; more are counted.
inline constexpr usize kFollowMost = 4096;

// `program` in words, as the check's lines say it.
[[nodiscard]] std::string program_words(std::optional<Program> program);
// Binding::stage's hash: its first 16 characters as a hexadecimal number
// (Rust's u64::from_str_radix, a leading '+' allowed), 0 where they are not.
[[nodiscard]] u64 hash_prefix(std::string_view hash) noexcept;
// The flips since the check began (flipped).
[[nodiscard]] u64 flips() noexcept;
// The reads' counts since the last report, not taken.
[[nodiscard]] std::array<u64, 10> reads() noexcept;
// The check's counts at the flips since the last report, not taken: flips
// checked, bytes that differed, the 4 KiB pages they lay in, and of the
// bytes those in the card's own ranges.
[[nodiscard]] std::array<u64, 4> checked() noexcept;
// The differing ranges being followed.
[[nodiscard]] usize followed() noexcept;
// The readers of differing ranges tallied since the last report.
[[nodiscard]] usize readers() noexcept;
// Tests and refdiff: keep the diagnostics or not (none: LARP_DIAGNOSTICS
// decides), the check or not (none: LARP_HEAP_CHECK decides), and where the
// lines go (null: the log, at the Rust's levels).
void set_diagnostics(std::optional<bool> on) noexcept;
void set_heap_check(std::optional<bool> on) noexcept;
void set_line_sink(void (*sink)(std::string_view line)) noexcept;

inline constexpr usize kCounts = 2 * kEvents + 6;
inline constexpr usize kRefused = 2 * kEvents;
inline constexpr usize kDropped = 2 * kEvents + 2;
inline constexpr usize kFaulted = 2 * kEvents + 4;
inline constexpr usize kHeldUs = 2 * kEvents + 5;
inline constexpr u64 kLieNear = 64;
inline constexpr u64 kLieClose = 4096;

// Whether a consecutive queued copy (arena, offset, at, len) from the same
// staging arena buffer can be coalesced into the previous entry without
// introducing any gap: the merged length.
[[nodiscard]] constexpr std::optional<u64> can_coalesce_span(std::optional<usize> prev_arena, u64 prev_offset, u64 prev_at,
                                                             u64 prev_len, u32 prev_pieces, std::optional<usize> arena,
                                                             u64 offset, u64 at, u64 len) noexcept {
  constexpr u64 kMost = ~u64{0};
  const auto sum_is = [](u64 a, u64 b, u64 want) { return a <= kMost - b && a + b == want; };
  if (arena.has_value() && prev_arena == arena && sum_is(prev_offset, prev_len, offset) && sum_is(prev_at, prev_len, at) &&
      prev_pieces < ~u32{0} && prev_len <= kMost - len)
    return prev_len + len;
  return std::nullopt;
}

inline constexpr usize kOutsideInline = 4;
// Stack-first storage for the disjoint pieces outside returns. cards_own
// holds only frame heaps 4 and 5 (typically 2-4 ranges), so announcements
// never allocate under the feed's lock.
struct OutsidePieces {
  std::array<std::pair<usize, usize>, kOutsideInline> first{};
  usize first_len = 0;
  std::vector<std::pair<usize, usize>> spilled;

  void push(std::pair<usize, usize> piece) {
    if (first_len < kOutsideInline)
      first[first_len++] = piece;
    else
      spilled.push_back(piece);
  }
  [[nodiscard]] usize size() const noexcept { return first_len + spilled.size(); }
  [[nodiscard]] std::pair<usize, usize> operator[](usize i) const noexcept {
    return i < first_len ? first[i] : spilled[i - first_len];
  }
};
// [from, to) without the ranges in `skip` (sorted and apart), in order.
[[nodiscard]] OutsidePieces outside(usize from, usize to, std::span<const std::pair<usize, usize>> skip);
// cards_own's ranges: the empty ones left out, sorted, those that touch or
// overlap joined.
[[nodiscard]] std::vector<std::pair<usize, usize>> joined(std::span<const std::pair<usize, usize>> ranges);
// How the copies of one send lie in the card buffer, for what fewer and
// larger copies could be: sends (1), copies; of the copies, sorted by where
// they go and each held against the furthest byte those before it reach,
// those that begin before it, at it (and of these, those whose upload piece
// also begins where that copy's ends), within kLieNear bytes behind it and
// those bytes, within kLieClose and those bytes, and further.
[[nodiscard]] std::array<u64, 10> lie(std::span<const Queued> queued);
// line's words for the counts `c` over `frames` frames.
[[nodiscard]] std::string line_text(const std::array<u64, kCounts>& c, f64 frames);
// The words behind line for lie's sums `c` over `frames` frames; none where
// no send was counted.
[[nodiscard]] std::optional<std::string> lie_text(const std::array<u64, 10>& c, f64 frames);
// The counts since the last line, not taken.
[[nodiscard]] std::array<u64, kCounts> counts() noexcept;
// Upload buffers made for the feed since the start: arenas, buffers of
// their own; and their bytes.
[[nodiscard]] std::array<u64, 4> uploads() noexcept;
// For the tests: the feed as at the start (what it holds is let go), the
// check's counts and what it follows included.
void reset();

}  // namespace detail
}  // namespace larp::gpu::heapfeed
