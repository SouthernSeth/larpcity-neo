// larp-gpu cardzones.rs: where the card's time goes, summed by what ran with
// LARP_CARD_TIMES set and printed behind the frame line (`report`).
//
// A host list recorded with the sums on takes a timestamp of the card's
// clock at its start (kStart) and wherever the work recorded into it becomes
// another kind (`mark`): draws of another pipeline, dispatches of another
// program, work of the layer's own (`own`), the title's next render phase
// (`title_records`). The list's close takes the last one and copies them all
// into a read-back buffer of the list's that stays mapped (`close`). Nothing
// waits for them: when the list's flight lands (`landed`), each stretch
// between two timestamps is added to its mark's name, by host queue.
//
// The layer's own lists (`layer`, `layer_close`): one kind of work each,
// carried by the submission that prepares them (`layers_sent`) and landed in
// the order the queues ran them (`layers_landed`). Frame generation's lists
// keep their marks themselves (`OwnerLanded`). The time on a queue between
// two lists goes under "between lists", told apart by how the next list came
// to the queue (`sending`, `sent_at`, `behind`); one close in kProbeEvery
// measures what the read-back of the timestamps takes.
//
// Not here: the profiler (Tracy) zones of the Rust's builds that are its
// client (larp_tracy::ON): Tracy is not vendored, so lists take timestamps
// with the sums on only. What lists record on the host (the timestamp heap,
// EndQuery, ResolveQueryData) goes through StampCalls (cardzones_win.cpp
// fills the real ones on the host device); what the module asks of `host`
// (the queues' clocks) and the reports printed behind its line go through
// CardzonesHooks. host.rs's HostList carries an OnList (its `zones`) and its
// host list: the functions here take those two, for host.rs's port to call
// with them, and for the hook tables of draw, list and hudless that take a
// HostList.
#pragma once

#include <array>
#include <atomic>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "larp/core/base.h"

namespace larp::gpu::pipeline {
struct HostPipeline;
}  // namespace larp::gpu::pipeline

namespace larp::gpu::cardzones {

// The mark at the start of a list (`own`): what the title records before its
// first draw or dispatch there (clears, copies, barriers).
inline constexpr const char* kStart = "list start, before a draw or dispatch";
// The mark behind the layer's answer to the title's upscaler dispatch (`own`;
// dlss, fsr): what the title records from there to its next draw or dispatch.
inline constexpr const char* kAfterUpscaler = "the title's work behind its upscaler dispatch";

// queues::GRAPHICS: the host queue the layer's own lists go to.
inline constexpr usize kGraphics = 0;

// Waits a host queue was told to make before what is sent to it from then on
// (`behind`): for the copy queue's fence, the other host queue's, the compute
// queue's for the relay's fetch of card copies.
inline constexpr u8 kWaitCopy = 1;
inline constexpr u8 kWaitOther = 2;
inline constexpr u8 kWaitFetch = 4;

// One close in this many measures what the read-back of its timestamps takes.
inline constexpr u64 kProbeEvery = 8;
// A submission sent less than this before the list ahead of it ended is
// counted apart in the time between lists.
inline constexpr u64 kSentLateMs = 1;
// Marks a list its owner lands keeps (OwnerLanded): frame generation's take two.
inline constexpr usize kOwnerLandedMarks = 2;

// Whether the card's time is summed by what ran (LARP_CARD_TIMES set and not
// 0; read once).
[[nodiscard]] bool times() noexcept;
// Whether a draw is marked by its pipeline and not by its targets.
[[nodiscard]] inline bool draws_by_pipeline() noexcept { return times(); }
// At each frame presented.
void frame() noexcept;
// Says what the title records on this thread from here on (null: nothing
// named), and gives what was said before: for a hook around a stretch of the
// title's recording, which puts back what it got. The text must live for the
// run (its address tells scopes apart).
const char* title_records(const char* what) noexcept;

// A list's timestamps: a query heap and a read-back buffer with room for them
// twice, mapped at `at` for as long as it lives. Opaque host objects, one
// reference each.
struct Stamps {
  void* heap = nullptr;
  void* back = nullptr;
  const u64* at = nullptr;
  u32 count = 0;  // the heap's timestamps: the bytes of half of `back`, over 8
};

// What a list's timestamps ask of the host (cardzones_win.cpp: D3D12 on the
// host device). `list` is the host's ID3D12GraphicsCommandList.
struct StampCalls {
  // A heap of `count` timestamps and its read-back buffer of count * 16
  // bytes, mapped, counted in hostmem's Diagnostics pool (false: none).
  bool (*make)(u32 count, Stamps* out) = nullptr;
  void (*release)(const Stamps& stamps) = nullptr;
  // ID3D12GraphicsCommandList::EndQuery (a timestamp).
  void (*end_query)(void* list, void* heap, u32 index) = nullptr;
  // ID3D12GraphicsCommandList::ResolveQueryData of timestamps.
  void (*resolve)(void* list, void* heap, u32 start, u32 count, void* back, u64 offset) = nullptr;
};
void set_stamp_calls(const StampCalls& calls) noexcept;

struct CardzonesHooks {
  // Whether there is a host device (host::host(): a send ahead is then noted, `layer_close`).
  bool (*host_present)() = nullptr;
  // Host::queue_clock(queue): host queue `queue`'s clock now and its ticks a
  // second (false: not read, or no host).
  bool (*host_queue_clock)(usize queue, u64* now, u64* hz) = nullptr;
  // The reports printed behind the line: framewaits::report,
  // tablefill::report, descriptor::stage::ways::report.
  void (*framewaits_report)(f64 frames) = nullptr;
  void (*tablefill_report)(f64 frames) = nullptr;
  void (*stage_ways_report)(f64 frames) = nullptr;
};
void set_cardzones_hooks(const CardzonesHooks& hooks) noexcept;

// A place in a list where its work became another kind.
struct Mark {
  const char* scope = nullptr;
  std::string name;
};

// A host list's marks (host.rs's HostList::zones).
class OnList {
 public:
  OnList() = default;
  OnList(const OnList&) = delete;
  OnList& operator=(const OnList&) = delete;
  ~OnList();
  // For a list taken into use again.
  void reset();

 private:
  friend struct Access;
  struct Marks {
    std::optional<Stamps> stamps;
    std::vector<Mark> marks;  // mark i is at timestamp i
    bool on = false;          // this recording takes timestamps
    usize closed = 0;         // timestamps the close copied out (0: none)
    bool probed = false;      // the close measured its read-back: one more timestamp behind those
  };
  std::atomic<u64> key_{0};  // what the last mark was for (0: none since the reset)
  std::mutex lock_;
  Marks marks_;
};

// How lists came to their queue: the submission they were sent as, by a
// number of its own (0: none taken); what the queue's clock read before the
// call that sent its first lists (0: not read); the waits put on the queue
// ahead of them (kWait bits).
struct Sending {
  u64 submission = 0;
  u64 clock = 0;
  u8 behind = 0;
};

// Before work of kind `what` (not 0) is recorded into host list `list`, whose
// marks are `zones`: a mark named `name()` if the last one was for another
// kind or under another phase of the title's.
void mark_named(OnList& zones, void* list, u64 what, std::string (*name)(const void* context), const void* context);
template <class Name>
void mark(OnList& zones, void* list, u64 what, const Name& name) {
  mark_named(zones, list, what, [](const void* c) -> std::string { return (*static_cast<const Name*>(c))(); }, &name);
}
// `mark` for work of the layer's own, by its name (a text that lives for the run).
void own(OnList& zones, void* list, const char* name);
// Discards any recorded marks on a list that is skipped without submission.
inline void discard(OnList& zones) { zones.reset(); }
// At the close of `list`, behind everything recorded into it: the last
// timestamp, and all of them into the list's buffer.
void close(OnList& zones, void* list);
// After the card ran `list` (its marks `zones`) on host queue `queue`, lists
// in the order it ran them; `sent`: how its submission was sent (`sent_at`).
void landed(usize queue, const OnList& zones, Sending sent);

// A list of the layer's own (`layer`), one recording of it.
struct Layer {
  uptr list = 0;  // the list, for layer_close to find it by
  OnList zones;
  usize queue = 0;
  // Sent to the graphics queue at once, ahead of its submission's lists; else among them.
  bool ahead = false;
  // Among them: before the submission's title list of this place (their number: behind all of them).
  std::optional<usize> at;
  // Sent ahead: how it was sent, a submission of its own.
  Sending sent;
};
using Layers = std::vector<std::unique_ptr<Layer>>;

// At the start of `list`, a list of the layer's own, open and recorded while
// a submission is prepared on this thread: its first timestamp, under
// `name`. `ahead`: it goes to the graphics queue at once, ahead of the
// submission's lists; else it runs among them.
void layer(void* list, bool ahead, const char* name);
// Before `list`, a list `layer` began, is closed: `close` for it.
void layer_close(void* list);
// In a submission's preparing on host queue `queue`, once the layer's lists
// that run before its title list of place `run` are recorded: those not
// placed yet are placed there.
void layers_before(usize run, usize queue);
// At the end of a submission's preparing with `runs` title lists: the layer's
// lists it recorded, in the order the queues run them (the sends ahead
// first), for its flight.
[[nodiscard]] Layers layers_sent(usize runs, usize queue);
// At the end of a submission waited for at once: its lists of the layer's
// own are not read.
void layers_unread();
// As a flight lands, before its title list of place `run` (SIZE_MAX: behind
// the last): its layer's lists that ran before it, each landed. `sent`: the
// flight's `sent_at`.
void layers_landed(Layers& layers, usize run, Sending sent);

// Host queue `queue` was told to make the wait `what` (a kWait bit).
void behind(usize queue, u8 what) noexcept;
// Before lists of the submission this thread prepares go to host queue
// `queue`: noted at the first of them.
void sending(usize queue) noexcept;
// What `sending` noted for the submission this thread prepared, for its flight.
[[nodiscard]] Sending sent_at() noexcept;

// The marks of a list of the layer's own that is no flight's (frame
// generation's): its owner sends it to the graphics queue itself, and lands
// it once it knows the list has run. With the sums on only.
class OwnerLanded {
 public:
  // At the start of `list`, open: its first timestamp, under `name`.
  void begin(void* list, const char* name);
  // Before work of another kind: a mark under `name` (past kOwnerLandedMarks: counted, not taken).
  void mark(void* list, const char* name);
  // Before `list` is closed and sent to the graphics queue: `close` for it, and how it is sent.
  void close(void* list);
  // The list was closed and not sent after all.
  void not_sent();
  // The card has run the list: `landed` for it, once for each run.
  void landed();

 private:
  friend struct Access;
  OnList zones_;
  Sending sent_;
};

// With LARP_CARD_TIMES, behind the frame line: the card's time since the last
// report by what ran, over the frames presented since (the lines at Info,
// with the hooks' reports between them).
void report();

// What a pipeline's work goes under: its programs, each by `program`, joined
// by " + " (made once per pipeline and kept in its card_name).
[[nodiscard]] std::string pipeline(const pipeline::HostPipeline& p);
// A program's name in a mark: the name LARP_SHADER_NAMES's file gives its hash
// (lines `hash<TAB>name`, read once), else its stage and hash; with the sums
// on, the stage and hash follow a name.
[[nodiscard]] std::string program(std::string_view stage, std::string_view hash);

// Fills the hook entries of other modules that need no HostList:
// framewaits', heapfeed's and descriptor::stage's cardzones_times, draw's
// cardzones_draws_by_pipeline and cardzones_pipeline; and this module's
// framewaits_report and stamp calls (cardzones_win.cpp).
void install() noexcept;

namespace detail {
// Tests and refdiff: the switch as if LARP_CARD_TIMES said `on` (nullopt: read it).
void set_times(std::optional<bool> on) noexcept;
// Tests and refdiff: where report's lines go (null: the log, at Info).
void set_line_sink(void (*sink)(std::string_view line)) noexcept;
// Tests and refdiff: the shader names file's lines as LARP_SHADER_NAMES would
// give them, read at the next `program` (nullopt: read the variable).
void set_shader_names(std::optional<std::string> text) noexcept;
// The marks a list's close copied out and whether it probed, and its mapped
// read-back (null: none): what the card writes, for tests to write.
struct Closed {
  usize closed = 0;
  bool probed = false;
  usize marks = 0;
  u64* at = nullptr;
};
[[nodiscard]] Closed closed(OnList& zones);
[[nodiscard]] Closed closed(OwnerLanded& owner);
// The layers recorded on this thread and not yet sent.
[[nodiscard]] usize layers_pending() noexcept;
}  // namespace detail

}  // namespace larp::gpu::cardzones
