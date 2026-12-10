// The title's write-combined heap (port of larp-gpu wcheap.rs at 06c7b857,
// all but diagnostics).
//
// A buffer of the heap is final (`gpu/finals.h`, Class::WcHeap) from the end
// of a write of the title's to the next one. What the title says: a buffer
// lies in the heap when its creator's cpu_kind (mem_flags & 3) is 0 or 1 and
// the title's creation allocated its memory (mem_flags bit 2). Every CPU
// write to such a buffer is inside a write window that ends at the title's
// unlock (a ring lock or a texture lock), or the initial-data copy inside the
// creation. Its memory goes back to the heap through the title's release of
// its parts, which names it.
//
// What is done with it: a write lock opened over the heap ends what is final
// there and is noted open (`locked`); its unlock (`unlocking`) makes the
// locked part of the buffer final with a new generation, if the lock was
// seen open, it was a write lock (mode 2) and this was its last opener. A
// creation with initial data makes the buffer final (`created`); one without,
// and a release (`released`), end what is final there. Only ranges in the
// heap's reservation are touched.
//
// Buffers the GPU writes: a buffer the creation allocates in the heap with
// the unordered-access bind (0x80) or a copy-destination bind (0x104, 0x108),
// that is not a readback ring and not a member of a ring of the title's
// (made inside the ring fill, `ring_filling`), is taken as the GPU's from its
// creation to its release, where the layer registers its resource
// (`registering`, from shadow's table): its copy in the card's memory is
// never refreshed, snapshot, compared or written back. So are the members
// with that bind of the rings made inside `taken_rings_making`'s functions.
// The members of the rings made inside `object_rings_making`'s functions are
// buffer objects of `gpu/bufobj.h`'s class whatever their copy-destination
// bind. Readback objects (`gpu/copyback.h` readbacks) are taken the same way,
// in either heap. Its initial data, and the whole buffer at the close of each
// write lock on it, go up from title memory to the copy ahead of the next
// submission (shadow's table). Its release gives the range back.
//
// Every call outside the module is a `WcheapCalls` entry (the real ones are
// regions', bufobj's, shadow's table's, readbacks' and finals').
//
// Diagnostics (what the Rust's `diagnostics` feature builds): the registry
// of the heap's buffers (bind, initial data, write locks, ring membership,
// creation chain: `registry`, `meeting`, `any_buffer`), the counts of the
// events, the notes of final ranges a write of ours ended (`ended_by_us`,
// `states`), the classes of the heap's bytes a refresh asks about, by what
// they lie in (`refresh`), the frame lines (`report`), and the check of the
// taken ring members' title bytes (hashed at their creation and at each
// write lock's close, and again each frame where no lock is open:
// `check::sweep`). Here built always and kept when `diagnostics()`
// (LARP_DIAGNOSTICS builds, or as the tests set it), their code in
// wcheap_diag.cpp. What they ask of modules not here (writers.rs, host.rs,
// bufobj's `seen`, `rings`, `report`, regions' `wc_heap_parts`, finals'
// counts) is a `WcheapCalls` entry with no real one: null, not there. Their
// callers outside the module (finals' written and report, bufobj's sweep,
// shadow's refresh, askwhy, writers, seen) are not ported yet.
#pragma once

#include <array>
#include <expected>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include "larp/core/base.h"
#include "larp/gpu/bufobj.h"
#include "larp/gpu/finals.h"
#include "larp/gpu/shadow_table.h"

namespace larp::gpu::copyback::readbacks {
struct Readback;
}

namespace larp::gpu::wcheap {

// A title resource as its object says (mem_flags at +0x10, memory at +0x18,
// count at +8 times stride at +0xC give `len`, the bind flags at +0xE).
struct Resource {
  u16 mem_flags = 0;
  // The bind flags (0x80: unordered access, written by shaders).
  u16 bind = 0;
  usize memory = 0;
  // count * stride: the buffer's bytes.
  usize len = 0;

  // mem_flags & 0x1F80 (format << 7) is 0x980 for textures.
  [[nodiscard]] constexpr bool texture() const noexcept { return (mem_flags & 0x1F80) == 0x980; }
  // Memory the creation allocated (bit 2), from the write-combined heap
  // (cpu_kind 0 or 1).
  [[nodiscard]] constexpr bool owned_here() const noexcept { return (mem_flags & 4) != 0 && (mem_flags & 3) <= 1; }
};

// A title lock (ptr +0, size +0x18, resource +0x30, mode +0x3C) as it is at a call.
struct Lock {
  usize ptr = 0;
  usize size = 0;
  // 1 read, 2 write, 3 read-write, 4 discard, 5 no-overwrite.
  u8 mode = 0;
  // None for a null resource.
  std::optional<Resource> resource;
};

// Where the title keeps what the ring functions read of the calling thread,
// and nothing else: read by the open-lock diagnostic of the two rings locked
// across the render frame (bufobj's `rings`). The slot of the thread's TLS
// array holding the title's static TLS block; the thread's flags byte in that
// block and the bits the ring functions test; the live game tick count (a
// dword) and the pointer to the snapshot count, as addresses.
struct RingWatch {
  std::optional<u32> tls_index;
  usize flags_at = 0;
  u8 flags_mask = 0;
  usize live_counter = 0;
  usize snapshot_counter = 0;
};

using ReadbackRef = std::shared_ptr<copyback::readbacks::Readback>;

// The title's frames above an event, nearest first; 0 ends it (writers.rs's
// DEPTH).
inline constexpr usize kDepth = 6;
using Chain = std::array<u64, kDepth>;

// What became of a creation, as bufobj's `seen` takes it (its Verdict): an
// object of the class in a heap, left out of the class, a texture, not
// decided.
struct SeenVerdict {
  enum class Kind : u8 { Registered, Out, Texture, Undecided } kind = Kind::Undecided;
  bufobj::Heap heap = bufobj::Heap::WcHeap;  // Registered
  bufobj::Out out = bufobj::Out::GpuWrite;   // Out
};

// finals.rs's counts of a class, as its `counts::take` gives them.
inline constexpr usize kFinalsCounts = 31;
using FinalsCounts = std::array<u64, kFinalsCounts>;

// Every call wcheap.rs makes outside itself. set_wcheap_calls fills null
// entries with the real ones; the diagnostics' entries with none stay null.
struct WcheapCalls {
  // gpu/regions.h.
  bool (*in_wc_heap)(usize at, usize len) = nullptr;
  bool (*in_coherent)(usize at, usize len) = nullptr;
  bool (*meets_wc_heap)(usize at, usize len) = nullptr;
  bool (*take)(usize start, usize len) = nullptr;
  bool (*untake)(usize start) = nullptr;
  bool (*touches_taken)(usize at, usize len) = nullptr;
  bool (*in_taken)(usize at, usize len) = nullptr;
  std::vector<usize> (*taken_meeting)(usize at, usize len) = nullptr;
  // gpu/bufobj.h (`make_object`: Object::make).
  std::expected<bufobj::Heap, bufobj::Out> (*decide)(u16 bind, u16 mem_flags, usize start, usize len) = nullptr;
  bufobj::ObjectRef (*make_object)(usize start, usize len, u16 bind, u16 mem_flags, bufobj::Heap heap, bool by_api,
                                   bool borrowed) = nullptr;
  std::vector<bufobj::ObjectRef> (*created)(const bufobj::ObjectRef& object) = nullptr;
  std::vector<bufobj::ObjectRef> (*allocated_over)(usize start, usize len) = nullptr;
  void (*left_out)(bufobj::Out why) = nullptr;
  bool (*created_borrowed)(const bufobj::ObjectRef& object) = nullptr;
  bool (*meets)(usize start, usize len) = nullptr;
  void (*borrowed_out)(bufobj::Out why) = nullptr;
  bufobj::ObjectRef (*released)(usize start) = nullptr;
  bufobj::ObjectRef (*released_borrowed)(usize start) = nullptr;
  bufobj::ObjectRef (*at)(usize start) = nullptr;
  bufobj::ObjectRef (*holding)(usize address) = nullptr;
  void (*leave)(const bufobj::Object& object, bufobj::Leave why) = nullptr;
  void (*lock_opened)(const bufobj::Object& object) = nullptr;
  bool (*lock_closing)(const bufobj::Object& object) = nullptr;
  void (*closed)(const bufobj::Object& object, bufobj::Closed how) = nullptr;
  // gpu/shadow_table.h.
  void (*register_object)(const bufobj::ObjectRef& object) = nullptr;
  void (*let_go_object)(const bufobj::ObjectRef& object) = nullptr;
  bool (*let_go_taken)(u64 start) = nullptr;
  bool (*meets_registered)(usize start, usize len) = nullptr;
  std::optional<bool> (*taken_written)(u64 start) = nullptr;
  bufobj::Closed (*object_written)(const bufobj::ObjectRef& object) = nullptr;
  // gpu/copyback.h readbacks.
  void (*rb_created)(usize start, usize len, bool coherent) = nullptr;
  bool (*rb_released)(usize start) = nullptr;
  ReadbackRef (*rb_at)(usize start) = nullptr;
  void (*rb_locked)(copyback::readbacks::Readback& rb, bool read) = nullptr;
  void (*rb_closing)(copyback::readbacks::Readback& rb) = nullptr;
  // gpu/finals.h.
  void (*end)(usize from, usize to, finals::Ended why) = nullptr;
  void (*end_origin)(finals::Class cls, usize origin, finals::Ended why) = nullptr;
  u64 (*make)(finals::Class cls, usize start, usize end, usize origin, const char* how) = nullptr;
  // The module's warn lines (larp_gpu::wcheap).
  void (*warn)(std::string_view text) = nullptr;

  // Diagnostics. finals' `meeting` (finals::detail::meeting).
  std::vector<finals::FinalRef> (*meeting)(usize from, usize to) = nullptr;
  // shadow's owned_uploads and taken_copies, regions' taken_now.
  std::array<u64, 5> (*owned_uploads)() = nullptr;
  std::array<u64, 2> (*taken_copies)() = nullptr;
  std::array<u64, 2> (*taken_now)() = nullptr;
  // No real ones (not ported; null: not there). writers::title_chain (null:
  // no frames).
  Chain (*title_chain)() = nullptr;
  // host::read_title: `into.size()` bytes of title memory at `from` (false:
  // a page of them cannot be read; null: none can).
  bool (*read_title)(usize from, std::span<u8> into) = nullptr;
  // bufobj's seen::seen (`object`: the object of the class the creation
  // made, if any) and seen::gone.
  void (*seen)(usize start, usize len, bool borrowed, const SeenVerdict& verdict,
               const bufobj::Object* object) = nullptr;
  void (*seen_gone)(usize start, bool borrowed) = nullptr;
  // bufobj's rings::watch and rings::opened.
  void (*rings_watch)(const RingWatch& watch) = nullptr;
  void (*rings_opened)(usize name, usize ring, std::optional<u8> member, std::array<usize, 3> members, u8 count,
                       u64 counter) = nullptr;
  // regions' wc_heap_parts: the parts of [from, to) in the heap, in order
  // (null: none).
  std::vector<std::pair<usize, usize>> (*wc_heap_parts)(usize from, usize to) = nullptr;
  // finals' counts::take, counts::now and counts::ever of a class (null: 0),
  // and check::on (null: off).
  FinalsCounts (*finals_take)(finals::Class cls) = nullptr;
  std::pair<u64, u64> (*finals_now)(finals::Class cls) = nullptr;
  u64 (*finals_ever)(finals::Class cls, usize what) = nullptr;
  bool (*finals_check_on)(finals::Class cls) = nullptr;
  // bufobj's report: its frame lines, after the heap's.
  void (*bufobj_report)(f64 frames) = nullptr;
};

[[nodiscard]] const WcheapCalls& wcheap_calls() noexcept;
// Replaces the table (null entries: the real ones). Save and put back.
void set_wcheap_calls(const WcheapCalls& calls) noexcept;

// The ring fill begins (`entering`) or ends on this thread: the buffers made
// between are ring members.
void ring_filling(bool entering) noexcept;
// A function that makes rings whose members are taken begins or ends on this thread.
void taken_rings_making(bool entering) noexcept;
// A function that makes rings whose members are buffer objects (despite their
// copy-destination bind) begins or ends on this thread.
void object_rings_making(bool entering) noexcept;
// The title's creation is about to run for a buffer with these bind flags and
// mem_flags; `allocates`: it allocates the memory; `initial_data`: it copies
// initial data in.
void creating(u16 bind, u16 mem_flags, bool allocates, bool initial_data);
// The layer registers a buffer resource over `[start, start + len)` (shadow's
// table): taken (with whether it has initial data) if it is the buffer the
// title is creating on this thread and the take's rule holds; else, with the
// class's rule of `gpu/bufobj.h` holding, that object's registration; else
// mirrored.
[[nodiscard]] shadow::Registered registering(usize start, usize len);
// The creation returned (`ok`: it succeeded) on this thread: a take inside a
// creation that failed is given back.
void create_ended(bool ok);
// The creation returned true for `resource` without allocating (its memory
// is the caller's): a buffer object of the class if the rules hold.
void created_borrowed(const Resource& resource);
// The hook that tells `buffer_releasing` is placed.
void borrowed_releases_seen() noexcept;
// The title's release of a buffer is about to run: the object of the class on
// borrowed memory, if any, goes.
void buffer_releasing(const Resource& resource);
// The open-lock diagnostic's thread state is read as `watch` says (once,
// before the title runs): bufobj's rings::watch, with the diagnostics.
void watch_rings(const RingWatch& watch);
// The ring lock returned true on one of the two watched rings (its global
// at image offset `name`, the ring object `ring`): `member` the index of the
// member locked, if it is one of the `count` members whose memory is
// `members`, and the ring's counter (ring+0x20) after the lock. bufobj's
// rings::opened, with the diagnostics.
void watched_ring_locked(usize name, usize ring, std::optional<u8> member, std::array<usize, 3> members, u8 count,
                         u64 counter);
// Another title buffer was still registered over a buffer being taken and
// was let go (shadow's table); `copy`: it had a host copy. Counted by the
// diagnostics.
void stale_entry(bool copy);
// The title's lock returned true for `lock`: a lock that may write over the
// heap ends what is final there and is noted open.
void locked(const Lock& lock);
// The title's unlock of `lock` is about to run: the end of a write window.
void unlocking(const Lock& lock);
// The creation returned true for `resource`, having allocated its memory;
// `initial_data`: it copied initial data in.
void created(const Resource& resource, bool initial_data);
// The buffer memory at `memory` (cpu_kind `cpu_kind`) is about to go back to its heap.
void released(usize memory, u8 cpu_kind);

// Read locks on taken buffers since the start (must be 0).
[[nodiscard]] u64 read_locks_taken() noexcept;
// Creations over a taken buffer whose release was not seen, since the start (must be 0).
[[nodiscard]] u64 stale_takes() noexcept;

// Fills shadow's ShadowHooks registering and stale_entry (the others kept).
void install();

// ---- Diagnostics ----

// Whether they are kept.
[[nodiscard]] bool diagnostics() noexcept;

// The creation under way on this thread, as `creating` read it: bind flags,
// mem_flags, a ring member (bufobj's `seen` reads it).
[[nodiscard]] std::optional<std::tuple<u16, u16, bool>> creation_under_way() noexcept;

// A buffer the creation hook saw in the heap.
struct Buf {
  usize len = 0;
  u16 bind = 0;
  bool initial_data = false;
  // Write locks opened on it.
  u64 write_locks = 0;
  // The GPU's from its creation (`registering`).
  bool taken = false;
  // Of a taken buffer: write locks closed, each sending it up whole.
  u64 lock_uploads = 0;
  // Made inside the ring fill: a ring member.
  bool ring = false;
  // The title's frames above its creation.
  Chain chain{};
  // The check's hash of a taken ring member's title bytes and the events
  // (write locks opened and closed) it was taken at; none inside when its
  // bytes could not be read.
  std::optional<std::pair<u64, std::optional<u64>>> check;
};
// By memory; they do not overlap.
using Registry = std::map<usize, Buf>;

// The registry, its lock held while the guard lives.
class [[nodiscard]] RegistryGuard {
 public:
  RegistryGuard(std::mutex& mu, Registry& map) : lock_(mu), map_(&map) {}
  Registry& operator*() const noexcept { return *map_; }
  Registry* operator->() const noexcept { return map_; }

 private:
  std::unique_lock<std::mutex> lock_;
  Registry* map_;
};
// The registry of the heap's buffers (kept with the diagnostics).
[[nodiscard]] RegistryGuard registry();
// Whether the creation hook saw any buffer.
[[nodiscard]] bool any_buffer() noexcept;
// The buffers of `map` sharing a byte with [from, to), by memory.
[[nodiscard]] std::vector<std::pair<usize, const Buf*>> meeting(const Registry& map, usize from, usize to);

// A write of ours ended `f` (finals' written): noted until an event or a
// lock over it.
void ended_by_us(const finals::Final& f);
// Per piece of `pieces` (in order, apart, in the heap), its bytes in final
// ranges of the heap, inside an open lock, and ended by a write of ours since
// their event. Each lock is taken once for all of them.
[[nodiscard]] std::vector<std::array<usize, 3>> states(std::span<const std::pair<usize, usize>> pieces);
// A refresh of a host copy over `gaps` (where no shader writes, in order):
// its bytes in the heap are counted by class (final and held by the copy,
// final and not held, inside an open lock, ended by a write of ours since
// their event, never had an event), and the asked ones by what they lie in.
void refresh(const finals::Held& held, std::span<const std::pair<usize, usize>> gaps);
// The frame lines (at Debug; finals' report calls it), bufobj's after them.
void report(f64 frames);

// The taken ring members' title bytes change only at their events: hashed at
// the creation and at each write lock's close, and again once a frame where
// no write lock is open. A difference is a CPU write with no event, said once
// per creation chain.
namespace check {
// Once a frame (bufobj's check::sweep): each taken ring member with no write
// lock open is hashed again and held against the hash of its last event.
void sweep();
}  // namespace check

namespace detail {
// The write locks seen open: (pointer, end, openers), by pointer.
[[nodiscard]] std::vector<std::tuple<usize, usize, u32>> open_locks();
// Starts afresh (this thread's creation and depths, the open locks, the
// counts, the borrowed releases' flag, and the diagnostics' registry, notes,
// counts and chains said), for tests. The said-once line of a registration
// away from the buffer's memory stays said.
void reset_for_tests();

// The diagnostics' counts since the last report, not taken (kCounts).
inline constexpr usize kCounts = 56;
[[nodiscard]] std::array<u64, kCounts> counts() noexcept;
// The notes of ended ranges: (start, end, the buffer's memory), by start.
[[nodiscard]] std::vector<std::tuple<usize, usize, usize>> ended_notes();
// Tests and refdiff: keep the diagnostics or not (none: LARP_DIAGNOSTICS
// decides), and where their lines go (null: the log, at the Rust's levels).
void set_diagnostics(std::optional<bool> on) noexcept;
void set_line_sink(void (*sink)(std::string_view line)) noexcept;
// The frames as the lines print them, nearest first: "0x.. < 0x..".
[[nodiscard]] std::string chain_text(const Chain& chain);
}  // namespace detail

}  // namespace larp::gpu::wcheap
