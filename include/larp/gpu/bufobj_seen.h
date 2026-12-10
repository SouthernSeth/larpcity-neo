// larp-gpu bufobj/seen.rs and bufobj/rings.rs (diagnostics): every buffer
// creation seen in the two heaps with what became of it, the asks that find
// no registered object named by the creation they fall in (the misses), and
// the two rings whose write lock stays open while the render side records
// and submits (147BE0328, 14AB56208).
//
// seen: the creations are kept from their creation to their release (`gone`);
// one that allocated memory takes the place of every record over it, records
// on borrowed memory may lie over another's. `holding`, `meeting` and
// `pieces` name the creations over an address or a range for the finders
// (askwhy, writers); `missed` counts a miss by the innermost creation holding
// its address, or, inside none, by its 64 KiB page and the ask's title chain.
//
// rings: at each open of a watched ring's write lock and at each list's first
// use of a member under it, the title thread's state is read as the ring
// functions read it (the flags byte of the thread's title TLS block, the live
// and snapshot counters) with the ring's own counter; counted by ring and
// thread flags, the first few said with the title's chain.
//
// The Rust builds both with its `diagnostics` feature only; the bufobj
// registry's creation hook, the lookup's misses, writers and askwhy are to
// call them in LARP_DIAGNOSTICS builds. What they ask of writers.rs (the
// title's call chains, the module an address lies in) and wcheap.rs (the
// creation under way) goes through SeenHooks.
#pragma once

#include <array>
#include <optional>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include "larp/core/base.h"
#include "larp/gpu/bufobj.h"

namespace larp::gpu::bufobj::seen {

// Frames kept per chain (writers.rs's DEPTH), nearest first; 0 ends it.
inline constexpr usize kDepth = 6;
using Chain = std::array<u64, kDepth>;

// What became of a creation: an object of the class in a heap, left out of
// the class, no class (a texture), no class (not decided: an empty buffer).
struct Verdict {
  enum class Kind : u8 { Registered, Out, Texture, Undecided } kind = Kind::Undecided;
  Heap heap = Heap::WcHeap;                 // Registered
  bufobj::Out out = bufobj::Out::GpuWrite;  // Out
  [[nodiscard]] static Verdict registered(Heap h) { return {Kind::Registered, h, {}}; }
  [[nodiscard]] static Verdict left_out(bufobj::Out why) { return {Kind::Out, {}, why}; }
  [[nodiscard]] static Verdict texture() { return {Kind::Texture, {}, {}}; }
  [[nodiscard]] static Verdict undecided() { return {Kind::Undecided, {}, {}}; }
  [[nodiscard]] std::string words(bool borrowed) const;
  friend bool operator==(const Verdict& a, const Verdict& b) {
    if (a.kind != b.kind) return false;
    if (a.kind == Kind::Registered) return a.heap == b.heap;
    if (a.kind == Kind::Out) return a.out == b.out;
    return true;
  }
  // A total order (of the Rust's derived Hash/Eq keys; the C++ maps need one).
  [[nodiscard]] u32 rank() const noexcept {
    return static_cast<u32>(kind) << 8 | (kind == Kind::Registered ? static_cast<u32>(heap)
                                          : kind == Kind::Out      ? static_cast<u32>(out)
                                                                   : 0);
  }
};

// The creator's bind flags, mem_flags and whether it ran inside
// gbuf_ring_fill (a ring member), as the creation hook read them.
using Flags = std::tuple<u16, u16, bool>;

// What names a group of creations: everything but the start and size.
struct Kind {
  bool borrowed = false;
  Verdict verdict;
  std::optional<Flags> flags;
  Chain chain{};
  friend bool operator==(const Kind&, const Kind&) = default;
};

// A creation seen in the two heaps, as the finders name it.
struct Desc {
  usize start = 0;
  usize len = 0;
  bool borrowed = false;
  Verdict verdict;
  std::optional<Flags> flags;
  Chain chain{};
  [[nodiscard]] Kind kind() const { return {borrowed, verdict, flags, chain}; }
  // Its bind, mem_flags with the GPU's kind and the readback mark, a ring
  // member, what became of it, its creator.
  [[nodiscard]] static std::string kind_words(const Kind& kind);
  // As kind_words, with its start and size first.
  [[nodiscard]] std::string words() const;
  friend bool operator==(const Desc&, const Desc&) = default;
};

// The words for why a candidate is left out (bufobj.rs's OUT_WORDS).
[[nodiscard]] std::string_view out_words(bufobj::Out why) noexcept;

struct SeenHooks {
  // writers::title_chain (the calling thread's frames outside the layer) and
  // title_chain_within::<48>; null: no frames (all 0).
  Chain (*title_chain)() = nullptr;
  Chain (*title_chain_within_48)() = nullptr;
  // writers::module_of: the module an address lies in (0: none).
  usize (*module_of)(usize address) = nullptr;
  // wcheap::creation_under_way: the creation's bind, mem_flags and ring
  // membership as its hook read them (nullopt: none under way).
  std::optional<Flags> (*creation_under_way)() = nullptr;
};
void set_seen_hooks(const SeenHooks& hooks) noexcept;

// A creation of `[start, start + len)` in the two heaps returned true;
// `object_chain`: the chain of the object of the class it made (else the
// title's chain now is taken).
void seen(usize start, usize len, bool borrowed, Verdict verdict, std::optional<Chain> object_chain);
// The innermost creation holding `address` (the smallest), if any.
[[nodiscard]] std::optional<Desc> holding(usize address);
// The creations sharing a byte with `[from, to)`, by start (at most `most`),
// and the count of all of them.
[[nodiscard]] std::pair<std::vector<Desc>, usize> meeting(usize from, usize to, usize most);
// Bytes of `[from, to)` by the innermost creation holding each (nullopt: in
// none), in address order.
[[nodiscard]] std::vector<std::tuple<usize, usize, std::optional<Desc>>> pieces(usize from, usize to);
// The buffer at `start` was released (`borrowed`: its memory was the caller's).
void gone(usize start, bool borrowed);
// An ask for `[address, end)` in the two heaps found no registered object:
// counted by the creation it falls in.
void missed(usize address, usize end);
// The three report lines (at Debug).
void report();
// bufobj's DiagHooks entries for seen and rings: `missed`, `report` and
// rings::report.
void fill(DiagHooks& hooks) noexcept;

namespace detail {
// Tests and refdiff: where the lines go (null: the log).
void set_line_sink(void (*sink)(std::string_view line)) noexcept;
// writers.rs's chain_text: the frames, nearest first, "0x.. < 0x..".
[[nodiscard]] std::string chain_text(const Chain& chain);
}  // namespace detail

}  // namespace larp::gpu::bufobj::seen

namespace larp::gpu::bufobj::rings {

using seen::Chain;

// wcheap.rs's RingWatch: where the title thread's state is. The slot of the
// thread's TLS array holding the title's static TLS block, the thread's
// flags byte in it and the bits the ring functions test, the live game tick
// count (a dword) and the pointer to the snapshot count, as addresses.
struct RingWatch {
  std::optional<u32> tls_index;
  usize flags_at = 0;
  u8 flags_mask = 0;
  usize live_counter = 0;
  usize snapshot_counter = 0;
};

// Where the thread state is (wcheap::watch_rings); set once.
void watch(const RingWatch& w);
// Whether `frame` lies in the title's image (nullopt: not known).
[[nodiscard]] std::optional<bool> in_title(u64 frame);
// A chain as the lines print it.
[[nodiscard]] std::string chain_words(const Chain& chain);
// A write lock on the watched ring whose global is at image offset `name`
// opened on this thread: `ring` the ring object, `member` the member locked
// (nullopt: not one of `members`), the memory of its `count` members, its
// counter after the lock.
void opened(usize name, usize ring, std::optional<u8> member, std::array<usize, 3> members, u8 count, u64 counter);
// A list's first use of `object` under an open write lock: an ask for
// `asked` bytes at `address` (`kept` of them inside its copy), made by `who`.
void used(const Object& object, u64 address, u64 asked, u64 kept, std::string_view who);
// The report line (at Debug).
void report();

namespace detail {
// Tests and refdiff: forget the watch (the Rust's OnceLock is never reset).
void reset_watch() noexcept;
}  // namespace detail

}  // namespace larp::gpu::bufobj::rings
