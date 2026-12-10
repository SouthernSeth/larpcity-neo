// Query heaps and the title's occlusion queries on the host GPU (port of
// larp-gpu query.rs). A title heap keeps one answer per query (Answers);
// occlusion answers start at kOld, "visible to every test", until the host
// counts them.
//
// The recording half: the title's occlusion queries run as host queries in
// segments on its host lists (OnList, host.rs's HostList::queries): at every
// title Begin or End the host query open on the host list is ended, and if
// title queries are still open a new one is begun, so at most one host
// occlusion query is active at a time although the title nests them (Vulkan
// forbids two active queries of one type). Each segment's count is added to
// every title query open for it when the list has run (deferred writes of the
// list); the title's ResolveQueryData stores the answers into its buffer when
// the resolving list has run. What it asks of host.rs's HostList (its
// OnList, its command list, its deferred writes) and of the host device (a
// chunk of host slots) goes through QueryHooks; install() fills the entries
// of ListHooks and DrawHooks that stand for it.
//
// The Rust's `diagnostics` feature (LARP_DIAGNOSTICS here) adds counters and
// their report, the draws inside queries by description, and a pending word
// per answer written at its End and cleared when the ending list has run;
// detail::set_diagnostics turns them on in any build (tests, refdiff).
#pragma once

#include <array>
#include <atomic>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "larp/gpu/object.h"
#include "larp/gpu/pageable.h"
#include "larp/gpu/queue.h"

struct ID3D12GraphicsCommandList;
struct ID3D12QueryHeap;
struct ID3D12Resource;

namespace larp::gpu::list {
struct HostList;
}  // namespace larp::gpu::list

namespace larp::gpu::query {

using object::Hresult;
using object::Iid;
using object::This;

inline constexpr std::array<Iid, 4> kHeapIids = {
    object::guid(0x0d9658ae, 0xed45, 0x469e, {0xa6, 0x1d, 0x97, 0x0e, 0xc5, 0x83, 0xca, 0xb4}),
    kPageableIids[0],
    kPageableIids[1],
    kPageableIids[2],
};

// D3D12 query types.
inline constexpr u32 kOcclusion = 0;
inline constexpr u32 kBinaryOcclusion = 1;
inline constexpr u32 kTimestamp = 2;
inline constexpr u32 kPipelineStatistics = 3;
// D3D12's occlusion heap type.
inline constexpr u32 kHeapOcclusion = 0;

// The answer of an occlusion query the host did not count: a million
// samples, visible to every test.
inline constexpr u64 kOld = u64{1} << 20;

// D3D12_QUERY_HEAP_DESC.
struct Desc {
  u32 kind;
  u32 count;
  u32 nodes;
};

// A heap's answers, one per query: the answer, then a word that is not 0
// from the recording of the query's End until the list that ended it has
// run (diagnostics). Held by the heap and by every host list whose steps
// name them.
class Answers {
 public:
  explicit Answers(u32 count);
  // The address of query `index`'s answer (what the resolving list stores from).
  [[nodiscard]] uptr answer(u32 index) const noexcept;
  [[nodiscard]] std::atomic<u64>& pending(u32 index) noexcept { return words_[index][1]; }
  [[nodiscard]] u32 count() const noexcept { return static_cast<u32>(words_.size()); }

 private:
  std::vector<std::array<std::atomic<u64>, 2>> words_;
};

// Device method (slot 0x138).
Hresult create(This device, const Desc* desc, const Iid* iid, This* out);

// The heap's description, if `heap` is one of ours.
[[nodiscard]] std::optional<Desc> desc_of(This heap);
// The occlusion heap's answers if the layer answers query `index` in it (an
// occlusion heap, `index` inside it).
[[nodiscard]] std::shared_ptr<Answers> occlusion(This heap, u32 index);

// The title's ResolveQueryData(heap, kind, first, n) with the queries
// answered: the heap's answers (to be held by the resolving list) and the
// address of each answer of first..first+n inside the heap (the rest are not
// resolved). None: not one the layer answers (not occlusion, not ours).
struct Resolved {
  std::shared_ptr<Answers> answers;
  std::vector<uptr> at;
};
[[nodiscard]] std::optional<Resolved> resolved(This heap, u32 kind, u32 first, u32 n);

// The answer at `at` (one of Answers'), as the resolving list's landing
// stores it into the title's buffer; counted by value (diagnostics).
[[nodiscard]] u64 landed(uptr at) noexcept;

// ---- The recording half ----

using list::HostList;

// Host queries a chunk of a list's slots holds.
inline constexpr u32 kChunk = 512;
// The most title queries open on one host list at once; a Begin beyond is
// not counted (the old answer).
inline constexpr usize kOpenMost = 64;

// A chunk of host slots: an occlusion query heap of kChunk queries and a
// read-back buffer of kChunk qwords mapped at `data` (one reference each).
struct Chunk {
  ID3D12QueryHeap* heap = nullptr;
  ID3D12Resource* back = nullptr;
  const u64* data = nullptr;
};

// A title query open on a host list.
struct Open {
  std::shared_ptr<Answers> answers;
  u32 index = 0;
  // The title's draws while it was open, and those that reached the host.
  u64 draws = 0;
  u64 recorded = 0;
  // The host slots of its segments on this list whose steps are not recorded yet.
  std::vector<u32> slots;
  // Begun on this list, its step from zero not recorded yet.
  bool fresh = false;
  u32 segments = 0;
  // Begun in an earlier part of its title list (hand_over).
  bool cut = false;
  // A segment could not be had for it (no host slot).
  bool lost = false;
};

// A host list's occlusion queries (host.rs's HostList::queries).
class OnList {
 public:
  OnList() = default;
  OnList(const OnList&) = delete;
  OnList& operator=(const OnList&) = delete;
  ~OnList();
  // A title query is open on the list: its draws are told (drawn).
  [[nodiscard]] bool open() const noexcept { return open_.load(std::memory_order_relaxed); }
  // A segment or an open query was recorded since the last reset.
  [[nodiscard]] bool has_work() const noexcept { return open() || touched_.load(std::memory_order_relaxed); }
  // The list's steps name `answers` (a resolve's): held until its reset.
  void hold(const std::shared_ptr<Answers>& answers);

 private:
  friend struct OnListAccess;
  struct State {
    std::vector<Chunk> chunks;                      // kept over resets
    u32 used = 0;                                   // slots taken since the reset
    std::vector<Open> open;                         // the title queries open on the list
    std::optional<u32> segment;                     // the host slot of the segment open now
    std::vector<std::shared_ptr<Answers>> held;     // answers the list's steps name, each once
    void (*release)(const Chunk& chunk) = nullptr;  // what lets the chunks go, as they were made
  };
  std::mutex lock_;
  State state_;
  std::atomic<bool> open_{false};
  std::atomic<bool> touched_{false};
};

struct QueryHooks {
  // HostList::queries (null: the list has none; nothing is recorded).
  OnList* (*host_list_queries)(const HostList* list) = nullptr;
  // HostList::list: its ID3D12GraphicsCommandList (borrowed).
  ID3D12GraphicsCommandList* (*host_list_commands)(const HostList* list) = nullptr;
  // HostList::defer_write: `what` stored at `at` (`bytes`) when the list has run.
  void (*host_list_defer_write)(const HostList* list, u8* at, queue::Written what, usize bytes) = nullptr;
  // A chunk of host slots, its heap and read-back buffer counted and named
  // (false: none). Null: made on the host device (query_record_win.cpp).
  bool (*make_chunk)(Chunk* out) = nullptr;
  void (*release_chunk)(const Chunk& chunk) = nullptr;
};
void set_query_hooks(const QueryHooks& hooks) noexcept;

// The title's BeginQuery / EndQuery(heap, kind, index) on host list `list`.
void begin(const HostList* list, This heap, u32 kind, u32 index);
void end(const HostList* list, This heap, u32 kind, u32 index);
// A title draw on `list` (`ran`: recorded on the host), with title queries
// open there: they note it. `what(context)` describes the host pipeline and
// targets it drew with (diagnostics; null: not described).
void drawn(const HostList* list, bool ran, std::string (*what)(const void* context) = nullptr,
           const void* context = nullptr);
// Records `work`, a draw of the layer's own, into `list` outside the title's
// queries: the open segment ends before it and another begins after.
void outside_begin(const HostList* list);
void outside_end(const HostList* list);
template <class F>
void outside(const HostList* list, F&& work) {
  outside_begin(list);
  work();
  outside_end(list);
}
// `list` is closed where its title list waits for a memory value: the open
// segment ends there, and the open queries go on in the next part (take_over).
[[nodiscard]] std::vector<Open> hand_over(const HostList* list);
void take_over(const HostList* list, std::vector<Open> open);
// Before `list` closes: its open segment ends, queries still open get the old
// answer, and the counts are resolved into the chunks' read-back buffers.
void close(const HostList* list);
// `list` is reset: its slots are free, the answers it held let go.
void reset(const HostList* list);

// The report's line (LARP_DIAGNOSTICS builds; at Debug).
void report(f64 frames);

// Fills ListHooks' query_begin, query_end, query_hand_over, query_take_over
// and host_list_hold_answers, and DrawHooks' host_list_queries_open and
// query_drawn, from this module and QueryHooks.
void install() noexcept;

namespace detail {
// Tests and refdiff: the diagnostics feature's parts on or off (the default:
// LARP_DIAGNOSTICS).
void set_diagnostics(bool on) noexcept;
[[nodiscard]] bool diagnostics() noexcept;
// The counters (query.rs's C_*), counted where diagnostics are on.
void count(usize at, u64 n) noexcept;
inline constexpr usize kBegins = 0, kEnds = 5, kResolves = 10, kResolvedN = 15, kBeyond = 20, kResolvedBeyond = 21,
                       kNested = 22, kSegments = 23, kSplit = 24, kCut = 25, kOpenAtClose = 26, kUnbegun = 27,
                       kNoneDrawn = 28, kNoSlot = 29, kFull = 30, kTwice = 31, kSomeDropped = 32, kBands = 33,
                       kLate = 37, kDraws = 38, kDrawsDropped = 39, kChunks = 40, kCounters = 41;
// A query type's place among the counters of each kind.
[[nodiscard]] usize type_place(u32 kind) noexcept;
// The counters since the last report, taken.
[[nodiscard]] std::array<u64, kCounters> take_counters() noexcept;
// The report's line, the counters taken.
[[nodiscard]] std::string report_line(f64 frames);
}  // namespace detail

}  // namespace larp::gpu::query
