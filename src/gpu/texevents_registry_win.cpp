// texevents.rs's registry: the host textures, the entries by address, what
// each title slot shows, the holds, and the uploads with their queue; with
// the diagnostics, their counts, the check, the doubts followed, the levels
// not there at a read and the report.
#include <windows.h>
#include <d3d12.h>

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstring>
#include <deque>
#include <format>
#include <iterator>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <system_error>
#include <thread>
#include <tuple>
#include <utility>
#include <variant>

#include "larp/core/log.h"
#include "larp/gpu/descriptor_stage.h"
#include "larp/gpu/frame.h"
#include "larp/gpu/texevents.h"

namespace larp::gpu::texevents {

static_assert(sizeof(PlacedFootprint) == sizeof(D3D12_PLACED_SUBRESOURCE_FOOTPRINT));
static_assert(offsetof(PlacedFootprint, row_pitch) == offsetof(D3D12_PLACED_SUBRESOURCE_FOOTPRINT, Footprint.RowPitch));
static_assert(sizeof(resource::ResourceDesc) == sizeof(D3D12_RESOURCE_DESC));

// ---- ResourceRef ----

ResourceRef ResourceRef::adopt(ID3D12Resource* resource) noexcept {
  ResourceRef r;
  r.p_ = resource;
  return r;
}
ResourceRef ResourceRef::share(ID3D12Resource* resource) noexcept {
  if (resource != nullptr) resource->AddRef();
  return adopt(resource);
}
ResourceRef::ResourceRef(const ResourceRef& other) noexcept : p_(other.p_) {
  if (p_ != nullptr) p_->AddRef();
}
ResourceRef::~ResourceRef() {
  if (p_ != nullptr) p_->Release();
}

namespace {

constexpr std::string_view kModule = "larp_gpu::texevents";
constexpr auto kRelaxed = std::memory_order_relaxed;

using detail::add;
using Clock = std::chrono::steady_clock;

// The start of a timed stretch (diagnostics only), and the microseconds since.
std::optional<Clock::time_point> began() {
  if (!diagnostics()) return std::nullopt;
  return Clock::now();
}
u64 us_since(const std::optional<Clock::time_point>& at) {
  if (!at) return 0;
  return static_cast<u64>(std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - *at).count());
}

void fetch_max(std::atomic<u64>& a, u64 v) noexcept {
  u64 seen = a.load(kRelaxed);
  while (seen < v && !a.compare_exchange_weak(seen, v, kRelaxed)) {
  }
}

u64 minus(u64 a, u64 b) noexcept { return a > b ? a - b : 0; }

const D3D12_RESOURCE_DESC& host_desc_of(const resource::ResourceDesc& d) noexcept {
  return *reinterpret_cast<const D3D12_RESOURCE_DESC*>(&d);
}

ID3D12Device* device() {
  const auto hook = texevents_hooks().host_device;
  return hook != nullptr ? hook() : nullptr;
}
u64 host_finished() {
  const auto hook = texevents_hooks().host_finished;
  return hook != nullptr ? hook() : 0;
}
u64 host_started() {
  const auto hook = texevents_hooks().host_started;
  return hook != nullptr ? hook() : 0;
}

const descriptor::Placed* placed_view(const descriptor::View& view) noexcept {
  const auto* const p = std::get_if<descriptor::Placed>(&view);
  return p != nullptr && !p->unordered ? p : nullptr;
}

// Host textures of the registry alive, and their bytes; by size class; made
// and retired by event kind; made by who needed them first; those the host
// had no memory for; those made with another description than described.
std::atomic<u64> g_alive[2];
std::atomic<u64> g_alive_by[detail::kSizes.size() + 1][2];
std::atomic<u64> g_made[4], g_retired[4], g_made_by[3], g_not_made, g_made_unlike;

// Events numbered in their order.
std::atomic<u64> g_serial{1};

// A texture the title placed, by its start address.
struct Entry {
  resource::Words key{};
  // The first level its last event showed.
  u32 first = 0;
  u64 serial = 0;
  usize kind = 0;
  std::shared_ptr<const Shape> shape;
  std::shared_ptr<Hosted> hosted;
  u64 frame = 0;
  // For the check: the hash of the bytes read for its last upload; the
  // title's return chain of its last event.
  std::optional<std::array<u8, 32>> hash;
  std::array<u64, 6> chain{};
};

// What a title slot shows: the address, the description key and the view
// words it was made from.
struct Shown {
  u64 address = 0;
  resource::Words key{};
  std::array<u32, 10> view{};
};

using Slots = std::vector<std::pair<u64, std::shared_ptr<Hosted>>>;

struct Registry {
  std::map<u64, Entry> entries;
  // Title slots whose host slot shows a texture of the registry: by handle
  // the view it was made from, and by address the handles and textures.
  std::map<u64, Shown> by_handle;
  // Title slots whose record a texture event wrote, with that record's key.
  std::map<u64, u64> written;
  std::map<u64, Slots> by_address;
  // Title slots whose host slot still shows a texture whose memory the title
  // released.
  std::map<u64, std::pair<Shown, std::shared_ptr<Hosted>>> lingering;
  // By mip handle, in the order exchanged: the entries that wait behind the
  // handle's entry until a drain has sent their texture's copies.
  std::map<u64, std::vector<Entry>> waiting;
  // Where the check goes on.
  u64 cursor = 0;

  void forget_slot(u64 handle) {
    lingering.erase(handle);
    const auto shown = by_handle.find(handle);
    if (shown == by_handle.end()) return;
    const u64 at = shown->second.address;
    by_handle.erase(shown);
    if (const auto slots = by_address.find(at); slots != by_address.end()) {
      std::erase_if(slots->second, [handle](const auto& s) { return s.first == handle; });
      if (slots->second.empty()) by_address.erase(slots);
    }
  }

  // The title slot at `handle` is made from `view` of the texture `found`
  // has, or (none) shows no texture of the registry.
  void show(u64 handle, const descriptor::View& view, const Found& found) {
    forget_slot(handle);
    const auto* const p = std::get_if<descriptor::Placed>(&view);
    if (!found.ok() || p == nullptr) return;
    const u64 at = detail::address(p->desc);
    Shown shown;
    shown.address = at;
    shown.key = resource::placed_desc_key(p->resource);
    std::copy_n(p->desc.begin(), 10, shown.view.begin());
    by_handle.insert_or_assign(handle, shown);
    by_address[at].emplace_back(handle, found.hosted);
  }

  // The entry at `address` leaves the registry, and those waiting behind it.
  void remove_entry(u64 address) {
    if (const auto e = entries.find(address); e != entries.end()) {
      const std::shared_ptr<Hosted> hosted = std::move(e->second.hosted);
      entries.erase(e);
      hosted->leave();
    }
    if (!waiting.empty()) {
      if (const auto w = waiting.find(address); w != waiting.end()) {
        const std::vector<Entry> behind = std::move(w->second);
        waiting.erase(w);
        for (const Entry& e : behind) e.hosted->leave();
      }
    }
  }

  // No entry at `address` after an event that makes none.
  void unplace(u64 address) {
    remove_entry(address);
    descriptor::stage::left(address, address + 1);
  }

  // The starts of the entries whose range meets [start, end).
  [[nodiscard]] std::vector<u64> meeting(u64 start, u64 end) const {
    std::vector<u64> out;
    if (auto before = entries.lower_bound(start); before != entries.begin()) {
      --before;
      if (before->second.shape->meets(before->first, start, end)) out.push_back(before->first);
    }
    if (start < end)
      for (auto e = entries.lower_bound(start); e != entries.end() && e->first < end; ++e) out.push_back(e->first);
    return out;
  }
};

std::mutex g_registry_mu;
Registry g_registry;

// What an upload's bytes are.
enum class Bytes : u8 {
  // Not read yet.
  Waiting,
  // The texture thread or a drain reads them.
  Reading,
  // Read: detiled into upload memory (none: not detiled, or no memory), and
  // the bytes counted against the bound.
  Read,
  // The texture's memory was released, or a drain took the upload.
  Dropped,
};

// An upload whose bytes are read after its event: by the texture thread, or
// by the drain if that comes first.
struct Late {
  std::shared_ptr<Hosted> hosted;
  std::shared_ptr<const Shape> shape;
  u64 address = 0;
  std::mutex mu;
  std::condition_variable settled;
  Bytes state = Bytes::Waiting;
  ResourceRef buffer;
  u64 offset = 0;
  u64 counted = 0;
};

struct Pending {
  std::shared_ptr<Late> late;
  u64 frame = 0;
};

struct Arena {
  ResourceRef buffer;
  u8* data = nullptr;
  u64 used = 0;
};

// What Queue::cut lacks, and what make_upload makes for it.
struct Want {
  bool own = false;
  u64 len = 0;
};
struct Made {
  bool own = false;
  ResourceRef buffer;
  u8* data = nullptr;
};

struct Queue {
  std::vector<Pending> uploads;
  std::vector<u64> mirrors;
  Slots unbind;
  // The upload bytes that wait, counted against kBound.
  u64 bytes = 0;
  std::optional<Arena> arena;
  // Uploads of texture objects the title fills.
  std::vector<ObjectUpload> objects;

  // `len` bytes of upload memory. `made`: a buffer made for this cut, used
  // if it is the one lacking; what is left of it (or the arena it replaced)
  // stays in `made` for the caller to drop outside the lock. The error: what
  // to make first.
  std::variant<Cut, Want> cut(u64 len, std::optional<Made>& made) {
    if (len > kOwnUpload) {
      if (made && made->own) {
        Cut c{std::move(made->buffer), 0, made->data};
        made.reset();
        return c;
      }
      return Want{true, len};
    }
    len = (len + kPlacement - 1) / kPlacement * kPlacement;
    if (!arena || arena->used + len > kArena) {
      if (!made || made->own) return Want{false, 0};
      std::optional<Arena> old = std::move(arena);
      arena = Arena{std::move(made->buffer), made->data, 0};
      if (old)
        made = Made{false, std::move(old->buffer), old->data};
      else
        made.reset();
    }
    Arena& a = *arena;
    const u64 at = a.used;
    a.used += len;
    return Cut{a.buffer, at, a.data + at};
  }
};

std::mutex g_queue_mu;
Queue g_queue;

std::optional<Made> make_upload(const Want& want) {
  const TexeventsHooks& hooks = texevents_hooks();
  if (device() == nullptr || hooks.host_upload_buffer == nullptr) return std::nullopt;
  ID3D12Resource* buffer = nullptr;
  u8* data = nullptr;
  if (!hooks.host_upload_buffer(want.own ? want.len : kArena, &buffer, &data) || buffer == nullptr) return std::nullopt;
  if (!want.own && hooks.host_name != nullptr) hooks.host_name(buffer, "texture events' upload memory");
  return Made{want.own, ResourceRef::adopt(buffer), data};
}

// `len` bytes of upload memory for `then`, run under the queue's lock, if
// `may` allows it there. None: not allowed, or the host has no memory.
template <typename May, typename Then>
std::optional<Cut> upload_then(u64 len, May&& may, Then&& then) {
  Want want;
  {
    const std::lock_guard lock(g_queue_mu);
    if (!may(g_queue)) return std::nullopt;
    std::optional<Made> none;
    auto cut = g_queue.cut(len, none);
    if (auto* const c = std::get_if<Cut>(&cut)) {
      then(g_queue, *c);
      return std::move(*c);
    }
    want = std::get<Want>(cut);
  }
  // (Made outside the lock; what is left over is let go outside it too.)
  std::optional<Made> made = make_upload(want);
  if (!made) return std::nullopt;
  const std::lock_guard lock(g_queue_mu);
  if (!may(g_queue)) return std::nullopt;
  auto cut = g_queue.cut(len, made);
  auto* const c = std::get_if<Cut>(&cut);
  if (c == nullptr) return std::nullopt;
  then(g_queue, *c);
  return std::move(*c);
}

// descriptor::stage::changed for the address: what a staged view shows there
// is another texture now.
void told(u64 address) { descriptor::stage::changed(address, address + 1); }

// Slots held on what they show (hold): the record's key, the texture waited
// for, whether the drain was told, and whether the slot showed nothing.
struct HeldSlot {
  u64 key = 0;
  std::shared_ptr<Hosted> hosted;
  bool due = false;
  bool nothing = false;
  // Submissions started and the frame when the hold began.
  u64 started = 0;
  u64 frame = 0;
};
std::mutex g_held_mu;
std::map<u64, HeldSlot> g_held;
std::atomic<u64> g_holding{0};
// The most submissions and frames a slot, and a freed slot, was held for,
// since the last line.
std::array<std::atomic<u64>, 2> g_held_most{}, g_freed_most{};

void given_up(usize why) { add(stats::GIVEN_UP + why, 1); }

// A hold ended with its flip.
void flipped(const HeldSlot& h) {
  add(stats::FLIPS, 1);
  if (!diagnostics()) return;
  const u64 subs = minus(host_started(), h.started), frames = minus(detail::frame_now(), h.frame);
  add(stats::HELD_SUBMISSIONS, subs);
  add(stats::HELD_FRAMES, frames);
  fetch_max(g_held_most[0], subs);
  fetch_max(g_held_most[1], frames);
}

// A write that came while a list could run before the copy (a making or a
// hold begun), apart when nothing ran.
void exposed(usize showed, std::optional<bool> early) {
  if (early == false) add(stats::EXPOSED + showed, 1);
  if (early == true) add(stats::IDLE + showed, 1);
}

// Released textures a slot still shows: (submission, frame, handle, texture).
struct Lingering {
  u64 number = 0;
  u64 frame = 0;
  u64 handle = 0;
  std::shared_ptr<Hosted> hosted;
};
std::mutex g_linger_mu;
std::vector<Lingering> g_linger;
std::atomic<u64> g_lingering{0};
constexpr u64 kLingerFrames = 2;

// Freed title slots whose host slot keeps the texture it showed until the
// title's pool has the slot back.
struct Freed {
  // Submissions started and the frame at the free.
  u64 began = 0;
  u64 frame = 0;
  // The texture the slot shows, kept alive while it does.
  std::shared_ptr<Hosted> showed;
};
std::mutex g_freed_mu;
std::map<u64, Freed> g_freed;
std::atomic<u64> g_freed_count{0};

// One event at a time.
std::mutex g_event_mu;

// The frame of the last drain (diagnostics: a frame's first settles the
// doubts and runs the check).
std::atomic<u64> g_take_frame{~u64{0}};

bool give_up_hold(u64 handle) {
  if (g_holding.load(kRelaxed) == 0) return false;
  const std::lock_guard lock(g_held_mu);
  if (g_held.erase(handle) == 0) return false;
  g_holding.fetch_sub(1, kRelaxed);
  return true;
}

Found find(const Registry& r, const descriptor::View& view) {
  Found none;
  const descriptor::Placed* const p = placed_view(view);
  if (p == nullptr) return none;
  const u64 at = detail::address(p->desc);
  if (at == 0) {
    none.miss = Miss::NoMemory;
    return none;
  }
  const resource::Words key = resource::placed_desc_key(p->resource);
  const auto e = r.entries.find(at);
  if (e == r.entries.end()) {
    const bool handle = descriptor::mip_is_handle(at);
    none.miss = handle ? Miss::Creation : Miss::NoEntry;
    none.count = handle ? stats::CREATION_NULL : stats::NO_TEXTURE_NONE;
    return none;
  }
  if (e->second.key != key) {
    none.count = stats::NO_TEXTURE_OTHER;
    return none;
  }
  Found found;
  found.clamped = e->second.first != resource::first_mip(p->desc);
  std::copy_n(p->desc.begin(), 10, found.words.begin());
  const Shape& s = *e->second.shape;
  if (s.held > 0 && !detail::from_level(found.words, s.base, s.held, s.levels)) {
    none.count = stats::NO_TEXTURE_OTHER;
    none.clamped = found.clamped;
    return none;
  }
  found.hosted = e->second.hosted;
  return found;
}

// ---- Doubts (diagnostics) ----

// What an entry is doubted for: its bytes changed after its event (the
// check), an event named memory it holds, a write of ours landed in it, the
// levels it shows were not all there at its read.
constexpr usize kChanged = 0, kOverlap = 1, kOwnWrite = 2, kNotThere = 3, kDoubts = 4;
// Frames a doubt is followed before it is said to stand.
constexpr u64 kWait = 120;
// Doubts followed at once, at most.
constexpr usize kOpenBound = usize{1} << 16;

using EntryId = std::pair<u64, u64>;
struct Doubt {
  usize kind = 0;
  EntryId entry;
  std::optional<EntryId> other;
  u64 found = 0;
  std::string seen;
};
struct Doubts {
  std::vector<Doubt> open;
  // The open ones and those found standing: a doubt is followed once.
  std::set<std::tuple<usize, EntryId, std::optional<EntryId>>> known;
};
std::mutex g_doubts_mu;
Doubts g_doubts;
// Since the start, per kind of doubt: found, settled by a later event at the
// address, settled by the entry leaving, standing after kWait frames, not
// followed (over the bound); the most frames a settled one took; the frames
// the settled ones took, summed.
constexpr usize kFound = 0, kSuperseded = 1, kLeft = 2, kStanding = 3, kUnfollowed = 4, kLongest = 5, kTook = 6;
std::array<std::array<std::atomic<u64>, 7>, kDoubts> g_followed{};
std::array<std::atomic<u64>, kDoubts> g_standing_said{};

// Follows a doubt about `entry` (and `other`) found in `found`. Called with
// the registry's lock held.
void follow(usize kind, EntryId entry, std::optional<EntryId> other, u64 found, std::string seen) {
  const std::lock_guard lock(g_doubts_mu);
  if (!g_doubts.known.emplace(kind, entry, other).second) return;
  g_followed[kind][kFound].fetch_add(1, kRelaxed);
  if (g_doubts.open.size() >= kOpenBound) {
    g_doubts.known.erase({kind, entry, other});
    g_followed[kind][kUnfollowed].fetch_add(1, kRelaxed);
    return;
  }
  g_doubts.open.push_back(Doubt{kind, entry, other, found, std::move(seen)});
}

// How an entry stands against a doubt about its event: still that event's
// (none), or settled: by a later event at its address (true), by leaving
// the registry (false).
std::optional<bool> settled(const Registry& r, EntryId id) {
  const auto e = r.entries.find(id.first);
  if (e == r.entries.end()) return false;
  if (e->second.serial == id.second) return std::nullopt;
  return true;
}

// An entry as a log line says it.
std::string described(const Registry& r, u64 address, u64 frame) {
  static constexpr std::array<std::string_view, 4> kKinds = {"new address", "same address other levels",
                                                             "same address another texture", "same texture again"};
  const auto e = r.entries.find(address);
  if (e == r.entries.end()) return std::format("{:#x} (no entry)", address);
  const Entry& n = e->second;
  std::string key = "[";
  for (usize i = 0; i < n.key.size(); ++i) key += std::format("{}{:x}", i == 0 ? "" : ", ", n.key[i]);
  key += "]";
  return std::format(
      "{:#x}+{:#x} (read {:#x}) first level {} of {}, by a {} event {} frames ago (the title's return chain {}), "
      "description {}",
      address, n.shape->len, n.shape->size, n.first, n.shape->layout.desc.mips, kKinds[n.kind < 4 ? n.kind : 3],
      minus(frame, n.frame), detail::chain_text(n.chain), key);
}

// The first title level of `shape` from which every level's bytes at
// `address` are there now (texture::mapped_bytes), the levels from `l` on
// being the pieces detail::runs gives for `l`; kNoneThere: not even the
// smallest level.
u32 complete_from(u64 address, const Shape& shape) {
  const auto mapped = texevents_hooks().texture_mapped_bytes;
  const auto there = [&](const std::vector<std::pair<u64, u64>>& pieces) {
    for (const auto& [at, len] : pieces) {
      const u64 n = mapped != nullptr
                        ? mapped(reinterpret_cast<const u8*>(static_cast<usize>(address + at)), static_cast<usize>(len))
                        : len;
      if (n < len) return false;
    }
    return true;
  };
  const u32 end = std::max(shape.layout.desc.mips, shape.held + 1);
  for (u32 level = shape.held; level < end; ++level) {
    if (const auto pieces = detail::runs(shape.layout, level)) {
      if (there(*pieces)) return level;
    } else if (level == shape.held && there(shape.runs)) {
      return level;
    }
  }
  return kNoneThere;
}

// The levels an entry shows were not all there at its read (`missing`
// bytes of them, read as zeros): counted, and followed. Called with the
// registry's lock held.
void not_there(const Registry& r, EntryId entry, const Shape& shape, u64 missing, bool at_drain, u64 frame) {
  if (missing == 0) return;
  add(stats::MISSING_READS, 1);
  add(stats::MISSING_BYTES, missing);
  u64 shown = 0;
  for (const auto& run : shape.runs) shown += run.second;
  std::string seen = std::format("{:#x} of the {:#x} bytes of its shown levels not there at its {} read", missing,
                                 shown, at_drain ? "drain's" : "event's");
  static std::atomic<u64> said{0};
  if (said.fetch_add(1, kRelaxed) < 16)
    detail::emit(std::format("texture events: the levels an entry shows were not all there at its read (zeros shown "
                             "until a later event at its address or its release; followed) entry={} seen={}",
                             described(r, entry.first, frame), seen),
                 true);
  follow(kNotThere, entry, std::nullopt, frame, std::move(seen));
}

// Settles the doubts a later event or a release answered, and says the first
// that stood for kWait frames.
void settle(u64 frame) {
  constexpr u64 kSaidBound = 32;
  std::vector<Doubt> open;
  {
    const std::lock_guard lock(g_doubts_mu);
    if (g_doubts.open.empty()) return;
    open = std::exchange(g_doubts.open, {});
  }
  const std::lock_guard lock(g_registry_mu);
  const Registry& r = g_registry;
  std::vector<Doubt> kept;
  kept.reserve(open.size());
  std::vector<std::tuple<usize, EntryId, std::optional<EntryId>>> done;
  for (Doubt& doubt : open) {
    std::optional<bool> answer;
    if (doubt.other && doubt.kind == kOverlap) {
      // An overlap stands while both entries are there and their ranges
      // meet, whatever events came at their addresses.
      const auto range = [&r](u64 a) -> std::optional<std::pair<u64, u64>> {
        const auto e = r.entries.find(a);
        if (e == r.entries.end()) return std::nullopt;
        return std::pair{a, a + std::max<u64>(e->second.shape->len, 1)};
      };
      const auto a = range(doubt.entry.first), b = range(doubt.other->first);
      if (a && b) {
        if (a->second <= b->first || b->second <= a->first) answer = true;
      } else {
        answer = false;
      }
    } else {
      answer = settled(r, doubt.entry);
    }
    const u64 took = minus(frame, doubt.found);
    auto& count = g_followed[doubt.kind];
    if (answer) {
      count[*answer ? kSuperseded : kLeft].fetch_add(1, kRelaxed);
      fetch_max(count[kLongest], took);
      count[kTook].fetch_add(took, kRelaxed);
      done.emplace_back(doubt.kind, doubt.entry, doubt.other);
    } else if (took >= kWait) {
      count[kStanding].fetch_add(1, kRelaxed);
      if (g_standing_said[doubt.kind].fetch_add(1, kRelaxed) < kSaidBound) {
        static constexpr std::array<std::string_view, kDoubts> kWhat = {
            "an entry's bytes changed after its event and no later event came at its address (a class with no event)",
            "an event named memory an entry of another start holds and neither has had a later event or left (a "
            "release with no event, or shown ranges that overlap)",
            "a write of ours landed in an entry's range and it has had no later event (a level shown before its "
            "bytes, or a release with no event)",
            "the levels an entry shows were not all there at its read and it has had no later event or release "
            "(zeros shown where the bytes were missing)",
        };
        detail::emit(
            std::format("texture events: {}, {} frames on entry={} other={} seen={} frames_since_found={}",
                        kWhat[doubt.kind], kWait, described(r, doubt.entry.first, frame),
                        doubt.other ? described(r, doubt.other->first, frame) : std::string(), doubt.seen, took),
            true);
      }
    } else {
      kept.push_back(std::move(doubt));
    }
  }
  const std::lock_guard doubts(g_doubts_mu);
  for (const auto& key : done) g_doubts.known.erase(key);
  // (Found during the settling: after the ones kept.)
  for (Doubt& d : g_doubts.open) kept.push_back(std::move(d));
  g_doubts.open = std::move(kept);
}

// The check's part of a frame: up to 64 MiB of entries' bytes hashed again,
// each compared with its hash at its upload; a change is followed.
void check(u64 frame) {
  constexpr usize kCheckBytesAFrame = usize{64} << 20;
  struct Item {
    u64 address;
    std::shared_ptr<const Shape> shape;
    std::array<u8, 32> hash;
    u64 serial;
  };
  std::vector<Item> batch;
  {
    const std::lock_guard lock(g_registry_mu);
    Registry& r = g_registry;
    usize sum = 0;
    const u64 cursor = r.cursor;
    std::optional<u64> last;
    const auto visit = [&](auto from, auto to) {
      for (auto e = from; e != to; ++e) {
        if (sum >= kCheckBytesAFrame) return false;
        last = e->first;
        if (e->second.hash) {
          sum += e->second.shape->size;
          batch.push_back(Item{e->first, e->second.shape, *e->second.hash, e->second.serial});
        }
      }
      return true;
    };
    if (visit(r.entries.lower_bound(cursor), r.entries.end())) visit(r.entries.begin(), r.entries.lower_bound(cursor));
    r.cursor = last ? *last + 1 : 0;
  }
  const auto at = began();
  for (const Item& item : batch) {
    u64 missing = 0;
    const auto bytes =
        detail::title_runs(item.address, item.shape->size, item.shape->runs, detail::Reader::Check, missing);
    const std::array<u8, 32> now = detail::hash_runs(bytes, item.shape->runs);
    u64 read = 0;
    for (const auto& run : item.shape->runs) read += run.second;
    add(stats::CHECK_BYTES, read);
    if (now == item.hash) continue;
    const std::lock_guard lock(g_registry_mu);
    const auto e = g_registry.entries.find(item.address);
    if (e != g_registry.entries.end() && e->second.serial == item.serial) {
      e->second.hash = now;
      follow(kChanged, {item.address, item.serial}, std::nullopt, frame,
             std::format("changed {} frames after its event", minus(frame, e->second.frame)));
    }
  }
  add(stats::CHECK_US, us_since(at));
}

// The first submission whose lists `fresh`'s copy goes ahead of: its
// drain's, or the next one if it has not been drained.
u64 copy_before(const Hosted& fresh) {
  const u64 sent = fresh.sent();
  return sent == 0 ? host_started() + 1 : sent;
}

// A stage binds `view` of entry `e`: its levels against those its host
// texture has bytes of (texlevels).
void drawn(const descriptor::Placed& p, const Entry& e) {
  const auto bound = texevents_hooks().texlevels_bound;
  if (bound == nullptr) return;
  const u32 mips = e.shape->layout.desc.mips;
  const u32 first = resource::first_mip(p.desc);
  const u32 end = p.desc[5] == ~u32{0} ? mips : static_cast<u32>(std::min<u64>(u64{first} + p.desc[5], mips));
  const u32 held = e.shape->held;
  const u32 shown = std::max(first, held);
  const u32 present = e.hosted->present();
  usize kind = kLevelsNotDrained;
  if (present == kNeverRead)
    kind = e.hosted->ready() ? kLevelsNever : kLevelsNotDrained;
  else if (present > shown)
    kind = kLevelsMissing;
  else if (e.hosted->ready())
    kind = kLevelsFull;
  LevelsTex tex = detail::brief_of(e.key);
  tex.address = detail::address(p.desc);
  tex.bytes = e.shape->len;
  tex.registry = true;
  bound(kind, first < held, tex, first, end, held, present);
}

// Whether a list sent before `fresh`'s copy can read a slot made of it now:
// none if its copy is ahead of every reader; true if no submission runs.
std::optional<bool> exposure(const Hosted& fresh) {
  if (fresh.copied_before_any_reader()) return std::nullopt;
  return host_finished() >= host_started();
}

void read_late(Late& late, bool by_drain);

// The texture thread's queue.
struct TextureThread {
  std::mutex mu;
  std::condition_variable wake;
  std::deque<std::shared_ptr<Late>> work;
  bool running = false;
};

// Hands the upload to the texture thread (started at the first), which reads
// its bytes; with no thread the drains read them.
void send_late(const std::shared_ptr<Late>& late) {
  static TextureThread* const thread = [] {
    auto* const t = new TextureThread;  // lives as long as its thread: the process
    try {
      std::thread([t] {
        SetThreadDescription(GetCurrentThread(), L"larp-textures");
        if (const auto hook = texevents_hooks().host_frame_thread; hook != nullptr) hook();
        for (;;) {
          std::shared_ptr<Late> next;
          {
            std::unique_lock lock(t->mu);
            t->wake.wait(lock, [t] { return !t->work.empty(); });
            next = std::move(t->work.front());
            t->work.pop_front();
          }
          read_late(*next, false);
        }
      }).detach();
      t->running = true;
    } catch (const std::system_error& e) {
      log_text(Level::Warn, kModule,
               std::string("texture events: no texture thread, the drains read the textures' bytes: ") + e.what());
    }
    return t;
  }();
  if (!thread->running) return;
  {
    const std::lock_guard lock(thread->mu);
    thread->work.push_back(late);
  }
  thread->wake.notify_one();
}

// Reads the upload's bytes and detiles them into upload memory, if no one
// has yet. `by_drain`: the drain reads what the texture thread has not
// reached (and waits for one it is reading).
void read_late(Late& late, bool by_drain) {
  {
    std::unique_lock lock(late.mu);
    while (by_drain && late.state == Bytes::Reading) late.settled.wait(lock);
    if (late.state != Bytes::Waiting) return;
    late.state = Bytes::Reading;
  }
  const auto read_began = began();
  // The state after the read, unless a release dropped the upload meanwhile.
  const auto settle = [&late](Bytes to, ResourceRef buffer = {}, u64 offset = 0, u64 counted = 0) {
    bool kept = false;
    {
      const std::lock_guard lock(late.mu);
      kept = late.state == Bytes::Reading;
      if (kept) {
        late.state = to;
        late.buffer = std::move(buffer);
        late.offset = offset;
        late.counted = counted;
      }
    }
    late.settled.notify_all();
    return kept;
  };
  if (late.hosted->texture(by_drain ? Maker::Drain : Maker::Thread) == nullptr) {
    if (settle(Bytes::Read)) {
      add(stats::REFUSED, 1);
      bool gone = false;
      {
        const std::lock_guard lock(g_registry_mu);
        const auto e = g_registry.entries.find(late.address);
        gone = e != g_registry.entries.end() && e->second.hosted == late.hosted;
        if (gone) g_registry.unplace(late.address);
      }
      if (gone) told(late.address);
    }
    return;
  }
  const detail::Footprints* const f = late.shape->footprints(late.hosted->desc());
  std::optional<Cut> memory;
  if (f != nullptr) {
    const u64 total = f->total;
    memory = upload_then(
        total, [by_drain, total](const Queue& q) { return by_drain || q.bytes == 0 || q.bytes + total <= kBound; },
        [by_drain, total](Queue& q, const Cut&) {
          if (!by_drain) q.bytes += total;
        });
  }
  if (f == nullptr || !memory) {
    // (Left to the drain; a drain's uploads nothing.)
    settle(by_drain ? Bytes::Read : Bytes::Waiting);
    return;
  }
  u64 missing = 0;
  const std::span<const u8> tiled =
      detail::title_runs(late.address, late.shape->size, late.shape->runs,
                         by_drain ? detail::Reader::Drain : detail::Reader::Thread, missing);
  std::optional<std::array<u8, 32>> hash;
  if (diagnostics()) hash = detail::hash_runs(tiled, late.shape->runs);
  const bool detiled = detail::detile_into(late.shape->layout, tiled, memory->data, f->parts);
  const u64 counted = by_drain ? 0 : f->total;
  // (Dropped while it was read: the release took nothing from the bound,
  // and the count stays until the next drain.)
  if (!settle(Bytes::Read, detiled ? memory->buffer : ResourceRef{}, memory->offset, counted)) {
    // Released while it was read: the bytes may be anything.
    add(stats::READ_RELEASED, 1);
    return;
  }
  add(by_drain ? stats::DRAIN_READ_US : stats::LATE_US, us_since(read_began));
  if (!detiled) {
    add(stats::NOT_DETILED, 1);
    return;
  }
  add(by_drain ? stats::BYTES_AT_DRAIN : stats::BYTES_AT_EVENT, f->total);
  if (by_drain) add(stats::DEFERRED, 1);
  if (diagnostics()) late.hosted->read_for_copy(late.address, *late.shape, missing);
  if (hash || missing > 0) {
    const std::lock_guard lock(g_registry_mu);
    const auto e = g_registry.entries.find(late.address);
    if (e != g_registry.entries.end() && e->second.hosted == late.hosted) {
      if (hash) e->second.hash = hash;
      if (diagnostics())
        not_there(g_registry, {late.address, e->second.serial}, *late.shape, missing, by_drain, detail::frame_now());
    }
  }
}

// Releases the entries that start in [start, start + len): they leave the
// registry, the slots that show them linger, and their uploads are dropped.
u64 release(u64 start, u64 len, usize why) {
  if (len == 0) return 0;
  add(why, 1);
  const u64 end = start + len < start ? ~u64{0} : start + len;
  descriptor::stage::left(start, end);
  const std::lock_guard lock(g_registry_mu);
  Registry& r = g_registry;
  std::vector<u64> gone;
  for (auto e = r.entries.lower_bound(start); e != r.entries.end() && e->first < end; ++e) gone.push_back(e->first);
  for (const u64 a : gone) {
    r.remove_entry(a);
    told(a);
  }
  add(stats::REMOVED, gone.size());
  if (auto before = r.entries.lower_bound(start); before != r.entries.begin()) {
    --before;
    if (before->second.shape->meets(before->first, start, end)) add(stats::OVERLAP_LEFT, 1);
  }
  std::vector<u64> addresses;
  for (auto a = r.by_address.lower_bound(start); a != r.by_address.end() && a->first < end; ++a)
    addresses.push_back(a->first);
  Slots unbind;
  for (const u64 a : addresses) {
    auto node = r.by_address.extract(a);
    if (node.empty()) continue;
    for (auto& [handle, hosted] : node.mapped()) {
      if (const auto shown = r.by_handle.find(handle); shown != r.by_handle.end()) {
        r.lingering.insert_or_assign(handle, std::pair{shown->second, hosted});
        r.by_handle.erase(shown);
      }
      unbind.emplace_back(handle, hosted);
    }
  }
  {
    const std::lock_guard queue(g_queue_mu);
    Queue& q = g_queue;
    u64 freed = 0;
    for (const Pending& p : q.uploads) {
      if (p.late->address < start || p.late->address >= end) continue;
      ResourceRef dropped;
      {
        const std::lock_guard state(p.late->mu);
        if (p.late->state == Bytes::Dropped) continue;
        if (p.late->state == Bytes::Read) freed += p.late->counted;
        p.late->state = Bytes::Dropped;
        dropped = std::move(p.late->buffer);
      }
      p.late->settled.notify_all();
      add(stats::DROPPED, 1);
    }
    q.bytes = q.bytes > freed ? q.bytes - freed : 0;
    q.unbind.insert(q.unbind.end(), unbind.begin(), unbind.end());
  }
  return gone.size();
}

std::shared_ptr<Late> new_late(std::shared_ptr<Hosted> hosted, std::shared_ptr<const Shape> shape, u64 address) {
  auto late = std::make_shared<Late>();
  late->hosted = std::move(hosted);
  late->shape = std::move(shape);
  late->address = address;
  return late;
}

}  // namespace

// ---- Shape's footprints ----

const detail::Footprints* Shape::footprints(const resource::ResourceDesc& host) const {
  if (!footprints_cell) return nullptr;
  detail::FootprintsCell& cell = *footprints_cell;
  std::call_once(cell.once, [&] {
    cell.value = detail::footprints(host, held - base, base);
    cell.asked.store(true, std::memory_order_release);
  });
  return cell.value ? &*cell.value : nullptr;
}

const detail::Footprints* Shape::footprints_made() const noexcept {
  if (!footprints_cell || !footprints_cell->asked.load(std::memory_order_acquire)) return nullptr;
  return footprints_cell->value ? &*footprints_cell->value : nullptr;
}

// ---- Hosted ----

std::shared_ptr<Hosted> Hosted::make(const Shape& shape, usize kind) {
  if (device() == nullptr) return nullptr;
  const auto desc = resource::placed_host_desc(shape.desc);
  if (!desc) return nullptr;
  std::shared_ptr<Hosted> h(new Hosted);
  h->desc_ = *desc;
  h->title_ = shape.desc;
  h->kind_ = kind;
  return h;
}

std::shared_ptr<Hosted> Hosted::for_handle(const Shape& shape) { return make(shape, kMipHandle); }

std::shared_ptr<Hosted> Hosted::for_loaded(const Shape& shape) {
  std::shared_ptr<Hosted> h = make(shape, kMipHandle);
  if (h) h->rest_ = kShaderRead | static_cast<u32>(D3D12_RESOURCE_STATE_COPY_SOURCE);
  return h;
}

ID3D12Resource* Hosted::texture(Maker by) {
  std::call_once(once_, [&] {
    u32 state = 1;
    ID3D12Device* const dev = device();
    if (dev != nullptr) {
      ID3D12Resource* const texture = resource::placed_host_texture(title_);
      if (texture == nullptr) {
        g_not_made.fetch_add(1, kRelaxed);
      } else {
        const D3D12_RESOURCE_DESC made = texture->GetDesc();
        const u64 bytes = dev->GetResourceAllocationInfo(0, 1, &made).SizeInBytes;
        // What the footprints go by.
        const D3D12_RESOURCE_DESC& d = host_desc_of(desc_);
        const bool unlike = made.Dimension != d.Dimension || made.Width != d.Width || made.Height != d.Height ||
                            made.DepthOrArraySize != d.DepthOrArraySize || made.MipLevels != d.MipLevels ||
                            made.Format != d.Format || made.SampleDesc.Count != d.SampleDesc.Count;
        if (unlike && g_made_unlike.fetch_add(1, kRelaxed) == 0) {
          log_text(Level::Error, kModule,
                   "texture events: a host texture was made with another description than the one its levels' "
                   "footprints were worked out from (said once; counted) made=" +
                       std::to_string(made.Width) + "x" + std::to_string(made.Height) + "x" +
                       std::to_string(made.DepthOrArraySize) + " levels " + std::to_string(made.MipLevels) +
                       " format " + std::to_string(static_cast<u32>(made.Format)) + " described=" +
                       std::to_string(d.Width) + "x" + std::to_string(d.Height) + "x" +
                       std::to_string(d.DepthOrArraySize) + " levels " + std::to_string(d.MipLevels) + " format " +
                       std::to_string(static_cast<u32>(d.Format)));
        }
        g_alive[0].fetch_add(1, kRelaxed);
        g_alive[1].fetch_add(bytes, kRelaxed);
        auto& sized = g_alive_by[detail::size_class(bytes)];
        sized[0].fetch_add(1, kRelaxed);
        sized[1].fetch_add(bytes, kRelaxed);
        g_made[kind_].fetch_add(1, kRelaxed);
        g_made_by[static_cast<usize>(by)].fetch_add(1, kRelaxed);
        texture_ = texture;
        bytes_ = bytes;
        state = 2;
      }
    }
    state_.store(state, std::memory_order_release);
  });
  return texture_;
}

ID3D12Resource* Hosted::made() const noexcept {
  return state_.load(std::memory_order_acquire) == 2 ? texture_ : nullptr;
}

std::optional<u64> Hosted::bytes() const noexcept {
  if (state_.load(std::memory_order_acquire) != 2) return std::nullopt;
  return bytes_;
}

void Hosted::set_sent(u64 number) noexcept {
  u64 none = 0;
  sent_.compare_exchange_strong(none, number, kRelaxed, kRelaxed);
  ready_.store(true, kRelaxed);
}

void Hosted::enter() noexcept {
  entries_.fetch_add(1, kRelaxed);
  left_.store(false, kRelaxed);
}

void Hosted::leave() noexcept {
  if (entries_.fetch_sub(1, kRelaxed) <= 1) {
    entries_.store(0, kRelaxed);
    left_.store(true, kRelaxed);
  }
}

void Hosted::read_for_copy(u64 address, const Shape& shape, u64 missing) {
  present_.store(missing == 0 ? shape.held : complete_from(address, shape), kRelaxed);
}

bool Hosted::copied_before_any_reader() const noexcept {
  const u64 sent = sent_.load(kRelaxed);
  return sent != 0 && host_finished() + 1 >= sent;
}

Hosted::~Hosted() {
  // (One that left before any needed it was never made.)
  if (state_.load(std::memory_order_acquire) != 2 || texture_ == nullptr) return;
  g_alive[0].fetch_sub(1, kRelaxed);
  g_alive[1].fetch_sub(bytes_, kRelaxed);
  auto& by = g_alive_by[detail::size_class(bytes_)];
  by[0].fetch_sub(1, kRelaxed);
  by[1].fetch_sub(bytes_, kRelaxed);
  g_retired[kind_].fetch_add(1, kRelaxed);
  // A running submission may still read it.
  if (const auto retire = texevents_hooks().host_retire; retire != nullptr)
    retire(texture_);
  else
    texture_->Release();
}

// ---- Events ----

void Found::take() noexcept {
  if (clamped) add(stats::CLAMPED, 1);
  if (count) add(*count, 1);
  clamped = false;
  count.reset();
}

void placed(const descriptor::View& view) {
  const descriptor::Placed* const p = placed_view(view);
  if (p == nullptr) return;
  const std::lock_guard one(g_event_mu);
  const auto event_began = began();
  const u64 address = detail::address(p->desc);
  if (address == 0) {
    add(stats::NO_MEMORY, 1);
    return;
  }
  if (descriptor::mip_is_handle(address)) return;
  const resource::ResourceHooks& rh = resource::resource_hooks();
  if (rh.pager_in_arena != nullptr && rh.pager_in_arena(static_cast<usize>(address), 1) && rh.mips_arena_texture != nullptr)
    rh.mips_arena_texture(address, true, p->resource);
  const resource::Words key = resource::placed_desc_key(p->resource);
  const u32 first = resource::first_mip(p->desc);
  const u64 serial = g_serial.fetch_add(1, kRelaxed);
  const auto refuse = [address] {
    {
      const std::lock_guard lock(g_registry_mu);
      g_registry.unplace(address);
    }
    told(address);
  };
  const std::shared_ptr<const Shape> s = shape(key, first, false);
  if (!s) {
    add(stats::NO_LAYOUT, 1);
    refuse();
    return;
  }
  usize kind = kNew;
  std::shared_ptr<Hosted> hosted;
  // Other entries this event's range meets, with their events.
  std::vector<EntryId> others;
  {
    const std::lock_guard lock(g_registry_mu);
    if (const auto e = g_registry.entries.find(address); e != g_registry.entries.end()) {
      if (e->second.key == key && e->second.first == first) {
        kind = kAgain;
        hosted = e->second.hosted;
      } else {
        kind = e->second.key == key ? kLevels : kOther;
      }
    }
    for (const u64 a : g_registry.meeting(address, address + std::max<u64>(s->len, 1))) {
      if (a == address) continue;
      if (const auto e = g_registry.entries.find(a); e != g_registry.entries.end())
        others.emplace_back(a, e->second.serial);
    }
    if (!others.empty()) add(stats::OVERLAPS, 1);
  }
  add(stats::EVENTS + kind, 1);
  const bool refilled = hosted != nullptr;
  if (!refilled) {
    hosted = Hosted::make(*s, kind);
    if (!hosted) {
      add(stats::REFUSED, 1);
      refuse();
      return;
    }
  }
  if (s->footprints(hosted->desc()) == nullptr) {
    add(stats::REFUSED, 1);
    refuse();
    return;
  }
  const u64 frame = detail::frame_now();
  const std::array<u64, 6> chain = diagnostics() ? detail::title_chain() : std::array<u64, 6>{};
  const std::lock_guard lock(g_registry_mu);
  Registry& r = g_registry;
  if (!refilled) {
    hosted->enter();
    Entry entry{key, first, serial, kind, s, hosted, frame, std::nullopt, chain};
    std::shared_ptr<Hosted> old;
    if (const auto e = r.entries.find(address); e != r.entries.end()) {
      old = std::move(e->second.hosted);
      e->second = std::move(entry);
    } else {
      r.entries.emplace(address, std::move(entry));
    }
    if (old) old->leave();
    told(address);
  } else if (const auto e = r.entries.find(address); e != r.entries.end() && e->second.hosted == hosted) {
    e->second.hash.reset();
    e->second.frame = frame;
    e->second.serial = serial;
    e->second.kind = kind;
    if (diagnostics()) e->second.chain = chain;
  }
  // Each overlap is followed until one of the two entries has a later event
  // or leaves.
  if (diagnostics())
    for (const EntryId& other : others) follow(kOverlap, other, EntryId{address, serial}, frame, std::string());
  hosted->queued.fetch_add(1, kRelaxed);
  const std::shared_ptr<Late> late = new_late(hosted, s, address);
  {
    const std::lock_guard queue(g_queue_mu);
    g_queue.uploads.push_back(Pending{late, frame});
  }
  send_late(late);
  add(stats::EVENT_US, us_since(event_began));
}

void slot_writing(u64 handle, u64 key) {
  const std::lock_guard lock(g_registry_mu);
  g_registry.written.insert_or_assign(handle, key);
}

void slot_written(u64 handle) {
  const std::lock_guard lock(g_queue_mu);
  g_queue.mirrors.push_back(handle);
}

void left(const descriptor::View& view) {
  const descriptor::Placed* const p = placed_view(view);
  if (p == nullptr || p->resource[0] == 1) return;
  if (const auto at = resource::object_at(detail::address(p->desc)))
    add(*at == resource::ObjectAt::HostWritten ? stats::LEFT_HOST_WRITTEN : stats::LEFT_CREATED, 1);
}

void released(usize start, usize len) { (void)release(start, len, stats::RELEASES); }
void unmapped(usize at, usize len) { (void)release(at, len, stats::UNMAPS); }
void handle_released(u64 handle) { (void)release(handle, 1, stats::HANDLE_RELEASES); }

void ours(usize at, usize len) {
  if (len == 0) return;
  const auto alias = texevents_hooks().streamed_alias;
  const usize other = alias != nullptr ? alias(at) : 0;
  const usize froms[2] = {at, other};
  for (usize i = 0; i < (other != 0 ? 2u : 1u); ++i) {
    const u64 start = froms[i], end = start + len < start ? ~u64{0} : start + len;
    const std::lock_guard lock(g_registry_mu);
    const std::vector<u64> hit = g_registry.meeting(start, end);
    if (hit.empty()) continue;
    const std::lock_guard queue(g_queue_mu);
    for (const u64 a : hit) {
      const auto e = g_registry.entries.find(a);
      if (e == g_registry.entries.end()) continue;
      add(stats::OWN_WRITES, 1);
      // Followed until the entry has a later event or leaves.
      if (diagnostics())
        follow(kOwnWrite, {a, e->second.serial}, std::nullopt, detail::frame_now(),
               std::format("write {:#x}+{:#x}", start, end - start));
      e->second.hosted->queued.fetch_add(1, kRelaxed);
      g_queue.uploads.push_back(Pending{new_late(e->second.hosted, e->second.shape, a), detail::frame_now()});
    }
  }
}

// ---- Lookups and slots ----

std::optional<bool> peek_ready(const descriptor::View& view) {
  const descriptor::Placed* const p = placed_view(view);
  if (p == nullptr) return std::nullopt;
  const resource::Words key = resource::placed_desc_key(p->resource);
  const std::lock_guard lock(g_registry_mu);
  const auto e = g_registry.entries.find(detail::address(p->desc));
  if (e == g_registry.entries.end() || e->second.key != key) return std::nullopt;
  return e->second.hosted->ready();
}

Found lookup(const descriptor::View& view) {
  Found found;
  {
    const std::lock_guard lock(g_registry_mu);
    found = find(g_registry, view);
  }
  found.take();
  return found;
}

void unshown(u64 handle) {
  const std::lock_guard lock(g_registry_mu);
  g_registry.forget_slot(handle);
}

void not_shown(u64 handle) {
  unshown(handle);
  not_held(handle);
}

void not_held(u64 handle) {
  if (give_up_hold(handle)) given_up(stats::GAVE_UP_OTHER_VIEW);
}

void slot_made(const Making& m) {
  add(stats::SLOT_MADE + m.showed, 1);
  exposed(m.showed, m.early);
  if (!diagnostics() || m.early != false || m.showed == kShowedSame) return;
  const TexeventsHooks& hooks = texevents_hooks();
  if (hooks.texlevels_exposed == nullptr) return;
  const MakingSeen d = m.seen;
  const bool in_flight = hooks.texlevels_in_flight != nullptr && hooks.texlevels_in_flight(d.handle, d.before_sub);
  hooks.texlevels_exposed(m.showed, false, d.moved, d.before, in_flight, [d] {
    const LevelsTex t = detail::brief_of(d.key);
    return std::format(
        "{:#x} first level {} of {}x{}x{} format {} levels {}; the slot showed {}", d.address, d.first, t.width,
        t.height, t.slices, t.format, t.mips,
        d.old_address ? std::format("a texture at {:#x}", *d.old_address) : std::string("nothing of the registry"));
  });
}

void nulled() { add(stats::NULLED, 1); }
void flips_took(u64 us) { add(stats::FLIP_US, us); }

Hold hold(u64 handle, u64 key, const descriptor::View& view, bool for_draw) {
  const descriptor::Placed* const p = placed_view(view);
  if (p == nullptr) return Hold{false, std::nullopt, Found{}};
  if (g_holding.load(kRelaxed) > 0) {
    const std::lock_guard lock(g_held_mu);
    if (const auto h = g_held.find(handle); h != g_held.end() && h->second.key == key && !h->second.due) {
      if (for_draw) add(stats::HELD_BINDS, 1);
      return Hold{true, std::nullopt, Found{}};
    }
  }
  const u64 address = detail::address(p->desc);
  const resource::Words new_key = resource::placed_desc_key(p->resource);
  Found texture;
  std::shared_ptr<Hosted> fresh;
  bool released = false, keep = false;
  usize showed = kShowedNothing;
  std::optional<bool> early;
  MakingSeen seen;
  {
    const std::lock_guard lock(g_registry_mu);
    Registry& r = g_registry;
    // What the slot is made of if it is made: read under the lock the
    // decision is taken under.
    texture = find(r, view);
    // What the slot shows: a texture of the registry, or one whose memory
    // the title released since, which the slot shows until it is made again
    // or its lists have finished.
    std::optional<std::pair<Shown, std::shared_ptr<Hosted>>> showing;
    if (const auto s = r.by_handle.find(handle); s != r.by_handle.end()) {
      if (const auto slots = r.by_address.find(s->second.address); slots != r.by_address.end())
        for (const auto& [h, old] : slots->second)
          if (h == handle) {
            showing.emplace(s->second, old);
            break;
          }
    } else {
      released = true;
      if (const auto l = r.lingering.find(handle); l != r.lingering.end()) showing = l->second;
    }
    if (const auto e = r.entries.find(address); e != r.entries.end() && e->second.key == new_key)
      fresh = e->second.hosted;
    if (!fresh) {
      released = released && showing.has_value();
      // (Kept on the released texture; else made null.)
      if (!released) r.show(handle, view, texture);
    } else {
      const auto written = r.written.find(handle);
      const bool own = written != r.written.end() && written->second == key;
      if (!showing) {
        showed = kShowedNothing;
      } else {
        const Shown& s = showing->first;
        // The record names the mip handle the slot shows: the same texture
        // by its name, the slot's own record or not.
        const bool same_mip_handle = s.address == address && descriptor::mip_is_handle(address);
        if (showing->second == fresh)
          showed = kShowedSame;
        else if (!own && !same_mip_handle)
          showed = kShowedCopied;
        else if (detail::same_texture(s.key, s.view, new_key, p->desc) ||
                 detail::same_but_place(s.key, s.view, new_key, p->desc))
          showed = s.address == address ? kShowedInPlace : kShowedMoved;
        else
          showed = kShowedOther;
      }
      const bool same = showed == kShowedInPlace || showed == kShowedMoved;
      if (released && showing) add(stats::LINGER_MADE + (same ? 1 : 0), 1);
      // Judged on the entry's texture while a newer one of the handle waits
      // for the drain that sends it.
      if (diagnostics() && !r.waiting.empty() && r.waiting.contains(address)) add(stats::HANDLE_MADE_WAITING, 1);
      // The same texture at two residencies, a volume's.
      if (p->desc[1] == 8 && same) add(stats::VOLUME_SAME, 1);
      if (diagnostics()) {
        const Shown* const shown = showing ? &showing->first : nullptr;
        if ((showed == kShowedOther || showed == kShowedMoved) && shown != nullptr && shown->address != address &&
            detail::same_but_place(shown->key, shown->view, new_key, p->desc)) {
          const auto e = r.entries.find(shown->address);
          seen.moved = e != r.entries.end() && showing->second == e->second.hosted;
        }
        seen.handle = handle;
        seen.before_sub = copy_before(*fresh);
        seen.before = own ? kBeforeOwn : kBeforeCopied;
        seen.address = address;
        seen.first = resource::first_mip(p->desc);
        seen.key = new_key;
        if (shown != nullptr) seen.old_address = shown->address;
      }
      // Held on what it shows (below), or made of `texture` and noted so.
      if (showed != kShowedSame) early = exposure(*fresh);
      keep = early.has_value() && (same || showed == kShowedNothing);
      if (!keep) r.show(handle, view, texture);
    }
  }
  std::unique_lock held(g_held_mu, std::defer_lock);
  if (g_holding.load(kRelaxed) > 0) held.lock();
  if (!fresh) {
    // No texture to show: the making reads null, unless the slot shows a
    // released texture: then it keeps it, as the console's slot names
    // memory with nothing loaded yet, until its lists have finished or a
    // record with a texture comes.
    if (held.owns_lock() && g_held.erase(handle) != 0) {
      g_holding.fetch_sub(1, kRelaxed);
      given_up(stats::GAVE_UP_NO_TEXTURE);
    }
    if (released) {
      add(stats::LINGER_KEPT, 1);
      return Hold{true, std::nullopt, Found{}};
    }
    return Hold{false, std::nullopt, std::move(texture)};
  }
  if (keep) {
    if (!held.owns_lock()) held.lock();
    if (const auto h = g_held.find(handle); h != g_held.end()) {
      if (h->second.hosted != fresh) add(stats::HELD_NEWER, 1);
      h->second.key = key;
      h->second.hosted = fresh;
      h->second.due = false;
      h->second.nothing = h->second.nothing && showed == kShowedNothing;
    } else {
      g_held.emplace(handle,
                     HeldSlot{key, fresh, false, showed == kShowedNothing, host_started(), detail::frame_now()});
      g_holding.fetch_add(1, kRelaxed);
      exposed(showed, early);
      const TexeventsHooks& hooks = texevents_hooks();
      if (diagnostics() && early == false && hooks.texlevels_exposed != nullptr) {
        const bool in_flight =
            hooks.texlevels_in_flight != nullptr && hooks.texlevels_in_flight(handle, seen.before_sub);
        hooks.texlevels_exposed(showed, true, seen.moved, 0, in_flight, [] { return std::string(); });
      }
    }
    if (for_draw) add(stats::HELD_BINDS, 1);
    return Hold{true, std::nullopt, Found{}};
  }
  if (held.owns_lock()) {
    if (const auto h = g_held.find(handle); h != g_held.end()) {
      const HeldSlot was = std::move(h->second);
      g_held.erase(h);
      g_holding.fetch_sub(1, kRelaxed);
      switch (showed) {
        case kShowedInPlace:
        case kShowedMoved:
        case kShowedSame:
          flipped(was);
          break;
        case kShowedNothing:
          if (was.nothing)
            flipped(was);
          else
            given_up(stats::GAVE_UP_NOTHING);
          break;
        default:
          given_up(stats::GAVE_UP_OTHER);
          break;
      }
    }
  }
  return Hold{false, Making{showed, early, seen}, std::move(texture)};
}

std::vector<u64> due() {
  std::vector<u64> out;
  if (g_holding.load(kRelaxed) > 0) {
    const std::lock_guard lock(g_held_mu);
    for (auto& [handle, h] : g_held) {
      if (h.hosted->has_left() || h.hosted->copied_before_any_reader()) {
        h.due = true;
        out.push_back(handle);
      }
    }
  }
  return out;
}

void linger(u64 handle, std::shared_ptr<Hosted> hosted, u64 number) {
  add(stats::LINGER_BEGUN, 1);
  {
    const std::lock_guard lock(g_linger_mu);
    g_linger.push_back(Lingering{number, detail::frame_now(), handle, std::move(hosted)});
  }
  g_lingering.fetch_add(1, kRelaxed);
}

std::vector<std::pair<u64, std::shared_ptr<Hosted>>> lingered(u64 finished) {
  std::vector<std::pair<u64, std::shared_ptr<Hosted>>> over;
  if (g_lingering.load(kRelaxed) == 0) return over;
  const u64 frame = detail::frame_now();
  {
    std::unique_lock holding(g_held_mu, std::defer_lock);
    if (g_holding.load(kRelaxed) > 0) holding.lock();
    const std::lock_guard all(g_linger_mu);
    std::unique_lock freed(g_freed_mu, std::defer_lock);
    if (g_freed_count.load(kRelaxed) > 0) freed.lock();
    usize i = 0;
    while (i < g_linger.size()) {
      const Lingering& l = g_linger[i];
      if (l.number <= finished && l.frame + kLingerFrames <= frame &&
          !(holding.owns_lock() && g_held.contains(l.handle)) && !(freed.owns_lock() && g_freed.contains(l.handle))) {
        over.emplace_back(l.handle, std::move(g_linger[i].hosted));
        // (swap_remove)
        if (i + 1 != g_linger.size()) g_linger[i] = std::move(g_linger.back());
        g_linger.pop_back();
      } else {
        ++i;
      }
    }
  }
  if (over.empty()) return over;
  g_lingering.fetch_sub(over.size(), kRelaxed);
  const std::lock_guard lock(g_registry_mu);
  Registry& r = g_registry;
  std::erase_if(over, [&r](const auto& o) {
    if (const auto l = r.lingering.find(o.first); l != r.lingering.end() && l->second.second == o.second)
      r.lingering.erase(l);
    return r.by_handle.contains(o.first);
  });
  return over;
}

bool linger_over(u64 handle) {
  const std::lock_guard lock(g_registry_mu);
  if (g_registry.by_handle.contains(handle)) return false;
  if (g_holding.load(kRelaxed) > 0) {
    const std::lock_guard held(g_held_mu);
    if (g_held.contains(handle)) return false;
  }
  if (g_freed_count.load(kRelaxed) > 0) {
    const std::lock_guard freed(g_freed_mu);
    if (g_freed.contains(handle)) return false;
  }
  return true;
}

void record_as_made(u64 handle) {
  if (give_up_hold(handle)) given_up(stats::GAVE_UP_REVERTED);
}

void tried(u64 handle) {
  const std::lock_guard lock(g_held_mu);
  if (const auto h = g_held.find(handle); h != g_held.end() && h->second.due) {
    g_held.erase(h);
    g_holding.fetch_sub(1, kRelaxed);
    given_up(stats::GAVE_UP_NOT_MADE);
  }
}

void slot_freed(u64 handle) {
  const u64 began_sub = host_started();
  const u64 frame = detail::frame_now();
  bool showed_any = false;
  {
    const std::lock_guard lock(g_registry_mu);
    Registry& r = g_registry;
    r.written.erase(handle);
    std::shared_ptr<Hosted> lingering, shows;
    if (const auto l = r.lingering.find(handle); l != r.lingering.end()) lingering = l->second.second;
    if (const auto s = r.by_handle.find(handle); s != r.by_handle.end())
      if (const auto slots = r.by_address.find(s->second.address); slots != r.by_address.end())
        for (const auto& [h, hosted] : slots->second)
          if (h == handle) {
            shows = hosted;
            break;
          }
    r.forget_slot(handle);
    if (shows) {
      const std::lock_guard queue(g_queue_mu);
      g_queue.unbind.emplace_back(handle, shows);
    }
    const std::shared_ptr<Hosted> showed = shows ? shows : lingering;
    showed_any = showed != nullptr;
    // Under the registry's lock: a making judges the slot under it too.
    const std::lock_guard freed(g_freed_mu);
    if (g_freed.contains(handle)) {
      // Freed again while held back from the pool: the title freed it twice
      // (must be 0).
      add(stats::FREED_RENEWED, 1);
    } else if (showed) {
      g_freed.emplace(handle, Freed{began_sub, frame, showed});
      g_freed_count.fetch_add(1, kRelaxed);
      add(stats::FREED_BEGUN, 1);
    }
  }
  if (showed_any) add(stats::FREED_SHOWING, 1);
  if (give_up_hold(handle)) {
    given_up(stats::GAVE_UP_OTHER_VIEW);
    add(stats::FREED_HELD, 1);
  }
}

void slot_returning(u64 handle) {
  if (g_freed_count.load(kRelaxed) == 0) return;
  Freed f;
  {
    const std::lock_guard freed(g_freed_mu);
    const auto at = g_freed.find(handle);
    if (at == g_freed.end()) return;
    f = std::move(at->second);
    g_freed.erase(at);
  }
  g_freed_count.fetch_sub(1, kRelaxed);
  add(stats::FREED_ENDED, 1);
  if (diagnostics()) {
    const u64 subs = minus(host_started(), f.began), frames = minus(detail::frame_now(), f.frame);
    add(stats::FREED_SUBMISSIONS, subs);
    add(stats::FREED_FRAMES, frames);
    fetch_max(g_freed_most[0], subs);
    fetch_max(g_freed_most[1], frames);
  }
  std::shared_ptr<Hosted> showed = std::move(f.showed);
  descriptor::mirror_now(handle);
  // (The texture is let go after the slot was made again.)
  showed.reset();
}

bool freed_held(u64 handle, const descriptor::View* view, bool for_draw) {
  if (g_freed_count.load(kRelaxed) == 0) return false;
  const std::lock_guard freed(g_freed_mu);
  const auto f = g_freed.find(handle);
  if (f == g_freed.end()) return false;
  if (view != nullptr) {
    g_freed.erase(f);
    g_freed_count.fetch_sub(1, kRelaxed);
    add(stats::FREED_WRITTEN, 1);
    return false;
  }
  if (for_draw) add(stats::FREED_BINDS, 1);
  return true;
}

// ---- Mip handles ----

void handle_shows(u64 handle, const resource::Words& key, u32 first, std::shared_ptr<const Shape> shape,
                  std::shared_ptr<Hosted> hosted) {
  const u64 serial = g_serial.fetch_add(1, kRelaxed);
  const u64 frame = detail::frame_now();
  bool replaced = false;
  {
    const std::lock_guard lock(g_registry_mu);
    Registry& r = g_registry;
    const auto shown = r.entries.find(handle);
    const bool waits = hosted->sent() == 0 && shown != r.entries.end();
    hosted->enter();
    Entry entry{key, first, serial, kLevels, std::move(shape), std::move(hosted), frame};
    if (waits) {
      r.waiting[handle].push_back(std::move(entry));
      add(stats::HANDLE_WAITED, 1);
    } else {
      if (shown != r.entries.end()) {
        const std::shared_ptr<Hosted> old = std::move(shown->second.hosted);
        shown->second = std::move(entry);
        old->leave();
      } else {
        r.entries.emplace(handle, std::move(entry));
      }
      if (const auto w = r.waiting.find(handle); w != r.waiting.end()) {
        const std::vector<Entry> passed = std::move(w->second);
        r.waiting.erase(w);
        add(stats::HANDLE_PASSED, passed.size());
        for (const Entry& e : passed) e.hosted->leave();
      }
      replaced = true;
    }
  }
  if (replaced) told(handle);
}

void handle_sent(u64 handle, const std::shared_ptr<Hosted>& hosted) {
  bool made = false;
  {
    const std::lock_guard lock(g_registry_mu);
    Registry& r = g_registry;
    const auto w = r.waiting.find(handle);
    if (w == r.waiting.end()) return;
    std::vector<Entry>& waiting = w->second;
    const auto at = std::find_if(waiting.begin(), waiting.end(), [&](const Entry& e) { return e.hosted == hosted; });
    if (at == waiting.end()) return;
    Entry entry = std::move(*at);
    // (Those ahead of it are passed.)
    const std::vector<Entry> ahead(std::make_move_iterator(waiting.begin()), std::make_move_iterator(at));
    waiting.erase(waiting.begin(), at + 1);
    if (waiting.empty()) r.waiting.erase(w);
    add(stats::HANDLE_PASSED, ahead.size());
    for (const Entry& e : ahead) e.hosted->leave();
    if (const auto shown = r.entries.find(handle); shown == r.entries.end()) {
      entry.hosted->leave();
    } else {
      const std::shared_ptr<Hosted> old = std::move(shown->second.hosted);
      shown->second = std::move(entry);
      old->leave();
      add(stats::HANDLE_SENT, 1);
      made = true;
    }
  }
  if (made) told(handle);
}

std::vector<u64> slots_showing(u64 address) {
  std::vector<u64> out;
  const std::lock_guard lock(g_registry_mu);
  if (const auto slots = g_registry.by_address.find(address); slots != g_registry.by_address.end())
    for (const auto& s : slots->second) out.push_back(s.first);
  return out;
}

// ---- The drain ----

std::vector<ObjectUpload> take_objects() {
  const std::lock_guard lock(g_queue_mu);
  return std::exchange(g_queue.objects, {});
}

std::optional<Cut> upload_memory(u64 len) {
  return upload_then(len, [](const Queue&) { return true; }, [](Queue&, const Cut&) {});
}

std::optional<std::vector<std::pair<u32, PlacedFootprint>>> Upload::copies() const {
  if (!from || !shape) return std::nullopt;
  const detail::Footprints* const f = shape->footprints_made();
  if (f == nullptr) return std::nullopt;
  std::vector<std::pair<u32, PlacedFootprint>> out;
  out.reserve(f->parts.size());
  for (usize i = 0; i < f->parts.size() && i < f->subresources.size(); ++i) {
    PlacedFootprint footprint = f->parts[i].footprint;
    footprint.offset += offset;
    out.emplace_back(f->subresources[i], footprint);
  }
  return out;
}

std::optional<Drained> take() {
  if (diagnostics()) {
    const u64 frame = detail::frame_now();
    if (g_take_frame.exchange(frame, kRelaxed) != frame) {
      settle(frame);
      check(frame);
      mips::frame();
    }
  }
  const auto drain_began = began();
  const auto unread = [](const Pending& p) {
    const std::lock_guard state(p.late->mu);
    return p.late->state == Bytes::Waiting || p.late->state == Bytes::Reading;
  };
  std::vector<Pending> pending;
  Drained out;
  for (;;) {
    // The uploads no one has read are read here, outside the queue's lock;
    // one the texture thread is reading is waited for.
    std::vector<std::shared_ptr<Late>> late;
    {
      const std::lock_guard lock(g_queue_mu);
      for (const Pending& p : g_queue.uploads)
        if (unread(p)) late.push_back(p.late);
    }
    for (const auto& l : late) read_late(*l, true);
    const std::lock_guard lock(g_queue_mu);
    Queue& q = g_queue;
    if (std::any_of(q.uploads.begin(), q.uploads.end(), unread)) continue;
    if (q.uploads.empty() && q.mirrors.empty() && q.unbind.empty()) return std::nullopt;
    q.bytes = 0;
    pending = std::move(q.uploads);
    out.mirrors = std::move(q.mirrors);
    out.unbind = std::move(q.unbind);
    q.uploads.clear();
    q.mirrors.clear();
    q.unbind.clear();
    break;
  }
  add(stats::DRAINS, 1);
  out.uploads.reserve(pending.size());
  const u64 now = diagnostics() ? detail::frame_now() : 0;
  for (Pending& p : pending) {
    Late& late = *p.late;
    late.hosted->queued.fetch_sub(1, kRelaxed);
    if (diagnostics()) detail::waited(minus(now, p.frame), late.hosted->ready());
    Upload upload;
    upload.hosted = late.hosted;
    {
      const std::lock_guard state(late.mu);
      if (late.state == Bytes::Read && late.buffer) {
        upload.from = std::move(late.buffer);
        upload.offset = late.offset;
        upload.shape = late.shape;
      }
      late.buffer = ResourceRef{};
      late.state = Bytes::Dropped;
    }
    if (upload.from && upload.shape)
      if (const detail::Footprints* const f = upload.shape->footprints_made()) add(stats::COPIES, f->parts.size());
    out.uploads.push_back(std::move(upload));
  }
  add(stats::DRAIN_US, us_since(drain_began));
  return out;
}

// ---- Diagnostics ----

void picked(const descriptor::View& view) {
  if (!diagnostics()) return;
  const descriptor::Placed* const p = placed_view(view);
  if (p == nullptr || p->resource[0] == 1) return;
  const resource::Words key = resource::placed_desc_key(p->resource);
  bool ready = false;
  u32 queued = 0;
  {
    const std::lock_guard lock(g_registry_mu);
    const auto e = g_registry.entries.find(detail::address(p->desc));
    if (e == g_registry.entries.end() || e->second.key != key) return;
    drawn(*p, e->second);
    ready = e->second.hosted->ready();
    queued = e->second.hosted->queued.load(kRelaxed);
  }
  detail::pick_counted(queued > 0, ready);
}

void nulled_naming(const descriptor::View* view) {
  if (!diagnostics() || view == nullptr) return;
  const descriptor::Placed* const p = placed_view(*view);
  if (p != nullptr && descriptor::mip_is_handle(detail::address(p->desc)) && peek_ready(*view).has_value())
    add(stats::NULLED_NAMING, 1);
}

void report(f64 frames) {
  using namespace stats;
  mips::report(frames);
  detail::waits_report(frames);
  if (const auto levels = texevents_hooks().texlevels_report; levels != nullptr) levels(frames);
  const std::array<u64, COUNTS> c = detail::take_counts();
  const auto per = [&](usize i) { return static_cast<f64>(c[i]) / frames; };
  const auto mb = [&](usize i) { return static_cast<f64>(c[i]) / 1e6 / frames; };
  const auto ms = [&](usize i) { return static_cast<f64>(c[i]) / 1e3 / frames; };
  usize entries = 0, slots = 0, handles_waiting = 0;
  {
    const std::lock_guard lock(g_registry_mu);
    entries = g_registry.entries.size();
    slots = g_registry.by_handle.size();
  }
  usize waiting = 0;
  f64 mb_waiting = 0;
  {
    const std::lock_guard lock(g_queue_mu);
    waiting = g_queue.uploads.size();
    mb_waiting = static_cast<f64>(g_queue.bytes) / 1e6;
  }
  detail::emit(std::format(
      "  texture events per frame, placed views: new address {:.1f}, same address other levels {:.1f}, same address "
      "another texture {:.1f}, same texture again {:.1f}; read and detiled {:.2f} MB by the texture thread in {:.2f} "
      "ms, {:.2f} MB by a drain in {:.2f} ms ({:.1f} uploads a drain reached first or over the upload bound), {:.2f} "
      "reads thrown away (their memory released meanwhile); {:.2f} ms in events; left to the texture object at their "
      "address: {:.1f} of a texture the host writes, {:.1f} of a resource object's memory; no console layout {:.2f}, "
      "host texture refused {:.2f}, not detiled {:.2f}; reads of pieces not all there: an entry's by the texture "
      "thread {:.2f}, by a drain {:.2f}, a texture object's host copy's {:.2f}, the check's {:.2f}; entries read with "
      "bytes of their shown levels not there {:.2f}, {:.3f} MB of them (zeros shown until a later event: followed, "
      "the line \"texture events followed\"); views of no memory (address 0: a mip slot's texture before its first "
      "levels), no entry, their slots null {:.2f}",
      per(EVENTS + kNew), per(EVENTS + kLevels), per(EVENTS + kOther), per(EVENTS + kAgain), mb(BYTES_AT_EVENT),
      ms(LATE_US), mb(BYTES_AT_DRAIN), ms(DRAIN_READ_US), per(DEFERRED), per(READ_RELEASED), ms(EVENT_US),
      per(LEFT_HOST_WRITTEN), per(LEFT_CREATED), per(NO_LAYOUT), per(REFUSED), per(NOT_DETILED), per(UNREADABLE),
      per(UNREADABLE + 1), per(UNREADABLE + 2), per(UNREADABLE + 3), per(MISSING_READS), mb(MISSING_BYTES),
      per(NO_MEMORY)));
  detail::emit(std::format(
      "  texture events per frame: drains {:.2f} ({:.1f} subresource copies, {:.2f} ms); records made with no host "
      "texture: another description {:.1f}, no entry {:.1f} (expected 0 in a settled frame), a mip handle with no "
      "texture yet (its creation view) {:.1f} (null by design, not counted with them); views of another first level, "
      "clamped to the levels held {:.1f}; events naming memory an entry of another start holds {:.2f}, writes of ours "
      "into an entry's range {:.2f} (each followed: the line \"texture events followed\")",
      per(DRAINS), per(COPIES), ms(DRAIN_US), per(NO_TEXTURE_OTHER), per(NO_TEXTURE_NONE), per(CREATION_NULL),
      per(CLAMPED), per(OVERLAPS), per(OWN_WRITES)));
  const auto by = [&](usize at, usize n) {
    std::string out;
    for (usize i = 0; i < n; ++i) out += std::format("{}{:.1f}", i == 0 ? "" : "/", per(at + i));
    return out;
  };
  const f64 flips = static_cast<f64>(std::max<u64>(c[FLIPS], 1));
  const std::array<u64, 2> most = {g_held_most[0].exchange(0, kRelaxed), g_held_most[1].exchange(0, kRelaxed)};
  detail::emit(std::format(
      "  texture events per frame, host slots made from a record of the registry (by what the slot showed: the same "
      "texture/nothing/a texture, the record copied into the slot/another texture/the same texture in place, at other "
      "levels or the same (dropped and loaded again)/at another address, at other levels or the same (a fresh "
      "range's swap-in)): {}; of them and of the holds begun, written while a list that may run before the new "
      "texture's copy was unfinished (the copy not sent, or sent behind a submission not finished: a list could read "
      "the texture unfilled; the exposure without holds; the last two are held): {}; written with the copy not sent "
      "and nothing running on the card (no list could read it early; the last two held all the same): {}; holds "
      "begun again for a later texture {:.2f}; flips {:.1f}, held for {:.1f} submissions (the most {}) and {:.2f} "
      "frames (the most {}) on average; binds that found their slot held (the old texture shown, the record naming "
      "the new) {:.1f}; given up: the slot made null (its old texture released; made from its record then) {:.2f}, "
      "its record copied or of another texture now {:.2f}, of a view not the registry's {:.2f}, the texture left the "
      "registry {:.2f}, its record written back to the view shown {:.2f}, nothing made at the drain {:.2f} (expected "
      "0); held now {}; {:.3f} ms of the drain's makings of due slots",
      by(SLOT_MADE, kShowed), by(EXPOSED, kShowed), by(IDLE, kShowed), per(HELD_NEWER), per(FLIPS),
      static_cast<f64>(c[HELD_SUBMISSIONS]) / flips, most[0], static_cast<f64>(c[HELD_FRAMES]) / flips, most[1],
      per(HELD_BINDS), per(GIVEN_UP + GAVE_UP_NOTHING), per(GIVEN_UP + GAVE_UP_OTHER),
      per(GIVEN_UP + GAVE_UP_OTHER_VIEW), per(GIVEN_UP + GAVE_UP_NO_TEXTURE), per(GIVEN_UP + GAVE_UP_REVERTED),
      per(GIVEN_UP + GAVE_UP_NOT_MADE), g_holding.load(kRelaxed), ms(FLIP_US)));
  {
    const std::lock_guard lock(g_registry_mu);
    for (const auto& w : g_registry.waiting) handles_waiting += w.second.size();
  }
  detail::emit(std::format(
      "  texture events per frame, mip handles' textures exchanged before any drain sent them (waiting behind the "
      "handle's entry, which makings show until the drain that sends them) {:.2f}: made the entry by that drain "
      "{:.2f}, passed over for a later one {:.2f}; makings judged on the entry while one waited {:.2f}; waiting now "
      "{}; makings of a volume's view judged the same texture at another residency {:.2f}",
      per(HANDLE_WAITED), per(HANDLE_SENT), per(HANDLE_PASSED), per(HANDLE_MADE_WAITING), handles_waiting,
      per(VOLUME_SAME)));
  detail::emit(std::format(
      "  texture events per frame, slots showing a texture whose memory the title released (the console's slot names "
      "it until the title writes the slot): kept on it at the drain {:.2f}; made from a record with a texture while "
      "they showed it: at once (another texture) {:.2f}, held on it until the new copy runs first (the same texture) "
      "{:.2f}; left on it by a record with no texture yet {:.2f}; made null once the lists sent by then had finished "
      "and two frames gone by {:.2f}, of them with a record naming a mip handle the registry has a texture for {:.2f} "
      "(expected 0); showing one now {}",
      per(LINGER_BEGUN), per(LINGER_MADE), per(LINGER_MADE + 1), per(LINGER_KEPT), per(NULLED), per(NULLED_NAMING),
      g_lingering.load(kRelaxed)));
  const f64 ended = static_cast<f64>(std::max<u64>(c[FREED_ENDED], 1));
  const std::array<u64, 2> freed_most = {g_freed_most[0].exchange(0, kRelaxed), g_freed_most[1].exchange(0, kRelaxed)};
  usize freed_held_now = 0;
  {
    const std::lock_guard lock(g_freed_mu);
    freed_held_now = g_freed.size();
  }
  detail::emit(std::format(
      "  texture events per frame, view slots the title freed while they showed a texture of the registry or a "
      "released one (shown nothing of it from there on: the next record there is another view's) {:.2f}; slots freed "
      "while held on their old texture for a record (among the holds given up for a view not the registry's) {:.2f}; "
      "freed slots kept on what they showed until the title's pool has them back: begun {:.2f}, freed again while "
      "held {:.2f} (expected 0), ended made null as the slot went back to the pool {:.2f}, held for {:.1f} "
      "submissions (the most {}) and {:.2f} frames (the most {}) on average; ended by a view written there while "
      "held {:.2f} (expected 0); binds that found their slot so held (the old texture shown) {:.2f}; held now {}",
      per(FREED_SHOWING), per(FREED_HELD), per(FREED_BEGUN), per(FREED_RENEWED), per(FREED_ENDED),
      static_cast<f64>(c[FREED_SUBMISSIONS]) / ended, freed_most[0], static_cast<f64>(c[FREED_FRAMES]) / ended,
      freed_most[1], per(FREED_WRITTEN), per(FREED_BINDS), freed_held_now));
  const auto three = [](const std::atomic<u64>* a) {
    return std::format("{}/{}/{}", a[0].load(kRelaxed), a[1].load(kRelaxed), a[2].load(kRelaxed));
  };
  const auto kinds = [](const std::atomic<u64>* a) {
    return std::format("{}/{}/{}/{}", a[0].load(kRelaxed), a[1].load(kRelaxed), a[2].load(kRelaxed),
                       a[3].load(kRelaxed));
  };
  std::string by_size;
  for (const auto& b : g_alive_by)
    by_size += std::format("{}{} ({:.0f} MB)", by_size.empty() ? "" : ", ", b[0].load(kRelaxed),
                           static_cast<f64>(b[1].load(kRelaxed)) / 1e6);
  detail::emit(std::format(
      "  texture events per frame, releases: chunk releases {:.1f}, pager unmaps {:.1f}, mip handles released {:.1f}; "
      "entries removed by all {:.2f}, entries meeting a released range from before it left {:.2f}, queued uploads "
      "dropped {:.2f}, slots made null {:.2f}; now {} entries (mip handles' among them), {} slots showing entries, {} "
      "host textures alive ({:.1f} MB; by what each takes of its heap, up to 16/32/64/128/256 KiB/1/4 MiB/more: {}), "
      "{} uploads waiting ({:.1f} MB); since the start host textures made by new address/other levels/another "
      "texture/a mip handle {}, retired {}; made by who needed them first, the texture thread/a drain/a bind or copy "
      "making a slot {}, the host had no memory for {}, made with another description than their footprints' {} "
      "(expected 0)",
      per(RELEASES), per(UNMAPS), per(HANDLE_RELEASES), per(REMOVED), per(OVERLAP_LEFT), per(DROPPED), per(NULLED),
      entries, slots, g_alive[0].load(kRelaxed), static_cast<f64>(g_alive[1].load(kRelaxed)) / 1e6, by_size, waiting,
      mb_waiting, kinds(g_made), kinds(g_retired), three(g_made_by), g_not_made.load(kRelaxed),
      g_made_unlike.load(kRelaxed)));
  detail::objects_lines(c, frames);
  const auto f = [](usize k) {
    const auto n = [k](usize i) { return g_followed[k][i].load(kRelaxed); };
    const u64 settled_n = n(kSuperseded) + n(kLeft);
    return std::format(
        "found {}, settled by a later event at the address {} or by a release {} (the longest after {} frames, {:.1f} "
        "on average), standing {} (expected 0), not followed {}",
        n(kFound), n(kSuperseded), n(kLeft), n(kLongest),
        settled_n > 0 ? static_cast<f64>(n(kTook)) / static_cast<f64>(settled_n) : 0.0, n(kStanding), n(kUnfollowed));
  };
  usize open = 0;
  {
    const std::lock_guard lock(g_doubts_mu);
    open = g_doubts.open.size();
  }
  detail::emit(std::format(
      "  texture events followed since the start (an entry doubted is settled by a later event at its address or by "
      "its release, or stands after {} frames; the first 32 standing of each kind are logged): bytes changed after "
      "the event (the check) {}; events naming memory another entry holds (settled when the two ranges no longer "
      "meet, or one entry left) {}; writes of ours into an entry {}; shown levels not there at the entry's read "
      "(zeros shown until it is settled) {}; {} followed now",
      kWait, f(kChanged), f(kOverlap), f(kOwnWrite), f(kNotThere), open));
}

namespace detail {

std::optional<Footprints> footprints(const resource::ResourceDesc& desc, u32 first, u32 base) {
  ID3D12Device* const dev = device();
  if (dev == nullptr) return std::nullopt;
  const D3D12_RESOURCE_DESC& d = host_desc_of(desc);
  const u32 mips = std::max<u32>(d.MipLevels, 1);
  const bool three_d = d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D;
  const u32 slices = three_d ? 1 : std::max<u32>(d.DepthOrArraySize, 1);
  const u32 subresources = mips * slices;
  // The ranges of subresources copied, each (first, count).
  std::vector<std::pair<u32, u32>> ranges;
  if (first == 0 || slices == 1) {
    const u32 from = std::min(first, subresources - 1);
    ranges.emplace_back(from, subresources - from);
  } else {
    const u32 from = std::min(first, mips - 1);
    for (u32 s = 0; s < slices; ++s) ranges.emplace_back(s * mips + from, mips - from);
  }
  Footprints out;
  out.parts.reserve(subresources);
  out.subresources.reserve(subresources);
  for (const auto& [start, count] : ranges) {
    // (A next range starts on the placement alignment; the first at 0.)
    out.total = (out.total + kPlacement - 1) / kPlacement * kPlacement;
    std::vector<D3D12_PLACED_SUBRESOURCE_FOOTPRINT> placed_rows(count);
    std::vector<UINT> rows(count);
    UINT64 bytes = 0;
    dev->GetCopyableFootprints(&d, start, count, 0, placed_rows.data(), rows.data(), nullptr, &bytes);
    for (u32 i = 0; i < count; ++i) {
      const D3D12_PLACED_SUBRESOURCE_FOOTPRINT& f = placed_rows[i];
      const u32 sub = start + i;
      Part part;
      part.mip = base + (three_d ? sub : sub % mips);
      part.slice = three_d ? 0 : sub / mips;
      part.footprint = PlacedFootprint{f.Offset + out.total, static_cast<u32>(f.Footprint.Format), f.Footprint.Width,
                                       f.Footprint.Height, f.Footprint.Depth, f.Footprint.RowPitch};
      part.rows = rows[i];
      out.parts.push_back(part);
      out.subresources.push_back(sub);
    }
    out.total += bytes;
  }
  return out;
}

bool detile_into(const tex::Layout& layout, std::span<const u8> tiled, u8* data, std::span<const Part> parts) {
  for (const Part& p : parts) {
    const usize pitch = p.footprint.row_pitch;
    const usize len = pitch * p.rows * p.footprint.depth;
    // The caller's upload memory holds every part's footprint.
    const std::span<u8> linear(data + p.footprint.offset, len);
    if (const auto done = layout.detile(tiled, p.mip, p.slice, linear, pitch, pitch * p.rows); !done) {
      static std::once_flag once;
      std::call_once(once, [&] {
        log_text(Level::Warn, kModule,
                 "texture of a title event not detiled mip=" + std::to_string(p.mip) + " slice=" + std::to_string(p.slice) +
                     " width=" + std::to_string(layout.desc.width) + " height=" + std::to_string(layout.desc.height) +
                     " mips=" + std::to_string(layout.desc.mips) + " swizzle=" + std::to_string(layout.desc.swizzle.value));
      });
      return false;
    }
  }
  return true;
}

std::span<const u8> title_runs(u64 address, usize size, std::span<const std::pair<u64, u64>> runs) {
  u64 missing = 0;
  return title_runs(address, size, runs, Reader::Object, missing);
}

std::span<const u8> title_runs(u64 address, usize size, std::span<const std::pair<u64, u64>> runs, Reader reader,
                               u64& missing) {
  thread_local std::vector<u8> read;
  if (read.size() < size) read.resize(size, 0);
  const std::span<u8> bytes(read.data(), size);
  const TexeventsHooks& hooks = texevents_hooks();
  for (const auto& [run_at, run_len] : runs) {
    const usize at = static_cast<usize>(run_at), len = static_cast<usize>(run_len);
    if (at > size || len > size - at) continue;
    u8* const piece = bytes.data() + at;
    const u8* const from = reinterpret_cast<const u8*>(static_cast<usize>(address + at));
    if (hooks.host_read_title == nullptr || !hooks.host_read_title(from, piece, len)) {
      add(stats::UNREADABLE + static_cast<usize>(reader), 1);
      if (diagnostics()) {
        const u64 there = hooks.texture_mapped_bytes != nullptr ? hooks.texture_mapped_bytes(from, len) : len;
        missing += len > there ? len - there : 0;
      }
      // The piecewise copy skips what is not there: zeros first, not the
      // bytes of an earlier read of this thread's.
      std::memset(piece, 0, len);
      if (hooks.host_copy_mapped != nullptr) hooks.host_copy_mapped(piece, from, len);
    }
  }
  return bytes;
}

void push_object(ObjectUpload upload) {
  const std::lock_guard lock(g_queue_mu);
  g_queue.objects.push_back(std::move(upload));
}

Sizes sizes() {
  Sizes s;
  {
    const std::lock_guard lock(g_registry_mu);
    s.entries = g_registry.entries.size();
    for (const auto& w : g_registry.waiting) s.waiting += w.second.size();
    s.shown = g_registry.by_handle.size();
    s.lingering = g_registry.lingering.size();
  }
  {
    const std::lock_guard lock(g_held_mu);
    s.held = g_held.size();
  }
  {
    const std::lock_guard lock(g_freed_mu);
    s.freed = g_freed.size();
  }
  const std::lock_guard lock(g_queue_mu);
  s.uploads = g_queue.uploads.size();
  return s;
}

void reset() {
  reset_objects();
  // (What is dropped is let go outside the locks.)
  Registry registry;
  Queue queue;
  std::map<u64, HeldSlot> held;
  std::vector<Lingering> linger_list;
  std::map<u64, Freed> freed;
  {
    const std::lock_guard lock(g_registry_mu);
    std::swap(registry, g_registry);
  }
  {
    const std::lock_guard lock(g_queue_mu);
    std::swap(queue, g_queue);
  }
  {
    const std::lock_guard lock(g_held_mu);
    std::swap(held, g_held);
    g_holding.store(0, kRelaxed);
  }
  {
    const std::lock_guard lock(g_linger_mu);
    std::swap(linger_list, g_linger);
    g_lingering.store(0, kRelaxed);
  }
  {
    const std::lock_guard lock(g_freed_mu);
    std::swap(freed, g_freed);
    g_freed_count.store(0, kRelaxed);
  }
  Doubts doubts;
  {
    const std::lock_guard lock(g_doubts_mu);
    std::swap(doubts, g_doubts);
  }
  for (auto& k : g_followed)
    for (auto& n : k) n.store(0, kRelaxed);
  for (auto& n : g_standing_said) n.store(0, kRelaxed);
  for (auto& n : g_held_most) n.store(0, kRelaxed);
  for (auto& n : g_freed_most) n.store(0, kRelaxed);
  g_take_frame.store(~u64{0}, kRelaxed);
}

}  // namespace detail

}  // namespace larp::gpu::texevents
