#include "larp/gpu/bufobj.h"

#include <algorithm>
#include <cstring>
#include <format>
#include <mutex>
#include <string_view>

#include "larp/core/hash.h"
#include "larp/core/log.h"
#include "larp/gpu/descriptor_stage.h"
#include "larp/gpu/frame.h"
#include "larp/gpu/regions.h"
#include "larp/gpu/shadow_copy.h"

namespace larp::gpu::bufobj {

namespace {

using namespace detail;

constexpr std::string_view kModule = "larp_gpu::bufobj";
constexpr auto kRelaxed = std::memory_order_relaxed;
constexpr usize kMax = ~usize{0};

// Since the start.
std::atomic<u64> g_ever[kCountsN]{};

void add(usize what, u64 n) { g_ever[what].fetch_add(n, kRelaxed); }

// The objects by start; they do not overlap.
ObjectIndex g_objects;
std::atomic<bool> g_any{false};
// Write locks opened on objects so far, counted after the object's own count
// (`opened`).
std::atomic<u64> g_opened{0};

usize saturating_end(usize from, usize len) noexcept { return len > kMax - from ? kMax : from + len; }

// The last object of `map` starting at or below `from`.
const ObjectRef* at_or_below(const ObjectMap& map, usize from) {
  auto it = map.upper_bound(from);
  if (it == map.begin()) return nullptr;
  return &std::prev(it)->second;
}

void grow(HeapBounds& h, usize start, usize end) {
  h.count += 1;
  h.min = std::min(h.min, start);
  h.max = std::max(h.max, end);
}

// ---- Diagnostics' state ----

DiagHooks g_diag;
// -1: LARP_DIAGNOSTICS decides; 0, 1: set by the tests.
std::atomic<int> g_diag_forced{-1};
std::atomic<void (*)(std::string_view)> g_sink{nullptr};

constexpr std::array<std::string_view, kLeaves> kLeaveWords = {
    "a read lock",
    "shader writes declared",
    "a copy's destination",
    "a write of the layer's",
};
constexpr std::array<std::string_view, kOuts> kOutWords = {
    "a GPU-write bind",
    "the readback mark",
    "memory partly outside the two heaps",
    "over memory another registered buffer holds",
    "an API resource made for it",
    "a readback object (the GPU's, copied back behind its writers)",
};
constexpr std::array<std::string_view, kMisses> kMissWords = {"begun inside a registered buffer and ending beyond it",
                                                              "nothing known"};
constexpr std::array<std::string_view, 2> kHeapNames = {"WcHeap", "Coherent"};

void emit(Level level, std::string_view text) {
  if (const auto sink = g_sink.load(kRelaxed))
    sink(text);
  else
    log_text(level, kModule, text);
}

// The leaves said, by reason and creation chain.
std::mutex g_leaves_said_lock;
std::vector<std::pair<u8, Chain>> g_leaves_said;

// The misses since the start by who asked and what the address was.
struct Asker {
  const char* file;
  u32 line;
  u32 column;
  std::array<u64, kMisses> n{};
};
std::mutex g_missed_lock;
std::vector<Asker> g_missed;

// The objects used under an open lock, by start: bytes, bind, lists that used
// it recorded while a write lock on it was open, of them submitted with it
// still open, its creation chain.
struct OpenUse {
  usize len;
  u16 bind;
  u64 lists;
  u64 submitted;
  Chain chain;
};
std::mutex g_open_uses_lock;
std::map<usize, OpenUse> g_open_uses;

// The check: where the sweep goes on from and the frame it last ran in, and
// the creation chains whose change was said.
constexpr usize kPerFrame = 16 << 20;
std::mutex g_cursor_lock;
std::pair<usize, u64> g_cursor{0, ~u64{0}};
std::mutex g_changed_said_lock;
std::vector<Chain> g_changed_said;

// The counts at the last report.
std::mutex g_last_lock;
std::array<u64, kCountsN> g_last{};

std::string location_text(const char* file, u32 line, u32 column) {
  return std::format("{}:{}:{}", file, line, column);
}

}  // namespace

// The check's state of an object.
struct CheckAccess {
  static void set(const Object& o, std::pair<u64, std::optional<u64>> v) {
    const std::lock_guard guard(o.check_lock_);
    o.check_ = v;
  }
  static std::optional<std::pair<u64, std::optional<u64>>> get(const Object& o) {
    const std::lock_guard guard(o.check_lock_);
    return o.check_;
  }
  static u64 events(const Object& o) { return o.events_.load(kRelaxed); }
  static Heap heap(const Object& o) { return o.heap_; }
  static void set_chain(Object& o, const Chain& chain) { o.chain_ = chain; }
};

std::shared_ptr<Object> Object::make(usize start_, usize len_, u16 bind, u16 mem_flags, Heap in_heap, bool api,
                                     bool lent) {
  auto o = std::make_shared<Object>(start_, len_, bind, mem_flags, in_heap, api, lent);
  if (diagnostics() && g_diag.title_chain != nullptr) CheckAccess::set_chain(*o, g_diag.title_chain());
  return o;
}

void Object::leave(Leave why) const {
  u8 in = 0;
  if (!left_.compare_exchange_strong(in, static_cast<u8>(why), kRelaxed, kRelaxed)) return;
  add(kLeft + static_cast<usize>(why) - 1, 1);
  descriptor::stage::changed(start, start + len);
  if (!diagnostics()) return;
  bool first = false;
  {
    const std::lock_guard guard(g_leaves_said_lock);
    const std::pair<u8, Chain> key{static_cast<u8>(why), chain_};
    first = std::find(g_leaves_said.begin(), g_leaves_said.end(), key) == g_leaves_said.end();
    if (first) g_leaves_said.push_back(key);
  }
  if (first) {
    emit(Level::Warn,
         std::format("buffer objects: an object left the class ({}), mirrored from now on (said once per reason and "
                     "creation chain; counted) address={:#x} size={} bind={:#x} mem_flags={:#x} heap={} used={} "
                     "created_by={}",
                     kLeaveWords[static_cast<usize>(why) - 1], start, len, bind_, mem_flags_,
                     kHeapNames[static_cast<usize>(heap_)], used(), detail::chain_text(chain_)));
  }
}

std::optional<std::string_view> Object::left_words() const noexcept {
  const u8 why = left_.load(kRelaxed);
  if (why == 0) return std::nullopt;
  return kLeaveWords[why - 1];
}

std::optional<Leave> Object::left() const noexcept {
  const u8 why = left_.load(kRelaxed);
  if (why == 0) return std::nullopt;
  return static_cast<Leave>(why);
}

namespace detail {

std::array<u64, kCountsN> counts() noexcept {
  std::array<u64, kCountsN> out{};
  for (usize i = 0; i < kCountsN; ++i) out[i] = g_ever[i].load(kRelaxed);
  return out;
}

std::vector<const ObjectRef*> meeting(const ObjectMap& map, usize from, usize end) {
  std::vector<const ObjectRef*> out;
  for (auto it = map.lower_bound(end); it != map.begin();) {
    --it;
    if (it->second->end() <= from) break;
    out.push_back(&it->second);
  }
  return out;
}

void ObjectsTable::note_removed(std::span<const ObjectRef> removed) {
  bool need_min[2] = {false, false};
  bool need_max[2] = {false, false};
  for (const ObjectRef& gone : removed) {
    const usize hi = static_cast<usize>(gone->heap());
    HeapBounds& h = heaps[hi];
    h.count -= 1;
    if (h.count == 0) {
      h = HeapBounds{};
      need_min[hi] = false;
      need_max[hi] = false;
    } else {
      if (gone->start == h.min) need_min[hi] = true;
      if (gone->end() == h.max) need_max[hi] = true;
    }
  }
  // Objects do not overlap, so starts and ends both rise in key order.
  for (const Heap heap : {Heap::WcHeap, Heap::Coherent}) {
    const usize hi = static_cast<usize>(heap);
    if (heaps[hi].count == 0) continue;
    if (need_min[hi]) {
      boundary_rescans += 1;
      heaps[hi].min = kMax;
      for (const auto& [start, o] : map) {
        if (o->heap() == heap) {
          heaps[hi].min = o->start;
          break;
        }
      }
    }
    if (need_max[hi]) {
      boundary_rescans += 1;
      heaps[hi].max = 0;
      for (auto it = map.rbegin(); it != map.rend(); ++it) {
        if (it->second->heap() == heap) {
          heaps[hi].max = it->second->end();
          break;
        }
      }
    }
  }
}

std::pair<std::vector<ObjectRef>, bool> ObjectsTable::insert_replacing(const ObjectRef& object) {
  const usize end = object->end();
  std::vector<usize> over = std::move(meeting_scratch);
  over.clear();
  for (const ObjectRef* o : meeting(map, object->start, end))
    if (*o != object) over.push_back((*o)->start);
  std::vector<ObjectRef> stale;
  for (const usize s : over) {
    if (auto node = map.extract(s)) stale.push_back(std::move(node.mapped()));
  }
  over.clear();
  meeting_scratch = std::move(over);
  if (!stale.empty()) note_removed(stale);
  bool changed = true;
  const auto [slot, fresh] = map.try_emplace(object->start, object);
  if (!fresh) {
    if (slot->second == object) {
      changed = !stale.empty();
    } else {
      const ObjectRef prev = std::move(slot->second);
      slot->second = object;
      note_removed(std::span(&prev, 1));
      grow(heaps[static_cast<usize>(object->heap())], object->start, end);
    }
  } else {
    grow(heaps[static_cast<usize>(object->heap())], object->start, end);
  }
  return {std::move(stale), changed};
}

bool ObjectsTable::insert_if_disjoint(const ObjectRef& object) {
  const usize end = object->end();
  if (!meeting(map, object->start, end).empty()) return false;
  map[object->start] = object;
  grow(heaps[static_cast<usize>(object->heap())], object->start, end);
  return true;
}

ObjectRef ObjectsTable::remove_key(usize start, bool want_borrowed) {
  const auto found = map.find(start);
  if (found == map.end() || found->second->borrowed() != want_borrowed) return nullptr;
  const ObjectRef gone = std::move(found->second);
  map.erase(found);
  note_removed(std::span(&gone, 1));
  return gone;
}

std::vector<ObjectRef> ObjectsTable::remove_meeting(usize start, usize end) {
  std::vector<usize> over = std::move(meeting_scratch);
  over.clear();
  for (const ObjectRef* o : meeting(map, start, end)) over.push_back((*o)->start);
  std::vector<ObjectRef> stale;
  for (const usize s : over) {
    if (auto node = map.extract(s)) stale.push_back(std::move(node.mapped()));
  }
  over.clear();
  meeting_scratch = std::move(over);
  if (!stale.empty()) note_removed(stale);
  return stale;
}

// The writer's order (C++ [atomics.fences], Boehm 2012 section 4): the odd
// count, a release fence so that store cannot sink past the six below, the
// six, then the even count published.
void ObjectsFast::publish(const ObjectsTable& table) noexcept {
  const u64 s = seq.load(kRelaxed);
  seq.store(s + 1, kRelaxed);
  std::atomic_thread_fence(std::memory_order_release);
  const HeapBounds& wc = table.heaps[0];
  const HeapBounds& coh = table.heaps[1];
  wc_count.store(wc.count, kRelaxed);
  wc_min.store(wc.min, kRelaxed);
  wc_max.store(wc.max, kRelaxed);
  coh_count.store(coh.count, kRelaxed);
  coh_min.store(coh.min, kRelaxed);
  coh_max.store(coh.max, kRelaxed);
  seq.store(s + 2, std::memory_order_release);
}

// The reader's: the count (nothing if odd), the six with acquire loads, an
// acquire fence, and the count again, which must be the same.
std::optional<std::array<HeapBounds, 2>> ObjectsFast::snapshot() const noexcept {
  constexpr auto kAcquire = std::memory_order_acquire;
  const u64 s1 = seq.load(kAcquire);
  if ((s1 & 1) != 0) return std::nullopt;
  const HeapBounds wc{wc_count.load(kAcquire), wc_min.load(kAcquire), wc_max.load(kAcquire)};
  const HeapBounds coh{coh_count.load(kAcquire), coh_min.load(kAcquire), coh_max.load(kAcquire)};
  std::atomic_thread_fence(kAcquire);
  if (seq.load(kAcquire) != s1) return std::nullopt;
  return std::array<HeapBounds, 2>{wc, coh};
}

bool ObjectIndex::may_hold_key(usize start) const noexcept {
  const auto snap = fast.snapshot();
  if (!snap) return true;
  const auto& [wc, coh] = *snap;
  return (wc.count > 0 && wc.min <= start && start <= wc.max) || (coh.count > 0 && coh.min <= start && start <= coh.max);
}

bool ObjectIndex::may_hold_addr(usize address) const noexcept {
  const auto snap = fast.snapshot();
  if (!snap) return true;
  const auto& [wc, coh] = *snap;
  return (wc.count > 0 && wc.min <= address && address < wc.max) ||
         (coh.count > 0 && coh.min <= address && address < coh.max);
}

bool ObjectIndex::may_contain(usize from, usize end) const noexcept {
  const auto snap = fast.snapshot();
  if (!snap) return true;
  const auto& [wc, coh] = *snap;
  return (wc.count > 0 && wc.min <= from && from < wc.max && end <= wc.max) ||
         (coh.count > 0 && coh.min <= from && from < coh.max && end <= coh.max);
}

bool ObjectIndex::may_meet(usize from, usize end) const noexcept {
  const auto snap = fast.snapshot();
  if (!snap) return true;
  const auto& [wc, coh] = *snap;
  return (wc.count > 0 && wc.min < end && from < wc.max) || (coh.count > 0 && coh.min < end && from < coh.max);
}

std::vector<ObjectRef> ObjectIndex::insert_replacing(const ObjectRef& object) {
  const std::unique_lock guard(lock);
  auto [stale, changed] = table.insert_replacing(object);
  if (changed) fast.publish(table);
  return std::move(stale);
}

bool ObjectIndex::insert_borrowed(const ObjectRef& object) {
  const std::unique_lock guard(lock);
  if (!table.insert_if_disjoint(object)) return false;
  fast.publish(table);
  return true;
}

std::vector<ObjectRef> ObjectIndex::allocated_over(usize start, usize len) {
  if (len == 0) return {};
  const usize end = saturating_end(start, len);
  if (!may_meet(start, end)) return {};
  {
    const std::shared_lock guard(lock);
    if (meeting(table.map, start, end).empty()) return {};
  }
  const std::unique_lock guard(lock);
  std::vector<ObjectRef> stale = table.remove_meeting(start, end);
  if (!stale.empty()) fast.publish(table);
  return stale;
}

ObjectRef ObjectIndex::remove_key(usize start, bool want_borrowed) {
  if (!may_hold_key(start)) return nullptr;
  {
    const std::shared_lock guard(lock);
    const auto found = table.map.find(start);
    if (found == table.map.end() || found->second->borrowed() != want_borrowed) return nullptr;
  }
  const std::unique_lock guard(lock);
  ObjectRef gone = table.remove_key(start, want_borrowed);
  if (gone) fast.publish(table);
  return gone;
}

bool ObjectIndex::meets(usize start, usize len) const {
  const usize end = saturating_end(start, std::max<usize>(len, 1));
  if (!may_meet(start, end)) return false;
  const std::shared_lock guard(lock);
  return !meeting(table.map, start, end).empty();
}

ObjectRef ObjectIndex::at(usize start) const {
  if (!may_hold_key(start)) return nullptr;
  const std::shared_lock guard(lock);
  const auto found = table.map.find(start);
  return found != table.map.end() ? found->second : nullptr;
}

ObjectRef ObjectIndex::holding(usize address) const {
  if (!may_hold_addr(address)) return nullptr;
  const std::shared_lock guard(lock);
  const ObjectRef* o = at_or_below(table.map, address);
  return o != nullptr && address < (*o)->end() ? *o : nullptr;
}

bool ObjectIndex::in_one(usize from, usize len) const {
  const usize end = saturating_end(from, std::max<usize>(len, 1));
  if (!may_contain(from, end)) return false;
  const std::shared_lock guard(lock);
  const ObjectRef* o = at_or_below(table.map, from);
  if (o == nullptr) return false;
  const usize obj_end = (*o)->end();
  return from < obj_end && (*o)->in_class() && end <= obj_end;
}

void ObjectIndex::leave_over(usize from, usize len, Leave why) const {
  if (len == 0) return;
  const usize end = saturating_end(from, len);
  if (!may_meet(from, end)) return;
  std::vector<ObjectRef> leaving;
  {
    const std::shared_lock guard(lock);
    for (const ObjectRef* o : meeting(table.map, from, end))
      if ((*o)->in_class()) leaving.push_back(*o);
  }
  // (Outside the lock: a leave tells the staged views.)
  for (const ObjectRef& o : leaving) o->leave(why);
}

void reset() {
  {
    const std::unique_lock guard(g_objects.lock);
    g_objects.table = ObjectsTable{};
    g_objects.fast.publish(g_objects.table);
  }
  g_any.store(false, std::memory_order_release);
  g_opened.store(0, std::memory_order_release);
  for (auto& v : g_ever) v.store(0, kRelaxed);
  {
    const std::lock_guard guard(g_leaves_said_lock);
    g_leaves_said.clear();
  }
  {
    const std::lock_guard guard(g_missed_lock);
    g_missed.clear();
  }
  {
    const std::lock_guard guard(g_open_uses_lock);
    g_open_uses.clear();
  }
  {
    const std::lock_guard guard(g_cursor_lock);
    g_cursor = {0, ~u64{0}};
  }
  {
    const std::lock_guard guard(g_changed_said_lock);
    g_changed_said.clear();
  }
  {
    const std::lock_guard guard(g_last_lock);
    g_last = {};
  }
}

void set_diagnostics(std::optional<bool> on) noexcept { g_diag_forced.store(on ? (*on ? 1 : 0) : -1, kRelaxed); }

void set_line_sink(void (*sink)(std::string_view line)) noexcept { g_sink.store(sink, kRelaxed); }

std::string chain_text(const Chain& chain) {
  std::string out;
  for (const u64 f : chain) {
    if (f == 0) break;
    if (!out.empty()) out += " < ";
    out += std::format("{:#x}", f);
  }
  return out;
}

}  // namespace detail

bool any() noexcept { return g_any.load(kRelaxed); }

void registered_over(usize start, usize len) {
  if (g_ever[kOverlaid].fetch_add(1, kRelaxed) == 0) {
    log_text(Level::Warn, kModule,
             std::format("buffer objects: another buffer was registered over an object of the class, whose copy is not "
                         "its own (said once; counted) start={:#x} len={}",
                         start, len));
  }
}

std::expected<Heap, Out> decide(u16 bind, u16 mem_flags, usize start, usize len) {
  if ((bind & 0x80) != 0 || bind == 0x104 || bind == 0x108) return std::unexpected(Out::GpuWrite);
  if (((mem_flags >> 3) & 2) != 0) return std::unexpected(Out::Readback);
  if (regions::in_wc_heap(start, len)) return Heap::WcHeap;
  if (regions::in_coherent(start, len)) return Heap::Coherent;
  return std::unexpected(Out::Elsewhere);
}

void left_out(Out why) { add(kOut + static_cast<usize>(why), 1); }

std::vector<ObjectRef> created(const ObjectRef& object) {
  std::vector<ObjectRef> stale = g_objects.insert_replacing(object);
  g_any.store(true, std::memory_order_release);
  const usize heap = static_cast<usize>(object->heap());
  add(kCreated + heap, 1);
  add(kCreatedBytes + heap, object->len);
  add(object->by_api() ? kByApi : kAtReturn, 1);
  add(kStale, stale.size());
  // (An object used inside its creation keeps the hash of what went up.)
  if (diagnostics() && !object->used()) check::now(*object);
  return stale;
}

std::vector<ObjectRef> allocated_over(usize start, usize len) {
  std::vector<ObjectRef> stale = g_objects.allocated_over(start, len);
  if (!stale.empty()) add(kStale, stale.size());
  return stale;
}

bool meets(usize start, usize len) { return g_objects.meets(start, len); }

bool created_borrowed(const ObjectRef& object) {
  if (!g_objects.insert_borrowed(object)) return false;
  g_any.store(true, std::memory_order_release);
  const usize heap = static_cast<usize>(object->heap());
  add(kBorrowedIn + heap, 1);
  add(kBorrowedInBytes + heap, object->len);
  if (diagnostics()) check::now(*object);
  return true;
}

void borrowed_out(Out why) { add(kBorrowedOut + static_cast<usize>(why), 1); }

ObjectRef released(usize start) {
  ObjectRef gone = g_objects.remove_key(start, false);
  if (gone) add(kReleased, 1);
  return gone;
}

ObjectRef released_borrowed(usize start) {
  ObjectRef gone = g_objects.remove_key(start, true);
  if (gone) add(kBorrowedReleased, 1);
  return gone;
}

ObjectRef at(usize start) { return g_objects.at(start); }
ObjectRef holding(usize address) { return g_objects.holding(address); }
bool in_one(usize from, usize len) { return g_objects.in_one(from, len); }
void leave_over(usize from, usize len, Leave why) { g_objects.leave_over(from, len, why); }
void layer_writes(usize from, usize len) { leave_over(from, len, Leave::LayerWrite); }
void destination(usize from, usize len) { leave_over(from, len, Leave::CopyDest); }

void lock_opened(const Object& object) {
  object.open_.fetch_add(1, kRelaxed);
  g_opened.fetch_add(1, std::memory_order_release);
  object.events_.fetch_add(1, kRelaxed);
  add(kLocks, 1);
}

u64 opened() noexcept { return g_opened.load(std::memory_order_acquire); }

bool lock_closing(const Object& object) {
  u32 n = object.open_.load(kRelaxed);
  bool seen = false;
  while (n != 0 && !seen) seen = object.open_.compare_exchange_weak(n, n - 1, kRelaxed, kRelaxed);
  object.events_.fetch_add(1, kRelaxed);
  if (!seen) add(kClosesUnseen, 1);
  return seen;
}

void closed(const Object& object, Closed how) {
  if (how != Closed::BeforeUse) return;
  add(kClosesBeforeUse, 1);
  if (diagnostics()) check::now(object);
}

void sent(const Object& object, Sent why, std::span<const u8> bytes) {
  add(why == Sent::First ? kFirstUses : kCloses, 1);
  add(why == Sent::First ? kFirstBytes : kCloseBytes, bytes.size());
  if (diagnostics()) check::sent(object, bytes);
}

void directory_declared() { add(kDirectory, 1); }
void lock_event(const Object& object) { object.events_.fetch_add(1, kRelaxed); }

void sent_at_submission(u64 bytes) {
  add(kAtSubmit, 1);
  add(kAtSubmitBytes, bytes);
}

void no_upload() { add(kNoUpload, 1); }

void upload_memory(bool arena, u64 bytes) {
  add(arena ? kArenas : kOwnUploads, 1);
  add(arena ? kArenaBytes : kOwnUploadBytes, bytes);
}

// ---- Diagnostics ----

void set_diag_hooks(const DiagHooks& hooks) noexcept { g_diag = hooks; }
DiagHooks diag_hooks() noexcept { return g_diag; }

bool diagnostics() noexcept {
  const int forced = g_diag_forced.load(kRelaxed);
#if defined(LARP_DIAGNOSTICS)
  return forced != 0;
#else
  return forced > 0;
#endif
}

bool counts_miss(usize address) noexcept { return regions::in_wc_heap(address, 0) || regions::in_coherent(address, 0); }

void missed(usize address, usize len, Miss what, std::source_location who) {
  const usize kind = static_cast<usize>(what);
  add(kMiss + kind, 1);
  if (g_diag.seen_missed != nullptr) g_diag.seen_missed(address, saturating_end(address, std::max<usize>(len, 1)));
  bool first = false;
  {
    const std::lock_guard guard(g_missed_lock);
    const auto it = std::find_if(g_missed.begin(), g_missed.end(), [&](const Asker& a) {
      return a.line == who.line() && a.column == who.column() && std::strcmp(a.file, who.file_name()) == 0;
    });
    if (it != g_missed.end()) {
      it->n[kind] += 1;
      first = it->n[kind] == 1;
    } else {
      Asker a{who.file_name(), who.line(), who.column()};
      a.n[kind] = 1;
      g_missed.push_back(a);
      first = true;
    }
  }
  if (first) {
    emit(Level::Debug,
         std::format("buffer objects: an ask in the two heaps found no registered object ({}; said once per asker and "
                     "kind; counted) address={:#x} len={} asked_at={} reservation={}",
                     kMissWords[kind], address, len, location_text(who.file_name(), who.line(), who.column()),
                     regions::describe(regions::base_of(address))));
  }
}

void used_open(const Object& object) {
  add(kUsesOpen, 1);
  const std::lock_guard guard(g_open_uses_lock);
  auto it = g_open_uses.try_emplace(object.start, OpenUse{object.len, object.bind(), 0, 0, object.chain()}).first;
  it->second.lists += 1;
}

void submitting(std::span<const ObjectRef> objects) {
  for (const ObjectRef& o : objects) {
    if (!o || !o->lock_open() || !o->in_class()) continue;
    add(kSubmittedOpen, 1);
    bool first = false;
    {
      const std::lock_guard guard(g_open_uses_lock);
      auto it = g_open_uses.try_emplace(o->start, OpenUse{o->len, o->bind(), 0, 0, o->chain()}).first;
      it->second.submitted += 1;
      first = it->second.submitted == 1;
    }
    if (first) {
      emit(Level::Debug,
           std::format("buffer objects: a list that uses an object was submitted while a write lock on it was open "
                       "(said once per object; counted) address={:#x} size={} bind={:#x} created_by={}",
                       o->start, o->len, o->bind(), detail::chain_text(o->chain())));
    }
  }
}

namespace check {

namespace {

// The hash of `object`'s title bytes now; none if a page of them cannot be
// read.
std::optional<u64> read(const Object& object) {
  thread_local std::vector<u8> scratch;
  scratch.assign(object.len, 0);
  if (g_diag.read_title == nullptr || !g_diag.read_title(object.start, scratch)) return std::nullopt;
  add(kCheckBytes, object.len);
  return hash(scratch);
}

// `object`'s title bytes changed with no event: counted, said once per
// creation chain.
void changed(const Object& object) {
  add(kChanged, 1);
  bool first = false;
  {
    const std::lock_guard guard(g_changed_said_lock);
    first = std::find(g_changed_said.begin(), g_changed_said.end(), object.chain()) == g_changed_said.end();
    if (first) g_changed_said.push_back(object.chain());
  }
  // Taken again: what it holds now is the next judge.
  now(object);
  if (first) {
    emit(Level::Warn,
         std::format("buffer objects: an object's title bytes changed with no event of the title's (a write with no "
                     "lock; said once per creation chain; counted) address={:#x} size={} bind={:#x} mem_flags={:#x} "
                     "heap={} created_by={}",
                     object.start, object.len, object.bind(), object.mem_flags(),
                     kHeapNames[static_cast<usize>(CheckAccess::heap(object))], detail::chain_text(object.chain())));
  }
}

}  // namespace

u64 hash(std::span<const u8> bytes) noexcept {
  const std::array<u8, 32> h = blake3_256(bytes);
  u64 first = 0;
  for (usize i = 0; i < 8; ++i) first |= u64{h[i]} << (8 * i);
  return first;
}

void now(const Object& object) {
  const u64 events = CheckAccess::events(object);
  const std::optional<u64> sum = read(object);
  if (!sum) add(kUnreadable, 1);
  CheckAccess::set(object, {events, sum});
}

void sent(const Object& object, std::span<const u8> bytes) {
  CheckAccess::set(object, {CheckAccess::events(object), hash(bytes)});
}

void sweep() {
  const u64 frame_now = g_diag.frame != nullptr ? g_diag.frame() : frame::current();
  usize from = 0;
  {
    const std::lock_guard guard(g_cursor_lock);
    if (g_cursor.second == frame_now) return;
    g_cursor.second = frame_now;
    from = g_cursor.first;
  }
  // The ring members the GPU owns in the write-combined heap, by the same rule.
  if (g_diag.wcheap_check_sweep != nullptr) g_diag.wcheap_check_sweep();
  std::vector<ObjectRef> todo;
  usize bytes = 0;
  usize next = 0;
  {
    const std::shared_lock guard(g_objects.lock);
    const ObjectMap& map = g_objects.table.map;
    const auto split = map.lower_bound(from);
    bool stopped = false;
    const auto visit = [&](ObjectMap::const_iterator b, ObjectMap::const_iterator e) {
      for (auto it = b; it != e && !stopped; ++it) {
        if (bytes >= kPerFrame) {
          next = it->first;
          stopped = true;
          break;
        }
        const ObjectRef& o = it->second;
        if (!o->in_class() || o->lock_open()) continue;
        bytes += o->len;
        todo.push_back(o);
      }
    };
    visit(split, map.end());
    visit(map.begin(), split);
  }
  {
    const std::lock_guard guard(g_cursor_lock);
    g_cursor.first = next;
  }
  for (const ObjectRef& o : todo) {
    const u64 before = CheckAccess::events(*o);
    const auto kept = CheckAccess::get(*o);
    if (!kept || !kept->second) continue;
    if (kept->first != before || o->lock_open()) continue;
    const std::optional<u64> now_sum = read(*o);
    add(kChecks, 1);
    // The lock state read again after hashing.
    if (CheckAccess::events(*o) != before || o->lock_open() || !o->in_class()) continue;
    if (now_sum && *now_sum != *kept->second) changed(*o);
  }
}

}  // namespace check

void report(f64 frames) {
  if (!diagnostics()) return;
  const std::array<u64, kCountsN> ever = detail::counts();
  std::array<u64, kCountsN> d{};
  {
    const std::lock_guard guard(g_last_lock);
    for (usize i = 0; i < kCountsN; ++i) d[i] = ever[i] - g_last[i];
    g_last = ever;
  }
  const auto per = [&](usize i) { return static_cast<f64>(d[i]) / frames; };
  const auto mb = [&](usize i) { return static_cast<f64>(d[i]) / 1e6 / frames; };
  u64 alive = 0, alive_bytes = 0, left = 0, left_bytes = 0, used = 0, borrowed = 0, borrowed_bytes = 0;
  {
    const std::shared_lock guard(g_objects.lock);
    for (const auto& [_, o] : g_objects.table.map) {
      if (o->in_class()) {
        alive += 1;
        alive_bytes += o->len;
        used += o->used() ? 1 : 0;
      } else {
        left += 1;
        left_bytes += o->len;
      }
      if (o->borrowed()) {
        borrowed += 1;
        borrowed_bytes += o->len;
      }
    }
  }
  const std::array<u64, 2> copies = shadow::uploaded_copies();
  const usize wc = static_cast<usize>(Heap::WcHeap);
  const usize coh = static_cast<usize>(Heap::Coherent);
  emit(Level::Debug,
       std::format(
           "  buffer objects: now {} in the class ({:.1f} MB), {} of them used, {} copies holding {:.1f} MB of the "
           "card's memory (each on 64 KiB); {} registered that left the class ({:.1f} MB); per frame created in the "
           "write-combined heap {:.1f} ({:.2f} MB), in the coherent heap {:.1f} ({:.2f} MB); registered by the API's "
           "creation {:.1f}, at the creation's return {:.1f}; candidates left out: a GPU-write bind {:.1f}, the "
           "readback mark {:.1f}, memory elsewhere {:.1f}, readback objects (the GPU's) {:.1f}; released {:.1f}; since "
           "the start {} objects let go at a creation over them (release not seen; expected 0), {} other buffers "
           "registered over an object (expected 0)",
           alive, static_cast<f64>(alive_bytes) / 1e6, used, copies[0], static_cast<f64>(copies[1]) / 1e6, left,
           static_cast<f64>(left_bytes) / 1e6, per(kCreated + wc), mb(kCreatedBytes + wc), per(kCreated + coh),
           mb(kCreatedBytes + coh), per(kByApi), per(kAtReturn), per(kOut + static_cast<usize>(Out::GpuWrite)),
           per(kOut + static_cast<usize>(Out::Readback)), per(kOut + static_cast<usize>(Out::Elsewhere)),
           per(kOut + static_cast<usize>(Out::ReadbackObject)), per(kReleased), ever[kStale], ever[kOverlaid]));
  std::string outs;
  for (usize i = 0; i < kOuts; ++i) {
    if (i > 0) outs += ", ";
    outs += std::format("{} {:.2f} ({} since the start)", kOutWords[i], per(kBorrowedOut + i), ever[kBorrowedOut + i]);
  }
  emit(Level::Debug,
       std::format("  buffer objects on borrowed memory (a creation's memory field set by its caller, in the two "
                   "heaps): now {} registered ({:.3f} MB); per frame in the class in the write-combined heap {:.2f} "
                   "({:.3f} MB), in the coherent heap {:.2f} ({:.3f} MB), since the start {}; left out: {}; released "
                   "{:.2f} ({} since the start)",
                   borrowed, static_cast<f64>(borrowed_bytes) / 1e6, per(kBorrowedIn + wc), mb(kBorrowedInBytes + wc),
                   per(kBorrowedIn + coh), mb(kBorrowedInBytes + coh), ever[kBorrowedIn] + ever[kBorrowedIn + 1], outs,
                   per(kBorrowedReleased), ever[kBorrowedReleased]));
  emit(Level::Debug,
       std::format("  buffer objects per frame, uploads from title memory: first uses {:.1f} ({:.2f} MB), at a write "
                   "lock's close {:.1f} ({:.2f} MB); closes before the first use (nothing sent) {:.1f}; write locks "
                   "opened {:.1f}, closes with no lock seen open {:.1f}; uploads with no upload memory {:.1f}; upload "
                   "arenas made {:.2f} ({:.2f} MB), uploads with a buffer of their own {:.2f} ({:.2f} MB); since the "
                   "start {} first uses, {} closes sent up; sent at the submission of a list that used the object "
                   "under an open lock {:.1f} ({:.2f} MB)",
                   per(kFirstUses), mb(kFirstBytes), per(kCloses), mb(kCloseBytes), per(kClosesBeforeUse), per(kLocks),
                   per(kClosesUnseen), per(kNoUpload), per(kArenas), mb(kArenaBytes), per(kOwnUploads),
                   mb(kOwnUploadBytes), ever[kFirstUses], ever[kCloses], per(kAtSubmit), mb(kAtSubmitBytes)));
  std::string leaves;
  for (usize i = 0; i < kLeaves; ++i) {
    if (i > 0) leaves += ", ";
    leaves += std::format("{} {:.2f} ({} since the start)", kLeaveWords[i], per(kLeft + i), ever[kLeft + i]);
  }
  emit(Level::Debug,
       std::format("  buffer objects that left the class, per frame by reason (expected 0): {}; objects' copies in the "
                   "by-address directory when a program that stores by address was recorded (not taken as a write) "
                   "{:.1f} ({} since the start)",
                   leaves, per(kDirectory), ever[kDirectory]));
  std::string misses;
  for (usize i = 0; i < kMisses; ++i) {
    if (i > 0) misses += ", ";
    misses += std::format("{} {:.1f} ({} since the start)", kMissWords[i], per(kMiss + i), ever[kMiss + i]);
  }
  std::string by;
  {
    std::vector<Asker> rows;
    {
      const std::lock_guard guard(g_missed_lock);
      rows = g_missed;
    }
    std::stable_sort(rows.begin(), rows.end(),
                     [](const Asker& a, const Asker& b) { return a.n[0] + a.n[1] > b.n[0] + b.n[1]; });
    for (usize i = 0; i < rows.size() && i < 12; ++i) {
      if (i > 0) by += ", ";
      by += std::format("{} {}/{}", location_text(rows[i].file, rows[i].line, rows[i].column), rows[i].n[0],
                        rows[i].n[1]);
    }
  }
  emit(Level::Debug, std::format("  buffer objects, the miss count (asks in the two heaps that found no registered "
                                 "object) per frame: {}; by who asked since the start (crossing/unknown): {}",
                                 misses, by.empty() ? std::string("none") : by));
  if (g_diag.seen_report != nullptr) g_diag.seen_report();
  std::string objects;
  {
    std::vector<std::pair<usize, OpenUse>> rows;
    {
      const std::lock_guard guard(g_open_uses_lock);
      rows.assign(g_open_uses.begin(), g_open_uses.end());
    }
    std::stable_sort(rows.begin(), rows.end(), [](const auto& a, const auto& b) {
      if (a.second.submitted != b.second.submitted) return a.second.submitted > b.second.submitted;
      return a.second.lists > b.second.lists;
    });
    for (usize i = 0; i < rows.size() && i < 10; ++i) {
      if (i > 0) objects += "; ";
      const auto& [start, v] = rows[i];
      objects += std::format("{:#x} {} bytes bind {:#x}: {} lists, {} submitted open, created by {}", start, v.len,
                             v.bind, v.lists, v.submitted, detail::chain_text(v.chain));
    }
  }
  emit(Level::Debug,
       std::format("  buffer objects, the open-lock count: lists recorded using an object while a write lock on it "
                   "was open, per frame {:.2f}, since the start {}; of them submitted with it still open since the "
                   "start {} (their objects go up at that submission); by object: {}",
                   per(kUsesOpen), ever[kUsesOpen], ever[kSubmittedOpen],
                   objects.empty() ? std::string("none") : objects));
  if (g_diag.rings_report != nullptr) g_diag.rings_report();
  emit(Level::Debug,
       std::format("  buffer objects checked per frame: {:.0f} objects hashed again ({:.1f} MB read for hashes in "
                   "all); since the start {} objects whose title bytes changed with no event (expected 0), {} hashes "
                   "not taken (bytes not readable)",
                   per(kChecks), mb(kCheckBytes), ever[kChanged], ever[kUnreadable]));
}

}  // namespace larp::gpu::bufobj
