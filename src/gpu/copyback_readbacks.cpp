// copyback/readbacks.rs (larp-gpu 06c7b857): readback objects, the GPU's from their creation to their release,
// copied back behind the submissions that write them and landed at the title's address once each has run; with its
// diagnostics (the objects' own counts, the check at a read lock, the copies that only compare, the report). Every
// call outside the module is a ReadbacksCalls entry (copyback_readbacks_win.cpp has the real ones).
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <format>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "larp/core/hash.h"
#include "larp/gpu/copyback.h"
#include "larp/gpu/shadow_copy.h"

namespace larp::gpu::copyback::readbacks {

ReadbacksCalls real_readbacks_calls() noexcept;  // copyback_readbacks_win.cpp

namespace {

constexpr auto kRelaxed = std::memory_order_relaxed;

ReadbacksCalls fill(const ReadbacksCalls& given) noexcept {
  const ReadbacksCalls real = real_readbacks_calls();
  ReadbacksCalls c = given;
  auto put = [](auto& entry, auto other) {
    if (entry == nullptr) entry = other;
  };
  put(c.finished, real.finished);
  put(c.read_back_buffer, real.read_back_buffer);
  put(c.name, real.name);
  put(c.add_ref, real.add_ref);
  put(c.release, real.release);
  put(c.read_title, real.read_title);
  put(c.frame_current, real.frame_current);
  put(c.uav_barrier, real.uav_barrier);
  put(c.copy_buffer, real.copy_buffer);
  put(c.map, real.map);
  put(c.unmap, real.unmap);
  put(c.our_write, real.our_write);
  put(c.readback_written, real.readback_written);
  put(c.warn, real.warn);
  put(c.debug, real.debug);
  return c;
}

ReadbacksCalls& table() noexcept {
  static ReadbacksCalls t = fill(ReadbacksCalls{});
  return t;
}

const ReadbacksCalls& calls() noexcept { return table(); }

// ----- Counts (since the start) -----

constexpr usize MADE = 0;  // + heap (0 write-combined, 1 coherent)
constexpr usize MADE_BYTES = 2;  // + heap
constexpr usize RELEASED = 4;
constexpr usize OVER = 5;
constexpr usize WRITER_SUBMISSIONS = 6;
constexpr usize COPIES = 7;
constexpr usize COPY_BYTES = 8;
constexpr usize NO_BUFFER = 9;
constexpr usize NO_LIST = 10;
constexpr usize BUFFERS = 11;
constexpr usize BUFFER_BYTES = 12;
constexpr usize LANDED = 13;
constexpr usize LANDED_BYTES = 14;
constexpr usize LATENCY_FRAMES = 15;
constexpr usize LATENCY_MOST = 16;
constexpr usize GONE = 17;
constexpr usize NOT_MAPPED = 18;
constexpr usize READ_CURRENT = 19;
constexpr usize READ_IN_AIR = 20;  // + 0..3
constexpr usize READ_NOTHING = 23;
constexpr usize READ_NEVER = 24;
constexpr usize WRITE_LOCKS = 25;
constexpr usize CLOSES = 26;
constexpr usize CLOSE_UNCHANGED = 27;
constexpr usize CPU_WRITES = 28;
constexpr usize CPU_WRITE_BYTES = 29;
constexpr usize CPU_WRITES_IN_AIR = 30;
constexpr usize CPU_WRITES_NO_COPY = 31;
constexpr usize CLOSE_NOT_JUDGED = 32;
// The check (diagnostics).
constexpr usize C_READS = 33;
constexpr usize C_EQUAL = 34;
constexpr usize C_DIFFERENT = 35;
constexpr usize C_NOT_HASHED = 36;
constexpr usize VERIFY_COPIES = 37;
constexpr usize VERIFY_EQUAL = 38;
constexpr usize VERIFY_DIFFERENT = 39;
constexpr usize VERIFY_SKIPPED = 40;
static_assert(kReadbackCounts == VERIFY_SKIPPED + 1);

std::array<std::atomic<u64>, kReadbackCounts> g_ever{};

void add(usize i, u64 n) noexcept { g_ever[i].fetch_add(n, kRelaxed); }

// Said once (each site its own).
std::atomic<bool> g_once_not_mapped{false}, g_said_write_lock{false};

// With the check: compares asked for and not yet sent.
std::atomic<bool> g_verify_waiting{false};
bool first_time(std::atomic<bool>& said) noexcept { return !said.exchange(true, kRelaxed); }

// By start; they do not overlap.
std::shared_mutex g_objects_lock;
std::map<usize, std::shared_ptr<Readback>> g_objects;
// Whether any was made (one relaxed load at every lock otherwise).
std::atomic<bool> g_any{false};

using Hash = std::array<u8, 32>;

// The hash of the object's title memory now; none if not readable.
std::optional<Hash> title_hash(const Readback& rb) {
  thread_local std::vector<u8> scratch;
  scratch.resize(rb.len, 0);
  if (!calls().read_title(rb.start, std::span<u8>(scratch))) return std::nullopt;
  return blake3_256(std::span<const u8>(scratch));
}

// A read-back buffer of its size that no submission in the air uses, noted as used by `number` (a reference).
ID3D12Resource* buffer_of(Readback& rb, u64 number) {
  constexpr usize kMost = 4;
  const ReadbacksCalls& c = calls();
  const u64 finished = c.finished();
  std::lock_guard g(rb.buffers_lock);
  for (auto& b : rb.buffers) {
    if (b.second <= finished) {
      b.second = number;
      c.add_ref(b.first);
      return b.first;
    }
  }
  ID3D12Resource* const buffer = c.read_back_buffer(static_cast<u64>(rb.len));
  if (buffer == nullptr) return nullptr;
  c.name(buffer, std::format("readback object {:#x}+{:#x}, copied back", rb.start, rb.len));
  add(BUFFERS, 1);
  add(BUFFER_BYTES, static_cast<u64>(rb.len));
  if (rb.buffers.size() < kMost) {
    c.add_ref(buffer);
    rb.buffers.emplace_back(buffer, number);
  }
  return buffer;
}

// Marks the start of a landing write to title memory (even -> odd seq).
void begin_land(Readback& rb) noexcept {
  rb.seq.fetch_add(1, std::memory_order_acq_rel);
  std::atomic_thread_fence(std::memory_order_release);
}

// Publishes `hash` and ends a landing write (odd -> even seq) under the hash's lock.
void finish_land(Readback& rb, const std::optional<Hash>& hash) {
  std::lock_guard g(rb.hash_lock);
  rb.hash = hash;
  rb.seq.fetch_add(1, std::memory_order_release);
}

// Publishes an uploaded hash and moves seq by 2 under the hash's lock.
void finish_upload(Readback& rb, const Hash& hash) {
  std::lock_guard g(rb.hash_lock);
  rb.hash = hash;
  rb.seq.fetch_add(2, std::memory_order_release);
}

// What compare_seqlocked found: not judged (a landing or upload ran concurrently, or title memory was unreadable);
// equal to the hash at the observed even seq; different (or no hash) at an uncontested even seq. `now` and `seq`
// with Equal and Different, `had_hash` with Different.
struct Compared {
  enum Kind : u8 { NotJudged, Equal, Different };
  Kind kind = NotJudged;
  Hash now{};
  u64 seq = 0;
  bool had_hash = false;
};

// Title memory's hash taken under the seq seqlock, compared with the hash only if seq stayed even and unchanged
// across the read and the hash's lookup.
Compared compare_seqlocked(Readback& rb) {
  const u64 seq = rb.seq.load(std::memory_order_acquire);
  if (seq % 2 != 0) return {};
  const std::optional<Hash> now = title_hash(rb);
  if (!now) return {};
  std::atomic_thread_fence(std::memory_order_acquire);
  std::lock_guard g(rb.hash_lock);
  if (rb.seq.load(std::memory_order_acquire) != seq) return {};
  if (rb.hash && *rb.hash == *now) return {Compared::Equal, *now, seq, true};
  return {Compared::Different, *now, seq, rb.hash.has_value()};
}

// `v` with `precision` decimals, as the Rust's `{:.N}` says it.
std::string num(f64 v, int precision) {
  if (std::isnan(v)) return "NaN";
  return std::format("{:.{}f}", v, precision);
}

// shadow.rs's joined: sorted, the ranges that meet or touch joined.
std::vector<std::pair<usize, usize>> joined(std::vector<std::pair<usize, usize>> ranges) {
  std::sort(ranges.begin(), ranges.end());
  std::vector<std::pair<usize, usize>> out;
  out.reserve(ranges.size());
  for (const auto& [from, to] : ranges) {
    if (!out.empty() && from <= out.back().second) {
      out.back().second = std::max(out.back().second, to);
    } else {
      out.emplace_back(from, to);
    }
  }
  return out;
}

usize saturating_sub(usize a, usize b) noexcept { return a > b ? a - b : 0; }

}  // namespace

const ReadbacksCalls& readbacks_calls() noexcept { return table(); }
void set_readbacks_calls(const ReadbacksCalls& c) noexcept { table() = fill(c); }

u64 ever(usize i) noexcept { return i < kReadbackCounts ? g_ever[i].load(kRelaxed) : 0; }

Readback::~Readback() {
  for (const auto& b : buffers) calls().release(b.first);
}

Copy::~Copy() {
  rb.reset();
  shadow.reset();
  if (buffer != nullptr) calls().release(std::exchange(buffer, nullptr));
}

u64 Copy::bytes() const noexcept {
  u64 n = 0;
  for (const auto& [from, to] : ranges) n += static_cast<u64>(to - from);
  return n;
}

void Writes::insert(usize from, usize to) {
  const auto first = static_cast<usize>(
      std::partition_point(ranges.begin(), ranges.end(), [&](const auto& r) { return r.second < from; }) -
      ranges.begin());
  const auto after = static_cast<usize>(
      std::partition_point(ranges.begin(), ranges.end(), [&](const auto& r) { return r.first <= to; }) -
      ranges.begin());
  if (first == after) {
    ranges.insert(ranges.begin() + static_cast<std::ptrdiff_t>(first), std::pair<usize, usize>(from, to));
  } else {
    ranges[first] = {std::min(from, ranges[first].first), std::max(to, ranges[after - 1].second)};
    ranges.erase(ranges.begin() + static_cast<std::ptrdiff_t>(first + 1),
                 ranges.begin() + static_cast<std::ptrdiff_t>(after));
  }
}

// ----- Naming -----

void created(usize start, usize len, bool coherent) {
  auto rb = std::make_shared<Readback>(start, len);
  rb->coherent = coherent;
  // What the layer leaves there to begin with is what the creation left: a lock closed before the card copy is
  // made is then judged against it, not taken for a CPU write.
  {
    std::optional<Hash> h = title_hash(*rb);
    std::lock_guard g(rb->hash_lock);
    rb->hash = h;
  }
  const usize end = start + len;
  {
    std::unique_lock map(g_objects_lock);
    std::vector<usize> over;
    for (auto it = g_objects.lower_bound(end); it != g_objects.begin();) {
      --it;
      if (it->first + it->second->len > start) {
        over.push_back(it->first);
      } else {
        break;
      }
    }
    for (const usize s : over) {
      if (auto old = g_objects.extract(s)) {
        {
          std::lock_guard a(old.mapped()->alive_lock);
          old.mapped()->alive = false;
        }
        add(OVER, 1);
      }
    }
    g_objects.insert_or_assign(start, rb);
    g_any.store(true, std::memory_order_release);
  }
  add(MADE + static_cast<usize>(coherent), 1);
  add(MADE_BYTES + static_cast<usize>(coherent), static_cast<u64>(len));
  calls().debug("a readback object: the GPU's, copied back behind its writers");
}

std::shared_ptr<Readback> at(usize start) {
  if (!g_any.load(std::memory_order_acquire)) return nullptr;
  std::shared_lock map(g_objects_lock);
  const auto it = g_objects.find(start);
  return it == g_objects.end() ? nullptr : it->second;
}

std::shared_ptr<Readback> of(usize start, usize len) {
  auto rb = at(start);
  if (rb && rb->len != len) rb.reset();
  return rb;
}

void copy_made(Readback& rb, const std::shared_ptr<shadow::Shadow>& copy) {
  if (!diagnostics()) return;
  std::lock_guard g(rb.copy_lock);
  rb.copy = copy;
}

bool released(usize start) {
  if (!g_any.load(std::memory_order_acquire)) return false;
  std::unique_lock map(g_objects_lock);
  auto rb = g_objects.extract(start);
  if (!rb) return false;
  {
    std::lock_guard a(rb.mapped()->alive_lock);
    rb.mapped()->alive = false;
  }
  add(RELEASED, 1);
  return true;
}

// ----- The copies -----

std::vector<Copy> copies(std::span<const list::HostList* const> runs, u64 number) {
  if (!g_any.load(std::memory_order_acquire)) return {};
  const ReadbacksCalls& c = calls();
  struct Written {
    std::shared_ptr<Readback> rb;
    std::shared_ptr<shadow::Shadow> shadow;
    std::vector<std::pair<usize, usize>> ranges;
  };
  std::vector<Written> writes;
  for (const list::HostList* run : runs) {
    std::vector<Writes> declared;
    if (c.readback_writes != nullptr) declared = c.readback_writes(run);
    for (Writes& w : declared) {
      std::shared_ptr<Readback> rb = std::static_pointer_cast<Readback>(w.shadow->readback_object);
      if (!rb) continue;
      usize kept = 0;
      for (const auto& [from0, to0] : w.ranges) {
        const usize from = saturating_sub(from0, rb->start);
        const usize to = std::min(saturating_sub(to0, rb->start), rb->len);
        if (from < to) w.ranges[kept++] = {from, to};
      }
      w.ranges.resize(kept);
      if (w.ranges.empty()) continue;
      const auto same = std::find_if(writes.begin(), writes.end(), [&](const Written& x) { return x.rb == rb; });
      if (same != writes.end()) {
        same->ranges.insert(same->ranges.end(), w.ranges.begin(), w.ranges.end());
      } else {
        writes.push_back(Written{std::move(rb), std::move(w.shadow), std::move(w.ranges)});
      }
    }
  }
  if (!writes.empty()) add(WRITER_SUBMISSIONS, 1);
  std::vector<Copy> out;
  out.reserve(writes.size());
  for (Written& slot : writes) {
    Written w = std::move(slot);  // let go at the end of each turn, as the Rust's loop does
    bool alive = false;
    {
      std::lock_guard a(w.rb->alive_lock);
      alive = w.rb->alive;
    }
    if (!alive) continue;
    ID3D12Resource* const buffer = buffer_of(*w.rb, number);
    if (buffer == nullptr) {
      add(NO_BUFFER, 1);
      continue;
    }
    out.emplace_back(std::move(w.rb), std::move(w.shadow), buffer, joined(std::move(w.ranges)));
  }
  if (diagnostics() && g_verify_waiting.exchange(false, kRelaxed)) {
    std::vector<std::shared_ptr<Readback>> all;
    {
      std::shared_lock map(g_objects_lock);
      all.reserve(g_objects.size());
      for (const auto& [start, rb] : g_objects) all.push_back(rb);
    }
    for (std::shared_ptr<Readback>& slot : all) {
      std::shared_ptr<Readback> rb = std::move(slot);  // let go at the end of each turn, as the Rust's loop does
      std::optional<Verify> v;
      {
        std::lock_guard g(rb->verify_lock);
        v = std::exchange(rb->verify, std::nullopt);
      }
      if (!v) continue;
      std::shared_ptr<shadow::Shadow> shadow;
      {
        std::lock_guard g(rb->copy_lock);
        shadow = rb->copy.lock();
      }
      if (shadow && std::any_of(out.begin(), out.end(), [&](const Copy& cp) { return cp.rb == rb; })) shadow.reset();
      if (!shadow) {
        add(VERIFY_SKIPPED, 1);
        continue;
      }
      ID3D12Resource* const buffer = buffer_of(*rb, number);
      if (buffer == nullptr) {
        add(VERIFY_SKIPPED, 1);
        continue;
      }
      const usize len = rb->len;
      out.emplace_back(std::move(rb), std::move(shadow), buffer, std::vector<std::pair<usize, usize>>{{0, len}}, v);
    }
  }
  return out;
}

void record(ID3D12GraphicsCommandList* list, std::span<const Copy> copies) {
  if (copies.empty()) return;
  const ReadbacksCalls& c = calls();
  c.uav_barrier(list);
  for (const Copy& cp : copies) {
    for (const auto& [from, to] : cp.ranges) {
      c.copy_buffer(list, cp.buffer, static_cast<u64>(from), *cp.shadow, static_cast<u64>(from),
                    static_cast<u64>(to - from));
    }
  }
}

void not_recorded(std::span<const Copy> copies) { add(NO_LIST, static_cast<u64>(copies.size())); }

void recorded(const list::HostList* last, std::vector<Copy> copies, u64 frame) {
  if (copies.empty()) return;
  std::vector<Back> backs;
  backs.reserve(copies.size());
  for (Copy& cp : copies) {
    if (cp.verify) {
      add(VERIFY_COPIES, 1);
    } else {
      add(COPIES, 1);
      add(COPY_BYTES, cp.bytes());
      cp.rb->sent.fetch_add(1, kRelaxed);
      std::lock_guard g(cp.rb->in_air_lock);
      cp.rb->in_air.push_back(frame);
    }
    backs.push_back(Back{std::move(cp), frame});
  }
  if (const auto defer = calls().defer_backs) defer(last, std::move(backs));
}

// A copy that only compares (diagnostics): the card's bytes, unchanged by any landing, upload or copy sent since
// the read, against title memory's hash then.
void verify(const Copy& copy, const Verify& v) {
  const ReadbacksCalls& c = calls();
  Readback& rb = *copy.rb;
  bool alive = false;
  {
    std::lock_guard a(rb.alive_lock);
    alive = rb.alive;
  }
  if (!alive || rb.seq.load(std::memory_order_acquire) != v.seq || rb.sent.load(kRelaxed) != v.sent) {
    add(VERIFY_SKIPPED, 1);
    return;
  }
  u8* const data = c.map(copy.buffer, 0, rb.len);
  if (data == nullptr) {
    add(VERIFY_SKIPPED, 1);
    return;
  }
  const Hash card = blake3_256(std::span<const u8>(data, rb.len));
  c.unmap(copy.buffer);
  if (card == v.hash) {
    add(VERIFY_EQUAL, 1);
    return;
  }
  add(VERIFY_DIFFERENT, 1);
  static std::mutex said_lock;
  static std::vector<usize> said;
  std::lock_guard g(said_lock);
  if (std::find(said.begin(), said.end(), rb.start) == said.end()) {
    said.push_back(rb.start);
    c.warn(
        std::format("readback objects checked: the card's bytes differ from title memory at a read lock with no "
                    "copy in the air (said once per object) start={:#x} len={}",
                    rb.start, rb.len));
  }
}

void land(std::vector<Back> backs) {
  const ReadbacksCalls& c = calls();
  const u64 frame = c.frame_current();
  for (Back& slot : backs) {
    Back back = std::move(slot);  // let go at the end of each turn, after the alive lock
    const Copy& cp = back.copy;
    Readback& rb = *cp.rb;
    if (cp.verify) {
      verify(cp, *cp.verify);
      continue;
    }
    {
      std::lock_guard g(rb.in_air_lock);
      if (!rb.in_air.empty()) rb.in_air.pop_front();
    }
    const u64 waited = frame > back.frame ? frame - back.frame : 0;
    add(LATENCY_FRAMES, waited);
    u64 most = g_ever[LATENCY_MOST].load(kRelaxed);
    while (most < waited && !g_ever[LATENCY_MOST].compare_exchange_weak(most, waited, kRelaxed)) {
    }
    std::unique_lock alive(rb.alive_lock);
    if (!rb.alive) {
      add(GONE, 1);
      continue;
    }
    u8* const data = c.map(cp.buffer, cp.ranges.front().first, cp.ranges.back().second);
    if (data == nullptr) {
      add(NOT_MAPPED, 1);
      if (first_time(g_once_not_mapped))
        c.warn("a readback object's read-back buffer could not be mapped: not written");
      continue;
    }
    begin_land(rb);
    for (const auto& [from, to] : cp.ranges) c.our_write(rb.start + from, to - from, data + from);
    c.unmap(cp.buffer);
    // The whole object as the layer leaves it: what a lock's close compares title memory with.
    finish_land(rb, title_hash(rb));
    rb.landed_sent.store(back.frame + 1, kRelaxed);
    rb.landings.fetch_add(1, kRelaxed);
    add(LANDED, 1);
    add(LANDED_BYTES, cp.bytes());
  }
}

void sent_up(Readback& rb, std::span<const u8> bytes) { finish_upload(rb, blake3_256(bytes)); }

// ----- The title's locks -----

namespace {

// The check at a read lock (diagnostics), once a frame per object: title memory against what the layer last left
// there; and every few frames, with no copy in the air, a copy behind the next submission that only compares the
// card's bytes with title memory at this read.
void check(Readback& rb, bool nothing_in_air, u64 frame) {
  if (rb.checked.exchange(frame + 1, kRelaxed) == frame + 1) return;
  add(C_READS, 1);
  const Compared got = compare_seqlocked(rb);
  if (got.kind == Compared::NotJudged) {
    add(C_NOT_HASHED, 1);
    return;
  }
  // None: no hash to compare with.
  const std::optional<bool> equal = got.kind == Compared::Equal
                                        ? std::optional<bool>(true)
                                        : (got.had_hash ? std::optional<bool>(false) : std::optional<bool>());
  constexpr u64 kVerifyEvery = 8;
  const u64 last = rb.verified.load(kRelaxed);
  if (nothing_in_air && (last == 0 || frame + 1 >= last + kVerifyEvery)) {
    rb.verified.store(frame + 1, kRelaxed);
    {
      std::lock_guard g(rb.verify_lock);
      rb.verify = Verify{got.now, got.seq, rb.sent.load(kRelaxed)};
    }
    g_verify_waiting.store(true, kRelaxed);
  }
  if (!equal) {
    add(C_NOT_HASHED, 1);
  } else if (*equal) {
    add(C_EQUAL, 1);
  } else {
    add(C_DIFFERENT, 1);
    if (!rb.said.exchange(true, kRelaxed)) {
      calls().debug(
          std::format("readback objects checked: title memory at a read lock differs from what the layer "
                      "last left there (said once per object) start={:#x} len={}",
                      rb.start, rb.len));
    }
  }
}

}  // namespace

void locked(Readback& rb, bool read) {
  const ReadbacksCalls& c = calls();
  if (!read) {
    add(WRITE_LOCKS, 1);
    if (first_time(g_said_write_lock))
      c.debug("readback objects: a lock that may write on one (its close sends a CPU write up; said once; counted)");
    return;
  }
  std::optional<u64> in_air;
  {
    std::lock_guard g(rb.in_air_lock);
    if (!rb.in_air.empty()) in_air = rb.in_air.front();
  }
  const u64 landed = rb.landed_sent.load(kRelaxed);
  const u64 frame = c.frame_current();
  usize found = 0;
  if (landed == 0 && !in_air) {
    add(READ_NEVER, 1);
    found = 3;
  } else if (landed == 0) {
    add(READ_NOTHING, 1);
    found = 2;
  } else if (in_air) {
    const u64 age = std::clamp<u64>(frame > landed - 1 ? frame - (landed - 1) : 0, 1, 3);
    add(READ_IN_AIR + static_cast<usize>(age) - 1, 1);
    found = 1;
  } else {
    add(READ_CURRENT, 1);
  }
  if (diagnostics()) {
    rb.reads[found].fetch_add(1, kRelaxed);
    check(rb, !in_air, frame);
  }
}

void closing(Readback& rb) {
  add(CLOSES, 1);
  switch (compare_seqlocked(rb).kind) {
    case Compared::NotJudged:
      add(CLOSE_NOT_JUDGED, 1);
      return;
    case Compared::Equal:
      add(CLOSE_UNCHANGED, 1);
      return;
    case Compared::Different:
      break;
  }
  add(CPU_WRITES, 1);
  add(CPU_WRITE_BYTES, static_cast<u64>(rb.len));
  if (diagnostics()) rb.cpu_writes.fetch_add(1, kRelaxed);
  bool in_air = false;
  {
    std::lock_guard g(rb.in_air_lock);
    in_air = !rb.in_air.empty();
  }
  if (in_air) add(CPU_WRITES_IN_AIR, 1);
  if (!calls().readback_written(static_cast<u64>(rb.start))) add(CPU_WRITES_NO_COPY, 1);
}

// ----- The report (diagnostics) -----

void report(f64 frames) {
  if (!diagnostics()) return;
  static std::mutex last_lock;
  static std::array<u64, kReadbackCounts> last{};
  constexpr usize N = kReadbackCounts;
  std::array<u64, N> ever{};
  for (usize i = 0; i < N; ++i) ever[i] = g_ever[i].load(kRelaxed);
  std::array<u64, N> d{};
  {
    const std::lock_guard g(last_lock);
    for (usize i = 0; i < N; ++i) d[i] = ever[i] - last[i];
    last = ever;
  }
  const auto per = [&](usize i) { return static_cast<f64>(d[i]) / frames; };
  const auto mb = [&](usize i) { return static_cast<f64>(d[i]) / 1e6 / frames; };
  // Now, by heap and size: objects, and since their making copies sent, landed, read locks by what they found, CPU
  // writes found.
  struct Group {
    u64 n = 0;
    u64 sent = 0;
    u64 landed = 0;
    std::array<u64, kFound> reads{};
    u64 cpu = 0;
  };
  std::map<std::pair<bool, usize>, Group> groups;
  std::array<std::pair<u64, u64>, 2> now{};
  {
    std::shared_lock map(g_objects_lock);
    for (const auto& [start, rb] : g_objects) {
      Group& g = groups[{rb->coherent, rb->len}];
      g.n += 1;
      g.sent += rb->sent.load(kRelaxed);
      g.landed += rb->landings.load(kRelaxed);
      for (usize i = 0; i < kFound; ++i) g.reads[i] += rb->reads[i].load(kRelaxed);
      g.cpu += rb->cpu_writes.load(kRelaxed);
      auto& h = now[rb->coherent ? 1 : 0];
      h.first += 1;
      h.second += static_cast<u64>(rb->len);
    }
  }
  const ReadbacksCalls& c = calls();
  const u64 landed = d[LANDED] + d[GONE] + d[NOT_MAPPED];
  c.debug(std::format(
      "  copies back of readback objects (the GPU's from their creation, copied back behind the submissions that "
      "write them; never refreshed or asked about): now {} in the coherent heap ({} MB), {} in the write-combined "
      "heap ({} MB); since the start made {} / {} ({} / {} MB), released {}, let go under a creation over them {} "
      "(expected 0). Per frame: submissions writing one {}; copies {} ({} MB); not made: no read-back buffer {}, no "
      "list {}; read-back buffers made {} ({} MB); landed {} ({} MB), frames from send to landing mean {} (most "
      "since the start {}); not written: released {}, not mapped {}",
      now[1].first, num(static_cast<f64>(now[1].second) / 1e6, 3), now[0].first,
      num(static_cast<f64>(now[0].second) / 1e6, 3), ever[MADE + 1], ever[MADE],
      num(static_cast<f64>(ever[MADE_BYTES + 1]) / 1e6, 2), num(static_cast<f64>(ever[MADE_BYTES]) / 1e6, 2),
      ever[RELEASED], ever[OVER], num(per(WRITER_SUBMISSIONS), 1), num(per(COPIES), 1), num(mb(COPY_BYTES), 3),
      num(per(NO_BUFFER), 2), num(per(NO_LIST), 2), num(per(BUFFERS), 2), num(mb(BUFFER_BYTES), 3), num(per(LANDED), 1),
      num(mb(LANDED_BYTES), 3),
      num(landed > 0 ? static_cast<f64>(d[LATENCY_FRAMES]) / static_cast<f64>(landed) : 0.0, 2), ever[LATENCY_MOST],
      num(per(GONE), 2), num(per(NOT_MAPPED), 2)));
  u64 reads_ever = 0;
  for (usize i = READ_CURRENT; i <= READ_NEVER; ++i) reads_ever += ever[i];
  u64 in_air_ever = 0;
  for (usize i = READ_IN_AIR; i <= READ_NOTHING; ++i) in_air_ever += ever[i];
  c.debug(std::format(
      "  readback objects' locks per frame: read locks {}: every copy sent had landed (the newest GPU write handed "
      "back) {}, a newer copy in the air (the last landed handed back, its copy sent up to 1 frame before {}, 2 {}, "
      "3 or more {}), a copy in the air and none landed {}, no copy ever sent (the GPU never wrote it) {}; locks "
      "that may write {} (since the start {}); at a lock's close {}: title memory as the layer left it {}, a CPU "
      "write found and the object sent up whole {} ({} MB; of them with a copy in the air {}, before its card copy "
      "was made {}), not judged {}; the read waits for no copy (0 ms); since the start {} read locks, {} with a copy "
      "in the air, {} CPU writes found",
      num(per(READ_CURRENT) + per(READ_IN_AIR) + per(READ_IN_AIR + 1) + per(READ_IN_AIR + 2) + per(READ_NOTHING) +
              per(READ_NEVER),
          2),
      num(per(READ_CURRENT), 2), num(per(READ_IN_AIR), 2), num(per(READ_IN_AIR + 1), 2), num(per(READ_IN_AIR + 2), 2),
      num(per(READ_NOTHING), 2), num(per(READ_NEVER), 2), num(per(WRITE_LOCKS), 2), ever[WRITE_LOCKS],
      num(per(CLOSES), 2), num(per(CLOSE_UNCHANGED), 2), num(per(CPU_WRITES), 2), num(mb(CPU_WRITE_BYTES), 3),
      num(per(CPU_WRITES_IN_AIR), 2), num(per(CPU_WRITES_NO_COPY), 2), num(per(CLOSE_NOT_JUDGED), 2), reads_ever,
      in_air_ever, ever[CPU_WRITES]));
  for (const auto& [key, g] : groups) {
    u64 reads = 0;
    for (const u64 r : g.reads) reads += r;
    c.debug(
        std::format("  readback objects of {} B in the {} heap: {} now; since their making copies sent {}, "
                    "landed {}; read locks {} (every copy landed {}, a newer copy in the air {}, a copy in the air "
                    "and none landed {}, never written {}); CPU writes found at a lock's close {}",
                    key.second, key.first ? "coherent" : "write-combined", g.n, g.sent, g.landed, reads, g.reads[0],
                    g.reads[1], g.reads[2], g.reads[3], g.cpu));
  }
  c.debug(std::format(
      "  readback objects checked per frame, read locks judged (once a frame per object) {}: title memory against "
      "what the layer last left there: equal {}, different {}, not hashed {}; copies that only compare {}: the card's "
      "bytes equal to title memory at the read {}, different {} (expected 0), not judged {}; since the start {} "
      "judged, {} different, {} compares, {} the card different",
      num(per(C_READS), 2), num(per(C_EQUAL), 2), num(per(C_DIFFERENT), 2), num(per(C_NOT_HASHED), 2),
      num(per(VERIFY_COPIES), 2), num(per(VERIFY_EQUAL), 2), num(per(VERIFY_DIFFERENT), 2), num(per(VERIFY_SKIPPED), 2),
      ever[C_READS], ever[C_DIFFERENT], ever[VERIFY_EQUAL] + ever[VERIFY_DIFFERENT], ever[VERIFY_DIFFERENT]));
}

namespace detail {
void reset_readbacks() {
  std::map<usize, std::shared_ptr<Readback>> old;
  {
    std::unique_lock map(g_objects_lock);
    old.swap(g_objects);
  }
  while (!old.empty()) old.erase(old.begin());
}
}  // namespace detail

}  // namespace larp::gpu::copyback::readbacks
