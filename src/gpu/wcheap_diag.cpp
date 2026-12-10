// wcheap.rs's diagnostics (include/larp/gpu/wcheap.h): the registry of the
// heap's buffers, the counts, the notes of ranges a write of ours ended, the
// classes of the bytes refreshes ask about and what they lie in, the frame
// lines, and the check of the taken ring members' title bytes.
#include "wcheap_diag.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <format>
#include <string>
#include <vector>

#include "larp/core/hash.h"
#include "larp/core/log.h"

namespace larp::gpu::wcheap {

namespace {

constexpr std::string_view kModule = "larp_gpu::wcheap";
constexpr auto kRelaxed = std::memory_order_relaxed;
using diag::Holder;
using diag::Left;
using diag::NotFinal;
using diag::Open;
using Range = std::pair<usize, usize>;

const WcheapCalls& C() noexcept { return diag::calls(); }

// -1: LARP_DIAGNOSTICS decides; 0, 1: set by the tests.
std::atomic<int> g_forced{-1};
std::atomic<void (*)(std::string_view)> g_sink{nullptr};

// A line at the Rust's `level`: to the sink if one is set, else the log.
void emit(Level level, std::string_view line) {
  if (const auto sink = g_sink.load(kRelaxed))
    sink(line);
  else
    log_text(level, kModule, line);
}

// `v` with `precision` decimals, as the Rust's `{:.N}` says it.
std::string num(f64 v, int precision) {
  if (std::isnan(v)) return "NaN";
  return std::format("{:.{}f}", v, precision);
}

// The counts since the last report.
std::array<std::atomic<u64>, diag::counts::N> g_frame{};
// Ring members taken since the start, and their bytes.
std::atomic<u64> g_taken_rings{0};
std::atomic<u64> g_taken_ring_bytes{0};

// The registry of the heap's buffers, by memory.
std::mutex g_registry_mu;
Registry g_registry;
// Whether any creation was seen.
std::atomic<bool> g_any_buffer{false};

// The heap's final ranges a write of ours ended, by start: (end, the
// buffer's memory), until an event or a lock over them.
std::mutex g_ended_mu;
std::map<usize, std::pair<usize, usize>> g_ended;

// The bytes of [from, to) inside the ranges of `map` (by start, apart;
// `end_of` gives each one's end).
template <class V, class EndOf>
usize inside(const std::map<usize, V>& map, usize from, usize to, EndOf end_of) {
  usize sum = 0;
  for (auto it = map.lower_bound(to); it != map.begin();) {
    --it;
    const usize end = end_of(it->second);
    if (end <= from) break;
    sum += std::min(end, to) - std::max(it->first, from);
  }
  return sum;
}

// How many bytes of [a, b) of `f` `held` holds at `f`'s generation (finals'
// Held::holds).
usize holds(const finals::Held& held, const finals::Final& f, usize a, usize b) {
  const std::lock_guard guard(held.lock);
  const auto it = held.map.find(f.start);
  if (it == held.map.end() || it->second.first != f.generation) return 0;
  usize gone = 0;
  for (const auto& [x, y] : finals::detail::missing(it->second.second, a, b)) gone += y - x;
  return (b - a) - gone;
}

// [from, to) split by what its bytes lie in.
std::vector<std::tuple<usize, usize, Holder>> holders(usize from, usize to) {
  const RegistryGuard map = registry();
  std::vector<std::tuple<usize, usize, Holder>> out;
  usize at = from;
  for (const auto& [m, b] : meeting(*map, from, to)) {
    const usize x = std::max(m, from);
    const usize y = std::min(m + b->len, to);
    if (at < x) out.emplace_back(at, x, Holder::Nothing);
    const Holder holder = b->ring ? (diag::take_bind(b->bind) ? Holder::GpuWriteRing : Holder::Ring) : Holder::Buffer;
    out.emplace_back(x, y, holder);
    at = y;
  }
  if (at < to) out.emplace_back(at, to, Holder::Nothing);
  return out;
}

// ---- The check of the taken ring members.

std::atomic<u64> g_checks{0};
std::atomic<u64> g_check_bytes{0};
std::atomic<u64> g_changed{0};
std::atomic<u64> g_unreadable{0};
// The creation chains whose change was said.
std::mutex g_said_mu;
std::vector<Chain> g_said;

// The first 8 bytes of `bytes`' BLAKE3 hash, little-endian (bufobj's
// check::hash).
u64 hash(std::span<const u8> bytes) noexcept {
  const std::array<u8, 32> h = blake3_256(bytes);
  u64 first = 0;
  for (usize i = 0; i < 8; ++i) first |= u64{h[i]} << (8 * i);
  return first;
}

// The hash of [memory, memory + len) of title memory now; none if a page of
// it cannot be read.
std::optional<u64> check_read(usize memory, usize len) {
  std::vector<u8> bytes(len, 0);
  if (C().read_title == nullptr || !C().read_title(memory, bytes)) return std::nullopt;
  g_check_bytes.fetch_add(len, kRelaxed);
  return hash(bytes);
}

// Whether a write lock open now shares a byte with [memory, memory + len).
bool check_locked(usize memory, usize len) {
  const std::lock_guard guard(diag::open_lock());
  return inside(diag::open_map(), memory, memory + len, [](const Open& v) { return v.end; }) > 0;
}

// The taken ring member at `memory` changed with no event: counted, said once
// per creation chain, and hashed again.
void check_changed(usize memory) {
  g_changed.fetch_add(1, kRelaxed);
  usize len = 0;
  u16 bind = 0;
  Chain chain{};
  {
    const RegistryGuard map = registry();
    const auto it = map->find(memory);
    if (it == map->end()) return;
    len = it->second.len;
    bind = it->second.bind;
    chain = it->second.chain;
  }
  diag::check_now(memory);
  bool first = false;
  {
    const std::lock_guard guard(g_said_mu);
    first = std::find(g_said.begin(), g_said.end(), chain) == g_said.end();
    if (first) g_said.push_back(chain);
  }
  if (first) {
    emit(Level::Warn, std::format("write-combined heap: a ring member the GPU owns changed in title memory with no "
                                  "event of the title's (a CPU write with no lock; said once per creation chain; "
                                  "counted) address={:#x} size={} bind={:#x} created_by={}",
                                  memory, len, bind, detail::chain_text(chain)));
  }
}

// The check's line (with the taken buffers' lines).
void check_report(f64 frames) {
  const f64 checks = static_cast<f64>(g_checks.exchange(0, kRelaxed)) / frames;
  const f64 bytes = static_cast<f64>(g_check_bytes.exchange(0, kRelaxed)) / 1e6 / frames;
  emit(Level::Debug, std::format("  write-combined heap, taken ring members checked per frame: {} hashed again ({} MB "
                                 "read for hashes in all); since the start {} whose title bytes changed with no event "
                                 "(expected 0), {} hashes not taken (bytes not readable)",
                                 num(checks, 1), num(bytes, 2), g_changed.load(kRelaxed), g_unreadable.load(kRelaxed)));
}

// ---- finals' counts of the class (finals.rs's counts module's layout).
namespace fc {
inline constexpr usize ENDED = 2;
inline constexpr usize REMAPS = ENDED + 8;
inline constexpr usize SKIPS = REMAPS + 1;
inline constexpr usize SKIP_BYTES = SKIPS + 2;
inline constexpr usize SKIPPED_WHOLE = SKIP_BYTES + 2;
inline constexpr usize UPLOADS = SKIPPED_WHOLE + 2;
inline constexpr usize UPLOAD_BYTES = UPLOADS + 2;
inline constexpr usize READ_INSIDE = UPLOAD_BYTES + 2 + 3;
inline constexpr usize CHECKS = READ_INSIDE + 5;
inline constexpr usize CHECK_BYTES = CHECKS + 1;
static_assert(CHECK_BYTES + 1 == kFinalsCounts);
inline constexpr usize EVER_COPIED_BACK = 0;
inline constexpr usize EVER_CHANGED = 1;
inline constexpr usize EVER_UNREADABLE = 2;
// finals' Reader.
inline constexpr usize kRefresh = 1;
inline constexpr usize kBySize = 2;
inline constexpr usize kOnce = 3;
inline constexpr usize kCheck = 4;
}  // namespace fc

u64 finals_ever(usize what) { return C().finals_ever != nullptr ? C().finals_ever(finals::Class::WcHeap, what) : 0; }

// The uploads since the start at the last report.
std::mutex g_last_mu;
std::array<u64, 5> g_last{};

// The lines of the buffers the GPU writes.
void report_taken(f64 frames, const std::array<u64, diag::counts::N>& w) {
  using namespace diag::counts;
  const auto wper = [&](usize i) { return static_cast<f64>(w[i]) / frames; };
  const auto wmb = [&](usize i) { return static_cast<f64>(w[i]) / 1e6 / frames; };
  u64 taken = 0;
  u64 taken_bytes = 0;
  for (usize i = 0; i < 4; ++i) {
    taken += w[TAKEN + i];
    taken_bytes += w[TAKEN_BYTES + i];
  }
  // The uploads since the start; per frame against the last report.
  const std::array<u64, 5> ups = C().owned_uploads != nullptr ? C().owned_uploads() : std::array<u64, 5>{};
  std::array<u64, 5> up{};
  {
    const std::lock_guard guard(g_last_mu);
    for (usize i = 0; i < 5; ++i) up[i] = ups[i] - g_last[i];
    g_last = ups;
  }
  const std::array<u64, 2> copies = C().taken_copies != nullptr ? C().taken_copies() : std::array<u64, 2>{};
  const std::array<u64, 2> ranges = C().taken_now != nullptr ? C().taken_now() : std::array<u64, 2>{};
  usize live = 0;
  {
    const RegistryGuard map = registry();
    for (const auto& [m, b] : *map)
      if (b.taken && b.ring) ++live;
  }
  emit(
      Level::Debug,
      std::format(
          "  write-combined heap, buffers the GPU writes per frame: taken {} ({} MB): unordered-access bind without "
          "initial data {} ({} MB), with {} ({} MB), copy-destination bind without {} ({} MB), with {} ({} MB); left "
          "to title memory: ring members {}, readback rings {}, over a range the GPU owns already {}; takes given back "
          "(creation failed) {}; candidates with no resource registered {}; found at the take: other buffers' "
          "registrations over it {}, with a host copy made {}; uploads from title memory to the copies: first "
          "(initial data, or a write before the copy) {} ({} MB), at a write lock's close {} ({} MB), with no upload "
          "buffer {}; write locks on taken buffers opened {}, closed {}, closed with no buffer registered {}; released "
          "{}; read locks on taken buffers since the start {} (expected 0); creations over a taken buffer whose "
          "release was not seen since the start {} (expected 0); now {} taken ranges ({} MB), {} copies holding {} MB "
          "of the card's memory (the first uploads, the taken ranges and the copies include the readback objects of "
          "both heaps); ring members of the rings whose members are taken (the shallow-water rings, the ray-tracing "
          "instance rings, ring 14AB1A5A8+0x10, the per-view record writer's ring, ring 1498FB580) taken since the "
          "start {} ({} MB), now {} live",
          num(static_cast<f64>(taken) / frames, 1), num(static_cast<f64>(taken_bytes) / 1e6 / frames, 2),
          num(wper(TAKEN), 1), num(wmb(TAKEN_BYTES), 2), num(wper(TAKEN + 1), 1), num(wmb(TAKEN_BYTES + 1), 2),
          num(wper(TAKEN + 2), 1), num(wmb(TAKEN_BYTES + 2), 2), num(wper(TAKEN + 3), 1), num(wmb(TAKEN_BYTES + 3), 2),
          num(wper(LEFT + static_cast<usize>(Left::Ring)), 1), num(wper(LEFT + static_cast<usize>(Left::Readback)), 1),
          num(wper(LEFT + static_cast<usize>(Left::Overlap)), 1), num(wper(FAILED), 1), num(wper(UNREGISTERED), 1),
          num(wper(STALE_ENTRIES), 1), num(wper(STALE_COPIES), 1), num(static_cast<f64>(up[0]) / frames, 1),
          num(static_cast<f64>(up[1]) / 1e6 / frames, 2), num(static_cast<f64>(up[2]) / frames, 1),
          num(static_cast<f64>(up[3]) / 1e6 / frames, 2), num(static_cast<f64>(up[4]) / frames, 1),
          num(wper(TAKEN_LOCKS), 1), num(wper(TAKEN_UNLOCKS), 1), num(wper(TAKEN_UNLOCKS_LOST), 1),
          num(wper(TAKEN_RELEASED), 1), read_locks_taken(), stale_takes(), ranges[0],
          num(static_cast<f64>(ranges[1]) / 1e6, 1), copies[0], num(static_cast<f64>(copies[1]) / 1e6, 1),
          g_taken_rings.load(kRelaxed), num(static_cast<f64>(g_taken_ring_bytes.load(kRelaxed)) / 1e6, 2), live));
  check_report(frames);
  // The live taken buffers sent up most at write locks' close.
  std::vector<std::tuple<usize, usize, u16, u64, std::string>> top;
  {
    const RegistryGuard map = registry();
    for (const auto& [m, b] : *map)
      if (b.taken && b.lock_uploads > 0)
        top.emplace_back(m, b.len, b.bind, b.lock_uploads, detail::chain_text(b.chain));
  }
  if (!top.empty()) {
    std::stable_sort(top.begin(), top.end(),
                     [](const auto& a, const auto& b) { return std::get<3>(a) > std::get<3>(b); });
    const usize total = top.size();
    if (top.size() > 10) top.resize(10);
    std::string rows;
    for (const auto& [m, len, bind, n, chain] : top) {
      if (!rows.empty()) rows += "; ";
      rows += std::format("{:#x} {} bytes bind {:#x}: {}, created by {}", m, len, bind, n, chain);
    }
    emit(Level::Debug, std::format("  write-combined heap, taken buffers now live sent up whole at write locks' close "
                                   "since their creation ({} buffers; the 10 most): {}",
                                   total, rows));
  }
}

}  // namespace

// ---- The module's side.

namespace diag {

void counts::add(usize what, u64 n) noexcept { g_frame[what].fetch_add(n, kRelaxed); }

void taken_ring(u64 len) noexcept {
  g_taken_rings.fetch_add(1, kRelaxed);
  g_taken_ring_bytes.fetch_add(len, kRelaxed);
}

void forget_ended(usize from, usize to) {
  const std::lock_guard guard(g_ended_mu);
  for (auto it = g_ended.lower_bound(to); it != g_ended.begin();) {
    --it;
    if (it->second.first <= from) break;
    it = g_ended.erase(it);
  }
}

void released_notes(usize memory) {
  const std::lock_guard guard(g_ended_mu);
  for (auto it = g_ended.lower_bound(memory); it != g_ended.end() && it->second.second == memory;)
    it = g_ended.erase(it);
}

void registered(usize memory, const Buf& buf) {
  {
    const RegistryGuard map = registry();
    std::vector<usize> gone;
    for (const auto& [m, b] : meeting(*map, memory, memory + buf.len)) gone.push_back(m);
    for (const usize m : gone) map->erase(m);
    map->insert_or_assign(memory, buf);
  }
  g_any_buffer.store(true, kRelaxed);
}

void check_now(usize memory) {
  usize len = 0;
  u64 events = 0;
  {
    const RegistryGuard map = registry();
    const auto it = map->find(memory);
    if (it == map->end() || !it->second.taken || !it->second.ring) return;
    len = it->second.len;
    events = it->second.write_locks + it->second.lock_uploads;
  }
  const std::optional<u64> sum = check_read(memory, len);
  if (!sum) g_unreadable.fetch_add(1, kRelaxed);
  const RegistryGuard map = registry();
  if (const auto it = map->find(memory); it != map->end()) it->second.check = std::pair(events, sum);
}

}  // namespace diag

bool diagnostics() noexcept {
  const int forced = g_forced.load(kRelaxed);
#if defined(LARP_DIAGNOSTICS)
  return forced != 0;
#else
  return forced > 0;
#endif
}

void watch_rings(const RingWatch& watch) {
  if (diagnostics() && C().rings_watch != nullptr) C().rings_watch(watch);
}

void watched_ring_locked(usize name, usize ring, std::optional<u8> member, std::array<usize, 3> members, u8 count,
                         u64 counter) {
  if (diagnostics() && C().rings_opened != nullptr) C().rings_opened(name, ring, member, members, count, counter);
}

void stale_entry(bool copy) {
  if (!diagnostics()) return;
  diag::counts::add(diag::counts::STALE_ENTRIES, 1);
  diag::counts::add(diag::counts::STALE_COPIES, copy ? 1 : 0);
}

RegistryGuard registry() { return RegistryGuard(g_registry_mu, g_registry); }

bool any_buffer() noexcept { return g_any_buffer.load(kRelaxed); }

std::vector<std::pair<usize, const Buf*>> meeting(const Registry& map, usize from, usize to) {
  std::vector<std::pair<usize, const Buf*>> out;
  if (auto it = map.lower_bound(from); it != map.begin()) {
    --it;
    if (it->first + it->second.len > from) out.emplace_back(it->first, &it->second);
  }
  // map.range(from..to): an empty range where from >= to.
  if (from < to)
    for (auto it = map.lower_bound(from); it != map.end() && it->first < to; ++it)
      out.emplace_back(it->first, &it->second);
  return out;
}

void ended_by_us(const finals::Final& f) {
  if (!diagnostics()) return;
  const std::lock_guard guard(g_ended_mu);
  g_ended.insert_or_assign(f.start, std::pair(f.end, f.origin));
}

std::vector<std::array<usize, 3>> states(std::span<const std::pair<usize, usize>> pieces) {
  if (pieces.empty()) return {};
  const usize from = pieces.front().first;
  const usize to = pieces.back().second;
  std::map<usize, usize> finals_in;
  for (const finals::FinalRef& f : C().meeting(from, to))
    if (f->cls == finals::Class::WcHeap) finals_in.try_emplace(f->start, f->end);
  const std::lock_guard open_guard(diag::open_lock());
  const std::lock_guard ended_guard(g_ended_mu);
  std::vector<std::array<usize, 3>> out;
  out.reserve(pieces.size());
  for (const auto& [a, b] : pieces) {
    out.push_back({inside(finals_in, a, b, [](usize e) { return e; }),
                   inside(diag::open_map(), a, b, [](const Open& v) { return v.end; }),
                   inside(g_ended, a, b, [](const std::pair<usize, usize>& v) { return v.first; })});
  }
  return out;
}

void refresh(const finals::Held& held, std::span<const std::pair<usize, usize>> gaps) {
  if (!diagnostics()) return;
  using namespace diag::counts;
  std::array<usize, 5> bytes{};
  std::array<std::array<usize, 3>, diag::kHolders> by_holder{};
  bool met = false;
  for (const auto& [from, to] : gaps) {
    const std::vector<Range> parts_in =
        C().wc_heap_parts != nullptr ? C().wc_heap_parts(from, to) : std::vector<Range>{};
    for (const auto& [a, b] : parts_in) {
      met = true;
      usize at = a;
      std::vector<Range> plain;
      for (const finals::FinalRef& f : C().meeting(a, b)) {
        const usize x = std::max(f->start, a);
        const usize y = std::min(f->end, b);
        if (at < x) plain.emplace_back(at, x);
        if (f->cls == finals::Class::WcHeap) {
          const usize h = holds(held, *f, x, y);
          bytes[0] += h;
          bytes[1] += (y - x) - h;
        } else {
          plain.emplace_back(x, y);
        }
        at = y;
      }
      if (at < b) plain.emplace_back(at, b);
      std::vector<std::tuple<usize, usize, Holder>> parts;
      for (const auto& [x, y] : plain)
        for (const auto& part : holders(x, y)) parts.push_back(part);
      const std::lock_guard open_guard(diag::open_lock());
      const std::lock_guard ended_guard(g_ended_mu);
      for (const auto& [x, y, holder] : parts) {
        const usize o = inside(diag::open_map(), x, y, [](const Open& v) { return v.end; });
        const usize e = inside(g_ended, x, y, [](const std::pair<usize, usize>& v) { return v.first; });
        const usize n = (y - x) > o + e ? (y - x) - (o + e) : 0;
        bytes[2] += o;
        bytes[3] += e;
        bytes[4] += n;
        const std::array<usize, 3> asked{o, e, n};
        for (usize i = 0; i < 3; ++i) by_holder[static_cast<usize>(holder)][i] += asked[i];
      }
    }
  }
  if (!met) return;
  add(REFRESHES, 1);
  for (usize i = 0; i < bytes.size(); ++i) add(REFRESH_BYTES + i, bytes[i]);
  usize total = 0;
  for (const usize n : bytes) total += n;
  if (total > 0 && bytes[0] == total) add(REFRESHES_HELD, 1);
  if (bytes[2] > 0) add(REFRESHES_OPEN, 1);
  if (total > 0 && bytes[4] == total) add(REFRESHES_NEVER, 1);
  for (usize h = 0; h < diag::kHolders; ++h) {
    bool any = false;
    for (usize i = 0; i < 3; ++i) {
      add(HOLDER_BYTES + 3 * h + i, by_holder[h][i]);
      any = any || by_holder[h][i] > 0;
    }
    if (any) add(HOLDER_REFRESHES + h, 1);
  }
}

void report(f64 frames) {
  if (!diagnostics()) return;
  namespace wc = diag::counts;
  const FinalsCounts c = C().finals_take != nullptr ? C().finals_take(finals::Class::WcHeap) : FinalsCounts{};
  std::array<u64, wc::N> w{};
  for (usize i = 0; i < wc::N; ++i) w[i] = g_frame[i].exchange(0, kRelaxed);
  const auto per = [&](usize i) { return static_cast<f64>(c[i]) / frames; };
  const auto mb = [&](usize i) { return static_cast<f64>(c[i]) / 1e6 / frames; };
  const auto wper = [&](usize i) { return static_cast<f64>(w[i]) / frames; };
  const auto wmb = [&](usize i) { return static_cast<f64>(w[i]) / 1e6 / frames; };
  const auto [now, now_bytes] =
      C().finals_now != nullptr ? C().finals_now(finals::Class::WcHeap) : std::pair<u64, u64>{0, 0};
  usize open = 0;
  {
    const std::lock_guard guard(diag::open_lock());
    open = diag::open_map().size();
  }
  const auto nf = [](NotFinal why) { return wc::NOT_FINAL + static_cast<usize>(why); };
  emit(Level::Debug,
       std::format(
           "  write-combined heap: now {} final ranges, {} MB, {} write locks open; per frame made final: by an "
           "unlock {} ({} MB), by a creation with initial data {} ({} MB); {} write locks opened; unlocks made "
           "nothing final: no lock seen {}, another lock still open {}, not a write lock {}, a texture {}, not "
           "a buffer owned in the heap {}; {} creations without initial data, {} releases",
           now, num(static_cast<f64>(now_bytes) / 1e6, 1), open, num(wper(wc::UNLOCK_FINAL), 1),
           num(wmb(wc::UNLOCK_FINAL_BYTES), 2), num(wper(wc::CREATE_FINAL), 1), num(wmb(wc::CREATE_FINAL_BYTES), 2),
           num(wper(wc::LOCKS), 1), num(wper(nf(NotFinal::NoLock)), 1), num(wper(nf(NotFinal::StillOpen)), 1),
           num(wper(nf(NotFinal::NotWrite)), 1), num(wper(nf(NotFinal::Texture)), 1),
           num(wper(nf(NotFinal::NotOwned)), 1), num(wper(wc::CREATE_PLAIN), 1), num(wper(wc::RELEASES), 1)));
  const auto ended = [&](finals::Ended why) { return per(fc::ENDED + static_cast<usize>(why)); };
  const u64 copied_back = finals_ever(fc::EVER_COPIED_BACK);
  emit(Level::Debug,
       std::format("  write-combined heap per frame, final ranges ended by: an event over them {}, a write lock opened "
                   "{}, the buffer's release {}, a fresh allocation over them {} (expected 0), a copy-back of shader "
                   "writes {}, another write of ours {}; {} remaps of the runtime's over final ranges (nothing ended); "
                   "since the start {} ranges ended by copy-backs (final ranges the GPU wrote)",
                   num(ended(finals::Ended::Replaced), 1), num(ended(finals::Ended::LockOpened), 1),
                   num(ended(finals::Ended::BufferReleased), 1), num(ended(finals::Ended::Allocated), 2),
                   num(ended(finals::Ended::CopiedBack), 2), num(ended(finals::Ended::Written), 2),
                   num(per(fc::REMAPS), 2), copied_back));
  emit(Level::Debug,
       std::format(
           "  write-combined heap per frame, refreshes of host copies over it: {}, their bytes (where no shader "
           "writes) by class: final and held, passed over {} MB; final, copied once {} MB; inside an open lock "
           "{} MB; ended by a write of ours since their event {} MB; never had an event {} MB; refreshes all "
           "final and held {}, with bytes inside an open lock {}, all never had an event {}; not asked and not "
           "copied because final: buffer refreshes {} pieces {} MB ({} refreshes with nothing else to do), root "
           "views by size {} pieces {} MB; copied once: buffer refreshes {} ({} MB), root views by size {} ({} "
           "MB); read from title memory inside final ranges: buffer refreshes and root views by size {} MB, "
           "once per generation {} MB, by the check {} MB",
           num(wper(wc::REFRESHES), 0), num(wmb(wc::REFRESH_BYTES), 2), num(wmb(wc::REFRESH_BYTES + 1), 2),
           num(wmb(wc::REFRESH_BYTES + 2), 2), num(wmb(wc::REFRESH_BYTES + 3), 2), num(wmb(wc::REFRESH_BYTES + 4), 2),
           num(wper(wc::REFRESHES_HELD), 0), num(wper(wc::REFRESHES_OPEN), 0), num(wper(wc::REFRESHES_NEVER), 0),
           num(per(fc::SKIPS), 0), num(mb(fc::SKIP_BYTES), 2), num(per(fc::SKIPPED_WHOLE), 0),
           num(per(fc::SKIPS + 1), 0), num(mb(fc::SKIP_BYTES + 1), 2), num(per(fc::UPLOADS), 0),
           num(mb(fc::UPLOAD_BYTES), 2), num(per(fc::UPLOADS + 1), 0), num(mb(fc::UPLOAD_BYTES + 1), 2),
           num(mb(fc::READ_INSIDE + fc::kRefresh) + mb(fc::READ_INSIDE + fc::kBySize), 2),
           num(mb(fc::READ_INSIDE + fc::kOnce), 2), num(mb(fc::READ_INSIDE + fc::kCheck), 2)));
  const auto holder = [&](Holder h) {
    const usize at = wc::HOLDER_BYTES + 3 * static_cast<usize>(h);
    return std::format("{} refreshes, {} / {} / {} MB", num(wper(wc::HOLDER_REFRESHES + static_cast<usize>(h)), 0),
                       num(wmb(at), 2), num(wmb(at + 1), 2), num(wmb(at + 2), 2));
  };
  emit(
      Level::Debug,
      std::format("  write-combined heap per frame, the bytes those refreshes asked about (inside an open lock / ended "
                  "by a write of ours since their event / never had an event) by what they lie in: ring members with "
                  "a GPU-write bind left to title memory {}; other ring members {}; buffers that are no ring member "
                  "{}; no buffer the creation hook saw {}",
                  holder(Holder::GpuWriteRing), holder(Holder::Ring), holder(Holder::Buffer), holder(Holder::Nothing)));
  if (C().finals_check_on != nullptr && C().finals_check_on(finals::Class::WcHeap)) {
    const u64 changed = finals_ever(fc::EVER_CHANGED);
    const u64 unreadable = finals_ever(fc::EVER_UNREADABLE);
    emit(Level::Debug,
         std::format("  write-combined heap checked (LARP_WCHEAP_FINAL_CHECK) per frame: {} ranges checksummed again "
                     "({} MB read for checksums in all); since the start {} ranges whose title bytes changed while "
                     "final with no lock open (expected 0), {} whose bytes could not be read at their first copy (not "
                     "checked)",
                     num(per(fc::CHECKS), 0), num(mb(fc::CHECK_BYTES), 1), changed, unreadable));
  }
  report_taken(frames, w);
  if (C().bufobj_report != nullptr) C().bufobj_report(frames);
}

namespace check {

void sweep() {
  if (!diagnostics()) return;
  std::vector<std::tuple<usize, usize, u64, u64>> todo;
  {
    const RegistryGuard map = registry();
    for (const auto& [m, b] : *map)
      if (b.taken && b.ring && b.check && b.check->second)
        todo.emplace_back(m, b.len, b.check->first, *b.check->second);
  }
  for (const auto& [memory, len, events, kept] : todo) {
    if (check_locked(memory, len)) continue;
    const std::optional<u64> sum = check_read(memory, len);
    g_checks.fetch_add(1, kRelaxed);
    bool same = false;
    {
      const RegistryGuard map = registry();
      const auto it = map->find(memory);
      same = it != map->end() && it->second.write_locks + it->second.lock_uploads == events;
    }
    if (!same || check_locked(memory, len)) continue;
    if (sum && *sum != kept) check_changed(memory);
  }
}

}  // namespace check

namespace detail {

std::array<u64, kCounts> counts() noexcept {
  std::array<u64, kCounts> out{};
  for (usize i = 0; i < kCounts; ++i) out[i] = g_frame[i].load(kRelaxed);
  return out;
}

std::vector<std::tuple<usize, usize, usize>> ended_notes() {
  const std::lock_guard guard(g_ended_mu);
  std::vector<std::tuple<usize, usize, usize>> out;
  for (const auto& [s, v] : g_ended) out.emplace_back(s, v.first, v.second);
  return out;
}

void set_diagnostics(std::optional<bool> on) noexcept { g_forced.store(on ? (*on ? 1 : 0) : -1, kRelaxed); }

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

void reset_diagnostics() {
  for (auto& c : g_frame) c.store(0, kRelaxed);
  g_taken_rings.store(0, kRelaxed);
  g_taken_ring_bytes.store(0, kRelaxed);
  {
    const std::lock_guard guard(g_registry_mu);
    g_registry.clear();
  }
  g_any_buffer.store(false, kRelaxed);
  {
    const std::lock_guard guard(g_ended_mu);
    g_ended.clear();
  }
  g_checks.store(0, kRelaxed);
  g_check_bytes.store(0, kRelaxed);
  g_changed.store(0, kRelaxed);
  g_unreadable.store(0, kRelaxed);
  {
    const std::lock_guard guard(g_said_mu);
    g_said.clear();
  }
  const std::lock_guard guard(g_last_mu);
  g_last = {};
}

}  // namespace detail

}  // namespace larp::gpu::wcheap
