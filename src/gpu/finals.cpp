#include "larp/gpu/finals.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <format>

#include "larp/core/hash.h"
#include "larp/core/log.h"
#include "larp/gpu/frame.h"
#include "larp/gpu/streamed.h"

namespace larp::gpu::finals {
namespace detail {

bool has_overlapping(const Map& map, usize from, usize to) {
  const auto it = map.lower_bound(to);
  return it != map.begin() && std::prev(it)->second->end > from;
}

std::vector<FinalRef> overlapping(const Map& map, usize from, usize to) {
  // Ranges do not overlap, so their ends rise with their starts.
  std::vector<FinalRef> v;
  for (auto it = map.lower_bound(to); it != map.begin();) {
    --it;
    if (it->second->end <= from) break;
    v.push_back(it->second);
  }
  std::reverse(v.begin(), v.end());
  return v;
}

void FinalsTable::recompute_bounds() {
  classes = {};
  for (const auto& [start, f] : map) {
    ClassBounds& c = classes[static_cast<usize>(f->cls)];
    c.count += 1;
    c.min = std::min(c.min, f->start);
    c.max = std::max(c.max, f->end);
  }
}

void FinalsTable::note_removed(const std::vector<FinalRef>& gone) {
  usize removed_count[2] = {};
  std::optional<usize> min_removed_start[2];
  std::optional<usize> max_removed_start[2];
  for (const FinalRef& f : gone) {
    const usize idx = static_cast<usize>(f->cls);
    const ClassBounds c = classes[idx];
    removed_count[idx] += 1;
    if (f->start == c.min) min_removed_start[idx] = f->start;
    if (f->end == c.max) max_removed_start[idx] = f->start;
  }
  for (const Class cls : {Class::Streamed, Class::WcHeap}) {
    const usize idx = static_cast<usize>(cls);
    const usize n = removed_count[idx];
    if (n == 0) continue;
    ClassBounds& c = classes[idx];
    c.count -= n;
    if (c.count == 0) {
      c = ClassBounds{};
      continue;
    }
    // Ranges do not overlap, so starts and ends rise in key order: nothing
    // of the class lies below the old least start or above the old
    // greatest's.
    if (min_removed_start[idx]) {
      c.min = ~usize{0};
      for (auto it = map.lower_bound(*min_removed_start[idx]); it != map.end(); ++it)
        if (it->second->cls == cls) {
          c.min = it->second->start;
          break;
        }
    }
    if (max_removed_start[idx]) {
      c.max = 0;
      for (auto it = map.lower_bound(*max_removed_start[idx]); it != map.begin();) {
        --it;
        if (it->second->cls == cls) {
          c.max = it->second->end;
          break;
        }
      }
    }
  }
}

std::vector<FinalRef> FinalsTable::remove_overlapping(usize from, usize to) {
  std::vector<FinalRef> gone = overlapping(map, from, to);
  if (gone.empty()) return gone;
  for (const FinalRef& f : gone) map.erase(f->start);
  note_removed(gone);
  return gone;
}

std::vector<FinalRef> FinalsTable::insert_replacing(FinalRef entry) {
  std::vector<FinalRef> gone = remove_overlapping(entry->start, entry->end);
  const Class cls = entry->cls;
  const usize start = entry->start, end = entry->end;
  const auto [it, fresh] = map.insert_or_assign(start, std::move(entry));
  (void)it;
  if (!fresh) {
    recompute_bounds();
  } else {
    ClassBounds& c = classes[static_cast<usize>(cls)];
    c.count += 1;
    c.min = std::min(c.min, start);
    c.max = std::max(c.max, end);
  }
  return gone;
}

std::vector<FinalRef> FinalsTable::remove_origin(Class cls, usize origin) {
  std::vector<FinalRef> gone;
  auto it = map.lower_bound(origin);
  while (it != map.end() && it->second->cls == cls && it->second->origin == origin) {
    gone.push_back(std::move(it->second));
    it = map.erase(it);
  }
  if (!gone.empty()) note_removed(gone);
  return gone;
}

u64 FinalsFast::begin_publish() noexcept {
  const u64 s = seq.load(std::memory_order_relaxed);
  seq.store(s + 1, std::memory_order_relaxed);
  std::atomic_thread_fence(std::memory_order_release);
  return s;
}

void FinalsFast::end_publish(u64 s, const FinalsTable& table) noexcept {
  const ClassBounds streamed = table.classes[0], wc = table.classes[1];
  streamed_count.store(streamed.count, std::memory_order_relaxed);
  streamed_min.store(streamed.min, std::memory_order_relaxed);
  streamed_max.store(streamed.max, std::memory_order_relaxed);
  wc_count.store(wc.count, std::memory_order_relaxed);
  wc_min.store(wc.min, std::memory_order_relaxed);
  wc_max.store(wc.max, std::memory_order_relaxed);
  seq.store(s + 2, std::memory_order_release);
}

std::optional<std::array<ClassBounds, 2>> FinalsFast::snapshot() const noexcept {
  const u64 s1 = seq.load(std::memory_order_acquire);
  if ((s1 & 1) != 0) return std::nullopt;
  // The payload's loads are relaxed; the fence pairs with begin_publish's
  // before the count is read again.
  const ClassBounds streamed{streamed_count.load(std::memory_order_relaxed), streamed_min.load(std::memory_order_relaxed),
                             streamed_max.load(std::memory_order_relaxed)};
  const ClassBounds wc{wc_count.load(std::memory_order_relaxed), wc_min.load(std::memory_order_relaxed),
                       wc_max.load(std::memory_order_relaxed)};
  std::atomic_thread_fence(std::memory_order_acquire);
  if (seq.load(std::memory_order_acquire) != s1) return std::nullopt;
  return std::array<ClassBounds, 2>{streamed, wc};
}

bool FinalsIndex::may_meet(usize from, usize to) const noexcept {
  if (from >= to) return false;
  const auto snap = fast.snapshot();
  if (!snap) return true;
  const ClassBounds streamed = (*snap)[0], wc = (*snap)[1];
  return (streamed.count > 0 && from < streamed.max && to > streamed.min) ||
         (wc.count > 0 && from < wc.max && to > wc.min);
}

bool FinalsIndex::may_meet_class(Class cls, usize from, usize to) const noexcept {
  if (from >= to) return false;
  const auto snap = fast.snapshot();
  if (!snap) return true;
  const ClassBounds c = (*snap)[static_cast<usize>(cls)];
  return c.count > 0 && from < c.max && to > c.min;
}

bool FinalsIndex::may_have_origin_at_or_after(Class cls, usize origin) const noexcept {
  const auto snap = fast.snapshot();
  if (!snap) return true;
  const ClassBounds c = (*snap)[static_cast<usize>(cls)];
  return c.count > 0 && origin <= c.max;
}

bool FinalsIndex::in_class(Class cls, usize at) const {
  const usize to = at == ~usize{0} ? at : at + 1;
  if (!may_meet_class(cls, at, to)) return false;
  const std::shared_lock guard(lock);
  const auto it = table.map.upper_bound(at);
  if (it == table.map.begin()) return false;
  const Final& f = *std::prev(it)->second;
  return at < f.end && f.cls == cls;
}

std::vector<FinalRef> FinalsIndex::insert_replacing(FinalRef entry) {
  const std::unique_lock guard(lock);
  const u64 s = fast.begin_publish();
  std::vector<FinalRef> gone = table.insert_replacing(std::move(entry));
  fast.end_publish(s, table);
  return gone;
}

std::vector<FinalRef> FinalsIndex::remove_overlapping(usize from, usize to) {
  const std::unique_lock guard(lock);
  if (!has_overlapping(table.map, from, to)) return {};
  const u64 s = fast.begin_publish();
  std::vector<FinalRef> gone = table.remove_overlapping(from, to);
  fast.end_publish(s, table);
  return gone;
}

std::vector<FinalRef> FinalsIndex::remove_origin(Class cls, usize origin) {
  if (!may_have_origin_at_or_after(cls, origin)) return {};
  // Each (class, origin) owns a chunk [origin, origin + len) of its own and
  // the classes lie apart, so its entries are the map's from the first key
  // at or above `origin` on, with no other between.
  const auto first_is = [&] {
    const auto it = table.map.lower_bound(origin);
    return it != table.map.end() && it->second->cls == cls && it->second->origin == origin;
  };
  {
    const std::shared_lock guard(lock);
    if (!first_is()) return {};
  }
  const std::unique_lock guard(lock);
  if (!first_is()) return {};
  const u64 s = fast.begin_publish();
  std::vector<FinalRef> gone = table.remove_origin(cls, origin);
  fast.end_publish(s, table);
  return gone;
}

void merge_interval(std::vector<Range>& parts, usize a, usize b) {
  if (parts.empty()) {
    parts.emplace_back(a, b);
    return;
  }
  // The common case: at or past the last one.
  if (Range& last = parts.back(); a >= last.first) {
    if (a <= last.second)
      last.second = std::max(last.second, b);
    else
      parts.emplace_back(a, b);
    return;
  }
  parts.emplace_back(a, b);
  std::sort(parts.begin(), parts.end());
  usize write = 0;
  for (usize read = 1; read < parts.size(); ++read) {
    const auto [x, y] = parts[read];
    if (x <= parts[write].second) {
      parts[write].second = std::max(parts[write].second, y);
    } else {
      write += 1;
      parts[write] = {x, y};
    }
  }
  parts.resize(write + 1);
}

std::vector<Range> missing(const std::vector<Range>& parts, usize a, usize b) {
  std::vector<Range> out;
  usize at = a;
  for (const auto& [x, y] : parts) {
    if (y <= at) continue;
    if (x >= b) break;
    if (x > at) out.emplace_back(at, x);
    at = std::max(at, y);
    if (at >= b) break;
  }
  if (at < b) out.emplace_back(at, b);
  return out;
}

Plan plan(Held& held, const std::vector<FinalRef>& finals, usize from, usize to) {
  Plan p;
  const std::lock_guard guard(held.lock);
  Held::Map& h = held.map;
  // Entries of ranges no longer final, inside what is asked: gone.
  for (auto it = h.lower_bound(from); it != h.end() && it->first < to;) {
    const usize start = it->first;
    const u64 generation = it->second.first;
    const bool is = std::any_of(finals.begin(), finals.end(),
                                [&](const FinalRef& f) { return f->start == start && f->generation == generation; });
    it = is ? std::next(it) : h.erase(it);
  }
  usize at = from;
  for (const FinalRef& f : finals) {
    const usize a = std::max(f->start, from), b = std::min(f->end, to);
    if (at < a) p.plain.emplace_back(at, a);
    auto& entry = h.try_emplace(f->start, f->generation, std::vector<Range>{}).first->second;
    if (entry.first != f->generation) entry = {f->generation, {}};
    usize taking = 0;
    for (const Range& r : missing(entry.second, a, b)) {
      taking += r.second - r.first;
      p.upload.emplace_back(r, f);
    }
    if (taking < b - a) {
      p.skipped[static_cast<usize>(f->cls)] += b - a - taking;
      p.passed.push_back(f);
    }
    at = b;
  }
  if (at < to) p.plain.emplace_back(at, to);
  return p;
}

}  // namespace detail

namespace {

// Final ranges by start; they never overlap.
detail::FinalsIndex g_finals;
std::atomic<u64> g_generation{1};

constexpr usize add_sat(usize a, usize b) noexcept { return a + b < a ? ~usize{0} : a + b; }

bool any_meeting(usize from, usize to) {
  const std::shared_lock guard(g_finals.lock);
  return detail::has_overlapping(g_finals.table.map, from, to);
}

// ---- Diagnostics' state ----

constexpr std::string_view kModule = "larp_gpu::finals";
constexpr auto kRelaxed = std::memory_order_relaxed;

FinalsDiagHooks g_diag;
// -1: LARP_DIAGNOSTICS decides; 0, 1: set by the tests.
std::atomic<int> g_diag_forced{-1};
std::atomic<int> g_check_forced[kClasses] = {-1, -1};
std::atomic<void (*)(std::string_view)> g_sink{nullptr};

thread_local Reader t_reading = Reader::Other;

// Final ranges now and their bytes; per frame (taken at each report); since
// the start.
std::atomic<u64> g_now[kClasses][2]{};
std::atomic<u64> g_frame_counts[kClasses][counts::N]{};
std::atomic<u64> g_ever[kClasses][3]{};

void emit(Level level, std::string_view text) {
  if (const auto sink = g_sink.load(kRelaxed))
    sink(text);
  else
    log_text(level, kModule, text);
}

u64 ever_add(Class cls, usize what) noexcept {
  return g_ever[static_cast<usize>(cls)][what].fetch_add(1, kRelaxed) + 1;
}

void made(Class cls, usize size) noexcept {
  counts::add(cls, counts::MADE, 1);
  counts::add(cls, counts::MADE_BYTES, size);
  g_now[static_cast<usize>(cls)][0].fetch_add(1, kRelaxed);
  g_now[static_cast<usize>(cls)][1].fetch_add(size, kRelaxed);
}

void gone(Class cls, usize size) noexcept {
  g_now[static_cast<usize>(cls)][0].fetch_sub(1, kRelaxed);
  g_now[static_cast<usize>(cls)][1].fetch_sub(size, kRelaxed);
}

void ended(Class cls, Ended why) noexcept {
  counts::add(cls, counts::ENDED + static_cast<usize>(why), 1);
  if (why == Ended::CopiedBack) (void)ever_add(cls, counts::EVER_COPIED_BACK);
}

// `gone` stopped being final for `why`.
void gone_for(const std::vector<FinalRef>& gone_ranges, Ended why) {
  if (!diagnostics()) return;
  for (const FinalRef& f : gone_ranges) {
    gone(f->cls, f->end - f->start);
    ended(f->cls, why);
    if (f->cls == Class::WcHeap && (why == Ended::CopiedBack || why == Ended::Written) &&
        g_diag.wcheap_ended_by_us != nullptr)
      g_diag.wcheap_ended_by_us(*f);
  }
}

// The checksum of title memory [start, end), read as a copy reads it; none if
// a page of it cannot be read.
std::optional<u64> checksum(Class cls, usize start, usize end_) {
  thread_local std::vector<u8> scratch;
  scratch.assign(end_ - start, 0);
  reading(Reader::Check);
  if (g_diag.read_into == nullptr || !g_diag.read_into(start, scratch)) return std::nullopt;
  counts::add(cls, counts::CHECK_BYTES, end_ - start);
  const std::array<u8, 32> h = blake3_256(scratch);
  u64 first = 0;
  for (usize i = 0; i < 8; ++i) first |= u64{h[i]} << (8 * i);
  return first;
}

std::string chain_text(const Chain& chain) {
  std::string out;
  for (const u64 f : chain) {
    if (f == 0) break;
    if (!out.empty()) out += " < ";
    out += std::format("{:#x}", f);
  }
  return out;
}

}  // namespace

namespace detail {
std::vector<FinalRef> meeting(usize from, usize to) {
  const std::shared_lock guard(g_finals.lock);
  return overlapping(g_finals.table.map, from, to);
}
}  // namespace detail

void Held::mark(const Final& f, usize a, usize b) {
  const std::lock_guard guard(lock);
  auto& entry = map.try_emplace(f.start, f.generation, std::vector<Range>{}).first->second;
  // Another generation took the entry meanwhile: what was copied here is not
  // its bytes.
  if (entry.first != f.generation) return;
  detail::merge_interval(entry.second, a, b);
}

bool touches(usize from, usize to) noexcept { return g_finals.may_meet(from, to); }

bool in_class(Class cls, usize at) { return g_finals.in_class(cls, at); }

void end(usize from, usize to, Ended why) {
  if (!touches(from, to)) return;
  if (diagnostics() && why == Ended::LockOpened) {
    const std::vector<FinalRef> over = detail::meeting(from, to);
    if (over.empty()) return;
    // A lock of the title's is open and its pointer not yet back with the
    // title: the last moment the range's bytes are as its event left them.
    for (const FinalRef& f : over) check::again(*f, "the next lock");
  } else if (!any_meeting(from, to)) {
    return;
  }
  gone_for(g_finals.remove_overlapping(from, to), why);
}

void end_origin(Class cls, usize origin, Ended why) { gone_for(g_finals.remove_origin(cls, origin), why); }

u64 make(Class cls, usize start, usize end_, usize origin, const char* how) {
  const u64 generation = g_generation.fetch_add(1, std::memory_order_relaxed);
  Final f{start, end_, generation, cls, origin};
  const bool diag = diagnostics();
  if (diag) {
    f.how = how;
    if (check::on(cls) && g_diag.title_chain != nullptr) f.chain = g_diag.title_chain();
    f.check = std::make_shared<CheckState>();
  }
  gone_for(g_finals.insert_replacing(std::make_shared<const Final>(std::move(f))), Ended::Replaced);
  if (diag) made(cls, end_ - start);
  return generation;
}

void written(usize at, usize len, bool copy_back) {
  if (len == 0) return;
  const Ended why = copy_back ? Ended::CopiedBack : Ended::Written;
  end(at, add_sat(at, len), why);
  if (const auto bound = streamed::alias(at)) end(*bound, add_sat(*bound, len), why);
}

void remapped(usize at, usize len) noexcept {
  if (!diagnostics() || !touches(at, add_sat(at, len))) return;
  for (const FinalRef& f : detail::meeting(at, add_sat(at, len))) counts::add(f->cls, counts::REMAPS, 1);
}

// ---- Diagnostics ----

void set_finals_diag_hooks(const FinalsDiagHooks& hooks) noexcept { g_diag = hooks; }

bool diagnostics() noexcept {
  const int forced = g_diag_forced.load(kRelaxed);
#if defined(LARP_DIAGNOSTICS)
  return forced != 0;
#else
  return forced > 0;
#endif
}

void view_bound(usize at, usize len) {
  if (!diagnostics()) return;
  const usize end_ = add_sat(at, len > 1 ? len : 1);
  std::vector<FinalRef> over;
  if (touches(at, end_))
    for (const FinalRef& f : detail::meeting(at, end_))
      if (f->cls == Class::Streamed) over.push_back(f);
  const usize which = over.empty()                                                       ? counts::VIEWS_OUTSIDE
                      : over.size() == 1 && over[0]->start <= at && end_ <= over[0]->end ? counts::VIEWS_INSIDE
                                                                                         : counts::VIEWS_PARTLY;
  counts::add(Class::Streamed, which, 1);
}

void reading(Reader reader) noexcept { t_reading = reader; }

void read(usize from, usize len) {
  const Reader reader = std::exchange(t_reading, Reader::Other);
  if (!diagnostics()) return;
  const usize to = add_sat(from, len);
  if (!touches(from, to)) return;
  for (const FinalRef& f : detail::meeting(from, to))
    counts::add(f->cls, counts::READ_INSIDE + static_cast<usize>(reader),
                std::min(f->end, to) - std::max(f->start, from));
}

namespace counts {

void add(Class cls, usize what, u64 n) noexcept {
  g_frame_counts[static_cast<usize>(cls)][what].fetch_add(n, kRelaxed);
}

std::array<u64, N> take(Class cls) noexcept {
  std::array<u64, N> out{};
  for (usize i = 0; i < N; ++i) out[i] = g_frame_counts[static_cast<usize>(cls)][i].exchange(0, kRelaxed);
  return out;
}

std::pair<u64, u64> now(Class cls) noexcept {
  return {g_now[static_cast<usize>(cls)][0].load(kRelaxed), g_now[static_cast<usize>(cls)][1].load(kRelaxed)};
}

u64 ever(Class cls, usize what) noexcept { return g_ever[static_cast<usize>(cls)][what].load(kRelaxed); }

void skipped(Class cls, Path path, usize bytes, bool whole) noexcept {
  if (bytes > 0) {
    add(cls, SKIPS + static_cast<usize>(path), 1);
    add(cls, SKIP_BYTES + static_cast<usize>(path), bytes);
  }
  if (whole) add(cls, SKIPPED_WHOLE + static_cast<usize>(path), 1);
}

void uploaded(Class cls, Path path, usize bytes) noexcept {
  add(cls, UPLOADS + static_cast<usize>(path), 1);
  add(cls, UPLOAD_BYTES + static_cast<usize>(path), bytes);
}

}  // namespace counts

namespace check {

bool on(Class cls) {
  const usize i = static_cast<usize>(cls);
  const int forced = g_check_forced[i].load(kRelaxed);
  if (forced >= 0) return forced != 0;
  static const std::array<bool, kClasses> from_env = [] {
    std::array<bool, kClasses> v{};
    constexpr std::array<const char*, kClasses> kVariables = {"LARP_STREAMED_FINAL_CHECK", "LARP_WCHEAP_FINAL_CHECK"};
    constexpr std::array<std::string_view, kClasses> kWords = {
        "streamed chunks checked (LARP_STREAMED_FINAL_CHECK=1): each final range's title bytes are checksummed at its "
        "first copy and again, once a frame, whenever a copy of it is passed over",
        "write-combined heap checked (LARP_WCHEAP_FINAL_CHECK=1): each final range's title bytes are checksummed at "
        "its first copy and again, once a frame, whenever a copy of it is passed over; no lock of the title's is open "
        "on a final range, so a change is a write outside every lock seen",
    };
    for (usize k = 0; k < kClasses; ++k) {
      const char* value = std::getenv(kVariables[k]);
      v[k] = value != nullptr && std::strcmp(value, "1") == 0;
      if (v[k]) emit(Level::Debug, kWords[k]);
    }
    return v;
  }();
  return from_env[i];
}

void taken(const Final& f) {
  if (!f.check || !on(f.cls)) return;
  const std::lock_guard guard(f.check->lock);
  if (!f.check->sum) {
    const std::optional<u64> sum = checksum(f.cls, f.start, f.end);
    if (!sum) (void)ever_add(f.cls, counts::EVER_UNREADABLE);
    f.check->sum = sum;
  }
}

void passed(const Final& f) {
  if (!f.check || !on(f.cls)) return;
  const u64 frame_now = (g_diag.frame != nullptr ? g_diag.frame() : frame::current()) + 1;
  if (f.check->frame.exchange(frame_now, kRelaxed) == frame_now) return;
  again(f, "a copy passing over it");
}

void again(const Final& f, std::string_view found) {
  if (!f.check || !on(f.cls)) return;
  std::optional<u64> first;
  {
    const std::lock_guard guard(f.check->lock);
    if (!f.check->sum || !*f.check->sum) return;
    first = *f.check->sum;
  }
  counts::add(f.cls, counts::CHECKS, 1);
  const std::optional<u64> now_sum = checksum(f.cls, f.start, f.end);
  if (!now_sum) return;
  if (*now_sum == *first) return;
  // The range ended while its bytes were read (a lock of the title's opened, a
  // release, a placement): what was read may be the next write, which says
  // nothing about this range.
  {
    const std::shared_lock guard(g_finals.lock);
    const auto it = g_finals.table.map.find(f.start);
    if (it == g_finals.table.map.end() || it->second->generation != f.generation) return;
  }
  // A write of ours ends the range before it is made (`written`): a range
  // still final whose bytes differ was written by something else.
  if (f.check->said.exchange(true, kRelaxed)) return;
  const u64 n = ever_add(f.cls, counts::EVER_CHANGED);
  if (f.cls == Class::Streamed) {
    emit(Level::Warn, std::format("streamed chunks: a final range's title bytes changed after its placement "
                                  "(LARP_STREAMED_FINAL_CHECK; said once per range) address={:#x} title_address={:#x} "
                                  "size={} generation={} ranges_so_far={}",
                                  f.start, f.origin, f.end - f.start, f.generation, n));
  } else {
    emit(Level::Warn,
         std::format("write-combined heap: a final range's title bytes changed with no lock of the title's open on it "
                     "(LARP_WCHEAP_FINAL_CHECK; said once per range) address={:#x} buffer={:#x} size={} "
                     "generation={} made_final_by={} its_callers={} found_at={} ranges_so_far={}",
                     f.start, f.origin, f.end - f.start, f.generation, f.how, chain_text(f.chain), found, n));
  }
}

}  // namespace check

void report(f64 frames) {
  if (!diagnostics()) return;
  streamed::report(frames);
  if (g_diag.wcheap_report != nullptr) g_diag.wcheap_report(frames);
}

namespace detail {

void refreshed(const Plan& p, const std::vector<FinalRef>& finals, Path path) {
  const bool nothing_else = p.upload.empty() && p.plain.empty();
  std::array<bool, kClasses> met{};
  for (const FinalRef& f : finals) met[static_cast<usize>(f->cls)] = true;
  for (const Class cls : {Class::Streamed, Class::WcHeap})
    if (met[static_cast<usize>(cls)]) counts::skipped(cls, path, p.skipped[static_cast<usize>(cls)], nothing_else);
  for (const FinalRef& f : p.passed) check::passed(*f);
}

void set_diagnostics(std::optional<bool> on) noexcept { g_diag_forced.store(on ? (*on ? 1 : 0) : -1, kRelaxed); }

void set_check(Class cls, std::optional<bool> on) noexcept {
  g_check_forced[static_cast<usize>(cls)].store(on ? (*on ? 1 : 0) : -1, kRelaxed);
}

void set_line_sink(void (*sink)(std::string_view line)) noexcept { g_sink.store(sink, kRelaxed); }

void emit_line(std::string_view line) { emit(Level::Debug, line); }

void reset_diagnostics() noexcept {
  for (usize c = 0; c < kClasses; ++c) {
    for (auto& v : g_now[c]) v.store(0, kRelaxed);
    for (auto& v : g_frame_counts[c]) v.store(0, kRelaxed);
    for (auto& v : g_ever[c]) v.store(0, kRelaxed);
  }
  t_reading = Reader::Other;
}

}  // namespace detail

}  // namespace larp::gpu::finals
