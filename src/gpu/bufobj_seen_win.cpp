// larp-gpu bufobj/seen.rs and bufobj/rings.rs: the creations seen in the two
// heaps and the misses named by them, and the watched rings' write locks
// (include/larp/gpu/bufobj_seen.h).
#include <intrin.h>

#include <algorithm>
#include <atomic>
#include <cstring>
#include <format>
#include <map>
#include <mutex>

#include "larp/core/log.h"
#include "larp/gpu/bufobj_seen.h"

namespace larp::gpu::bufobj::seen {

namespace {

constexpr std::string_view kModule = "larp_gpu::bufobj";
constexpr usize kBack = 64;        // records looked at back from an address
constexpr usize kPageRows = 4096;  // page rows kept; asks beyond them are counted only
constexpr usize kRows = 12;        // rows printed per table

SeenHooks g_hooks;
std::atomic<void (*)(std::string_view)> g_sink{nullptr};

struct Creation {
  usize len;
  bool borrowed;
  Verdict verdict;
  Chain chain;
  std::optional<Flags> flags;
};

using Key = std::pair<usize, u64>;  // start, order of creation
std::mutex g_lock;
std::map<Key, Creation> g_creations;
std::atomic<u64> g_seq{0};

Desc desc_of(usize start, const Creation& c) { return Desc{start, c.len, c.borrowed, c.verdict, c.flags, c.chain}; }

// The innermost creation holding `address` (the smallest; of equal ones the
// highest key first, as the Rust's min_by_key over a reversed range).
std::optional<std::pair<Key, const Creation*>> innermost(usize address) {
  auto it = g_creations.upper_bound(Key{address, ~u64{0}});
  std::optional<std::pair<Key, const Creation*>> best;
  for (usize n = 0; n < kBack && it != g_creations.begin(); ++n) {
    --it;
    const auto& [k, c] = *it;
    if (!(address < k.first + c.len)) continue;
    if (!best || c.len < best->second->len) best = std::pair{k, &c};
  }
  return best;
}

// Misses inside a creation: (what became of it, borrowed, its chain).
struct InRow {
  u64 asks = 0;
  u64 crossing = 0;  // ending past the creation's end
  usize over = 0;    // by how much at most
  usize start = 0;   // the last creation's start and bytes
  usize len = 0;
};
struct InKey {
  Verdict verdict;
  bool borrowed;
  Chain chain;
  friend bool operator<(const InKey& a, const InKey& b) {
    return std::tuple(a.verdict.rank(), a.borrowed, a.chain) < std::tuple(b.verdict.rank(), b.borrowed, b.chain);
  }
};
// Misses inside none: (64 KiB page, the ask's title chain).
struct PageRow {
  u64 asks = 0;
  usize min = 0;
  usize max = 0;
};
using PageKey = std::pair<usize, Chain>;

std::mutex g_rows_lock;
std::map<InKey, InRow> g_inside;
std::map<PageKey, PageRow> g_outside;
std::array<std::atomic<u64>, 3> g_named{};  // inside a creation, inside none, past the page rows

Chain title_chain() { return g_hooks.title_chain != nullptr ? g_hooks.title_chain() : Chain{}; }
Chain title_chain_48() { return g_hooks.title_chain_within_48 != nullptr ? g_hooks.title_chain_within_48() : Chain{}; }

}  // namespace

// For rings, in this file: the hooks it shares with seen, and the lines' sink.
usize (*g_hooks_module_of())(usize) { return g_hooks.module_of; }
Chain g_hooks_title_chain() { return title_chain(); }
Chain g_hooks_title_chain_48() { return title_chain_48(); }

void emit_line(std::string_view line) {
  if (const auto sink = g_sink.load(std::memory_order_relaxed))
    sink(line);
  else
    log_text(Level::Debug, kModule, line);
}

std::string_view out_words(bufobj::Out why) noexcept {
  switch (why) {
    case bufobj::Out::GpuWrite:
      return "a GPU-write bind";
    case bufobj::Out::Readback:
      return "the readback mark";
    case bufobj::Out::Elsewhere:
      return "memory partly outside the two heaps";
    case bufobj::Out::Over:
      return "over memory another registered buffer holds";
    case bufobj::Out::Api:
      return "an API resource made for it";
    case bufobj::Out::ReadbackObject:
      break;
  }
  return "a readback object (the GPU's, copied back behind its writers)";
}

std::string Verdict::words(bool borrowed) const {
  std::string_view what;
  switch (kind) {
    case Kind::Registered:
      what = heap == Heap::WcHeap ? "registered (write-combined heap)" : "registered (coherent heap)";
      break;
    case Kind::Out:
      what = out_words(out);
      break;
    case Kind::Texture:
      what = "no class (a texture)";
      break;
    case Kind::Undecided:
      what = "no class (not decided)";
      break;
  }
  return borrowed ? std::format("borrowed memory, {}", what) : std::string(what);
}

std::string Desc::kind_words(const Kind& k) {
  std::string flags = "flags not read";
  if (k.flags) {
    const auto [bind, mem_flags, ring] = *k.flags;
    flags = std::format("bind {:#x}, mem_flags {:#x} (CPU's kind {}, GPU's kind {}{}){}", bind, mem_flags,
                        mem_flags & 3, (mem_flags >> 3) & 3, ((mem_flags >> 3) & 2) != 0 ? ", the readback mark" : "",
                        ring ? ", a ring member" : "");
  }
  return std::format("{}, {}, created by {}", flags, k.verdict.words(k.borrowed), rings::chain_words(k.chain));
}

std::string Desc::words() const { return std::format("{} B at {:#x}, {}", len, start, kind_words(kind())); }

void set_seen_hooks(const SeenHooks& hooks) noexcept { g_hooks = hooks; }

void seen(usize start, usize len, bool borrowed, Verdict verdict, std::optional<Chain> object_chain) {
  if (len == 0) return;
  const Chain chain = object_chain ? *object_chain : title_chain();
  const std::optional<Flags> flags =
      g_hooks.creation_under_way != nullptr ? g_hooks.creation_under_way() : std::nullopt;
  const u64 seq = g_seq.fetch_add(1, std::memory_order_relaxed);
  const usize end = len > ~usize{0} - start ? ~usize{0} : start + len;
  const std::lock_guard guard(g_lock);
  if (!borrowed) {
    // Memory just allocated: what was recorded over it is gone.
    std::vector<Key> gone;
    auto it = g_creations.lower_bound(Key{end, 0});
    for (usize n = 0; n < 64 && it != g_creations.begin(); ++n) {
      --it;
      if (it->first.first + it->second.len > start) gone.push_back(it->first);
    }
    for (const Key& k : gone) g_creations.erase(k);
  }
  g_creations.insert_or_assign(Key{start, seq}, Creation{len, borrowed, verdict, chain, flags});
}

std::optional<Desc> holding(usize address) {
  const std::lock_guard guard(g_lock);
  const auto hit = innermost(address);
  if (!hit) return std::nullopt;
  return desc_of(hit->first.first, *hit->second);
}

std::pair<std::vector<Desc>, usize> meeting(usize from, usize to, usize most) {
  const std::lock_guard guard(g_lock);
  std::vector<Desc> v;
  usize n = 0, before = 0;
  for (auto it = g_creations.lower_bound(Key{to, 0}); it != g_creations.begin();) {
    --it;
    const auto& [k, c] = *it;
    if (k.first < from) {
      before += 1;
      if (before > kBack) break;
      if (k.first + c.len <= from) continue;
    }
    n += 1;
    if (v.size() < most) v.push_back(desc_of(k.first, c));
  }
  std::reverse(v.begin(), v.end());
  return {std::move(v), n};
}

std::vector<std::tuple<usize, usize, std::optional<Desc>>> pieces(usize from, usize to) {
  const auto meet = meeting(from, to, 64).first;
  if (meet.empty()) return {{from, to, std::nullopt}};
  std::vector<usize> cuts = {from, to};
  for (const Desc& d : meet) {
    cuts.push_back(std::clamp(d.start, from, to));
    cuts.push_back(std::clamp(d.start + d.len, from, to));
  }
  std::sort(cuts.begin(), cuts.end());
  cuts.erase(std::unique(cuts.begin(), cuts.end()), cuts.end());
  std::vector<std::tuple<usize, usize, std::optional<Desc>>> out;
  for (usize i = 0; i + 1 < cuts.size(); ++i) {
    const usize a = cuts[i], b = cuts[i + 1];
    std::optional<Desc> d;
    for (const Desc& m : meet)
      if (m.start <= a && b <= m.start + m.len && (!d || m.len < d->len)) d = m;
    if (!out.empty() && std::get<1>(out.back()) == a && std::get<2>(out.back()) == d)
      std::get<1>(out.back()) = b;
    else
      out.emplace_back(a, b, d);
  }
  return out;
}

void gone(usize start, bool borrowed) {
  const std::lock_guard guard(g_lock);
  for (auto it = g_creations.lower_bound(Key{start, 0}); it != g_creations.end() && it->first.first == start;) {
    if (it->second.borrowed == borrowed)
      it = g_creations.erase(it);
    else
      ++it;
  }
}

void missed(usize address, usize end) {
  std::optional<std::tuple<usize, usize, Verdict, bool, Chain>> hit;
  {
    const std::lock_guard guard(g_lock);
    if (const auto h = innermost(address))
      hit = std::tuple{h->first.first, h->second->len, h->second->verdict, h->second->borrowed, h->second->chain};
  }
  if (hit) {
    const auto& [start, len, verdict, borrowed, chain] = *hit;
    g_named[0].fetch_add(1, std::memory_order_relaxed);
    const std::lock_guard guard(g_rows_lock);
    InRow& row = g_inside[InKey{verdict, borrowed, chain}];
    row.asks += 1;
    if (end > start + len) {
      row.crossing += 1;
      row.over = std::max(row.over, end - (start + len));
    }
    row.start = start;
    row.len = len;
    return;
  }
  const Chain chain = title_chain_48();
  const usize size = end - address;
  const std::lock_guard guard(g_rows_lock);
  const PageKey key{address >> 16, chain};
  if (const auto it = g_outside.find(key); it != g_outside.end()) {
    it->second.asks += 1;
    it->second.min = std::min(it->second.min, size);
    it->second.max = std::max(it->second.max, size);
    g_named[1].fetch_add(1, std::memory_order_relaxed);
  } else if (g_outside.size() < kPageRows) {
    g_outside.emplace(key, PageRow{1, size, size});
    g_named[1].fetch_add(1, std::memory_order_relaxed);
  } else {
    g_named[2].fetch_add(1, std::memory_order_relaxed);
  }
}

void report() {
  usize now = 0;
  // By (verdict, borrowed): creations, bytes; ties in key order.
  std::map<std::pair<u32, bool>, std::tuple<Verdict, u64, u64>> by;
  {
    const std::lock_guard guard(g_lock);
    now = g_creations.size();
    for (const auto& [k, c] : g_creations) {
      auto& e = by[{c.verdict.rank(), c.borrowed}];
      std::get<0>(e) = c.verdict;
      std::get<1>(e) += 1;
      std::get<2>(e) += c.len;
    }
  }
  std::vector<std::pair<std::pair<u32, bool>, std::tuple<Verdict, u64, u64>>> kinds(by.begin(), by.end());
  std::stable_sort(kinds.begin(), kinds.end(),
                   [](const auto& a, const auto& b) { return std::get<1>(a.second) > std::get<1>(b.second); });
  std::string kind_text;
  for (usize i = 0; i < kinds.size(); ++i) {
    const auto& [key, e] = kinds[i];
    if (i > 0) kind_text += ", ";
    kind_text += std::format("{} {} ({:.1f} MB)", std::get<0>(e).words(key.second), std::get<1>(e),
                             static_cast<f64>(std::get<2>(e)) / 1e6);
  }
  emit_line(
      std::format("  buffer objects, creations seen in the two heaps and not released: {}; by what became of them: {}",
                  now, kind_text.empty() ? std::string("none") : kind_text));
  std::string inside, outside;
  {
    const std::lock_guard guard(g_rows_lock);
    std::vector<std::pair<InKey, InRow>> rows(g_inside.begin(), g_inside.end());
    std::stable_sort(rows.begin(), rows.end(),
                     [](const auto& a, const auto& b) { return a.second.asks > b.second.asks; });
    for (usize i = 0; i < rows.size() && i < kRows; ++i) {
      const auto& [k, r] = rows[i];
      if (i > 0) inside += "; ";
      inside +=
          std::format("{} asks ({} ending past its end, by up to {} B): {}, {} B at {:#x}, created by {}", r.asks,
                      r.crossing, r.over, k.verdict.words(k.borrowed), r.len, r.start, rings::chain_words(k.chain));
    }
    std::vector<std::pair<PageKey, PageRow>> pages(g_outside.begin(), g_outside.end());
    std::stable_sort(pages.begin(), pages.end(),
                     [](const auto& a, const auto& b) { return a.second.asks > b.second.asks; });
    for (usize i = 0; i < pages.size() && i < kRows; ++i) {
      const auto& [k, r] = pages[i];
      if (i > 0) outside += "; ";
      outside += std::format("page {:#x}: {} asks of {} to {} B, asked by {}", k.first << 16, r.asks, r.min, r.max,
                             rings::chain_words(k.second));
    }
  }
  emit_line(std::format(
      "  buffer objects, the misses named since the start: {} inside a creation seen in the two heaps, {} inside none "
      "({} more past {} page rows, not named); by the creation they fall in, the {} most: {}",
      g_named[0].load(std::memory_order_relaxed), g_named[1].load(std::memory_order_relaxed),
      g_named[2].load(std::memory_order_relaxed), kPageRows, kRows, inside.empty() ? std::string("none") : inside));
  emit_line(
      std::format("  buffer objects, the misses inside no creation since the start by 64 KiB page and the ask's title "
                  "chain, the {} "
                  "most: {}",
                  kRows, outside.empty() ? std::string("none") : outside));
}

void fill(DiagHooks& hooks) noexcept {
  hooks.seen_missed = &missed;
  hooks.seen_report = &report;
  hooks.rings_report = &rings::report;
}

namespace detail {

void set_line_sink(void (*sink)(std::string_view line)) noexcept { g_sink.store(sink, std::memory_order_relaxed); }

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

}  // namespace larp::gpu::bufobj::seen

namespace larp::gpu::bufobj::rings {

namespace {

constexpr u64 kSay = 4;  // the first of each key said

std::mutex g_watch_lock;
std::optional<RingWatch> g_watch;
std::optional<usize> g_title;  // the title's module, read once

std::optional<RingWatch> watched() {
  const std::lock_guard guard(g_watch_lock);
  return g_watch;
}

usize module_of(usize address) {
  const auto f = seen::g_hooks_module_of();
  return f != nullptr ? f(address) : 0;
}

template <class T>
std::optional<T> read(usize at) {
  if (at == 0) return std::nullopt;
  T v{};
  std::memcpy(&v, reinterpret_cast<const void*>(at), sizeof v);
  return v;
}

// The calling thread's state as the ring functions read it.
struct State {
  std::optional<u8> flags;  // the flags byte & mask
  std::optional<u32> live;
  std::optional<u32> snapshot;
};

State state() {
  const auto w = watched();
  if (!w) return {};
  State s;
  if (w->tls_index) {
    const usize array = static_cast<usize>(__readgsqword(0x58));  // TEB.ThreadLocalStoragePointer
    if (array != 0)
      if (const auto block = read<usize>(array + 8 * usize{*w->tls_index}); block && *block != 0)
        if (const auto b = read<u8>(*block + w->flags_at)) s.flags = static_cast<u8>(*b & w->flags_mask);
  }
  s.live = read<u32>(w->live_counter);
  if (const auto snap = read<usize>(w->snapshot_counter)) s.snapshot = read<u32>(*snap);
  return s;
}

std::string flags_words(std::optional<u8> flags) {
  return flags ? std::format("flags {:#x}", *flags) : std::string("no title TLS block");
}
std::string number(std::optional<u32> n) { return n ? std::format("{}", *n) : std::string("?"); }
std::string counter_words(std::optional<u64> c) {
  return c ? std::format("{} (advanced at frame {})", static_cast<u32>(*c), *c >> 32) : std::string("?");
}
std::string ring_words(usize name) { return std::format("title+{:#x}", name); }
std::string debug_option(std::optional<u32> v) { return v ? std::format("Some({})", *v) : std::string("None"); }

struct Open {
  State state;
  u64 counter;
};
struct Ring {
  usize name;
  usize ring;
  std::array<usize, 3> members;
  u8 count;
  std::array<std::optional<Open>, 3> opens;
};

std::mutex g_lock;
std::vector<Ring> g_rings;
// Opens by (ring, thread flags, live == snapshot); uses by (ring, thread
// flags at the member's last open (nullopt: no open seen), at the use,
// whether the nearest frame at the use is the title's).
std::map<std::tuple<usize, std::optional<u8>, bool>, u64> g_opens;
using UseKey = std::tuple<usize, std::optional<std::optional<u8>>, std::optional<u8>, bool>;
std::map<UseKey, u64> g_uses;

}  // namespace

void watch(const RingWatch& w) {
  seen::emit_line(std::format(
      "buffer objects: the watched rings' thread state is read from the title's TLS block in this slot of the TLS "
      "array, and from these counters (diagnostics) tls_index={} flags_at={:#x} flags_mask={:#x} live_counter={:#x} "
      "snapshot_counter={:#x}",
      debug_option(w.tls_index), w.flags_at, w.flags_mask, w.live_counter, w.snapshot_counter));
  const std::lock_guard guard(g_watch_lock);
  if (!g_watch) g_watch = w;
}

std::optional<bool> in_title(u64 frame) {
  const auto w = watched();
  if (!w) return std::nullopt;
  usize title = 0;
  {
    const std::lock_guard guard(g_watch_lock);
    if (!g_title) g_title = module_of(w->live_counter);
    title = *g_title;
  }
  if (title == 0) return std::nullopt;
  return frame != 0 && module_of(static_cast<usize>(frame)) == title;
}

std::string chain_words(const Chain& chain) {
  if (chain[0] == 0) return "(no frame outside the layer)";
  if (in_title(chain[0]) == false)
    return std::format("(nearest frame not the title's) {}", seen::detail::chain_text(chain));
  return seen::detail::chain_text(chain);
}

void opened(usize name, usize ring, std::optional<u8> member, std::array<usize, 3> members, u8 count, u64 counter) {
  const State s = state();
  const bool same = s.live.has_value() && s.live == s.snapshot;
  u64 times = 0;
  {
    const std::lock_guard guard(g_lock);
    auto it = std::find_if(g_rings.begin(), g_rings.end(), [name](const Ring& r) { return r.name == name; });
    if (it == g_rings.end()) {
      g_rings.push_back(Ring{name, ring, members, count, {}});
      it = g_rings.end() - 1;
    }
    if (it->members != members) it->opens = {};
    it->ring = ring;
    it->members = members;
    it->count = count;
    if (member) it->opens[*member] = Open{s, counter};
    times = ++g_opens[{name, s.flags, same}];
  }
  if (times > kSay) return;
  const Chain chain = seen::g_hooks_title_chain();
  seen::emit_line(std::format(
      "buffer objects: a write lock on a watched ring opened (the first {} of each ring, thread flags and live == "
      "snapshot; counted) ring={} member={} member_memory={:#x} thread={} live={} snapshot={} ring_counter={} "
      "opened_by={}",
      kSay, ring_words(name), member ? std::format("{}", *member) : std::string("?"), member ? members[*member] : 0,
      flags_words(s.flags), number(s.live), number(s.snapshot), counter_words(counter), chain_words(chain)));
}

void used(const Object& object, u64 address, u64 asked, u64 kept, std::string_view who) {
  std::optional<std::tuple<usize, usize, usize, std::optional<Open>>> found;
  {
    const std::lock_guard guard(g_lock);
    for (const Ring& r : g_rings) {
      for (usize m = 0; m < r.count && m < 3; ++m)
        if (r.members[m] == object.start) {
          found = std::tuple{r.name, r.ring, m, r.opens[m]};
          break;
        }
      if (found) break;
    }
  }
  if (!found) return;
  const auto& [name, ring, member, open] = *found;
  const State s = state();
  const Chain chain = seen::g_hooks_title_chain_48();
  const bool title = in_title(chain[0]).value_or(false);
  u64 times = 0;
  {
    const std::lock_guard guard(g_lock);
    const std::optional<std::optional<u8>> opened_flags =
        open ? std::optional<std::optional<u8>>(open->state.flags) : std::nullopt;
    times = ++g_uses[UseKey{name, opened_flags, s.flags, title}];
  }
  if (times > kSay) return;
  const auto now = read<u64>(ring + 0x20);
  const u64 start = object.start, len = object.len;
  seen::emit_line(std::format(
      "buffer objects: a list uses a watched ring's member under its open write lock (the first {} of each ring and "
      "thread flags at the open and at the use; counted) ring={} member={} opened_thread={} opened_live={} "
      "opened_snapshot={} opened_ring_counter={} thread={} live={} snapshot={} ring_counter={} address={:#x} "
      "asked={} kept={} who={} member_base={:#x} member_width={} offset={} past_end={} asked_by={}",
      kSay, ring_words(name), member, open ? flags_words(open->state.flags) : std::string("no open seen"),
      number(open ? open->state.live : std::nullopt), number(open ? open->state.snapshot : std::nullopt),
      counter_words(open ? std::optional<u64>(open->counter) : std::nullopt), flags_words(s.flags), number(s.live),
      number(s.snapshot), counter_words(now), address, asked, kept, who, start, len, address - start,
      address + asked > start + len, chain_words(chain)));
}

void report() {
  std::string opens, uses;
  {
    const std::lock_guard guard(g_lock);
    for (const auto& [k, n] : g_opens) {
      const auto& [name, flags, same] = k;
      if (!opens.empty()) opens += ", ";
      opens += std::format("{} {}{} {}", ring_words(name), flags_words(flags), same ? " live == snapshot" : "", n);
    }
    for (const auto& [k, n] : g_uses) {
      const auto& [name, opened_flags, used_flags, title] = k;
      if (!uses.empty()) uses += ", ";
      uses += std::format("{} opened {} used {}{} {}", ring_words(name),
                          opened_flags ? flags_words(*opened_flags) : std::string("(no open seen)"),
                          flags_words(used_flags), title ? "" : " (nearest frame not the title's)", n);
    }
  }
  seen::emit_line(std::format(
      "  buffer objects, the watched rings since the start: write locks opened by (ring, thread flags, live == "
      "snapshot): {}; lists' first uses of a member under its open write lock by (ring, thread flags at the open, at "
      "the use, said when the nearest frame at the use is not the title's): {}",
      opens.empty() ? std::string("none") : opens, uses.empty() ? std::string("none") : uses));
}

namespace detail {

void reset_watch() noexcept {
  const std::lock_guard guard(g_watch_lock);
  g_watch.reset();
  g_title.reset();
}

}  // namespace detail

}  // namespace larp::gpu::bufobj::rings
