// barriers.rs's diagnostics (include/larp/gpu/barriers.h): the ops lines of
// the title's barrier calls and the layer's waits, the marks each host list
// keeps of its draws, barrier calls and the layouts its title barriers state,
// the uses of title textures counted by what those barriers said, and the
// report's counts.
#include <algorithm>
#include <array>
#include <atomic>
#include <format>
#include <map>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "larp/core/log.h"
#include "larp/gpu/barriers.h"
#include "larp/gpu/resource.h"

namespace larp::gpu::barriers {

namespace {

constexpr std::string_view kModule = "larp_gpu::barriers";
constexpr auto kRelaxed = std::memory_order_relaxed;

// -1: LARP_DIAGNOSTICS decides; 0, 1: set by the tests.
std::atomic<int> g_forced{-1};
std::atomic<void (*)(std::string_view)> g_sink{nullptr};

void emit(std::string_view line) {
  if (const auto sink = g_sink.load(kRelaxed))
    sink(line);
  else
    log_text(Level::Debug, kModule, line);
}

constexpr std::array<std::pair<u32, std::string_view>, 19> kSyncNames = {{
    {0x1, "ALL"},
    {0x2, "DRAW"},
    {0x4, "INDEX_INPUT"},
    {0x8, "VERTEX_SHADING"},
    {0x10, "PIXEL_SHADING"},
    {0x20, "DEPTH_STENCIL"},
    {0x40, "RENDER_TARGET"},
    {0x80, "COMPUTE_SHADING"},
    {0x100, "RAYTRACING"},
    {0x200, "COPY"},
    {0x400, "RESOLVE"},
    {0x800, "EXECUTE_INDIRECT"},
    {0x1000, "ALL_SHADING"},
    {0x2000, "NON_PIXEL_SHADING"},
    {0x4000, "EMIT_RTAS_POSTBUILD_INFO"},
    {0x8000, "CLEAR_UAV"},
    {0x80'0000, "BUILD_RTAS"},
    {0x100'0000, "COPY_RTAS"},
    {0x8000'0000, "SPLIT"},
}};
constexpr std::array<std::pair<u32, std::string_view>, 18> kAccessNames = {{
    {0x1, "VERTEX_BUFFER"},
    {0x2, "CONSTANT_BUFFER"},
    {0x4, "INDEX_BUFFER"},
    {0x8, "RENDER_TARGET"},
    {0x10, "UNORDERED_ACCESS"},
    {0x20, "DEPTH_STENCIL_WRITE"},
    {0x40, "DEPTH_STENCIL_READ"},
    {0x80, "SHADER_RESOURCE"},
    {0x100, "STREAM_OUTPUT"},
    {0x200, "INDIRECT_ARGUMENT"},
    {0x400, "COPY_DEST"},
    {0x800, "COPY_SOURCE"},
    {0x1000, "RESOLVE_DEST"},
    {0x2000, "RESOLVE_SOURCE"},
    {0x4000, "RTAS_READ"},
    {0x8000, "RTAS_WRITE"},
    {0x1'0000, "SHADING_RATE_SOURCE"},
    {0x8000'0000, "NO_ACCESS"},
}};

// The names of the bits of `value`, joined by `|`; bits without a name in hex;
// `zero` for none.
template <usize N>
std::string bit_names(u32 value, const std::array<std::pair<u32, std::string_view>, N>& names, std::string_view zero) {
  if (value == 0) return std::string(zero);
  std::string text;
  u32 left = value;
  for (const auto& [bit, name] : names) {
    if ((value & bit) == 0) continue;
    if (!text.empty()) text += '|';
    text += name;
    left &= ~bit;
  }
  if (left != 0) {
    if (!text.empty()) text += '|';
    text += std::format("{:#x}", left);
  }
  return text;
}

// A map that keeps its entries in the order they were first met (the Rust's
// hash maps have an order of their own; the report sorts, ties stay so).
template <class K, class V, class H>
struct Ordered {
  std::vector<std::pair<K, V>> items;
  std::unordered_map<K, usize, H> index;

  V& entry(const K& k) {
    const auto [it, fresh] = index.try_emplace(k, items.size());
    if (fresh) items.emplace_back(k, V{});
    return items[it->second].second;
  }
};

struct GlobalHash {
  usize operator()(const Global& g) const noexcept {
    u64 h = 0xcbf2'9ce4'8422'2325ull;
    for (const u32 v : {g.sync[0], g.sync[1], g.access[0], g.access[1]}) h = (h ^ v) * 0x100'0000'01b3ull;
    return static_cast<usize>(h);
  }
};
struct UsizeHash {
  usize operator()(usize v) const noexcept { return std::hash<usize>{}(v); }
};
using Site = std::pair<std::string, u32>;
struct SiteHash {
  usize operator()(const Site& s) const noexcept { return std::hash<std::string>{}(s.first) * 31 + s.second; }
};
struct PairHash {
  usize operator()(const std::pair<u32, u32>& p) const noexcept { return (u64{p.first} << 32 | p.second) * 31; }
};

std::array<std::atomic<u64>, stats::kCounters> g_count{};

std::mutex g_stats_lock;
// Entries by their four values (all read, kept or not); buffer entries by the
// object they name; uses by their place in the code and `Moved`; those of
// Other and EarlierOther by the title's layout and the host state the use
// needs.
Ordered<Global, u64, GlobalHash> g_pairs;
Ordered<usize, u64, UsizeHash> g_objects;
Ordered<Site, std::array<u64, 7>, SiteHash> g_moved;
Ordered<std::pair<u32, u32>, u64, PairHash> g_moved_other;
// The textures a title barrier named in a list submitted so far, each with the
// layout the last one left the whole of it in (none: it named a range).
std::unordered_map<usize, std::optional<u32>> g_named;

// What barriers keeps of a host list's draws and barrier calls, for the list
// numbered `id`: taken anew when the number is not the list's now.
struct Marks {
  u64 id = 0;
  // A key of the target set of the list's last draw, and the barrier calls
  // recorded since.
  u64 targets = 0;
  u32 since_draw = 0;
  // Barrier calls of any kind recorded into the list.
  u64 calls = 0;
  // The title's barrier calls ordering execute-indirect after them, and its
  // syncs 0x420.
  u64 ordering = 0;
  // The layout the title's barriers in this list last stated of each texture
  // they named: of the whole texture, or none where its last entry named a
  // range of subresources.
  std::unordered_map<usize, std::optional<u32>> stated;
  // The uses in this list of textures no barrier of the list had named, each
  // its texture, the host state the use needs and the use's place in the
  // code: counted when the list is submitted.
  std::vector<std::tuple<usize, u32, Site>> pending;
};
std::mutex g_marks_lock;
std::unordered_map<const list::HostList*, Marks> g_marks;

// The marks of `list` (the caller holds g_marks_lock).
Marks& marks(const list::HostList* list) {
  const u64 id = barriers_hooks().host_list_id != nullptr ? barriers_hooks().host_list_id(list) : 0;
  Marks& m = g_marks[list];
  if (m.id != id) m = Marks{.id = id};
  return m;
}

// One use counted: `said`, the layout the title's last barrier left the whole
// texture in (none: it named a range), holds host state `wanted`, does not, or
// is none, as `classes`.
void count_move(std::optional<u32> said, u32 wanted, const Site& site, std::array<stats::Moved, 3> classes) {
  // (The common state, no bit: held by the common layouts alone.)
  const auto holds = [&](u32 layout) {
    return wanted == 0 ? layout == 0 || layout == 18 : (detail::layout_holds(layout) & wanted) == wanted;
  };
  const std::lock_guard guard(g_stats_lock);
  stats::Moved cls = classes[2];
  if (said) {
    if (holds(*said)) {
      cls = classes[0];
    } else {
      g_moved_other.entry({*said, wanted}) += 1;
      cls = classes[1];
    }
  }
  g_moved.entry(site)[static_cast<usize>(cls)] += 1;
}

std::string file_name(std::string_view path) {
  const usize slash = path.find_last_of("/\\");
  return std::string(slash == std::string_view::npos ? path : path.substr(slash + 1));
}

}  // namespace

bool diagnostics() noexcept {
  const int forced = g_forced.load(kRelaxed);
#if defined(LARP_DIAGNOSTICS)
  return forced != 0;
#else
  return forced > 0;
#endif
}

std::string text(const Global& g) {
  return std::format("sync {}>{} access {}>{}", detail::sync_name(g.sync[0]), detail::sync_name(g.sync[1]),
                     detail::access_name(g.access[0]), detail::access_name(g.access[1]));
}

std::string describe(u32 count, const u8* groups, const detail::Read& read, std::string_view recorded) {
  using namespace detail;
  std::string out = "title barriers:";
  if (groups == nullptr || count > kMostGroups) {
    out += std::format(" {} groups at {:#x}: not read", count, reinterpret_cast<usize>(groups));
  } else {
    // As in `read`.
    const Group* const all = reinterpret_cast<const Group*>(groups);
    bool first = true;
    const auto entry = [&](const std::string& s) {
      out += first ? " " : "; ";
      out += s;
      first = false;
    };
    for (u32 g = 0; g < count; ++g) {
      const Group& group = all[g];
      if (group.records == nullptr || group.count == 0 || group.count > kMostRecords) {
        entry(std::format("group of type {} with {} records: not read", group.kind, group.count));
      } else if (group.kind == kGroupBuffer) {
        const BufferRecord* const records = reinterpret_cast<const BufferRecord*>(group.records);
        for (u32 i = 0; i < group.count; ++i) {
          const BufferRecord& r = records[i];
          const std::string range =
              r.offset == 0 && r.size == ~u64{0} ? std::string() : std::format(" range {:#x}+{:#x}", r.offset, r.size);
          entry(std::format("buffer {:#x}{} {}", r.resource, range, text(Global{r.sync, r.access})));
        }
      } else if (group.kind == kGroupTexture) {
        const TextureRecord* const records = reinterpret_cast<const TextureRecord*>(group.records);
        for (u32 i = 0; i < group.count; ++i) {
          const TextureRecord& r = records[i];
          const auto& s = r.sub;
          entry(std::format("texture {:#x} sub {}+{} {}+{} plane {}+{} {} layout {}>{} flags {:#x}", r.resource, s[0],
                            s[1], s[2], s[3], s[4], s[5], text(Global{r.sync, r.access}), layout_name(r.layout[0]),
                            layout_name(r.layout[1]), r.flags));
        }
      } else {
        entry(std::format("group of unknown type {} with {} records", group.kind, group.count));
      }
    }
  }
  std::string widened =
      read.widened > 0 ? std::format(" ({} given COMPUTE_SHADING / SHADER_RESOURCE for the clamp's read)", read.widened)
                       : std::string();
  if (read.any_access > 0)
    widened += std::format(" ({} given any access: pairs no global barrier takes)", read.any_access);
  out += std::format(" -> {} global{}, {} dropped (SyncBefore NONE {}, SyncAfter NONE {}){}; {}", read.kept.size(),
                     widened, read.dropped[0] + read.dropped[1], read.dropped[0], read.dropped[1],
                     read.orders_indirect ? ", orders execute-indirect" : "", recorded);
  return out;
}

void used(const list::HostList* list, usize resource, u32 wanted, std::source_location at) {
  if (!diagnostics()) return;
  const Site site{at.file_name(), at.line()};
  std::optional<u32> said;
  {
    const std::lock_guard guard(g_marks_lock);
    Marks& m = marks(list);
    const auto it = m.stated.find(resource);
    if (it == m.stated.end()) {
      m.pending.emplace_back(resource, wanted, site);
      return;
    }
    said = it->second;
  }
  count_move(said, wanted, site, {stats::Moved::Stated, stats::Moved::Other, stats::Moved::Ranged});
}

void submitted(const list::HostList* list) {
  if (!diagnostics()) return;
  std::vector<std::tuple<usize, u32, Site>> pending;
  std::vector<std::pair<usize, std::optional<u32>>> stated;
  {
    const std::lock_guard guard(g_marks_lock);
    Marks& m = marks(list);
    stated.assign(m.stated.begin(), m.stated.end());
    pending = std::exchange(m.pending, {});
  }
  if (pending.empty() && stated.empty()) return;
  std::vector<std::optional<std::optional<u32>>> said;
  {
    const std::lock_guard guard(g_stats_lock);
    for (const auto& p : pending) {
      // Found: what the last list said (none inside: it named a range); not
      // found: no list said anything.
      const auto it = g_named.find(std::get<0>(p));
      if (it != g_named.end())
        said.emplace_back(std::in_place, it->second);
      else
        said.emplace_back(std::nullopt);
    }
    for (const auto& [r, s] : stated) g_named[r] = s;
  }
  for (usize i = 0; i < pending.size(); ++i) {
    const auto& [_, wanted, site] = pending[i];
    if (said[i])
      count_move(*said[i], wanted, site,
                 {stats::Moved::EarlierStated, stats::Moved::EarlierOther, stats::Moved::EarlierRanged});
    else
      count_move(std::nullopt, wanted, site, {stats::Moved::Never, stats::Moved::Never, stats::Moved::Never});
  }
}

void recorded(const list::HostList* list, usize site) {
  if (!diagnostics()) return;
  stats::add(site, 1);
  const std::lock_guard guard(g_marks_lock);
  Marks& m = marks(list);
  m.since_draw += 1;
  m.calls += 1;
}

void other_barrier(const list::HostList* list) {
  if (!diagnostics()) return;
  const std::lock_guard guard(g_marks_lock);
  marks(list).calls += 1;
}

void title_ordered_indirect(const list::HostList* list) {
  if (!diagnostics()) return;
  const std::lock_guard guard(g_marks_lock);
  marks(list).ordering += 1;
}

std::pair<u64, u64> epochs(const list::HostList* list) {
  const std::lock_guard guard(g_marks_lock);
  const Marks& m = marks(list);
  return {m.calls, m.ordering};
}

void drawn(const list::HostList* list, u64 targets) {
  if (!diagnostics()) return;
  const std::lock_guard guard(g_marks_lock);
  Marks& m = marks(list);
  if (m.targets == targets) stats::add(stats::BETWEEN_DRAWS, m.since_draw);
  m.targets = targets;
  m.since_draw = 0;
}

void execution(Execution e, bool first) {
  if (!diagnostics()) return;
  switch (e.kind) {
    case Execution::Kind::Bound:
      stats::add(e.ordered ? stats::INDIRECT_BOUND_ORDERED : stats::INDIRECT_BOUND_OPEN, 1);
      break;
    case Execution::Kind::Elsewhere:
      stats::add(stats::INDIRECT_ELSEWHERE, 1);
      break;
    case Execution::Kind::Clamped:
      stats::add(stats::INDIRECT_CLAMPED, 1);
      break;
  }
  if (first) stats::add(stats::INDIRECT_FIRST, 1);
}

void unordered(bool indirect) {
  if (diagnostics()) stats::add(indirect ? stats::UNORDERED_INDIRECT : stats::UNORDERED_OTHER, 1);
}

void sync_seen(const list::HostList* list, bool cache, u32 flags, u32 control, std::string_view recorded) {
  if (!diagnostics()) return;
  stats::add(cache ? stats::SYNC_418 : stats::SYNC_420, 1);
  if (barriers_hooks().host_list_note_op != nullptr)
    barriers_hooks().host_list_note_op(list, [&] {
      return std::format("pipeline sync {} flags {:#x} control {:#x}: {}",
                         cache ? "0x418 (caches)" : "0x420 (wait for earlier work)", flags, control, recorded);
    });
}

namespace stats {

void add(usize c, u64 n) noexcept { g_count[c].fetch_add(n, kRelaxed); }

void report(f64 frames) {
  std::array<f64, kCounters> c{};
  for (usize i = 0; i < kCounters; ++i) c[i] = static_cast<f64>(g_count[i].exchange(0, kRelaxed)) / frames;
  decltype(g_pairs.items) pairs;
  decltype(g_objects.items) objects;
  decltype(g_moved.items) sites;
  decltype(g_moved_other.items) other;
  {
    const std::lock_guard guard(g_stats_lock);
    pairs = std::exchange(g_pairs, {}).items;
    objects = std::exchange(g_objects, {}).items;
  }
  std::stable_sort(objects.begin(), objects.end(), [](const auto& a, const auto& b) { return a.second > b.second; });
  std::string most = "none";
  if (!objects.empty()) {
    const auto [object, n] = objects.front();
    const auto bytes = resource::buffer_bytes(reinterpret_cast<object::This>(object));
    const std::string size = bytes ? std::format("{:#x} bytes", bytes->second) : std::string("not a title buffer now");
    most = std::format("{:.1f} name the most-named object {:#x} ({})", static_cast<f64>(n) / frames, object, size);
  }
  u64 others = 0;
  for (usize i = 1; i < objects.size(); ++i) others += objects[i].second;
  emit(std::format(
      "  title barriers per frame: {:.1f} calls ({:.1f} with nothing passed to the host, {:.1f} with an entry ordering "
      "execute-indirect after it); entries {:.1f} buffer, {:.1f} texture; of the buffer entries {:.1f} kept as global "
      "barriers ({:.1f} of them given any access, their pair being none a global barrier takes), dropped {:.1f} with "
      "SyncBefore NONE and {:.1f} with SyncAfter NONE; of the texture entries {:.1f} passed as texture barriers on "
      "their host textures and {:.1f} not (the host refused the texture; must be 0); {:.1f} groups of an unknown type "
      "or count and {:.1f} entries with a value outside the title's mappings, each made a full barrier; of the buffer "
      "entries {}, {:.1f} name {} other objects",
      c[CALLS], c[EMPTY_CALLS], c[CALLS_ORDERING_INDIRECT], c[BUFFER_ENTRIES], c[TEXTURE_ENTRIES], c[PASSED],
      c[ANY_ACCESS], c[DROPPED_BEFORE], c[DROPPED_AFTER], c[TEXTURES_PASSED], c[TEXTURES_REFUSED], c[UNKNOWN_GROUPS],
      c[UNKNOWN_VALUES], most, static_cast<f64>(others) / frames, objects.empty() ? 0 : objects.size() - 1));
  emit(std::format(
      "  the layer's own on title textures per frame: {:.1f} subresource ranges taken to a copy layout and back at a "
      "submission (uploads, the copy back, the capture, the present); at the title's barriers of depth textures with "
      "a colour twin, {:.1f} twins given what the depth texture holds (entering UNORDERED_ACCESS) and {:.1f} depth "
      "textures what the twin holds (leaving it), {:.1f} not given (a range of a depth texture with a stencil plane; "
      "must be 0)",
      c[BRACKETS], c[TWINS_IN], c[TWINS_OUT], c[TWINS_NOT]));
  {
    {
      const std::lock_guard guard(g_stats_lock);
      sites = std::exchange(g_moved, {}).items;
      other = std::exchange(g_moved_other, {}).items;
    }
    const auto sum = [](const std::array<u64, 7>& n) {
      u64 t = 0;
      for (const u64 v : n) t += v;
      return t;
    };
    std::stable_sort(sites.begin(), sites.end(),
                     [&](const auto& a, const auto& b) { return sum(a.second) > sum(b.second); });
    std::array<u64, 7> all{};
    for (const auto& [_, n] : sites)
      for (usize i = 0; i < 7; ++i) all[i] += n[i];
    const auto per = [&](u64 n) { return static_cast<f64>(n) / frames; };
    const auto row = [&](const std::array<u64, 7>& n) {
      std::string out;
      for (usize i = 0; i < 7; ++i) out += std::format("{}{:.1f}", i > 0 ? " / " : "", per(n[i]));
      return out;
    };
    std::string by_site;
    for (usize i = 0; i < sites.size() && i < 16; ++i)
      by_site += std::format("{}{}:{} {}", i > 0 ? "; " : "", file_name(sites[i].first.first), sites[i].first.second,
                             row(sites[i].second));
    std::stable_sort(other.begin(), other.end(), [](const auto& a, const auto& b) { return a.second > b.second; });
    std::string others_text;
    for (usize i = 0; i < other.size() && i < 8; ++i)
      others_text +=
          std::format("{}layout {} for state {:#x} {:.1f}", i > 0 ? ", " : "",
                      detail::layout_name(other[i].first.first), other[i].first.second, per(other[i].second));
    emit(std::format(
        "  uses of title textures by the title's commands per frame (once a list and texture and kind of use), by what "
        "the title's barriers said of the texture (its last one in the same list left the whole texture in a layout "
        "that holds the use / in one that does not / named a range of it / none in the list yet, and the last one of "
        "the lists submitted before it left it in a layout that holds the use / in one that does not / named a range "
        "of it / no title barrier submitted before named it: a texture the title does not track, in the common "
        "layout): {} in all; by the use's place in the code: {}; those in a layout that does not hold the use (must be "
        "none): {}",
        row(all), by_site, others_text.empty() ? std::string("none") : others_text));
  }
  std::stable_sort(pairs.begin(), pairs.end(), [](const auto& a, const auto& b) { return a.second > b.second; });
  std::string top;
  for (usize i = 0; i < pairs.size() && i < 10; ++i)
    top +=
        std::format("{}{} {:.1f}", i > 0 ? ", " : "", text(pairs[i].first), static_cast<f64>(pairs[i].second) / frames);
  emit(std::format("  title barrier entries per frame by their values, the ten most frequent of {}: {}", pairs.size(),
                   top));
  emit(std::format(
      "  indirect executions of the title's own record per frame, by what orders the record: {:.1f} unclamped with "
      "the record in a UAV range bound earlier in its host list, {:.1f} of them with a title barrier ordering "
      "execute-indirect after the last such bind and {:.1f} with none; {:.1f} unclamped with the record bound as a UAV "
      "nowhere earlier in its host list (written in another list or not by a shader: the dump's scan places them); "
      "{:.1f} clamped; {:.1f} the first of their host list",
      c[INDIRECT_BOUND_ORDERED] + c[INDIRECT_BOUND_OPEN], c[INDIRECT_BOUND_ORDERED], c[INDIRECT_BOUND_OPEN],
      c[INDIRECT_ELSEWHERE], c[INDIRECT_CLAMPED], c[INDIRECT_FIRST]));
  emit(std::format(
      "  commands per frame binding an unordered access view that a command which may store bound earlier in the "
      "same host list, with no barrier call between: {:.1f} indirect executions, {:.1f} draws and dispatches (views: "
      "textures by resource, buffers by title range, root views by address and set size, a table entry's first view; "
      "views a program picks from the heap by index are not seen)",
      c[UNORDERED_INDIRECT], c[UNORDERED_OTHER]));
  emit(std::format(
      "  host barrier calls per frame by site: {:.1f} for the title's groups, {:.1f} before, {:.1f} between and {:.1f} "
      "after copies on the card, {:.1f} before the dump's copies, {:.1f} for pipeline syncs, {:.1f} after a clamp; "
      "{:.1f} of these between two draws of one target set in a host list (an upper bound on the render passes they "
      "end); pipeline syncs seen: {:.1f} 0x420, {:.1f} 0x418",
      c[SITE_TITLE], c[SITE_COPY_BEFORE], c[SITE_COPY_BETWEEN], c[SITE_COPY_AFTER], c[SITE_DUMP], c[SITE_SYNC],
      c[SITE_CLAMP_AFTER], c[BETWEEN_DRAWS], c[SYNC_420], c[SYNC_418]));
}

}  // namespace stats

namespace detail {

void note_entry(const Global& g) {
  const std::lock_guard guard(g_stats_lock);
  g_pairs.entry(g) += 1;
}

void note_object(usize resource) {
  const std::lock_guard guard(g_stats_lock);
  g_objects.entry(resource) += 1;
}

void note_read(const Read& read) {
  stats::add(stats::PASSED, read.kept.size());
  stats::add(stats::DROPPED_BEFORE, read.dropped[0]);
  stats::add(stats::DROPPED_AFTER, read.dropped[1]);
  stats::add(stats::CALLS, 1);
  stats::add(stats::TEXTURES_PASSED, read.textures.size());
  stats::add(stats::TEXTURES_REFUSED, read.refused);
  if (read.kept.empty() && read.textures.empty()) stats::add(stats::EMPTY_CALLS, 1);
  if (read.orders_indirect) stats::add(stats::CALLS_ORDERING_INDIRECT, 1);
}

void stated(const list::HostList* list, const Read& read) {
  if (read.told.empty() && read.ranged_named.empty()) return;
  const std::lock_guard guard(g_marks_lock);
  Marks& m = marks(list);
  for (const auto& [resource, after] : read.told) m.stated[resource] = after;
  for (const usize resource : read.ranged_named) m.stated[resource] = std::nullopt;
}

std::string sync_name(u32 sync) { return bit_names(sync, kSyncNames, "NONE"); }
std::string access_name(u32 access) { return bit_names(access, kAccessNames, "COMMON"); }
std::string layout_name(u32 layout) { return layout == ~u32{0} ? std::string("UNDEFINED") : std::to_string(layout); }

u32 layout_holds(u32 layout) noexcept {
  constexpr u32 kShader = 0x40 | 0x80;
  switch (layout) {
    // COMMON; GENERIC_READ.
    case 0:
      return kShader | 0x400 | 0x800;
    case 1:
      return kShader | 0x800;
    // RENDER_TARGET, UNORDERED_ACCESS, DEPTH_STENCIL_WRITE and _READ,
    // SHADER_RESOURCE, COPY_SOURCE, COPY_DEST, RESOLVE_SOURCE and _DEST.
    case 2:
      return 0x4;
    case 3:
      return 0x8;
    case 4:
      return 0x10 | 0x20;
    case 5:
      return 0x20;
    case 6:
      return kShader | 0x800;
    case 7:
      return 0x800;
    case 8:
      return 0x400;
    case 9:
      return 0x2000;
    case 10:
      return 0x1000;
    // The back buffer handed to the display: the common layout on the host.
    case 31:
      return kShader | 0x400 | 0x800;
    // The direct queue's COMMON, GENERIC_READ, UNORDERED_ACCESS,
    // SHADER_RESOURCE, COPY_SOURCE, COPY_DEST.
    case 18:
      return kShader | 0x400 | 0x800 | 0x8;
    case 19:
      return kShader | 0x800 | 0x20 | 0x2000;
    case 20:
      return 0x8;
    case 21:
      return kShader;
    case 22:
      return 0x800;
    case 23:
      return 0x400;
    default:
      return 0;
  }
}

void set_diagnostics(std::optional<bool> on) noexcept { g_forced.store(on ? (*on ? 1 : 0) : -1, kRelaxed); }

void set_line_sink(void (*sink)(std::string_view line)) noexcept { g_sink.store(sink, kRelaxed); }

void reset_diagnostics() {
  for (auto& v : g_count) v.store(0, kRelaxed);
  {
    const std::lock_guard guard(g_stats_lock);
    g_pairs = {};
    g_objects = {};
    g_moved = {};
    g_moved_other = {};
    g_named.clear();
  }
  const std::lock_guard guard(g_marks_lock);
  g_marks.clear();
}

}  // namespace detail

}  // namespace larp::gpu::barriers
