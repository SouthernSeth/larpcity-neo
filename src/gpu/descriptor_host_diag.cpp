// descriptor/host.rs's diagnostics (include/larp/gpu/descriptor_host.h): what
// the Rust builds only with its `diagnostics` feature and that needs no host
// device: the gate and the lines' sink, drawstat, the device writes, the
// buffer views left null and made, the texture check, and the words of the
// slot descriptions and pick keys (the heap's own reads are in
// descriptor_host_win.cpp).
#include <intrin.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <format>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

#include "larp/core/log.h"
#include "larp/gpu/descriptor_host.h"
#include "larp/gpu/formats.h"
#include "larp/gpu/mips.h"
#include "larp/gpu/resource.h"

namespace larp::gpu::descriptor::host {

namespace {

constexpr std::string_view kModule = "larp_gpu::descriptor::host";
constexpr auto kRelaxed = std::memory_order_relaxed;
constexpr u64 kRemadeAway = ~u32{0};

// -1: LARP_DIAGNOSTICS decides; 0, 1: set by the tests.
std::atomic<int> g_forced{-1};
std::atomic<void (*)(std::string_view)> g_sink{nullptr};

void emit(Level level, std::string_view line) {
  if (const auto sink = g_sink.load(kRelaxed))
    sink(line);
  else
    log_text(level, kModule, line);
}

bool takes(const View& v) {
  const auto f = descriptor_hooks().texevents_takes;
  return f != nullptr && f(v);
}

std::string_view why_name(u8 why) {
  const auto f = host_hooks().nullviews_name;
  return f != nullptr ? f(why) : std::string_view{};
}

std::optional<View> view_of_key(u64 key) { return view_at(static_cast<u32>(key), static_cast<u32>(key >> 32)); }

// `text`'s first `n` characters (Rust's `chars().take(n)`; the text is ASCII).
std::string first_chars(std::string text, usize n) {
  if (text.size() > n) text.resize(n);
  return text;
}

template <class T>
std::string words_debug(std::span<const T> words) {
  std::string out = "[";
  for (usize i = 0; i < words.size(); ++i) out += std::format("{}{}", i == 0 ? "" : ", ", words[i]);
  return out + "]";
}
std::string desc_debug(const std::optional<std::array<u32, 10>>& desc) {
  return desc ? std::format("Some({})", words_debug<u32>(*desc)) : std::string("None");
}

// ---- drawstat ----

std::array<std::atomic<u64>, drawstat::kN> g_total{};
// The fewest dynamic slots free after some were taken (the largest u64: none
// taken), since the last report.
std::atomic<u64> g_fewest_free{~u64{0}};
thread_local std::array<u64, drawstat::kN> t_local{};
// A moment to measure ticks against.
std::once_flag g_base_once;
std::chrono::steady_clock::time_point g_base_at;
u64 g_base_ticks = 0;
std::atomic<bool> g_base_set{false};

// The thread's counts into the totals.
void flush() {
  std::call_once(g_base_once, [] {
    g_base_at = std::chrono::steady_clock::now();
    g_base_ticks = drawstat::ticks();
    g_base_set.store(true, std::memory_order_release);
  });
  for (usize i = 0; i < drawstat::kN; ++i) {
    const u64 n = std::exchange(t_local[i], 0);
    if (n != 0) g_total[i].fetch_add(n, kRelaxed);
  }
}

// ---- left_null ----

std::mutex g_left_mu;
std::map<std::tuple<u8, bool, u64>, std::set<std::pair<u64, u64>>> g_left;

std::atomic<u64> g_texture_said{0};

// The views of textures with a stencil plane said (depth_stencil_view).
std::mutex g_stencil_mu;
std::vector<std::pair<i32, std::optional<std::array<u32, 10>>>> g_stencil_seen;

}  // namespace

bool diagnostics_kept() noexcept {
  const int forced = g_forced.load(kRelaxed);
#if defined(LARP_DIAGNOSTICS)
  return forced != 0;
#else
  return forced > 0;
#endif
}

namespace drawstat {

u64 ticks() noexcept { return __rdtsc(); }

void add(usize what, u64 n) noexcept { t_local[what] += n; }

void free_left(u32 free) noexcept {
  u64 seen = g_fewest_free.load(kRelaxed);
  while (u64{free} < seen && !g_fewest_free.compare_exchange_weak(seen, free, kRelaxed)) {
  }
}

Span::~Span() {
  const u64 t = ticks() - start_;
  add(count_, 1);
  add(time_, t);
  if (count_ == kTables && t_local[kTables] >= 256) flush();
}

void line(f64 frames) {
  std::array<f64, kN> v{};
  for (usize i = 0; i < kN; ++i) v[i] = static_cast<f64>(g_total[i].exchange(0, kRelaxed)) / frames;
  // Milliseconds per tick, from the ticks since the first flush.
  f64 per_tick = 0.0;
  if (g_base_set.load(std::memory_order_acquire)) {
    const f64 elapsed = std::chrono::duration<f64>(std::chrono::steady_clock::now() - g_base_at).count();
    const f64 t = static_cast<f64>(std::max<u64>(ticks() - g_base_ticks, 1));
    per_tick = elapsed * 1e3 / t;
  }
  const auto ms = [&](usize i) { return v[i] * per_tick; };
  emit(Level::Debug,
       std::format("  views for draws per frame, all recording threads: {:.0f} binds' tables {:.1f} ms; {:.0f} entries "
                   "looked at in the title's slots, {:.0f} of them made anew ({:.0f} buffer views, {:.1f} ms), {:.0f} "
                   "waits for the heap's lock {:.1f} ms; {:.0f} asks that a view's memory be readable {:.1f} ms: "
                   "buffer views of memory the layer owns {:.0f}, with a refresh step {:.0f}, with no host copy "
                   "{:.0f}, texture views {:.0f}, unordered texture views {:.0f}, others {:.0f}",
                   v[kTables], ms(kTablesT), v[kLooked], v[kMade], v[kMadeBuffers], ms(kMadeT), v[kLockWaits],
                   ms(kLockT), v[kReadable], ms(kReadableT), v[kBufferOwned], v[kBufferRefresh], v[kBufferNone],
                   v[kTexture], v[kTextureUnordered], v[kOther]));
  emit(Level::Debug,
       std::format("  texture reads on the bind path per frame: {:.0f} with their host side found; {:.0f} asks "
                   "answered by a staged view's kept texture; check: {:.0f} kept textures compared with what a use "
                   "finds now, {:.1f} different; targets noted as used at {:.0f} draws, not at {:.0f} (their list's "
                   "last uses unchanged); check: {:.0f} compared, {:.1f} different",
                   v[kTextureResolved], v[kTextureKept], v[kTextureCheckCompared], v[kTextureCheckDifferent],
                   v[kTargetsNoted], v[kTargetsSkipped], v[kTargetsCompared], v[kTargetsDifferent]));
  const u64 free = g_fewest_free.exchange(~u64{0}, kRelaxed);
  const std::string fewest = free == ~u64{0} ? "none were taken" : std::format("the fewest free were {}", free);
  emit(Level::Debug, std::format("  dynamic slots taken per frame: {:.0f} by the one-view tables of root UAVs; since "
                                 "the last report {}",
                                 v[kSlotsRootUavs], fewest));
  emit(Level::Debug,
       std::format("  descriptor tables as lists of view slots per frame: {:.0f} stage binds through lists {:.1f} ms, "
                   "{:.0f} binds of stages that name table entries and read none through lists, {:.0f} binds dropped "
                   "(a table nothing described, no scratch memory or single slot); {:.0f} view tables bound at them; "
                   "entries built or walked again: {:.0f} staged views, {:.0f} constant views, {:.0f} other single "
                   "slots, {:.0f} null ({:.0f} staged views of a view heap without the staged region); {:.0f} single "
                   "slots taken",
                   v[kListBinds], ms(kListT), v[kListNone], v[kListDropped], v[kListTables], v[kListStaged],
                   v[kListConstant], v[kListSingle], v[kListNull], v[kListElsewhere], v[kListSingles]));
  if (const auto f = host_hooks().tablefill_line) f(frames);
  emit(Level::Debug,
       std::format("  tables' constant views per frame: {:.0f} entries built or walked again; {:.0f} with no address "
                   "or no bytes, read as zeros; {:.0f} read by a raw view made at a single slot ({:.0f} of them filled "
                   "into scratch memory at submission, the rest read in a copy on the card), the others in the heap "
                   "view by offset, {:.0f} of those not on 256 bytes; {:.0f} in the fed heap that the heap view does "
                   "not show or off 16 bytes; entries named as constants with another view's record {:.1f}, constant "
                   "views in the heap view named as another kind {:.1f}",
                   v[kListConstant], v[kConstantsNull], v[kConstantsMade], v[kConstantsFilled], v[kConstantsOff256],
                   v[kConstantsNotViewed], v[kConstantsOtherRecord], v[kConstantsOtherKind]));
  f64 finds_sum = -0.0;
  for (usize i = 0; i < kFindKinds; ++i) finds_sum += v[kFinds + i];
  const auto find = [&](usize i) { return v[kFinds + i]; };
  emit(Level::Debug,
       std::format("  host copies by address on the bind path per frame: {:.0f} answered by a staged view's resolved "
                   "copy, {:.0f} by a draw state's memo, {:.0f} by the fed heap's one copy; {:.0f} asked of the "
                   "copies' table (vertex buffers {:.0f}, index buffers {:.0f}, root constant views {:.0f}, root "
                   "shader resource views {:.0f}, root view biases {:.0f}, tables' constant views {:.0f}, indirect "
                   "arguments and counts {:.0f}, tables' buffer views resolved again {:.0f} and buffer views staged "
                   "{:.0f}, one to three finds each); check: {:.0f} compared, {:.1f} different with no change told "
                   "since the answer's stamp that meets it, {:.1f} different after such a change",
                   v[kResolvedStaged], v[kResolvedMemo], v[kResolvedFed], finds_sum + v[kFindRootSrv], find(0), find(1),
                   find(2), v[kFindRootSrv], find(3), find(4), find(5), find(6), find(7), v[kCheckCompared],
                   v[kCheckDifferent], v[kCheckDifferentTold]));
  const auto sight = [&](usize i) { return v[kSights + i]; };
  emit(Level::Debug,
       std::format("  views at a bind per frame (staged entries of tables' lists): {:.0f} answered by the kept views' "
                   "table, {:.0f} by the slot their record carried, {:.0f} by the fallback (the thread's views of "
                   "per-frame memory made at a bind, views of placed memory kept by address), {:.0f} made now; {:.0f} "
                   "first sights in their list, {:.0f} repeat sights; refresh steps asked {:.0f} (asked again after "
                   "the list's refreshes are emptied); asks for a buffer view of memory the layer owns (a table's "
                   "entry once per list and view) {:.0f} with the list's hold of their copy new, {:.0f} with it held "
                   "already, {:.0f} of them reads of a buffer object's copy (a table's entry again after a write lock "
                   "on an object opens); {:.0f} unordered views through a copy whose writes do not stay (asked at "
                   "every use); host copies held by lists (every asker) {:.0f} first, {:.0f} again; check: {:.0f} "
                   "entries named with no more work compared, {:.1f} whose refresh, copy hold or open-lock note the "
                   "list did not have",
                   sight(0), sight(1), sight(2), sight(3), sight(4), sight(5), v[kRefreshes], v[kOwnedFirst],
                   v[kOwnedAgain], v[kOwnedObject], v[kUnorderedDeclared], v[kCopiesHeld], v[kCopiesHeldAgain],
                   v[kRepeatCompared], v[kRepeatDifferent]));
  const u64 highest = g_device_writes[0].load(kRelaxed), past = g_device_writes[1].load(kRelaxed);
  emit(Level::Debug, std::format("  title slots device calls wrote, since the start: the highest {} (the host's title "
                                 "slots end at {}), {} writes at or past that end",
                                 highest == 0 ? 0 : highest - 1, view_title_limit(), past));
}

}  // namespace drawstat

namespace texture_check {

namespace {
std::string describe(const TextureUse* t) {
  if (t == nullptr) return "no texture";
  const std::string placed = t->placed ? std::format("Some({})", detail::view_debug(*t->placed)) : "None";
  const std::string copy =
      t->side.copy ? std::format("Some({:#x})", reinterpret_cast<usize>(t->side.copy.get())) : std::string("None");
  const std::string alias = t->side.alias ? std::format("Some({:x})", *t->side.alias) : std::string("None");
  return std::format("placed {}, cast {}, copy {}, twin {}, alias {}", placed, t->side.cast, copy,
                     t->side.twin != nullptr, alias);
}
}  // namespace

void compare(const View& view, const TextureUse& kept) {
  drawstat::add(drawstat::kTextureCheckCompared, 1);
  const std::optional<TextureUse> fresh = texture_use(view);
  if (fresh && fresh->placed == kept.placed && fresh->side.same(kept.side)) return;
  drawstat::add(drawstat::kTextureCheckDifferent, 1);
  if (g_texture_said.fetch_add(1, kRelaxed) < 16)
    emit(Level::Warn, std::format("bind path check: a staged view kept another texture than a use finds now: kept {}, "
                                  "found {} (the first 16 are said) view={}",
                                  describe(&kept), describe(fresh ? &*fresh : nullptr), detail::view_debug(view)));
}

}  // namespace texture_check

namespace detail {

void set_diagnostics(std::optional<bool> on) noexcept { g_forced.store(on ? (*on ? 1 : 0) : -1, kRelaxed); }

void set_line_sink(void (*sink)(std::string_view line)) noexcept { g_sink.store(sink, kRelaxed); }

void reset_diagnostics() noexcept {
  for (auto& c : g_total) c.store(0, kRelaxed);
  t_local = {};
  g_fewest_free.store(~u64{0}, kRelaxed);
  for (auto& c : g_device_writes) c.store(0, kRelaxed);
  g_texture_said.store(0, kRelaxed);
  {
    std::lock_guard lock(g_stencil_mu);
    g_stencil_seen.clear();
  }
  std::lock_guard lock(g_left_mu);
  g_left.clear();
}

std::array<u64, drawstat::kN> drawstat_totals() noexcept {
  std::array<u64, drawstat::kN> out{};
  for (usize i = 0; i < drawstat::kN; ++i) out[i] = g_total[i].load(kRelaxed);
  return out;
}

void left_null(u8 why, bool unordered, u64 address, u64 len, u64 element, u64 first) {
  if (!diagnostics_kept()) return;
  std::string line;
  {
    std::lock_guard lock(g_left_mu);
    auto& views = g_left[{why, unordered, element}];
    if (!views.insert({address, len}).second || !std::has_single_bit(views.size())) return;
    line = std::format("buffer views left null: {} views={} unordered={} element={} first={} len={} address={:#x}",
                       why_name(why), views.size(), unordered, element, first, len, address);
  }
  emit(Level::Warn, line);
}

void null_buffer(u8 why) {
  if (!diagnostics_kept()) return;
  if (const auto f = host_hooks().nullviews_made_null) f(why);
}

u8 refusal(u32 format, u64 first, u32 count, bool raw, u64 unit, u64 width) noexcept {
  namespace w = buffer_null;
  const u64 start = unit > 1 && first > ~u64{0} / unit ? ~u64{0} : first * std::max<u64>(unit, 1);
  if (count == 0) return w::kNoElements;
  if (start >= width) return w::kPastEnd;
  if (raw) return w::kRawRefused;
  if (format != 0 && formats::family(format) == format && formats::family(format + 1) == format) return w::kTypeless;
  return w::kRefused;
}

bool structured_off_16(u64 offset, u64 first, u32 count, u32 stride) noexcept {
  const u64 bytes = u64{count} * u64{stride};
  if (stride == 0 || bytes % 4 != 0 || bytes / 4 > ~u32{0}) return false;
  if (stride != 0 && first > ~u64{0} / stride) return false;
  const u64 at = first * stride;
  if (at > ~u64{0} - offset) return false;
  return (at + offset) % 16 != 0;
}

void made_how(bool unordered, u32 format, u64 first, u32 count, u32 stride, bool title_raw, std::optional<u32> shift,
              u64 offset) {
  if (!diagnostics_kept()) return;
  namespace n = nullviews_ids;
  const HostHooks& h = host_hooks();
  usize how;
  if (shift) {
    const usize by = *shift / 4;
    how = title_raw ? n::kHowRaw + by : n::kHowStructuredRaw + by;
  } else if (format == 0 && stride > 0) {
    if (structured_off_16(offset, first, count, stride)) {
      if (h.nullviews_made != nullptr) h.nullviews_made(n::kMismatch);
      how = n::kHowStructuredOff16;
    } else {
      how = n::kHowStructuredOther;
    }
  } else {
    how = n::kHowTyped;
  }
  if (h.nullviews_count_how != nullptr) h.nullviews_count_how(unordered, how);
}

void diag_line(bool warn, std::string_view line) { emit(warn ? Level::Warn : Level::Debug, line); }

void depth_stencil_view(usize resource, i32 own, const std::optional<std::array<u32, 10>>& desc) {
  if (!diagnostics_kept() || !((own >= 19 && own <= 22) || (own >= 44 && own <= 47))) return;
  {
    std::lock_guard lock(g_stencil_mu);
    const std::pair<i32, std::optional<std::array<u32, 10>>> key{own, desc};
    if (g_stencil_seen.size() >= 64 || std::ranges::find(g_stencil_seen, key) != g_stencil_seen.end()) return;
    g_stencil_seen.push_back(key);
  }
  emit(Level::Debug, std::format("shader view: of a depth-stencil texture resource={:#x} texture_format={} view={}",
                                 resource, own, desc_debug(desc)));
}

std::string view_debug(const View& view) {
  if (const auto* c = std::get_if<Constant>(&view)) return std::format("Constant({}, {})", c->address, c->size);
  if (const auto* s = std::get_if<Shader>(&view))
    return std::format("Shader({}, {})", s->resource, desc_debug(s->desc));
  if (const auto* u = std::get_if<Unordered>(&view))
    return std::format("Unordered({}, {}, {})", u->resource, u->counter, desc_debug(u->desc));
  if (const auto* s = std::get_if<Sampler>(&view)) return std::format("Sampler({})", words_debug<u32>(s->desc));
  if (const auto* s = std::get_if<ConsoleSampler>(&view))
    return std::format("ConsoleSampler({})", words_debug<u32>(s->desc));
  const auto& p = std::get<Placed>(view);
  return std::format("Placed({}, {}, {})", p.unordered, words_debug<u32>(p.resource), words_debug<u32>(p.desc));
}

std::string describe_pick(bool sampler, u32 count, u32 index, std::optional<u64> handle, u64 made,
                          const std::optional<KeptShape>& kept, u8 why) {
  if (sampler) return "a sampler heap";
  // A computed index is clamped to the end of the host's title slots, a null slot.
  const u32 end = view_title_limit();
  if (end != 0 && index >= end)
    return std::format(
        "CLAMPED: past the host's title slots (they end at {}; the title's heap has {}): the program "
        "reads the null slot, zeros",
        end, count);
  if (index >= count)
    return std::format("past the title's {} slots: one of the host's own (the null slot ends the title's)", count);
  std::string text;
  if (!kept)
    text += "NULL (holds no resource: reads zeros)";
  else
    text += std::format("holds D3D12_RESOURCE_DIMENSION({}) {}x{}x{} levels {} format {}", kept->dimension, kept->width,
                        kept->height, kept->depth_or_array, kept->mips, kept->format);
  // The view in the title's slot now, and the one the host slot was made from.
  std::optional<std::optional<u64>> title;
  if (handle && *handle != 0) {
    u32 w[3];
    read_record(*handle, w);
    title = w[0] == kViewTag ? std::optional<u64>(u64{w[2]} << 32 | u64{w[1]}) : std::nullopt;
  }
  const auto words = [](u64 key) {
    const auto v = view_of_key(key);
    return first_chars(v ? view_debug(*v) : std::string("a view gone since"), 200);
  };
  if (made == 0)
    text += "; made from nothing (never made, left null, or waiting)";
  else
    text += "; made from " + words(made);
  if (!title)
    text += "; no title slot";
  else if (!*title)
    text += "; the title's slot holds no view of ours";
  else if (**title == made)
    text += "; the title's slot holds that view";
  else
    text += "; the title's slot holds ANOTHER view: " + words(**title);
  if (why == nullviews_ids::kMismatch)
    text += std::format("; {}", why_name(why));
  else if (why != 0)
    text += std::format("; reads nothing: {}", why_name(why));
  // How far its texture is filled.
  if (title && *title)
    if (const auto current = view_of_key(**title); current && takes(*current)) {
      const auto f = host_hooks().texevents_peek_ready;
      const std::optional<bool> ready = f != nullptr ? f(*current) : std::nullopt;
      text += std::format("; registry texture: {}", !ready   ? "NO entry of that description at its address"
                                                    : *ready ? "first copy drained"
                                                             : "first copy NOT drained");
    }
  return text;
}

HostHeap::PickKey pick_key(bool sampler, u32 count, u32 index, std::optional<u64> handle, u64 made, usize kept_raw) {
  const u32 end = view_title_limit();
  if (sampler || index >= count || (end != 0 && index >= end)) return {0, 0, 0, 4};
  u64 title = 0;
  if (handle && *handle != 0) {
    u32 w[3];
    read_record(*handle, w);
    title = w[0] == kViewTag ? u64{w[2]} << 32 | u64{w[1]} : 0;
  }
  u8 ready = 0;
  if (const auto v = view_of_key(title); v && takes(*v)) {
    const auto f = host_hooks().texevents_peek_ready;
    const std::optional<bool> r = f != nullptr ? f(*v) : std::nullopt;
    ready = !r ? 3 : *r ? 1 : 2;
  }
  return {made, kept_raw, title, ready};
}

std::optional<std::string> describe_slot(u64 made) {
  if (made == 0) return "null";
  const auto v = view_of_key(made);
  if (!v) return std::nullopt;
  std::string text = first_chars(view_debug(*v), 120);
  if (const auto range = buffer_range(*v)) {
    const auto [address, len] = *range;
    const HostHooks& h = host_hooks();
    std::optional<u64> host;
    if (h.shadow_find != nullptr)
      if (const Shadow s = h.shadow_find(address, std::max<u64>(len, 1)); s != nullptr)
        host = h.shadow_gpu != nullptr ? h.shadow_gpu(s.get(), address) : 0;
    // (Rust's `{:#x?}`: pretty, so a Some spreads over lines.)
    text += std::format(" title {:#x}+{:#x} host {}", address, len,
                        host ? std::format("Some(\n    {:#x},\n)", *host) : std::string("None"));
  }
  return text;
}

std::string nulled_what(u64 was) {
  const auto v = view_of_key(was);
  if (was == kRemadeAway) return "a record that named another texture since";
  if (!v) return "a view that has ended";
  usize r = 0;
  bool object = false;
  if (const auto* s = std::get_if<Shader>(&*v)) {
    r = s->resource;
    object = true;
  } else if (const auto* u = std::get_if<Unordered>(&*v)) {
    r = u->resource;
    object = true;
  }
  // The title makes views of no resource (null views): nothing to describe.
  if (object && r == 0) return "a view of no resource (a null view of the title's)";
  // (A view in the table is of a resource the title has not released.)
  if (object) return std::format("a view of an object, {}", resource::shape(reinterpret_cast<This>(r)));
  if (const auto* p = std::get_if<Placed>(&*v))
    return std::format("a placed view: resource dimension {} {}x{} format {}", p->resource[0], p->resource[4],
                       p->resource[6], p->resource[8]);
  return "a view of another kind";
}

std::string nulled_how(u64 was, By by, bool again, bool kept, u8 why) {
  const auto v = view_of_key(was);
  std::string from;
  if (was == kRemadeAway) {
    from = "a record that named another texture since";
  } else if (!v) {
    from = "a view that has ended";
  } else if (const auto* p = std::get_if<Placed>(&*v)) {
    const u64 at = u64{p->desc[10]} | u64{p->desc[11]} << 32;
    from = std::format("a placed view (buffer {}, resource dimension {}, view dimension {}) at {:#x}, a mip handle {}",
                       p->unordered, p->resource[0], p->desc[1], at, mips::is_handle(at));
  } else if (const auto* s = std::get_if<Shader>(&*v)) {
    from = std::format("a view of an object, view dimension {}",
                       s->desc ? std::format("Some({})", (*s->desc)[1]) : std::string("None"));
  } else {
    from = "a view of another kind";
  }
  const char* const name = by == By::Write ? "Write" : by == By::Draw ? "Draw" : "Drain";
  return std::format("by {}{}, made from {}; a host resource kept {}; its null reason before {}", name,
                     again ? " (made again)" : "", from, kept, why);
}

}  // namespace detail

}  // namespace larp::gpu::descriptor::host
