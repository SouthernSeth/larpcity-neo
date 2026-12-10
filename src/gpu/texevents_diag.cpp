// texevents.rs's diagnostics (include/larp/gpu/texevents.h): whether they are
// kept, where their lines go, the per-frame counts, the waits of the copies
// and the stage binds' picks, and the mip counts (texevents.rs's `mips`). The
// registry's and the objects' parts are in texevents_registry_win.cpp and
// texevents_objects_win.cpp.
#include <algorithm>
#include <array>
#include <atomic>
#include <cstring>
#include <deque>
#include <format>
#include <map>
#include <mutex>
#include <string>
#include <tuple>
#include <vector>

#include "larp/core/log.h"
#include "larp/gpu/frame.h"
#include "larp/gpu/texevents.h"

namespace larp::gpu::texevents {

namespace {

constexpr std::string_view kModule = "larp_gpu::texevents";
constexpr auto kRelaxed = std::memory_order_relaxed;

// -1: LARP_DIAGNOSTICS decides; 0, 1: set by the tests.
std::atomic<int> g_forced{-1};
std::atomic<void (*)(std::string_view)> g_sink{nullptr};

std::array<std::atomic<u64>, stats::COUNTS> g_frame{};

// Copies drained by the frames from their event (0, 1, 2, 3-4, 5-8, more),
// of an entry's first copy and of a later one; the most frames; stage binds'
// picks of a registry texture with a copy queued (its first, a later one),
// and picks in all.
std::array<std::array<std::atomic<u64>, 6>, 2> g_waits{};
std::atomic<u64> g_wait_most{0};
std::array<std::atomic<u64>, 3> g_picks{};

void fetch_max(std::atomic<u64>& a, u64 v) noexcept {
  u64 seen = a.load(kRelaxed);
  while (seen < v && !a.compare_exchange_weak(seen, v, kRelaxed)) {
  }
}

void fetch_min(std::atomic<u64>& a, u64 v) noexcept {
  u64 seen = a.load(kRelaxed);
  while (seen > v && !a.compare_exchange_weak(seen, v, kRelaxed)) {
  }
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

namespace detail {

void add(usize counter, u64 n) noexcept {
  if (counter < stats::COUNTS && diagnostics()) g_frame[counter].fetch_add(n, kRelaxed);
}

std::array<u64, stats::COUNTS> take_counts() noexcept {
  std::array<u64, stats::COUNTS> c{};
  for (usize i = 0; i < c.size(); ++i) c[i] = g_frame[i].exchange(0, kRelaxed);
  return c;
}

void emit(std::string_view line, bool warn) {
  if (const auto sink = g_sink.load(kRelaxed))
    sink(line);
  else
    log_text(warn ? Level::Warn : Level::Debug, kModule, line);
}

u64 frame_now() noexcept {
  const auto hook = texevents_hooks().frame_current;
  return hook != nullptr ? hook() : frame::current();
}

std::string chain_text(const std::array<u64, 6>& chain) {
  std::string out;
  for (const u64 f : chain) {
    if (f == 0) break;
    if (!out.empty()) out += " < ";
    out += std::format("{:#x}", f);
  }
  return out;
}

std::array<u64, 6> title_chain() {
  const auto hook = texevents_hooks().writers_title_chain;
  return hook != nullptr ? hook() : std::array<u64, 6>{};
}

LevelsTex brief_of(const resource::Words& d) noexcept {
  // (ResourceDesc's layout: width words 4-5, height 6, slices and levels 7,
  // format 8.)
  LevelsTex t;
  t.width = u64{d[4]} | u64{d[5]} << 32;
  t.height = d[6];
  t.slices = d[7] & 0xFFFF;
  t.mips = d[7] >> 16;
  t.format = d[8];
  return t;
}

void waited(u64 frames, bool later) noexcept {
  if (!diagnostics()) return;
  const usize bucket = frames <= 2 ? static_cast<usize>(frames) : frames <= 4 ? 3 : frames <= 8 ? 4 : 5;
  g_waits[later ? 1 : 0][bucket].fetch_add(1, kRelaxed);
  fetch_max(g_wait_most, frames);
}

void pick_counted(bool queued, bool ready) noexcept {
  if (!diagnostics()) return;
  g_picks[2].fetch_add(1, kRelaxed);
  if (queued) g_picks[ready ? 1 : 0].fetch_add(1, kRelaxed);
}

void waits_report(f64 frames) {
  std::array<std::array<f64, 6>, 2> w{};
  for (usize k = 0; k < 2; ++k)
    for (usize i = 0; i < 6; ++i) w[k][i] = static_cast<f64>(g_waits[k][i].exchange(0, kRelaxed)) / frames;
  const u64 most = g_wait_most.exchange(0, kRelaxed);
  std::array<f64, 3> picks{};
  for (usize i = 0; i < 3; ++i) picks[i] = static_cast<f64>(g_picks[i].exchange(0, kRelaxed)) / frames;
  const auto row = [](const std::array<f64, 6>& k) {
    return std::format("{:.1f}/{:.1f}/{:.1f}/{:.1f}/{:.1f}/{:.1f}", k[0], k[1], k[2], k[3], k[4], k[5]);
  };
  emit(
      std::format("  texture events' copies per frame by frames from the event to the drain (0/1/2/3-4/5-8/more): "
                  "an entry's first {}, a later one {}; the most {} frames; stage binds' picks of a registry "
                  "texture {:.1f}, of them with a copy queued and not drained: its first {:.1f}, a later one {:.1f}",
                  row(w[0]), row(w[1]), most, picks[2], picks[0], picks[1]));
}

void set_diagnostics(std::optional<bool> on) noexcept { g_forced.store(on ? (*on ? 1 : 0) : -1, kRelaxed); }

void set_line_sink(void (*sink)(std::string_view line)) noexcept { g_sink.store(sink, kRelaxed); }

}  // namespace detail

// ---- The mip counts ----

namespace mips {
namespace {

// A load then a drop of a slot, or the reverse, this many frames apart or
// fewer, is a reversal; events of a slot kept for its history.
constexpr u64 kReversal = 120;
constexpr usize kHistory = 12;

std::mutex g_at_mu;
std::optional<Globals> g_at;

std::optional<Globals> at() {
  const std::lock_guard lock(g_at_mu);
  return g_at;
}

template <typename T>
T read(usize at) {
  T v;
  std::memcpy(&v, reinterpret_cast<const void*>(at), sizeof v);
  return v;
}

struct SlotState {
  // (frame, event, level): `+n` / `-n` a swap-in to n levels (a load, a
  // drop), `=n` one with no change, `?n` asked for n.
  std::deque<std::tuple<u64, char, u8>> history;
  std::optional<u8> level;
  i8 direction = 0;
  u64 changed = 0;
  u32 swaps = 0;
  u32 reversals = 0;
  u64 reversals_all = 0;
  // Width, height, format and levels at the last swap-in.
  std::tuple<u16, u16, u8, u8> shape{};

  void note(u64 frame, char what, u8 level_now) {
    if (history.size() == kHistory) history.pop_front();
    history.emplace_back(frame, what, level_now);
  }
};

std::mutex g_slots_mu;
std::map<u16, SlotState> g_slots;

// The counts since the last line (texevents.rs's N).
enum N : usize {
  Asked,
  Added,
  AskPages,
  AskRing,
  AskMore,
  AskFewer,
  Eligible,
  RefusedFresh,
  RefusedEntries,
  RefusedPages,
  RefusedOneJob,
  RefusedForced,
  Loads,
  Drops,
  Same,
  Reversals,
  LowerCalls,
  LowerShortfall,
  LowerSaved,
  Expired,
  ReleasedElsewhere,
  RecordsMade,
  BandFiner,
  BandCoarser,
  Frames,
  StarvedFrames,
  PressureFrames,
  Count,
};
std::array<std::atomic<u64>, Count> g_c{};
std::array<std::atomic<u64>, 2> g_step = {~u64{0}, 0};
std::array<std::atomic<u64>, 2> g_at_speed{};
thread_local u32 t_expiring = 0;

void count(N n, u64 v) noexcept { g_c[n].fetch_add(v, kRelaxed); }

// A slot's (texture, requested +12, last queued +13, resident +14).
std::optional<std::tuple<usize, u8, u8, u8>> slot(const Globals& a, u16 index) {
  const usize base = read<usize>(a.slots);
  if (base == 0) return std::nullopt;
  const usize s = base + 16 * usize{index};
  return std::tuple{read<usize>(s), read<u8>(s + 12), read<u8>(s + 13), read<u8>(s + 14)};
}

}  // namespace

void hooked(const Globals& a) {
  const std::lock_guard lock(g_at_mu);
  if (!g_at) g_at = a;
}

void asked(usize texinfo, u8 target, u8 queued, u32 outcome) {
  if (!diagnostics()) return;
  count(Asked, 1);
  count(outcome == 0 ? Added : outcome == 1 ? AskPages : AskRing, 1);
  if (target > queued)
    count(AskMore, 1);
  else if (target < queued)
    count(AskFewer, 1);
  const u16 index = read<u16>(texinfo + 6);
  const u64 frame = detail::frame_now();
  const std::lock_guard lock(g_slots_mu);
  g_slots[index].note(frame, '?', target);
}

u8 queued(usize texinfo) {
  const auto a = at();
  if (!a) return 0;
  const auto s = slot(*a, read<u16>(texinfo + 6));
  return s ? std::get<2>(*s) : u8{0};
}

void eligible(u32 class_index, u16 index, usize job, u8 target, bool force, bool passed) {
  if (!diagnostics()) return;
  count(Eligible, 1);
  if (passed) return;
  if (force) {
    count(RefusedForced, 1);
    return;
  }
  const auto a = at();
  if (!a) return;
  const u32 fresh_n = read<u32>(job + 0x90), entries = read<u32>(job + 0x70), pages = read<u32>(job + 0x74);
  const std::array<u32, 3> limits = {read<u32>(a->limits), read<u32>(a->limits + 4), read<u32>(a->limits + 8)};
  const u32 n = (read<u32>(a->classes + 56 * (usize{class_index} & 0xFFF) + 4) >> 24) & 7;
  const auto s = slot(*a, index);
  const u8 requested = s ? std::get<1>(*s) : u8{0};
  N why = RefusedOneJob;
  if ((requested == 0 || n >= u32{target}) && fresh_n >= limits[0])
    why = RefusedFresh;
  else if (entries >= limits[1])
    why = RefusedEntries;
  else if (pages > limits[2])
    why = RefusedPages;
  count(why, 1);
}

void swapped(usize texinfo, u8 wanted) {
  if (!diagnostics()) return;
  const auto a = at();
  if (!a) return;
  const u16 index = read<u16>(texinfo + 6);
  const auto s = slot(*a, index);
  if (!s) return;
  const usize texture = std::get<0>(*s);
  std::optional<std::tuple<u16, u16, u8, u8>> shape;
  if (texture != 0) {
    const usize d = texture + 0x38;
    shape = std::tuple{read<u16>(d), read<u16>(d + 2), read<u8>(d + 7), read<u8>(d + 10)};
  }
  const u64 frame = detail::frame_now();
  bool reversed = false;
  {
    const std::lock_guard lock(g_slots_mu);
    SlotState& st = g_slots[index];
    if (shape) st.shape = *shape;
    st.swaps += 1;
    const i8 direction = !st.level ? 0 : wanted > *st.level ? 1 : wanted < *st.level ? -1 : 0;
    st.note(frame, "-=+"[direction + 1], wanted);
    st.level = wanted;
    if (direction == 0) {
      count(Same, 1);
    } else {
      count(direction > 0 ? Loads : Drops, 1);
      reversed = st.direction == -direction && (frame > st.changed ? frame - st.changed : 0) <= kReversal;
      if (reversed) {
        st.reversals += 1;
        st.reversals_all += 1;
      }
      st.direction = direction;
      st.changed = frame;
    }
  }
  if (reversed) count(Reversals, 1);
}

void lowered(i64 shortfall, i64 delta) {
  if (!diagnostics() || shortfall == 0) return;
  const auto abs = [](i64 v) { return v < 0 ? u64{0} - static_cast<u64>(v) : static_cast<u64>(v); };
  count(LowerCalls, 1);
  count(LowerShortfall, abs(shortfall));
  count(LowerSaved, abs(delta));
}

void expiring(bool entering) { t_expiring = entering ? t_expiring + 1 : (t_expiring > 0 ? t_expiring - 1 : 0); }

void released() {
  if (diagnostics()) count(t_expiring > 0 ? Expired : ReleasedElsewhere, 1);
}

void record_made() {
  if (diagnostics()) count(RecordsMade, 1);
}

void band_set(u8 old, u8 fresh) {
  if (!diagnostics()) return;
  const auto rank = [](u8 b) { return b >= 4 ? -1 : i32{b}; };
  if (rank(fresh) > rank(old))
    count(BandFiner, 1);
  else if (rank(fresh) < rank(old))
    count(BandCoarser, 1);
}

void frame() {
  if (!diagnostics()) return;
  const auto a = at();
  if (!a) return;
  const u8 starved = read<u8>(a->starved), pressure = read<u8>(a->pressure);
  const u32 step = read<u32>(a->step);
  count(Frames, 1);
  count(StarvedFrames, starved != 0 ? 1 : 0);
  count(PressureFrames, pressure != 0 ? 1 : 0);
  fetch_min(g_step[0], step);
  fetch_max(g_step[1], step);
  const f32 speed = read<f32>(a->motion + 0x10), from = read<f32>(a->motion + 0x30);
  const u8 lets = read<u8>(a->motion + 0x1D);
  g_at_speed[0].fetch_add(lets == 1 && speed >= from ? 1 : 0, kRelaxed);
  // (f32::max with 0: 0 for a NaN.)
  fetch_max(g_at_speed[1], static_cast<u64>((speed > 0.0f ? speed : 0.0f) * 1000.0f));
}

void report(f64 frames) {
  const auto a = at();
  if (!a) return;
  std::array<u64, Count> c{};
  for (usize i = 0; i < c.size(); ++i) c[i] = g_c[i].exchange(0, kRelaxed);
  const auto per = [&](N n) { return static_cast<f64>(c[n]) / frames; };
  const std::array<u64, 2> step = {g_step[0].exchange(~u64{0}, kRelaxed), g_step[1].exchange(0, kRelaxed)};
  const u8 starved = read<u8>(a->starved), pressure = read<u8>(a->pressure);
  const u64 reserve = read<u64>(a->reserve), used = read<u64>(a->used), budget = read<u64>(a->budget);
  const u32 step_now = read<u32>(a->step);
  const auto mb = [](u64 b) { return static_cast<f64>(b) / static_cast<f64>(u64{1} << 20); };
  struct Top {
    u16 index;
    u32 reversals;
    u64 all;
    std::tuple<u16, u16, u8, u8> shape;
    std::string history;
  };
  usize changed = 0, reversing = 0;
  u64 reversals = 0;
  std::vector<Top> top;
  {
    const std::lock_guard lock(g_slots_mu);
    for (auto& [index, s] : g_slots) {
      changed += s.swaps > 0 ? 1 : 0;
      reversing += s.reversals > 0 ? 1 : 0;
      reversals += s.reversals;
      if (s.reversals > 0) {
        std::string history;
        for (const auto& [f, w, l] : s.history) {
          if (!history.empty()) history += ' ';
          history += std::format("{}{}@{}", w, u32{l}, f);
        }
        top.push_back(Top{index, s.reversals, s.reversals_all, s.shape, std::move(history)});
      }
    }
    for (auto& [index, s] : g_slots) {
      s.swaps = 0;
      s.reversals = 0;
    }
  }
  std::sort(top.begin(), top.end(), [](const Top& x, const Top& y) {
    if (x.reversals != y.reversals) return x.reversals > y.reversals;
    if (x.all != y.all) return x.all > y.all;
    return x.index < y.index;
  });
  detail::emit(std::format(
      "  mip slots: changed {} (swap-ins per frame: loads {:.1f}, drops {:.1f}, no change {:.1f}); reversed within {} "
      "frames {} slots, {} times; asks per frame {:.1f} (added {:.1f}, refused for the job's pages {:.2f}, its ring "
      "{:.2f}; for more levels than last queued {:.1f}, fewer {:.1f}); eligibility per frame {:.1f}, refused unforced "
      "by the fresh-load limit {:.2f}, the entry limit {:.2f}, the page limit {:.2f}, one job per texture {:.2f}, "
      "forced {:.2f}",
      changed, per(Loads), per(Drops), per(Same), kReversal, reversing, reversals, per(Asked), per(Added),
      per(AskPages), per(AskRing), per(AskMore), per(AskFewer), per(Eligible), per(RefusedFresh), per(RefusedEntries),
      per(RefusedPages), per(RefusedOneJob), per(RefusedForced)));
  const std::array<f32, 2> view = {read<f32>(a->view), read<f32>(a->view + 4)};
  const std::array<f32, 4> scales = {read<f32>(a->scales), read<f32>(a->scales + 4), read<f32>(a->scales + 8),
                                     read<f32>(a->scales + 12)};
  const f32 bias = read<f32>(a->mip_bias);
  const u32 width = read<u32>(a->view + 8);
  const f32 ratio = scales[0] != 0.0f ? scales[1] / scales[0] : 0.0f;
  detail::emit(std::format(
      "  mip stream scales, as the title holds them now: viewport {} wide, aspect {:.3f}, field of view {:.2f}; "
      "projected scale {:.4f} against {:.4f} at 3840x2160 (the scan's distance scale {:.3f}); the samplers' global "
      "mip bias {:.3f}, so the bands' scale {:.3f}; the title's speed at or over the one it lowers rising bands from "
      "({:.2f}) in {} of {} frames, the greatest {:.2f}",
      width, view[1], view[0], scales[1], scales[0], ratio, bias, scales[3], read<f32>(a->motion + 0x30),
      g_at_speed[0].exchange(0, kRelaxed), c[Frames], static_cast<f64>(g_at_speed[1].exchange(0, kRelaxed)) / 1000.0));
  detail::emit(std::format(
      "  mip stream memory: starved now {}, in {} of {} frames; pressure now {}, in {} frames; reserve {:.1f} MB; pool "
      "used {:.1f} MB of a budget of {:.1f} MB; frame step {} ms (least {}, most {}); budget lowering per frame {:.2f} "
      "calls, shortfall {:.2f} MB, saved {:.2f} MB; records timed out per frame {:.1f}, other handle releases {:.1f}, "
      "records made {:.1f}; owner band changes per frame finer {:.1f}, coarser {:.1f}",
      u32{starved}, c[StarvedFrames], c[Frames], u32{pressure}, c[PressureFrames], mb(reserve), mb(used), mb(budget),
      step_now, step[0] == ~u64{0} ? 0 : step[0], step[1], per(LowerCalls), mb(c[LowerShortfall]) / frames,
      mb(c[LowerSaved]) / frames, per(Expired), per(ReleasedElsewhere), per(RecordsMade), per(BandFiner),
      per(BandCoarser)));
  for (usize i = 0; i < top.size() && i < 16; ++i) {
    const Top& t = top[i];
    const auto& [w, h, format, levels] = t.shape;
    detail::emit(
        std::format("  mip slot {} reversed {} times ({} since the start): {}x{} format {} {} levels; last "
                    "events (+n load to n levels, -n drop, =n no change, ?n asked, @frame) {}",
                    t.index, t.reversals, t.all, w, h, u32{format}, u32{levels}, t.history));
  }
}

}  // namespace mips

namespace detail {

void reset_diagnostics() {
  for (auto& c : g_frame) c.store(0, kRelaxed);
  for (auto& k : g_waits)
    for (auto& n : k) n.store(0, kRelaxed);
  g_wait_most.store(0, kRelaxed);
  for (auto& p : g_picks) p.store(0, kRelaxed);
  {
    const std::lock_guard lock(mips::g_at_mu);
    mips::g_at.reset();
  }
  {
    const std::lock_guard lock(mips::g_slots_mu);
    mips::g_slots.clear();
  }
  for (auto& c : mips::g_c) c.store(0, kRelaxed);
  mips::g_step[0].store(~u64{0}, kRelaxed);
  mips::g_step[1].store(0, kRelaxed);
  for (auto& s : mips::g_at_speed) s.store(0, kRelaxed);
  mips::t_expiring = 0;
  reset_objects_seen();
}

}  // namespace detail

}  // namespace larp::gpu::texevents
