// larp-gpu cardzones.rs: the marks of host lists, their landing, the sums by
// what ran, the time between lists and the report (include/larp/gpu/cardzones.h).
// The host's side (timestamp heaps, the switch and the names file read from
// the environment) is cardzones_win.cpp.
#include "larp/gpu/cardzones.h"

#include <algorithm>
#include <bit>
#include <format>
#include <limits>
#include <unordered_map>

#include "larp/core/log.h"
#include "larp/gpu/pipeline.h"

namespace larp::gpu::cardzones {

// cardzones_win.cpp: LARP_CARD_TIMES as the Rust reads it (set and neither
// empty nor "0"); LARP_SHADER_NAMES's file as text (nullopt: not set, not
// read, or not UTF-8).
bool read_times_switch() noexcept;
std::optional<std::string> read_shader_names();

struct Access {
  static OnList::Marks& marks(OnList& z) { return z.marks_; }
  static const OnList::Marks& marks(const OnList& z) { return z.marks_; }
  static std::mutex& lock(const OnList& z) { return const_cast<OnList&>(z).lock_; }
  static std::atomic<u64>& key(OnList& z) { return z.key_; }
  static OnList& zones(OwnerLanded& o) { return o.zones_; }
};

namespace {

constexpr std::string_view kModule = "larp_gpu::cardzones";
constexpr auto kRelaxed = std::memory_order_relaxed;

// The name of the time on a queue between its lists.
constexpr std::string_view kBetween = "between lists";
// What the name of a graphics pipeline's work starts with.
constexpr std::string_view kDraws = "draws: ";

std::atomic<int> g_times_override{-1};
std::atomic<int> g_times{-1};

std::atomic<u64> g_full{0};    // marks not taken since the last report, their list full
std::atomic<u64> g_frames{0};  // frames presented since the last report
std::atomic<u64> g_probes{0};  // the closes since the start, for kProbeEvery
std::atomic<u64> g_submissions{0};
std::array<std::atomic<u8>, 2> g_waits{};  // the waits put on each host queue since its last submission

thread_local const char* t_scope = nullptr;
thread_local Layers t_layers;
thread_local Sending t_sent;

std::mutex g_spare_lock;
Layers g_spare;  // layers whose runs were read, or will not be: used again by the next `layer`

StampCalls g_stamp_calls;
CardzonesHooks g_hooks;
std::atomic<void (*)(std::string_view)> g_sink{nullptr};

struct Sum {
  u64 stretches = 0;
  u64 ticks = 0;
  u64 longest = 0;
  void add(u64 t) {
    if (t > 0) {
      stretches += 1;
      ticks += t;
      longest = std::max(longest, t);
    }
  }
};

// What the measured read-backs took since the last report, per host queue.
std::array<std::mutex, 2> g_read_backs_lock;
std::array<Sum, 2> g_read_backs{};

// Sums by mark name, per host queue.
std::array<std::mutex, 2> g_sums_lock;
std::array<std::optional<std::unordered_map<std::string, Sum>>, 2> g_sums;

// A list landed on a host queue: its first and last timestamp, how it was
// sent, and the name of its last mark.
struct Span {
  u64 start = 0;
  u64 end = 0;
  Sending sent;
  std::string last;
};
// A host queue's lists landed since the last report, and of those before the
// one that reached furthest: its last timestamp, its last mark and its
// submission.
struct Spans {
  std::vector<Span> spans;
  u64 reach = 0;
  std::string last;
  u64 submission = 0;
};
std::array<std::mutex, 2> g_spans_lock;
std::array<Spans, 2> g_spans;

// The time on a host queue no landed list's timestamps cover.
struct Gaps {
  Sum all, inside, unsent, sent;
  std::array<Sum, 8> sent_behind{}, sent_late{}, sent_lead{};
  Sum unknown;
  std::unordered_map<std::string, Sum> after;
};

bool on() noexcept { return times(); }

usize limit() noexcept { return times() ? 4095 : 255; }

u64 key_of(const char* name) noexcept { return static_cast<u64>(reinterpret_cast<uptr>(name)) | 1; }

std::optional<Stamps> make_stamps(u32 count) {
  Stamps s;
  if (g_stamp_calls.make == nullptr || !g_stamp_calls.make(count, &s)) return std::nullopt;
  return s;
}

bool host_present() noexcept { return g_hooks.host_present != nullptr && g_hooks.host_present(); }

std::optional<std::pair<u64, u64>> queue_clock(usize queue) {
  u64 now = 0, hz = 0;
  if (g_hooks.host_queue_clock == nullptr || !g_hooks.host_queue_clock(queue, &now, &hz)) return std::nullopt;
  return std::pair{now, hz};
}

Sending sending_now(usize queue) noexcept {
  Sending s;
  s.submission = g_submissions.fetch_add(1, kRelaxed) + 1;
  s.clock = queue_clock(queue).transform([](auto c) { return c.first; }).value_or(0);
  s.behind = g_waits[queue].exchange(0, kRelaxed);
  return s;
}

const char* behind_name(u8 behind) noexcept {
  switch (behind) {
    case 0:
      return "no wait put on the queue";
    case kWaitCopy:
      return "behind a wait for the copy queue";
    case kWaitOther:
      return "behind a wait for the other queue";
    case kWaitFetch:
      return "behind a wait for the relay's fetch";
    default:
      return "behind waits of several kinds";
  }
}

// A mark of `zones`, the marks of `list`, open.
void marked(void* list, OnList& zones, u64 key, const char* scope, std::string name) {
  Access::key(zones).store(key, kRelaxed);
  const std::lock_guard guard(Access::lock(zones));
  auto& m = Access::marks(zones);
  if (m.marks.empty()) {
    m.on = times();
    if (m.on && !m.stamps) {
      m.stamps = make_stamps(static_cast<u32>(limit()) + 2);
      m.on = m.stamps.has_value();
    }
  }
  if (!m.on) return;
  if (m.marks.size() == limit()) {
    g_full.fetch_add(1, kRelaxed);
    return;
  }
  const u32 at = static_cast<u32>(m.marks.size());
  if (m.stamps && g_stamp_calls.end_query != nullptr) g_stamp_calls.end_query(list, m.stamps->heap, at);
  m.marks.push_back(Mark{scope, std::move(name)});
}

// `close` of `list`, whose marks are `zones`.
void close_on(void* list, OnList& zones) {
  const std::lock_guard guard(Access::lock(zones));
  auto& m = Access::marks(zones);
  const u32 count = static_cast<u32>(m.marks.size());
  if (!m.on || count == 0) return;
  if (!m.stamps) return;
  const Stamps& s = *m.stamps;
  // One close in so many measures what the read-back takes: the same
  // read-back first, into the buffer's second half, and a timestamp behind
  // it. The read-back that counts then takes that timestamp too.
  const bool probed = times() && g_probes.fetch_add(1, kRelaxed) % kProbeEvery == 0;
  if (g_stamp_calls.end_query != nullptr) g_stamp_calls.end_query(list, s.heap, count);
  if (probed) {
    const u64 half = u64{s.count} * 8;
    if (g_stamp_calls.resolve != nullptr) g_stamp_calls.resolve(list, s.heap, 0, count + 1, s.back, half);
    if (g_stamp_calls.end_query != nullptr) g_stamp_calls.end_query(list, s.heap, count + 1);
  }
  if (g_stamp_calls.resolve != nullptr) g_stamp_calls.resolve(list, s.heap, 0, count + 1 + (probed ? 1 : 0), s.back, 0);
  m.closed = usize{count} + 1;
  m.probed = probed;
}

// Adds a landed list's stretches to the sums of `queue`.
void sum(usize queue, const std::vector<Mark>& marks, const u64* t) {
  const std::lock_guard guard(g_sums_lock[queue]);
  auto& sums = g_sums[queue];
  if (!sums) sums.emplace();
  for (usize k = 0; k < marks.size(); ++k) {
    const u64 ticks = t[k + 1] >= t[k] ? t[k + 1] - t[k] : 0;
    Sum& s = (*sums)[marks[k].name];
    s.stretches += 1;
    s.ticks += ticks;
    s.longest = std::max(s.longest, ticks);
  }
}

// `landed` for a list whose marks are `zones`.
void landed_on(usize queue, const OnList& zones, Sending sent) {
  const std::lock_guard guard(Access::lock(zones));
  const auto& m = Access::marks(zones);
  if (!m.stamps || m.closed != m.marks.size() + 1) return;
  const u64* t = m.stamps->at;
  if (!times()) return;  // (the profiler's zones are not here)
  sum(queue, m.marks, t);
  // The list's end: its close, or behind the read-back a close that measured
  // it took first.
  u64 end = t[m.closed - 1];
  if (m.probed) {
    {
      const std::lock_guard rb(g_read_backs_lock[queue]);
      g_read_backs[queue].add(t[m.closed] >= end ? t[m.closed] - end : 0);
    }
    end = std::max(end, t[m.closed]);
  }
  const std::lock_guard sg(g_spans_lock[queue]);
  g_spans[queue].spans.push_back(Span{t[0], end, sent, m.marks.back().name});
}

// The time on host queue `queue` since the last report that no landed list's
// timestamps cover, by how the next list came to the queue. `late`:
// kSentLateMs in the queue's ticks.
Gaps between(usize queue, u64 late) {
  const std::lock_guard guard(g_spans_lock[queue]);
  Spans& spans = g_spans[queue];
  std::vector<Span> landed = std::exchange(spans.spans, {});
  std::sort(landed.begin(), landed.end(), [](const Span& a, const Span& b) { return a.start < b.start; });
  Gaps gaps;
  for (Span& s : landed) {
    if (spans.reach != 0 && s.start > spans.reach) {
      const u64 gap = s.start - spans.reach;
      gaps.all.add(gap);
      u64 had = 0;
      if (s.sent.submission != 0 && s.sent.submission == spans.submission) {
        gaps.inside.add(gap);
        had = gap;
      } else if (s.sent.clock == 0) {
        gaps.unknown.add(gap);
      } else {
        const u64 cut = std::clamp(s.sent.clock, spans.reach, s.start);
        gaps.unsent.add(cut - spans.reach);
        gaps.sent.add(s.start - cut);
        const usize b = s.sent.behind & 7;
        gaps.sent_behind[b].add(s.start - cut);
        const u64 lead = spans.reach >= s.sent.clock ? spans.reach - s.sent.clock : 0;
        gaps.sent_lead[b].add(lead);
        if (lead < late) gaps.sent_late[b].add(s.start - cut);
        had = s.start - cut;
      }
      if (had > 0) gaps.after[spans.last].add(had);
    }
    if (s.end >= spans.reach) {
      spans.reach = s.end;
      spans.last = std::move(s.last);
      spans.submission = s.sent.submission;
    }
  }
  return gaps;
}

void emit(const std::string& line) {
  if (const auto sink = g_sink.load(kRelaxed))
    sink(line);
  else
    log_text(Level::Info, kModule, line);
}

// The shader names file, read at the first `program`.
std::mutex g_names_lock;
std::optional<std::unordered_map<std::string, std::string>> g_names;
std::optional<std::optional<std::string>> g_names_text;  // set_shader_names

std::unordered_map<std::string, std::string> parse_names(const std::optional<std::string>& text) {
  std::unordered_map<std::string, std::string> names;
  if (!text) return names;
  std::string_view rest = *text;
  while (!rest.empty()) {
    const usize nl = rest.find('\n');
    std::string_view line = rest.substr(0, nl);
    rest = nl == std::string_view::npos ? std::string_view{} : rest.substr(nl + 1);
    if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
    const usize tab = line.find('\t');
    if (tab == std::string_view::npos) continue;
    const std::string_view hash = line.substr(0, tab);
    std::string_view name = line.substr(tab + 1);
    name = name.substr(0, name.find('\t'));
    if (!name.empty()) names.insert_or_assign(std::string(hash), std::string(name));
  }
  return names;
}

}  // namespace

bool times() noexcept {
  if (const int o = g_times_override.load(kRelaxed); o >= 0) return o != 0;
  int t = g_times.load(kRelaxed);
  if (t < 0) {
    const int read = read_times_switch() ? 1 : 0;
    g_times.compare_exchange_strong(t, read, kRelaxed);
    t = g_times.load(kRelaxed);
  }
  return t != 0;
}

void frame() noexcept {
  if (times()) g_frames.fetch_add(1, kRelaxed);
}

const char* title_records(const char* what) noexcept { return std::exchange(t_scope, what); }

void set_stamp_calls(const StampCalls& calls) noexcept { g_stamp_calls = calls; }
void set_cardzones_hooks(const CardzonesHooks& hooks) noexcept { g_hooks = hooks; }

OnList::~OnList() {
  if (marks_.stamps && g_stamp_calls.release != nullptr) g_stamp_calls.release(*marks_.stamps);
}

void OnList::reset() {
  if (!on()) return;
  key_.store(0, kRelaxed);
  const std::lock_guard guard(lock_);
  marks_.marks.clear();
  marks_.on = false;
  marks_.closed = 0;
  marks_.probed = false;
}

void mark_named(OnList& zones, void* list, u64 what, std::string (*name)(const void* context), const void* context) {
  if (!on()) return;
  const char* scope = t_scope;
  const u64 scoped = scope != nullptr ? std::rotl(static_cast<u64>(reinterpret_cast<uptr>(scope)), 32) : 0;
  const u64 key = (what ^ scoped) | 1;
  if (Access::key(zones).load(kRelaxed) != key) marked(list, zones, key, scope, name(context));
}

void own(OnList& zones, void* list, const char* name) {
  mark(zones, list, static_cast<u64>(reinterpret_cast<uptr>(name)), [name] { return std::string(name); });
}

void close(OnList& zones, void* list) {
  if (!on()) return;
  close_on(list, zones);
}

void landed(usize queue, const OnList& zones, Sending sent) {
  if (!on()) return;
  landed_on(queue, zones, sent);
}

void layer(void* list, bool ahead, const char* name) {
  if (!on() || !times()) return;
  std::unique_ptr<Layer> l;
  {
    const std::lock_guard guard(g_spare_lock);
    if (!g_spare.empty()) {
      l = std::move(g_spare.back());
      g_spare.pop_back();
    }
  }
  if (!l) {
    // One mark, the close's, and a measured read-back's.
    auto stamps = make_stamps(3);
    if (!stamps) return;
    l = std::make_unique<Layer>();
    Access::marks(l->zones).stamps = *stamps;
  }
  l->zones.reset();
  l->list = reinterpret_cast<uptr>(list);
  l->queue = kGraphics;
  l->ahead = ahead;
  l->at.reset();
  l->sent = Sending{};
  marked(list, l->zones, key_of(name), nullptr, name);
  t_layers.push_back(std::move(l));
}

void layer_close(void* list) {
  if (!on()) return;
  const uptr at = reinterpret_cast<uptr>(list);
  for (auto it = t_layers.rbegin(); it != t_layers.rend(); ++it) {
    Layer& x = **it;
    bool open = false;
    {
      const std::lock_guard guard(Access::lock(x.zones));
      open = Access::marks(x.zones).closed == 0;
    }
    if (x.list != at || !open) continue;
    close_on(list, x.zones);
    // (A send ahead goes to its queue right after its close.)
    if (x.ahead && times() && host_present()) x.sent = sending_now(kGraphics);
    break;
  }
}

void layers_before(usize run, usize queue) {
  if (!on()) return;
  for (auto& l : t_layers) {
    if (!l->ahead && !l->at) {
      l->at = run;
      l->queue = queue;
    }
  }
}

Layers layers_sent(usize runs, usize queue) {
  if (!on()) return {};
  layers_before(runs, queue);
  Layers layers = std::exchange(t_layers, {});
  std::stable_sort(layers.begin(), layers.end(), [](const auto& a, const auto& b) {
    const usize ka = a->at.value_or(0), kb = b->at.value_or(0);
    if (ka != kb) return ka < kb;
    return !a->ahead < !b->ahead;
  });
  return layers;
}

void layers_unread() {
  if (!on()) return;
  t_sent = Sending{};
  Layers layers = std::exchange(t_layers, {});
  const std::lock_guard guard(g_spare_lock);
  for (auto& l : layers) g_spare.push_back(std::move(l));
}

void layers_landed(Layers& layers, usize run, Sending sent) {
  if (layers.empty()) return;
  usize n = 0;
  while (n < layers.size() && layers[n]->at.value_or(0) <= run) ++n;
  Layers done;
  done.reserve(n);
  for (usize i = 0; i < n; ++i) done.push_back(std::move(layers[i]));
  layers.erase(layers.begin(), layers.begin() + static_cast<std::ptrdiff_t>(n));
  for (const auto& l : done) landed_on(l->queue, l->zones, l->ahead ? l->sent : sent);
  const std::lock_guard guard(g_spare_lock);
  for (auto& l : done) g_spare.push_back(std::move(l));
}

void behind(usize queue, u8 what) noexcept {
  if (times()) g_waits[queue].fetch_or(what, kRelaxed);
}

void sending(usize queue) noexcept {
  if (!times()) return;
  if (t_sent.submission == 0)
    t_sent = sending_now(queue);
  else
    // A wait put between a submission's sends holds lists inside it, not the next submission.
    g_waits[queue].store(0, kRelaxed);
}

Sending sent_at() noexcept { return std::exchange(t_sent, Sending{}); }

void OwnerLanded::begin(void* list, const char* name) {
  if (!times()) return;
  zones_.reset();
  {
    const std::lock_guard guard(Access::lock(zones_));
    auto& m = Access::marks(zones_);
    // Its marks, the close's, and a measured read-back's.
    if (!m.stamps) m.stamps = make_stamps(static_cast<u32>(kOwnerLandedMarks) + 2);
    if (!m.stamps) return;
  }
  marked(list, zones_, key_of(name), nullptr, name);
}

void OwnerLanded::mark(void* list, const char* name) {
  if (!times()) return;
  const u64 key = key_of(name);
  if (Access::key(zones_).load(kRelaxed) == key) return;
  usize taken = 0;
  {
    const std::lock_guard guard(Access::lock(zones_));
    taken = Access::marks(zones_).marks.size();
  }
  if (taken == 0) return;
  if (taken == kOwnerLandedMarks) {
    g_full.fetch_add(1, kRelaxed);
    return;
  }
  marked(list, zones_, key, nullptr, name);
}

void OwnerLanded::close(void* list) {
  if (!times()) return;
  close_on(list, zones_);
  bool closed = false;
  {
    const std::lock_guard guard(Access::lock(zones_));
    closed = Access::marks(zones_).closed != 0;
  }
  if (closed) sent_ = sending_now(kGraphics);
}

void OwnerLanded::not_sent() {
  if (times()) zones_.reset();
}

void OwnerLanded::landed() {
  if (!times()) return;
  landed_on(kGraphics, zones_, sent_);
  zones_.reset();
}

void report() {
  if (!times()) return;
  const f64 frames = static_cast<f64>(std::max<u64>(g_frames.exchange(0, kRelaxed), 1));
  struct Row {
    f64 ms, n, longest;
    std::string name;
  };
  std::vector<Row> all;
  std::array<std::pair<f64, usize>, 2> queues{};
  // The draws again by the program of their last stage.
  std::unordered_map<std::string, f64> last_stage;
  std::vector<std::string> stood;
  for (usize queue = 0; queue < 2; ++queue) {
    std::optional<u64> hz;
    if (const auto c = queue_clock(queue); c && c->second != 0) hz = c->second;
    Gaps gaps = between(queue, hz ? *hz * kSentLateMs / 1000 : 0);
    std::optional<std::unordered_map<std::string, Sum>> taken;
    {
      const std::lock_guard guard(g_sums_lock[queue]);
      taken = std::exchange(g_sums[queue], std::nullopt);
    }
    if (!taken) continue;
    if (!hz) continue;
    const auto& sums = *taken;
    const f64 per_second = static_cast<f64>(*hz);
    const auto ms = [per_second](u64 ticks) { return static_cast<f64>(ticks) * 1e3 / per_second; };
    f64 total = -0.0;
    for (const auto& [name, s] : sums) total += ms(s.ticks);
    queues[queue] = {total / frames, sums.size()};
    const std::string_view tag = queue == 0 ? "" : " (compute queue)";
    for (const auto& [name, s] : sums) {
      if (name.starts_with(kDraws)) {
        const std::string_view programs = std::string_view(name).substr(kDraws.size());
        const usize plus = programs.rfind(" + ");
        const std::string_view last = plus == std::string_view::npos ? programs : programs.substr(plus + 3);
        last_stage[std::string(last)] += ms(s.ticks) / frames;
      }
    }
    for (const auto& [name, s] : sums)
      all.push_back(Row{ms(s.ticks) / frames, static_cast<f64>(s.stretches) / frames, ms(s.longest),
                        std::format("{}{}", name, tag)});
    const auto gap = [&](const Sum& s, std::string name) {
      if (s.stretches > 0)
        all.push_back(
            Row{ms(s.ticks) / frames, static_cast<f64>(s.stretches) / frames, ms(s.longest), std::move(name)});
    };
    gap(gaps.all, std::format("{}{}", kBetween, tag));
    gap(gaps.inside, std::format("{}: lists of one submission{}", kBetween, tag));
    gap(gaps.unsent, std::format("{}: a submission not yet sent{}", kBetween, tag));
    gap(gaps.sent, std::format("{}: a submission sent and not begun{}", kBetween, tag));
    for (usize b = 0; b < 8; ++b) {
      const Sum& s = gaps.sent_behind[b];
      if (s.stretches > 0) {
        const Sum& late = gaps.sent_late[b];
        const Sum& lead = gaps.sent_lead[b];
        stood.push_back(std::format(
            "{}{} {:.3f} ms in {:.1f} stretches, of them {:.3f} ms in {:.1f} before a submission sent under {} ms "
            "before the list ahead of it ended or after; {:.1f} were sent before that, by {:.2f} ms on average and "
            "{:.2f} at most",
            behind_name(static_cast<u8>(b)), tag, ms(s.ticks) / frames, static_cast<f64>(s.stretches) / frames,
            ms(late.ticks) / frames, static_cast<f64>(late.stretches) / frames, kSentLateMs,
            static_cast<f64>(lead.stretches) / frames,
            ms(lead.ticks) / static_cast<f64>(std::max<u64>(lead.stretches, 1)), ms(lead.longest)));
      }
      gap(s, std::format("{}: a submission sent and not begun, {}{}", kBetween, behind_name(static_cast<u8>(b)), tag));
    }
    gap(gaps.unknown, std::format("{}: when a submission was sent not read{}", kBetween, tag));
    // What the read-backs of all the lists took, by those measured.
    Sum read;
    {
      const std::lock_guard guard(g_read_backs_lock[queue]);
      read = std::exchange(g_read_backs[queue], Sum{});
    }
    read.ticks *= kProbeEvery;
    read.stretches *= kProbeEvery;
    gap(read, std::format("{}: the lists' read-backs of their timestamps, by one in {} measured{}", kBetween,
                          kProbeEvery, tag));
    if (queue == kGraphics) {
      std::vector<std::pair<std::string, Sum>> after(gaps.after.begin(), gaps.after.end());
      std::stable_sort(after.begin(), after.end(),
                       [](const auto& a, const auto& b) { return a.second.ticks > b.second.ticks; });
      for (usize i = 0; i < after.size() && i < 3; ++i)
        gap(after[i].second, std::format("{}: a list the queue had and not begun, after {}", kBetween, after[i].first));
    }
  }
  std::stable_sort(all.begin(), all.end(), [](const Row& a, const Row& b) { return a.ms > b.ms; });
  std::string heaviest;
  for (usize i = 0; i < all.size() && i < 40; ++i) {
    if (i > 0) heaviest += "; ";
    heaviest += std::format("{} {:.3f} ({:.1f}, {:.3f})", all[i].name, all[i].ms, all[i].n, all[i].longest);
  }
  std::vector<std::pair<std::string, f64>> stages(last_stage.begin(), last_stage.end());
  std::stable_sort(stages.begin(), stages.end(), [](const auto& a, const auto& b) { return a.second > b.second; });
  std::string draws;
  for (usize i = 0; i < stages.size() && i < 30; ++i) {
    if (i > 0) draws += "; ";
    draws += std::format("{} {:.3f}", stages[i].first, stages[i].second);
  }
  emit(std::format(
      "the card's time by what ran (LARP_CARD_TIMES), per frame over {:.0f} frames: graphics queue {:.2f} ms in {} "
      "kinds, compute queue {:.2f} ms in {} kinds, {:.1f} marks not taken (list full); the heaviest as ms a frame "
      "(stretches a frame, the longest stretch in ms): {}; the draws of all pipelines by their last stage's program "
      "(the pixel program where there is one), the heaviest thirty of {} as ms a frame: {}",
      frames, queues[0].first, queues[0].second, queues[1].first, queues[1].second,
      static_cast<f64>(g_full.exchange(0, kRelaxed)) / frames, heaviest, stages.size(), draws));
  if (g_hooks.framewaits_report != nullptr) g_hooks.framewaits_report(frames);
  if (g_hooks.tablefill_report != nullptr) g_hooks.tablefill_report(frames);
  if (g_hooks.stage_ways_report != nullptr) g_hooks.stage_ways_report(frames);
  if (!stood.empty()) {
    std::string text;
    for (usize i = 0; i < stood.size(); ++i) {
      if (i > 0) text += "; ";
      text += stood[i];
    }
    emit(std::format(
        "the time submissions stood sent and not begun (LARP_CARD_TIMES), per frame over {:.0f} frames, by the waits "
        "put on their queue ahead of them: {}",
        frames, text));
  }
}

std::string pipeline(const pipeline::HostPipeline& p) {
  if (const char* made = p.card_name.load(std::memory_order_acquire)) return made;
  std::string programs;
  for (usize i = 0; i < p.stages.size(); ++i) {
    if (i > 0) programs += " + ";
    const auto& shader = p.stages[i].shader;
    programs += program(shader->stage, shader->hash);
  }
  std::string text;
  if (p.compute)
    text = p.stages.empty() ? std::string("dispatches") : programs;
  else
    text = p.stages.empty() ? std::string("draws") : std::format("{}{}", kDraws, programs);
  // Made once per pipeline and kept for the run (the Rust leaks it too).
  auto* kept = new std::string(std::move(text));
  const char* want = nullptr;
  if (!p.card_name.compare_exchange_strong(want, kept->c_str(), std::memory_order_acq_rel)) {
    delete kept;
    return want;
  }
  return *kept;
}

std::string program(std::string_view stage, std::string_view hash) {
  std::string name;
  bool found = false;
  {
    const std::lock_guard guard(g_names_lock);
    if (!g_names) g_names = parse_names(g_names_text ? *g_names_text : read_shader_names());
    if (const auto it = g_names->find(std::string(hash)); it != g_names->end()) {
      name = it->second;
      found = true;
    }
  }
  if (found && times()) return std::format("{} [{} {}]", name, stage, hash);
  if (found) return name;
  return std::format("{} {}", stage, hash);
}

namespace detail {

void set_times(std::optional<bool> on) noexcept { g_times_override.store(on ? (*on ? 1 : 0) : -1, kRelaxed); }

void set_line_sink(void (*sink)(std::string_view line)) noexcept { g_sink.store(sink, kRelaxed); }

void set_shader_names(std::optional<std::string> text) noexcept {
  const std::lock_guard guard(g_names_lock);
  g_names.reset();
  if (text)
    g_names_text = std::move(text);
  else
    g_names_text.reset();
}

Closed closed(OnList& zones) {
  const std::lock_guard guard(Access::lock(zones));
  const auto& m = Access::marks(zones);
  return Closed{m.closed, m.probed, m.marks.size(), m.stamps ? const_cast<u64*>(m.stamps->at) : nullptr};
}

Closed closed(OwnerLanded& owner) { return closed(Access::zones(owner)); }

usize layers_pending() noexcept { return t_layers.size(); }

}  // namespace detail

}  // namespace larp::gpu::cardzones
