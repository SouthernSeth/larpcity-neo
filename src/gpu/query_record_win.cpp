// larp-gpu query.rs, the recording half: the title's occlusion queries as host
// queries in segments on its host lists, their counts deferred into the
// answers, the counters' report, install() (include/larp/gpu/query.h).
#include <d3d12.h>
#include <windows.h>

#include <algorithm>
#include <format>
#include <map>

#include "larp/core/log.h"
#include "larp/gpu/draw.h"
#include "larp/gpu/host.h"
#include "larp/gpu/hostmem.h"
#include "larp/gpu/list.h"
#include "larp/gpu/query.h"

namespace larp::gpu::query {

struct OnListAccess {
  using State = OnList::State;
  static OnList::State& state(OnList& q) { return q.state_; }
  static std::mutex& lock(OnList& q) { return q.lock_; }
  static std::atomic<bool>& open(OnList& q) { return q.open_; }
  static std::atomic<bool>& touched(OnList& q) { return q.touched_; }
};

namespace {

constexpr auto kRelaxed = std::memory_order_relaxed;
constexpr std::string_view kModule = "larp_gpu::query";

QueryHooks g_hooks;

// The most slots one host list took and the deepest nesting, since the last
// report; the draws inside queries by description (diagnostics).
std::atomic<u64> g_slots_most{0};
std::atomic<u64> g_deepest{0};
std::mutex g_inside_lock;
std::map<std::string, u64> g_inside;

void fetch_max(std::atomic<u64>& a, u64 v) {
  u64 seen = a.load(kRelaxed);
  while (seen < v && !a.compare_exchange_weak(seen, v, kRelaxed, kRelaxed)) {
  }
}

using State = OnListAccess::State;
using Lock = std::unique_lock<std::mutex>;

OnList* queries_of(const HostList* list) {
  return g_hooks.host_list_queries != nullptr ? g_hooks.host_list_queries(list) : nullptr;
}

void defer_write(const HostList* list, uptr at, queue::Written what) {
  if (g_hooks.host_list_defer_write != nullptr) g_hooks.host_list_defer_write(list, reinterpret_cast<u8*>(at), what, 8);
}

queue::Written own(u64 value) { return queue::Written{queue::Written::Kind::Own, value}; }
queue::Written add(uptr from) { return queue::Written{queue::Written::Kind::Add, static_cast<u64>(from)}; }

ID3D12GraphicsCommandList* commands(const HostList* list) {
  return g_hooks.host_list_commands != nullptr ? g_hooks.host_list_commands(list) : nullptr;
}

// A chunk of host slots made on the host device: an occlusion heap and a
// mapped read-back buffer.
bool make_host_chunk(Chunk* out) {
  host::Host* const h = host::host();
  ID3D12Device* const device = h != nullptr ? h->device : nullptr;
  HRESULT hr = E_FAIL;
  ID3D12QueryHeap* heap = nullptr;
  ID3D12Resource* back = nullptr;
  void* data = nullptr;
  D3D12_HEAP_PROPERTIES readback{};
  readback.Type = D3D12_HEAP_TYPE_READBACK;
  if (device != nullptr) {
    D3D12_QUERY_HEAP_DESC hd{};
    hd.Type = D3D12_QUERY_HEAP_TYPE_OCCLUSION;
    hd.Count = kChunk;
    hr = device->CreateQueryHeap(&hd, IID_PPV_ARGS(&heap));
    if (SUCCEEDED(hr)) {
      D3D12_RESOURCE_DESC desc{};
      desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
      desc.Width = u64{kChunk} * 8;
      desc.Height = 1;
      desc.DepthOrArraySize = 1;
      desc.MipLevels = 1;
      desc.SampleDesc.Count = 1;
      desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
      hr = device->CreateCommittedResource(&readback, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COPY_DEST,
                                           nullptr, IID_PPV_ARGS(&back));
    }
    if (SUCCEEDED(hr)) hr = back->Map(0, nullptr, &data);
  }
  if (FAILED(hr)) {
    if (back != nullptr) back->Release();
    if (heap != nullptr) heap->Release();
    static std::once_flag once;
    std::call_once(once, [hr] {
      log_text(Level::Warn, kModule,
               std::format("occlusion queries: no host query heap, the title's queries answer a million samples "
                           "error={:#x}",
                           static_cast<u32>(hr)));
    });
    return false;
  }
  hostmem::committed(hostmem::Pool::ReadBack, readback, back);
  back->SetName(L"host occlusion query results");
  *out = Chunk{heap, back, static_cast<const u64*>(data)};
  return true;
}

void release_host_chunk(const Chunk& c) {
  if (c.back != nullptr) c.back->Release();
  if (c.heap != nullptr) c.heap->Release();
}

std::optional<Chunk> chunk() {
  Chunk c;
  const bool made = g_hooks.make_chunk != nullptr ? g_hooks.make_chunk(&c) : make_host_chunk(&c);
  if (!made) return std::nullopt;
  detail::count(detail::kChunks, 1);
  return c;
}

void hold(State& q, const std::shared_ptr<Answers>& answers) {
  for (const auto& a : q.held)
    if (a == answers) return;
  q.held.push_back(answers);
}

// The steps that give query `o` its count on this list, done when the list
// has run: from zero if it was begun here, then each segment's count added.
void flush(const HostList* list, State& q, Open& o) {
  const uptr at = o.answers->answer(o.index);
  if (std::exchange(o.fresh, false)) defer_write(list, at, own(0));
  for (const u32 slot : o.slots) {
    const Chunk& c = q.chunks[slot / kChunk];
    defer_write(list, at, add(reinterpret_cast<uptr>(c.data + slot % kChunk)));
  }
  o.slots.clear();
}

// Ends the open segment, if any: its count goes to every open query.
void end_segment(const HostList* list, State& q) {
  if (!q.segment) return;
  const u32 slot = *q.segment;
  q.segment.reset();
  const Chunk& c = q.chunks[slot / kChunk];
  if (auto* l = commands(list)) l->EndQuery(c.heap, D3D12_QUERY_TYPE_OCCLUSION, slot % kChunk);
  for (Open& o : q.open) {
    o.segments += 1;
    o.slots.push_back(slot);
  }
}

// Begins a segment for the open queries, if there are any.
void begin_segment(const HostList* list, State& q) {
  if (q.open.empty()) return;
  const u32 slot = q.used;
  if (slot / kChunk >= q.chunks.size()) {
    if (auto c = chunk()) {
      q.chunks.push_back(*c);
      q.release = g_hooks.make_chunk != nullptr ? g_hooks.release_chunk : &release_host_chunk;
    } else {
      for (Open& o : q.open) o.lost = true;
      return;
    }
  }
  q.used += 1;
  if (detail::diagnostics()) {
    detail::count(detail::kSegments, 1);
    fetch_max(g_slots_most, q.used);
  }
  const Chunk& c = q.chunks[slot / kChunk];
  if (auto* l = commands(list)) l->BeginQuery(c.heap, D3D12_QUERY_TYPE_OCCLUSION, slot % kChunk);
  q.segment = slot;
}

// Query `o`, no longer open on `list`, is answered: the old answer if the
// host could not count it.
void finish(const HostList* list, const Open& o) {
  if (detail::diagnostics()) {
    if (o.segments > 1) detail::count(detail::kSplit, 1);
    if (o.cut) detail::count(detail::kCut, 1);
    if (o.recorded < o.draws) detail::count(detail::kSomeDropped, 1);
  }
  std::optional<usize> why;
  if (o.lost)
    why = detail::kNoSlot;
  else if (o.draws > 0 && o.recorded == 0)
    why = detail::kNoneDrawn;
  if (why) {
    detail::count(*why, 1);
    defer_write(list, o.answers->answer(o.index), own(kOld));
  }
}

usize find_open(const State& q, const std::shared_ptr<Answers>& answers, u32 index) {
  for (usize i = 0; i < q.open.size(); ++i)
    if (q.open[i].answers == answers && q.open[i].index == index) return i;
  return q.open.size();
}

}  // namespace

OnList::~OnList() {
  if (state_.release != nullptr)
    for (const Chunk& c : state_.chunks) state_.release(c);
}

void OnList::hold(const std::shared_ptr<Answers>& answers) {
  const std::lock_guard guard(lock_);
  query::hold(state_, answers);
}

void set_query_hooks(const QueryHooks& hooks) noexcept { g_hooks = hooks; }

void begin(const HostList* list, This heap, u32 kind, u32 index) {
  detail::count(detail::kBegins + detail::type_place(kind), 1);
  if (kind != kOcclusion) return;
  const auto answers = occlusion(heap, index);
  if (answers == nullptr) return;
  OnList* const on = queries_of(list);
  if (on == nullptr) return;
  const std::lock_guard guard(OnListAccess::lock(*on));
  State& q = OnListAccess::state(*on);
  OnListAccess::touched(*on).store(true, kRelaxed);
  hold(q, answers);
  end_segment(list, q);
  // Begun again while open: what it counted so far is not its answer.
  if (const usize at = find_open(q, answers, index); at < q.open.size()) {
    q.open.erase(q.open.begin() + static_cast<std::ptrdiff_t>(at));
    detail::count(detail::kTwice, 1);
  }
  if (q.open.size() >= kOpenMost) {
    detail::count(detail::kFull, 1);
    defer_write(list, answers->answer(index), own(kOld));
    begin_segment(list, q);
    return;
  }
  if (detail::diagnostics() && !q.open.empty()) {
    detail::count(detail::kNested, 1);
    fetch_max(g_deepest, q.open.size() + 1);
  }
  q.open.push_back(Open{answers, index, 0, 0, {}, true, 0, false, false});
  begin_segment(list, q);
  OnListAccess::open(*on).store(true, kRelaxed);
}

void end(const HostList* list, This heap, u32 kind, u32 index) {
  detail::count(detail::kEnds + detail::type_place(kind), 1);
  if (kind != kOcclusion) return;
  const auto answers = occlusion(heap, index);
  if (answers == nullptr) return;
  OnList* const on = queries_of(list);
  if (on == nullptr) return;
  const std::lock_guard guard(OnListAccess::lock(*on));
  State& q = OnListAccess::state(*on);
  OnListAccess::touched(*on).store(true, kRelaxed);
  hold(q, answers);
  if (const usize at = find_open(q, answers, index); at == q.open.size()) {
    // Begun on another list, or not at all: not counted here.
    detail::count(detail::kUnbegun, 1);
    defer_write(list, answers->answer(index), own(kOld));
  } else {
    end_segment(list, q);
    Open o = std::move(q.open[at]);
    q.open.erase(q.open.begin() + static_cast<std::ptrdiff_t>(at));
    flush(list, q, o);
    finish(list, o);
    begin_segment(list, q);
  }
  OnListAccess::open(*on).store(!q.open.empty(), kRelaxed);
  if (detail::diagnostics()) {
    answers->pending(index).store(1, kRelaxed);
    defer_write(list, reinterpret_cast<uptr>(&answers->pending(index)), own(0));
  }
}

void drawn(const HostList* list, bool ran, std::string (*what)(const void* context), const void* context) {
  OnList* const on = queries_of(list);
  if (on == nullptr || !on->open()) return;
  {
    const std::lock_guard guard(OnListAccess::lock(*on));
    State& q = OnListAccess::state(*on);
    if (q.open.empty()) return;
    for (Open& o : q.open) {
      o.draws += 1;
      o.recorded += ran ? 1 : 0;
    }
  }
  if (detail::diagnostics()) {
    detail::count(detail::kDraws, 1);
    if (!ran) detail::count(detail::kDrawsDropped, 1);
    const std::string described = what != nullptr ? what(context) : std::string();
    const std::lock_guard guard(g_inside_lock);
    g_inside[described] += 1;
  }
}

void outside_begin(const HostList* list) {
  OnList* const on = queries_of(list);
  if (on == nullptr || !on->open()) return;
  const std::lock_guard guard(OnListAccess::lock(*on));
  end_segment(list, OnListAccess::state(*on));
}

void outside_end(const HostList* list) {
  OnList* const on = queries_of(list);
  if (on == nullptr || !on->open()) return;
  const std::lock_guard guard(OnListAccess::lock(*on));
  begin_segment(list, OnListAccess::state(*on));
}

std::vector<Open> hand_over(const HostList* list) {
  OnList* const on = queries_of(list);
  if (on == nullptr) return {};
  const std::lock_guard guard(OnListAccess::lock(*on));
  State& q = OnListAccess::state(*on);
  end_segment(list, q);
  OnListAccess::open(*on).store(false, kRelaxed);
  std::vector<Open> open = std::exchange(q.open, {});
  for (Open& o : open) {
    flush(list, q, o);
    o.cut = true;
  }
  return open;
}

void take_over(const HostList* list, std::vector<Open> open) {
  if (open.empty()) return;
  OnList* const on = queries_of(list);
  if (on == nullptr) return;
  const std::lock_guard guard(OnListAccess::lock(*on));
  State& q = OnListAccess::state(*on);
  for (const Open& o : open) hold(q, o.answers);
  q.open = std::move(open);
  begin_segment(list, q);
  OnListAccess::touched(*on).store(true, kRelaxed);
  OnListAccess::open(*on).store(true, kRelaxed);
}

void close(const HostList* list) {
  OnList* const on = queries_of(list);
  if (on == nullptr) return;
  const std::lock_guard guard(OnListAccess::lock(*on));
  State& q = OnListAccess::state(*on);
  if (q.used == 0 && q.open.empty()) return;
  end_segment(list, q);
  OnListAccess::open(*on).store(false, kRelaxed);
  for (const Open& o : q.open) {
    detail::count(detail::kOpenAtClose, 1);
    defer_write(list, o.answers->answer(o.index), own(kOld));
  }
  q.open.clear();
  const u32 used = q.used;
  for (usize i = 0; i < q.chunks.size(); ++i) {
    const u32 from = static_cast<u32>(i) * kChunk;
    if (from >= used) break;
    if (auto* l = commands(list))
      l->ResolveQueryData(q.chunks[i].heap, D3D12_QUERY_TYPE_OCCLUSION, 0, std::min(used - from, kChunk),
                          q.chunks[i].back, 0);
  }
}

void reset(const HostList* list) {
  OnList* const on = queries_of(list);
  if (on == nullptr) return;
  const std::lock_guard guard(OnListAccess::lock(*on));
  State& q = OnListAccess::state(*on);
  q.used = 0;
  q.segment.reset();
  q.open.clear();
  q.held.clear();
  OnListAccess::touched(*on).store(false, kRelaxed);
  OnListAccess::open(*on).store(false, kRelaxed);
}

void report(f64 frames) {
#if defined(LARP_DIAGNOSTICS)
  log_text(Level::Debug, kModule, detail::report_line(frames));
#else
  (void)frames;
#endif
}

void install() noexcept {
  list::ListHooks l = list::list_hooks();
  l.query_begin = &begin;
  l.query_end = &end;
  l.query_hand_over = [](const HostList* host) -> void* {
    std::vector<Open> open = hand_over(host);
    return open.empty() ? nullptr : new std::vector<Open>(std::move(open));
  };
  l.query_take_over = [](const HostList* host, void* open) {
    std::unique_ptr<std::vector<Open>> taken(static_cast<std::vector<Open>*>(open));
    if (taken) take_over(host, std::move(*taken));
  };
  l.host_list_hold_answers = [](const HostList* host, std::shared_ptr<Answers> answers) {
    if (OnList* const on = queries_of(host)) on->hold(answers);
  };
  list::set_list_hooks(l);
  draw::DrawHooks d = draw::draw_hooks();
  d.host_list_queries_open = [](const HostList* host) {
    const OnList* const on = queries_of(host);
    return on != nullptr && on->open();
  };
  d.query_drawn = [](const HostList* host, bool ran) { drawn(host, ran); };
  draw::set_draw_hooks(d);
}

namespace detail {

std::string report_line(f64 frames) {
  const auto c = take_counters();
  const auto per = [&](usize i) { return static_cast<f64>(c[i]) / frames; };
  const auto types = [&](usize from) {
    return std::format("occlusion {:.1f}, binary {:.1f}, timestamp {:.1f}, statistics {:.1f}, other {:.1f}", per(from),
                       per(from + 1), per(from + 2), per(from + 3), per(from + 4));
  };
  std::vector<std::pair<std::string, u64>> inside;
  {
    const std::lock_guard guard(g_inside_lock);
    inside.assign(g_inside.begin(), g_inside.end());
    g_inside.clear();
  }
  std::stable_sort(inside.begin(), inside.end(), [](const auto& a, const auto& b) { return a.second > b.second; });
  std::string shown;
  for (usize i = 0; i < inside.size() && i < 6; ++i) {
    if (i > 0) shown += ", ";
    shown += std::format("{:.1f} [{}]", static_cast<f64>(inside[i].second) / frames, inside[i].first);
  }
  return std::format(
      "  occlusion queries on the host, per frame: begins {}; ends {}; resolves {} of queries {}; outside the heap's "
      "count: begun or ended {:.1f}, resolved {:.1f}; nesting: begins with another open {:.1f}, deepest {}; segments "
      "{:.1f}; queries in more than one segment {:.1f}, spanning a cut {:.1f}; not counted (old answer): open at a "
      "host list's close {:.1f}, ended without a begin on the list {:.1f}, no title draw reached the host {:.1f}, no "
      "host slot {:.1f}, open set full {:.1f}, begun again while open {:.1f}; queries with some draws dropped {:.1f}; "
      "answers stored by value: 0 {:.1f}, 1-16 {:.1f}, 17-1023 {:.1f}, 1024 or more {:.1f}, with the ending list not "
      "landed {:.1f}; host slots at most {} a list, chunks made {:.1f}; draws inside {:.1f} (dropped {:.1f}), by host "
      "pipeline: {}",
      types(kBegins), types(kEnds), types(kResolves), types(kResolvedN), per(kBeyond), per(kResolvedBeyond),
      per(kNested), g_deepest.exchange(0, kRelaxed), per(kSegments), per(kSplit), per(kCut), per(kOpenAtClose),
      per(kUnbegun), per(kNoneDrawn), per(kNoSlot), per(kFull), per(kTwice), per(kSomeDropped), per(kBands),
      per(kBands + 1), per(kBands + 2), per(kBands + 3), per(kLate), g_slots_most.exchange(0, kRelaxed), per(kChunks),
      per(kDraws), per(kDrawsDropped), shown.empty() ? std::string("none") : shown);
}

}  // namespace detail

}  // namespace larp::gpu::query
