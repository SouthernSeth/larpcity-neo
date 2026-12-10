#include "larp/gpu/query.h"

#include <algorithm>
#include <array>

#include "larp/core/log.h"

namespace larp::gpu::query {
namespace {

struct Heap {
  object::Object header;
  Desc desc;
  std::shared_ptr<Answers> answers;
};

Hresult query(This self, const Iid* iid, This* out) {
  return object::answer(object::kQueryHeap, iid, object::is(iid, kHeapIids) ? self : nullptr, out);
}
u32 release(This self) { return object::release_owned<Heap>(self); }

// IUnknown 3, object 4, device child 1.
std::array<object::Fn, 24> make_functions() {
  auto f = object::d3d12_object(object::missing_table<object::kQueryHeap, 24>());
  f[0] = reinterpret_cast<object::Fn>(&query);
  f[2] = reinterpret_cast<object::Fn>(&release);
  f[7] = reinterpret_cast<object::Fn>(&object::parent_device);  // 0x38
  return f;
}
const auto kFunctions = make_functions();

#if defined(LARP_DIAGNOSTICS)
std::atomic<bool> g_diagnostics{true};
#else
std::atomic<bool> g_diagnostics{false};
#endif
std::array<std::atomic<u64>, detail::kCounters> g_counters{};

// Our query heap behind `self`, if it is one (its table says which).
const Heap* heap_of(This self) {
  if (self == nullptr || self->table() != kFunctions.data()) return nullptr;
  return reinterpret_cast<const Heap*>(self);
}

}  // namespace

Answers::Answers(u32 count) : words_(count) {
  for (auto& w : words_) {
    w[0].store(kOld, std::memory_order_relaxed);
    w[1].store(0, std::memory_order_relaxed);
  }
}

uptr Answers::answer(u32 index) const noexcept { return reinterpret_cast<uptr>(&words_[index][0]); }

Hresult create(This, const Desc* desc, const Iid* iid, This* out) {
  if (desc == nullptr) return object::kInvalidArg;
  LARP_LOG(Debug, "gpu", "query heap: created", log_arg("kind", desc->kind), log_arg("count", desc->count),
           log_arg("nodes", desc->nodes));
  auto* h = new Heap{object::Object(kFunctions.data()), *desc, std::make_shared<Answers>(desc->count)};
  return object::hand_out(object::kQueryHeap, h, iid, kHeapIids, out);
}

std::optional<Desc> desc_of(This self) {
  const Heap* h = heap_of(self);
  return h ? std::optional<Desc>(h->desc) : std::nullopt;
}

std::shared_ptr<Answers> occlusion(This self, u32 index) {
  const Heap* h = heap_of(self);
  if (h == nullptr || h->desc.kind != kHeapOcclusion) return nullptr;
  if (index >= h->desc.count) {
    detail::count(detail::kBeyond, 1);
    return nullptr;
  }
  return h->answers;
}

std::optional<Resolved> resolved(This self, u32 kind, u32 first, u32 n) {
  detail::count(detail::kResolves + detail::type_place(kind), 1);
  detail::count(detail::kResolvedN + detail::type_place(kind), n);
  if (kind != kOcclusion) return std::nullopt;
  const Heap* h = heap_of(self);
  if (h == nullptr || h->desc.kind != kHeapOcclusion) return std::nullopt;
  const u32 end = n > ~u32{0} - first ? ~u32{0} : first + n;  // saturating
  const u32 inside = std::min(end, h->desc.count);
  detail::count(detail::kResolvedBeyond, end - std::max(inside, first));
  Resolved r{h->answers, {}};
  for (u32 i = first; i < inside; ++i) r.at.push_back(h->answers->answer(i));
  return r;
}

u64 landed(uptr at) noexcept {
  const u64 value = reinterpret_cast<const std::atomic<u64>*>(at)->load(std::memory_order_relaxed);
  if (detail::diagnostics()) {
    // The answer's pending word follows it.
    if (reinterpret_cast<const std::atomic<u64>*>(at + 8)->load(std::memory_order_relaxed) != 0)
      detail::count(detail::kLate, 1);
    const usize band = value == 0 ? 0 : value <= 16 ? 1 : value <= 1023 ? 2 : 3;
    detail::count(detail::kBands + band, 1);
  }
  return value;
}

namespace detail {

void set_diagnostics(bool on) noexcept { g_diagnostics.store(on, std::memory_order_relaxed); }
bool diagnostics() noexcept { return g_diagnostics.load(std::memory_order_relaxed); }

void count(usize at, u64 n) noexcept {
  if (diagnostics()) g_counters[at].fetch_add(n, std::memory_order_relaxed);
}

usize type_place(u32 kind) noexcept { return kind <= kPipelineStatistics ? kind : 4; }

std::array<u64, kCounters> take_counters() noexcept {
  std::array<u64, kCounters> c{};
  for (usize i = 0; i < kCounters; ++i) c[i] = g_counters[i].exchange(0, std::memory_order_relaxed);
  return c;
}

}  // namespace detail

}  // namespace larp::gpu::query
