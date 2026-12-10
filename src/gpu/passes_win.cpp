// larp-gpu passes.rs: the host lists' calls counted for the render passes
// they end, by vkd3d-proton's rules (include/larp/gpu/passes.h).
#include <d3d12.h>
#include <windows.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <format>
#include <map>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "larp/core/log.h"
#include "larp/gpu/passes.h"

namespace larp::gpu::passes {

namespace {

constexpr const char* kModule = "larp_gpu::passes";
constexpr auto kRelaxed = std::memory_order_relaxed;

// The calls that end a pass.
enum Cause : usize {
  kTitle,
  kSync,
  kWaitClampAfter,
  kWaitCopyBefore,
  kWaitCopyBetween,
  kWaitCopyAfter,
  kWaitDump,
  kBarrierOther,
  kResourceBarrierCause,
  kTargets,
  kDispatchCause,
  kDispatchIndirect,
  kRays,
  kCopyResourceCause,
  kResolveCause,
  kClearBound,
  kClearUav,
  kCloseCause,
  kCauses,
};
constexpr std::array<std::string_view, kCauses> kCauseNames = {
    "the title's barrier groups",
    "the title's wait for earlier work (0x420)",
    "our wait after the clamp",
    "our wait before a copy",
    "our wait between copies",
    "our wait after a copy",
    "our wait for a dump",
    "Barrier calls of no site",
    "ResourceBarrier calls (ours)",
    "other targets set",
    "compute dispatches",
    "indirect compute dispatches",
    "ray dispatches",
    "CopyResource",
    "ResolveSubresource",
    "clears of a bound target",
    "clears of an unordered access view",
    "the list's end",
};

// The calls that suspend a pass.
enum Suspension : usize {
  kCopyBuffer,
  kCopyTexture,
  kQuery,
  kResolveQuery,
  kWriteImmediate,
  kBuild,
  kSuspensions,
};
constexpr std::array<std::string_view, kSuspensions> kSuspensionNames = {
    "CopyBufferRegion", "CopyTextureRegion",    "BeginQuery / EndQuery",
    "ResolveQueryData", "WriteBufferImmediate", "acceleration structure builds",
};

// Passes ended by each call, and the calls of each made with no pass open.
std::array<std::atomic<u64>, kCauses> g_ended{};
std::array<std::atomic<u64>, kCauses> g_idle{};
// Passes suspended by each call.
std::array<std::atomic<u64>, kSuspensions> g_suspended{};
// Draws, passes opened, passes begun again after a suspension, target sets
// naming the bound targets (no end), indirect executions of a signature the
// layer did not make, Barrier calls that are no-ops.
std::atomic<u64> g_draws{0}, g_opened{0}, g_resumed{0}, g_same_targets{0}, g_unknown_signatures{0}, g_noop_barriers{0};
// Ended passes by their draws: 1, 2 to 3, 4 to 15, 16 to 63, 64 and more.
std::array<std::atomic<u64>, 5> g_by_draws{};

std::mutex g_counts_lock;
// The ResourceBarrier calls of no site, by their first entry (its type, the
// states before and after of a transition, whether it names a buffer): the
// calls, and those that ended a pass.
std::map<std::tuple<i32, i32, i32, bool>, std::pair<u64, u64>> g_transitions;
// Direct compute dispatches by their group counts.
std::map<std::tuple<u32, u32, u32>, u64> g_groups;

// A list's pass, as vkd3d-proton holds it.
struct Pass {
  uptr list = 0;
  bool open = false;
  bool suspended = false;
  u32 draws = 0;
  // What was recorded since the list's reset: draws, compute and ray
  // dispatches, other counted calls.
  std::array<u32, 3> said{};
  // The bound targets' descriptor handles: colour, then depth last (0: none).
  std::array<usize, 9> targets{};
};

// The lists' passes, by the list's address.
struct Bucket {
  std::mutex lock;
  std::vector<Pass> passes;
};
std::array<Bucket, 16> g_passes;

template <class F>
auto with(const void* list, F&& f) {
  const uptr at = reinterpret_cast<uptr>(list);
  Bucket& b = g_passes[(at >> 6) % g_passes.size()];
  const std::lock_guard guard(b.lock);
  auto it = std::find_if(b.passes.begin(), b.passes.end(), [at](const Pass& p) { return p.list == at; });
  if (it == b.passes.end()) {
    b.passes.push_back(Pass{.list = at});
    it = b.passes.end() - 1;
  }
  return f(*it);
}

void draw(const void* list) {
  g_draws.fetch_add(1, kRelaxed);
  with(list, [](Pass& pass) {
    pass.said[0] += 1;
    if (!pass.open) {
      pass.open = true;
      pass.draws = 0;
      g_opened.fetch_add(1, kRelaxed);
    } else if (pass.suspended) {
      g_resumed.fetch_add(1, kRelaxed);
    }
    pass.suspended = false;
    pass.draws += 1;
  });
}

void end_of(Pass& pass, usize cause) {
  if (!pass.open) {
    g_idle[cause].fetch_add(1, kRelaxed);
    return;
  }
  g_ended[cause].fetch_add(1, kRelaxed);
  const usize bucket = pass.draws <= 1 ? 0 : pass.draws <= 3 ? 1 : pass.draws <= 15 ? 2 : pass.draws <= 63 ? 3 : 4;
  g_by_draws[bucket].fetch_add(1, kRelaxed);
  pass.open = false;
  pass.suspended = false;
}

void end(const void* list, usize cause) {
  with(list, [cause](Pass& pass) {
    if (cause == kDispatchCause || cause == kDispatchIndirect || cause == kRays)
      pass.said[1] += 1;
    else if (cause != kCloseCause)
      pass.said[2] += 1;
    end_of(pass, cause);
  });
}

void suspend(const void* list, usize kind) {
  with(list, [kind](Pass& pass) {
    pass.said[2] += 1;
    if (pass.open && !pass.suspended) {
      pass.suspended = true;
      g_suspended[kind].fetch_add(1, kRelaxed);
    }
  });
}

// A clear through the descriptor at `view`: of a bound target, it ends the
// pass; of another, it is held until that target is drawn to.
void clear(const void* list, usize view) {
  with(list, [view](Pass& pass) {
    pass.said[2] += 1;
    if (std::find(pass.targets.begin(), pass.targets.end(), view) != pass.targets.end()) end_of(pass, kClearBound);
  });
}

// The list at `list` is reset: nothing is bound in it, nothing recorded.
void forget(const void* list) {
  with(list, [list](Pass& pass) { pass = Pass{.list = reinterpret_cast<uptr>(list)}; });
}

// The cause of the barrier call this thread records next, plus one.
thread_local usize t_by = 0;

// The command signatures the layer made, with their argument's kind.
std::shared_mutex g_signatures_lock;
std::vector<std::pair<uptr, i32>> g_signatures;

// What the title's submissions held, by the title's queue and its kind:
// submissions, host lists, of them with nothing counted recorded, with no
// draw or dispatch but other counted calls, then their draws and dispatches.
std::vector<std::pair<std::pair<usize, u32>, std::array<u64, 6>>> g_submitted;

// The host's method table as it was (a copy, kept for the run), and where it is.
std::array<void*, slot::kWords> g_original{};
std::atomic<uptr> g_table{0};
constexpr uptr kRefused = ~uptr{0};

template <class F>
F original(usize at) {
  return reinterpret_cast<F>(g_original[at]);
}

std::atomic<void (*)(std::string_view)> g_sink{nullptr};

void say(std::string_view line) {
  if (const auto sink = g_sink.load(kRelaxed))
    sink(line);
  else
    log_text(Level::Debug, kModule, line);
}

// vkd3d-proton's `d3d12_command_list_barrier_is_noop`: every global and buffer
// entry's SyncBefore is NONE, and there is no texture group.
bool no_op(u32 count, const D3D12_BARRIER_GROUP* groups) {
  if (count == 0 || groups == nullptr) return true;
  for (u32 g = 0; g < count; ++g) {
    const D3D12_BARRIER_GROUP& group = groups[g];
    const u32 n = group.NumBarriers;
    if (group.Type == D3D12_BARRIER_TYPE_TEXTURE) return false;
    if (n == 0) continue;
    bool waits = false;
    if (group.Type == D3D12_BARRIER_TYPE_GLOBAL) {
      for (u32 i = 0; i < n; ++i) waits = waits || group.pGlobalBarriers[i].SyncBefore != D3D12_BARRIER_SYNC_NONE;
    } else if (group.Type == D3D12_BARRIER_TYPE_BUFFER) {
      for (u32 i = 0; i < n; ++i) waits = waits || group.pBufferBarriers[i].SyncBefore != D3D12_BARRIER_SYNC_NONE;
    }
    if (waits) return false;
  }
  return true;
}

// ---- The replaced methods: what each counts, then the host's own. ----

using List = ID3D12GraphicsCommandList;

HRESULT STDMETHODCALLTYPE close(List* self) {
  end(self, kCloseCause);
  // What was recorded stays until the reset: the submission reads it.
  with(self, [self](Pass& pass) { pass = Pass{.list = reinterpret_cast<uptr>(self), .said = pass.said}; });
  return original<HRESULT(STDMETHODCALLTYPE*)(List*)>(slot::kClose)(self);
}

HRESULT STDMETHODCALLTYPE reset(List* self, ID3D12CommandAllocator* allocator, ID3D12PipelineState* pipeline) {
  forget(self);
  return original<HRESULT(STDMETHODCALLTYPE*)(List*, ID3D12CommandAllocator*, ID3D12PipelineState*)>(slot::kReset)(
      self, allocator, pipeline);
}

void STDMETHODCALLTYPE draw_instanced(List* self, UINT a, UINT b, UINT c, UINT d) {
  draw(self);
  original<void(STDMETHODCALLTYPE*)(List*, UINT, UINT, UINT, UINT)>(slot::kDrawInstanced)(self, a, b, c, d);
}

void STDMETHODCALLTYPE draw_indexed(List* self, UINT a, UINT b, UINT c, INT d, UINT e) {
  draw(self);
  original<void(STDMETHODCALLTYPE*)(List*, UINT, UINT, UINT, INT, UINT)>(slot::kDrawIndexedInstanced)(self, a, b, c, d,
                                                                                                      e);
}

void STDMETHODCALLTYPE dispatch_mesh(List* self, UINT a, UINT b, UINT c) {
  draw(self);
  original<void(STDMETHODCALLTYPE*)(List*, UINT, UINT, UINT)>(slot::kDispatchMesh)(self, a, b, c);
}

void STDMETHODCALLTYPE dispatch(List* self, UINT a, UINT b, UINT c) {
  end(self, kDispatchCause);
  {
    const std::lock_guard guard(g_counts_lock);
    g_groups[{a, b, c}] += 1;
  }
  original<void(STDMETHODCALLTYPE*)(List*, UINT, UINT, UINT)>(slot::kDispatch)(self, a, b, c);
}

void STDMETHODCALLTYPE dispatch_rays(List* self, const D3D12_DISPATCH_RAYS_DESC* desc) {
  end(self, kRays);
  original<void(STDMETHODCALLTYPE*)(List*, const D3D12_DISPATCH_RAYS_DESC*)>(slot::kDispatchRays)(self, desc);
}

void STDMETHODCALLTYPE execute_indirect(List* self, ID3D12CommandSignature* signature, UINT count,
                                        ID3D12Resource* arguments, UINT64 at, ID3D12Resource* counts,
                                        UINT64 counts_at) {
  std::optional<i32> kind;
  {
    const std::shared_lock guard(g_signatures_lock);
    for (const auto& [s, k] : g_signatures)
      if (s == reinterpret_cast<uptr>(signature)) {
        kind = k;
        break;
      }
  }
  if (!kind)
    g_unknown_signatures.fetch_add(1, kRelaxed);
  else if (*kind == D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH)
    end(self, kDispatchIndirect);
  else if (*kind == D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH_RAYS)
    end(self, kRays);
  else
    draw(self);
  original<void(STDMETHODCALLTYPE*)(List*, ID3D12CommandSignature*, UINT, ID3D12Resource*, UINT64, ID3D12Resource*,
                                    UINT64)>(slot::kExecuteIndirect)(self, signature, count, arguments, at, counts,
                                                                     counts_at);
}

void STDMETHODCALLTYPE copy_buffer(List* self, ID3D12Resource* to, UINT64 to_at, ID3D12Resource* from, UINT64 from_at,
                                   UINT64 bytes) {
  suspend(self, kCopyBuffer);
  original<void(STDMETHODCALLTYPE*)(List*, ID3D12Resource*, UINT64, ID3D12Resource*, UINT64, UINT64)>(
      slot::kCopyBufferRegion)(self, to, to_at, from, from_at, bytes);
}

void STDMETHODCALLTYPE copy_texture(List* self, const D3D12_TEXTURE_COPY_LOCATION* to, UINT x, UINT y, UINT z,
                                    const D3D12_TEXTURE_COPY_LOCATION* from, const D3D12_BOX* part) {
  suspend(self, kCopyTexture);
  original<void(STDMETHODCALLTYPE*)(List*, const D3D12_TEXTURE_COPY_LOCATION*, UINT, UINT, UINT,
                                    const D3D12_TEXTURE_COPY_LOCATION*, const D3D12_BOX*)>(slot::kCopyTextureRegion)(
      self, to, x, y, z, from, part);
}

void STDMETHODCALLTYPE copy_resource(List* self, ID3D12Resource* to, ID3D12Resource* from) {
  end(self, kCopyResourceCause);
  original<void(STDMETHODCALLTYPE*)(List*, ID3D12Resource*, ID3D12Resource*)>(slot::kCopyResource)(self, to, from);
}

void STDMETHODCALLTYPE resolve(List* self, ID3D12Resource* to, UINT to_part, ID3D12Resource* from, UINT from_part,
                               DXGI_FORMAT format) {
  end(self, kResolveCause);
  original<void(STDMETHODCALLTYPE*)(List*, ID3D12Resource*, UINT, ID3D12Resource*, UINT, DXGI_FORMAT)>(
      slot::kResolveSubresource)(self, to, to_part, from, from_part, format);
}

void STDMETHODCALLTYPE resource_barrier(List* self, UINT count, const D3D12_RESOURCE_BARRIER* barriers) {
  const usize by = std::exchange(t_by, 0);
  const usize cause = by == 0 ? kResourceBarrierCause : by - 1;
  const bool ended = with(self, [cause](Pass& pass) {
    const bool open = pass.open;
    end_of(pass, cause);
    return open;
  });
  if (cause == kResourceBarrierCause && count != 0 && barriers != nullptr) {
    const D3D12_RESOURCE_BARRIER& first = barriers[0];
    std::tuple<i32, i32, i32, bool> key{static_cast<i32>(first.Type), 0, 0, false};
    if (first.Type == D3D12_RESOURCE_BARRIER_TYPE_TRANSITION) {
      const D3D12_RESOURCE_TRANSITION_BARRIER& entry = first.Transition;
      const bool buffer =
          entry.pResource != nullptr && entry.pResource->GetDesc().Dimension == D3D12_RESOURCE_DIMENSION_BUFFER;
      key = {static_cast<i32>(first.Type), static_cast<i32>(entry.StateBefore), static_cast<i32>(entry.StateAfter),
             buffer};
    }
    const std::lock_guard guard(g_counts_lock);
    auto& n = g_transitions[key];
    n.first += 1;
    n.second += ended ? 1 : 0;
  }
  original<void(STDMETHODCALLTYPE*)(List*, UINT, const D3D12_RESOURCE_BARRIER*)>(slot::kResourceBarrier)(self, count,
                                                                                                         barriers);
}

void STDMETHODCALLTYPE barrier(List* self, UINT32 count, const D3D12_BARRIER_GROUP* groups) {
  const usize by = std::exchange(t_by, 0);
  const usize cause = by == 0 ? kBarrierOther : by - 1;
  if (no_op(count, groups))
    g_noop_barriers.fetch_add(1, kRelaxed);
  else
    end(self, cause);
  original<void(STDMETHODCALLTYPE*)(List*, UINT32, const D3D12_BARRIER_GROUP*)>(slot::kBarrier)(self, count, groups);
}

void STDMETHODCALLTYPE set_targets(List* self, UINT count, const D3D12_CPU_DESCRIPTOR_HANDLE* colour, BOOL one_range,
                                   const D3D12_CPU_DESCRIPTOR_HANDLE* depth) {
  std::array<usize, 9> targets{};
  for (usize i = 0; i < std::min<usize>(count, 8); ++i) {
    if (colour == nullptr) break;
    // `count` handles, or one handle starting a range of `count`.
    targets[i] = one_range ? colour->ptr + i : colour[i].ptr;
  }
  if (depth != nullptr) targets[8] = depth->ptr;
  with(self, [&targets](Pass& pass) {
    if (pass.targets == targets) {
      g_same_targets.fetch_add(1, kRelaxed);
    } else {
      pass.targets = targets;
      end_of(pass, kTargets);
    }
  });
  original<void(STDMETHODCALLTYPE*)(List*, UINT, const D3D12_CPU_DESCRIPTOR_HANDLE*, BOOL,
                                    const D3D12_CPU_DESCRIPTOR_HANDLE*)>(slot::kOMSetRenderTargets)(self, count, colour,
                                                                                                    one_range, depth);
}

void STDMETHODCALLTYPE clear_depth(List* self, D3D12_CPU_DESCRIPTOR_HANDLE view, D3D12_CLEAR_FLAGS flags, FLOAT depth,
                                   UINT8 stencil, UINT rects, const D3D12_RECT* rect) {
  clear(self, view.ptr);
  original<void(STDMETHODCALLTYPE*)(List*, D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_CLEAR_FLAGS, FLOAT, UINT8, UINT,
                                    const D3D12_RECT*)>(slot::kClearDepthStencilView)(self, view, flags, depth, stencil,
                                                                                      rects, rect);
}

void STDMETHODCALLTYPE clear_colour(List* self, D3D12_CPU_DESCRIPTOR_HANDLE view, const FLOAT* colour, UINT rects,
                                    const D3D12_RECT* rect) {
  clear(self, view.ptr);
  original<void(STDMETHODCALLTYPE*)(List*, D3D12_CPU_DESCRIPTOR_HANDLE, const FLOAT*, UINT, const D3D12_RECT*)>(
      slot::kClearRenderTargetView)(self, view, colour, rects, rect);
}

void STDMETHODCALLTYPE clear_uint(List* self, D3D12_GPU_DESCRIPTOR_HANDLE table, D3D12_CPU_DESCRIPTOR_HANDLE view,
                                  ID3D12Resource* resource, const UINT* values, UINT rects, const D3D12_RECT* rect) {
  end(self, kClearUav);
  original<void(STDMETHODCALLTYPE*)(List*, D3D12_GPU_DESCRIPTOR_HANDLE, D3D12_CPU_DESCRIPTOR_HANDLE, ID3D12Resource*,
                                    const UINT*, UINT, const D3D12_RECT*)>(slot::kClearUnorderedAccessViewUint)(
      self, table, view, resource, values, rects, rect);
}

void STDMETHODCALLTYPE clear_float(List* self, D3D12_GPU_DESCRIPTOR_HANDLE table, D3D12_CPU_DESCRIPTOR_HANDLE view,
                                   ID3D12Resource* resource, const FLOAT* values, UINT rects, const D3D12_RECT* rect) {
  end(self, kClearUav);
  original<void(STDMETHODCALLTYPE*)(List*, D3D12_GPU_DESCRIPTOR_HANDLE, D3D12_CPU_DESCRIPTOR_HANDLE, ID3D12Resource*,
                                    const FLOAT*, UINT, const D3D12_RECT*)>(slot::kClearUnorderedAccessViewFloat)(
      self, table, view, resource, values, rects, rect);
}

void STDMETHODCALLTYPE begin_query(List* self, ID3D12QueryHeap* heap, D3D12_QUERY_TYPE kind, UINT index) {
  suspend(self, kQuery);
  original<void(STDMETHODCALLTYPE*)(List*, ID3D12QueryHeap*, D3D12_QUERY_TYPE, UINT)>(slot::kBeginQuery)(self, heap,
                                                                                                         kind, index);
}

void STDMETHODCALLTYPE end_query(List* self, ID3D12QueryHeap* heap, D3D12_QUERY_TYPE kind, UINT index) {
  suspend(self, kQuery);
  original<void(STDMETHODCALLTYPE*)(List*, ID3D12QueryHeap*, D3D12_QUERY_TYPE, UINT)>(slot::kEndQuery)(self, heap, kind,
                                                                                                       index);
}

void STDMETHODCALLTYPE resolve_query(List* self, ID3D12QueryHeap* heap, D3D12_QUERY_TYPE kind, UINT first, UINT count,
                                     ID3D12Resource* to, UINT64 at) {
  suspend(self, kResolveQuery);
  original<void(STDMETHODCALLTYPE*)(List*, ID3D12QueryHeap*, D3D12_QUERY_TYPE, UINT, UINT, ID3D12Resource*, UINT64)>(
      slot::kResolveQueryData)(self, heap, kind, first, count, to, at);
}

void STDMETHODCALLTYPE write_immediate(List* self, UINT count, const D3D12_WRITEBUFFERIMMEDIATE_PARAMETER* writes,
                                       const D3D12_WRITEBUFFERIMMEDIATE_MODE* modes) {
  suspend(self, kWriteImmediate);
  original<void(STDMETHODCALLTYPE*)(List*, UINT, const D3D12_WRITEBUFFERIMMEDIATE_PARAMETER*,
                                    const D3D12_WRITEBUFFERIMMEDIATE_MODE*)>(slot::kWriteBufferImmediate)(
      self, count, writes, modes);
}

void STDMETHODCALLTYPE build(List* self, const D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC* desc, UINT infos,
                             const D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC* info) {
  suspend(self, kBuild);
  original<void(STDMETHODCALLTYPE*)(List*, const D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC*, UINT,
                                    const D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC*)>(
      slot::kBuildRaytracingAccelerationStructure)(self, desc, infos, info);
}

template <class F>
void* entry(F f) {
  return reinterpret_cast<void*>(f);
}

}  // namespace

void by(usize site) noexcept {
  usize cause = kBarrierOther;
  switch (site) {
    case kSiteTitle:
      cause = kTitle;
      break;
    case kSiteSync:
      cause = kSync;
      break;
    case kSiteClampAfter:
      cause = kWaitClampAfter;
      break;
    case kSiteCopyBefore:
      cause = kWaitCopyBefore;
      break;
    case kSiteCopyBetween:
      cause = kWaitCopyBetween;
      break;
    case kSiteCopyAfter:
      cause = kWaitCopyAfter;
      break;
    case kSiteDump:
      cause = kWaitDump;
      break;
    default:
      break;
  }
  t_by = cause + 1;
}

void signature(const void* sig, u32 kind) {
  const std::unique_lock guard(g_signatures_lock);
  g_signatures.emplace_back(reinterpret_cast<uptr>(sig), static_cast<i32>(kind));
}

void submitted(usize queue, u32 kind, std::span<const uptr> lists) {
  std::array<u64, 6> sum{1, 0, 0, 0, 0, 0};
  for (const uptr list : lists) {
    const auto said = with(reinterpret_cast<const void*>(list), [](Pass& pass) { return pass.said; });
    sum[1] += 1;
    if (said[0] == 0 && said[1] == 0 && said[2] == 0)
      sum[2] += 1;
    else if (said[0] == 0 && said[1] == 0)
      sum[3] += 1;
    sum[4] += said[0];
    sum[5] += said[1];
  }
  const std::lock_guard guard(g_counts_lock);
  auto it = std::find_if(g_submitted.begin(), g_submitted.end(),
                         [&](const auto& s) { return s.first == std::pair{queue, kind}; });
  if (it == g_submitted.end()) {
    g_submitted.push_back({{queue, kind}, {}});
    it = g_submitted.end() - 1;
  }
  for (usize i = 0; i < 6; ++i) it->second[i] += sum[i];
}

void watch(ID3D12GraphicsCommandList* list) {
  static std::mutex install;
  const uptr table = *reinterpret_cast<const uptr*>(list);
  const std::lock_guard one(install);
  const uptr watched = g_table.load(kRelaxed);
  if (watched == table || watched == kRefused) return;
  if (watched != 0) {
    static std::once_flag once;
    std::call_once(once, [&] {
      if (g_sink.load(kRelaxed) != nullptr)
        say("render passes: a host list with another method table, its calls are not counted");
      else
        LARP_LOG(Debug, kModule, "render passes: a host list with another method table, its calls are not counted",
                 log_arg("table", reinterpret_cast<const void*>(table)),
                 log_arg("watched", reinterpret_cast<const void*>(watched)));
    });
    return;
  }
  // The table must be the newest interface's too (it is one table in
  // vkd3d-proton), or the entries past the first interface are not there.
  ID3D12GraphicsCommandList7* l7 = nullptr;
  const bool same = SUCCEEDED(list->QueryInterface(IID_PPV_ARGS(&l7))) && l7 != nullptr &&
                    reinterpret_cast<void*>(l7) == reinterpret_cast<void*>(list);
  if (l7 != nullptr) l7->Release();
  if (!same) {
    say("render passes: the host list's newest interface is another object, they are not counted");
    g_table.store(kRefused, kRelaxed);
    return;
  }
  void** const entries = reinterpret_cast<void**>(table);
  std::copy_n(entries, slot::kWords, g_original.begin());
  DWORD old = 0;
  if (VirtualProtect(entries, slot::kWords * sizeof(void*), PAGE_READWRITE, &old) == 0) {
    say("render passes: the host list's method table cannot be written, they are not counted");
    g_table.store(kRefused, kRelaxed);
    return;
  }
  entries[slot::kBarrier] = entry(&barrier);
  entries[slot::kDispatchMesh] = entry(&dispatch_mesh);
  entries[slot::kBuildRaytracingAccelerationStructure] = entry(&build);
  entries[slot::kDispatchRays] = entry(&dispatch_rays);
  entries[slot::kWriteBufferImmediate] = entry(&write_immediate);
  entries[slot::kClose] = entry(&close);
  entries[slot::kReset] = entry(&reset);
  entries[slot::kDrawInstanced] = entry(&draw_instanced);
  entries[slot::kDrawIndexedInstanced] = entry(&draw_indexed);
  entries[slot::kDispatch] = entry(&dispatch);
  entries[slot::kCopyBufferRegion] = entry(&copy_buffer);
  entries[slot::kCopyTextureRegion] = entry(&copy_texture);
  entries[slot::kCopyResource] = entry(&copy_resource);
  entries[slot::kResolveSubresource] = entry(&resolve);
  entries[slot::kResourceBarrier] = entry(&resource_barrier);
  entries[slot::kOMSetRenderTargets] = entry(&set_targets);
  entries[slot::kClearDepthStencilView] = entry(&clear_depth);
  entries[slot::kClearRenderTargetView] = entry(&clear_colour);
  entries[slot::kClearUnorderedAccessViewUint] = entry(&clear_uint);
  entries[slot::kClearUnorderedAccessViewFloat] = entry(&clear_float);
  entries[slot::kBeginQuery] = entry(&begin_query);
  entries[slot::kEndQuery] = entry(&end_query);
  entries[slot::kResolveQueryData] = entry(&resolve_query);
  entries[slot::kExecuteIndirect] = entry(&execute_indirect);
  VirtualProtect(entries, slot::kWords * sizeof(void*), old, &old);
  g_table.store(table, kRelaxed);
  say(std::format("render passes: the host lists' calls are counted for the passes they end (method table {:#x})",
                  table));
}

void report(f64 frames) {
  const auto take = [frames](std::atomic<u64>& c) { return static_cast<f64>(c.exchange(0, kRelaxed)) / frames; };
  const f64 draws = take(g_draws), opened = take(g_opened), resumed = take(g_resumed);
  std::array<f64, 5> by_draws{};
  for (usize i = 0; i < 5; ++i) by_draws[i] = take(g_by_draws[i]);
  const f64 same_targets = take(g_same_targets), noop = take(g_noop_barriers), unknown = take(g_unknown_signatures);
  say(std::format(
      "  render passes on the host (vkd3d-proton's rules, from every call on a host list): {:.0f} draws in {:.0f} "
      "passes a frame, {:.1f} draws a pass; passes of 1 draw {:.0f}, of 2 to 3 {:.0f}, of 4 to 15 {:.0f}, of 16 to 63 "
      "{:.0f}, of 64 and more {:.0f}; begun again after a suspension {:.0f}; target sets naming the bound targets (no "
      "end) {:.0f}; no-op Barrier calls {:.0f}; indirect executions of a signature not ours {:.0f}",
      draws, opened, draws / std::max(opened, 1e-9), by_draws[0], by_draws[1], by_draws[2], by_draws[3], by_draws[4],
      resumed, same_targets, noop, unknown));
  std::string ended;
  for (usize cause = 0; cause < kCauses; ++cause) {
    const f64 e = take(g_ended[cause]), idle = take(g_idle[cause]);
    if (e + idle > 0.0) ended += std::format("; {} {:.0f} of {:.0f}", kCauseNames[cause], e, e + idle);
  }
  say(
      std::format("  passes ended a frame, by the call that ended them (of that many such calls, the others made with "
                  "no pass open){}",
                  ended));
  std::string suspended;
  for (usize kind = 0; kind < kSuspensions; ++kind) {
    const f64 n = take(g_suspended[kind]);
    if (n > 0.0) suspended += std::format("; {} {:.0f}", kSuspensionNames[kind], n);
  }
  say(std::format("  passes suspended a frame, by the call{}", suspended));

  std::vector<std::pair<std::tuple<i32, i32, i32, bool>, std::pair<u64, u64>>> transitions;
  std::vector<std::pair<std::tuple<u32, u32, u32>, u64>> groups;
  std::vector<std::pair<std::pair<usize, u32>, std::array<u64, 6>>> queues;
  {
    const std::lock_guard guard(g_counts_lock);
    transitions.assign(g_transitions.begin(), g_transitions.end());
    g_transitions.clear();
    groups.assign(g_groups.begin(), g_groups.end());
    g_groups.clear();
    queues = std::exchange(g_submitted, {});
  }
  std::stable_sort(transitions.begin(), transitions.end(),
                   [](const auto& a, const auto& b) { return a.second > b.second; });
  std::string text;
  for (usize i = 0; i < transitions.size() && i < 16; ++i) {
    const auto& [key, n] = transitions[i];
    const auto& [kind, before, after, buffer] = key;
    std::string what;
    switch (kind) {
      case 0:
        what = std::format("{} {:#x} to {:#x}", buffer ? "buffer" : "texture", static_cast<u32>(before),
                           static_cast<u32>(after));
        break;
      case 1:
        what = "aliasing";
        break;
      case 2:
        what = "unordered access";
        break;
      default:
        what = std::format("type {}", kind);
        break;
    }
    text += std::format("; {} {:.1f} ({:.1f})", what, static_cast<f64>(n.first) / frames,
                        static_cast<f64>(n.second) / frames);
  }
  if (!text.empty())
    say(std::format(
        "  the ResourceBarrier calls of ours a frame, by their first entry (of them ending a pass), most first{}",
        text));
  std::stable_sort(groups.begin(), groups.end(), [](const auto& a, const auto& b) { return a.second > b.second; });
  text.clear();
  for (usize i = 0; i < groups.size() && i < 16; ++i) {
    const auto& [xyz, n] = groups[i];
    const auto& [x, y, z] = xyz;
    text += std::format("; {}x{}x{} {:.1f}", x, y, z, static_cast<f64>(n) / frames);
  }
  if (!text.empty())
    say(std::format("  direct compute dispatches a frame, by their groups ({} sizes), most first{}", groups.size(),
                    text));
  std::stable_sort(queues.begin(), queues.end(), [](const auto& a, const auto& b) {
    return std::pair{a.first.second, a.first.first} < std::pair{b.first.second, b.first.first};
  });
  text.clear();
  for (const auto& [qk, n] : queues) {
    const auto& [queue, kind] = qk;
    std::string name;
    switch (kind) {
      case 0:
        name = "graphics";
        break;
      case 2:
        name = "compute";
        break;
      case 3:
        name = "copy";
        break;
      case ~u32{0}:
        name = "no queue";
        break;
      default:
        name = std::format("kind {}", kind);
        break;
    }
    const auto per = [frames](u64 v) { return static_cast<f64>(v) / frames; };
    text += std::format(
        "; {} {:#x}: {:.1f} submissions of {:.1f} host lists ({:.1f} with nothing counted recorded, {:.1f} with no "
        "draw or dispatch), {:.1f} draws, {:.1f} dispatches",
        name, queue, per(n[0]), per(n[1]), per(n[2]), per(n[3]), per(n[4]), per(n[5]));
  }
  if (!text.empty())
    say(std::format(
        "  the title's submissions a frame, by its queue (the graphics queue's run on the host's graphics queue, the "
        "compute queues' on its compute queue, but in a timing run, where every submission runs on the graphics queue "
        "and is waited for; a host list is a title list or its part between two waits; dispatches are compute and "
        "rays, direct and indirect){}",
        text));
}

namespace detail {

void set_line_sink(void (*sink)(std::string_view line)) noexcept { g_sink.store(sink, kRelaxed); }

}  // namespace detail

}  // namespace larp::gpu::passes
