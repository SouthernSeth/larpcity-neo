// `refdiff gpu-passes <n>` (refdiff-rs gpu_passes: passes.rs on the same fakes,
// drawing the same cases): host lists that are fake COM objects, their method
// table stubs (QueryInterface gives the object itself), which `watch` patches
// as it would the host's; a fake resource answers GetDesc with its dimension.
// No device. First the slots patched (the Rust's from windows-rs's table
// layout), then per case: direct dispatches of a few group sizes and resource
// barriers of a few kinds, each size or kind a count of its own (the Rust
// orders them out of a hash map: no ties), and random calls of every kind
// `watch` counts, shuffled; then the report.
#include <d3d12.h>
#include <windows.h>

#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <string>
#include <utility>
#include <vector>

#include "larp/gpu/passes.h"

using namespace larp;

namespace {

namespace ps = gpu::passes;

struct Mix {
  u64 s;
  u64 next() {
    u64 z = (s += 0x9e37'79b9'7f4a'7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58'476d'1ce4'e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d0'49bb'1331'11ebull;
    return z ^ (z >> 31);
  }
  u32 below(u32 n) { return static_cast<u32>(next() % n); }
};

// ID3D12Resource's GetDesc slot (the Rust's from windows-rs's table layout).
constexpr usize kGetDesc = 10;
constexpr usize kResourceWords = 16;

struct Fake {
  void* const* vtbl;
  i32 dimension;
};

HRESULT STDMETHODCALLTYPE qi(void* self, REFIID, void** out) {
  *out = self;
  return S_OK;
}
ULONG STDMETHODCALLTYPE one(void*) { return 1; }
long STDMETHODCALLTYPE nop() { return 0; }
D3D12_RESOURCE_DESC* STDMETHODCALLTYPE get_desc(void* self, D3D12_RESOURCE_DESC* out) {
  *out = D3D12_RESOURCE_DESC{};
  out->Dimension = static_cast<D3D12_RESOURCE_DIMENSION>(static_cast<Fake*>(self)->dimension);
  return out;
}

void* const* table(usize words) {
  auto* t = new std::vector<void*>(words, reinterpret_cast<void*>(&nop));
  (*t)[0] = reinterpret_cast<void*>(&qi);
  (*t)[1] = reinterpret_cast<void*>(&one);
  (*t)[2] = reinterpret_cast<void*>(&one);
  if (words == kResourceWords) (*t)[kGetDesc] = reinterpret_cast<void*>(&get_desc);
  return t->data();
}

template <class T>
T* fake(void* const* vtbl, i32 dimension) {
  return reinterpret_cast<T*>(new Fake{vtbl, dimension});
}

struct Op {
  u32 kind;
  usize list;
  u32 a, b, c;
};

D3D12_CPU_DESCRIPTOR_HANDLE cpu(usize ptr) { return D3D12_CPU_DESCRIPTOR_HANDLE{ptr}; }

// A resource barrier: unordered access (0), a buffer's transition from 0x1 to
// 0x8 (1), a texture's from 0x4 to 0x80 (2), aliasing (3).
D3D12_RESOURCE_BARRIER resource_barrier(u32 key, ID3D12Resource* buf, ID3D12Resource* tex) {
  D3D12_RESOURCE_BARRIER b{};
  b.Flags = D3D12_RESOURCE_BARRIER_FLAG_NONE;
  switch (key) {
    case 0:
      b.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
      b.UAV.pResource = buf;
      break;
    case 1:
    case 2:
      b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
      b.Transition.pResource = key == 1 ? buf : tex;
      b.Transition.Subresource = 0;
      b.Transition.StateBefore = static_cast<D3D12_RESOURCE_STATES>(key == 1 ? 0x1 : 0x4);
      b.Transition.StateAfter = static_cast<D3D12_RESOURCE_STATES>(key == 1 ? 0x8 : 0x80);
      break;
    default:
      b.Type = D3D12_RESOURCE_BARRIER_TYPE_ALIASING;
      b.Aliasing.pResourceBefore = nullptr;
      b.Aliasing.pResourceAfter = tex;
      break;
  }
  return b;
}

// Barrier groups, variant `v`: none; a global entry not waiting; a global
// entry waiting; a texture group of no entries; a buffer entry not waiting;
// an empty buffer group and a global entry waiting.
void barrier(ID3D12GraphicsCommandList7* list, u32 v, ID3D12Resource* buf) {
  const auto global = [](D3D12_BARRIER_SYNC sync) {
    D3D12_GLOBAL_BARRIER g{};
    g.SyncBefore = sync;
    g.SyncAfter = D3D12_BARRIER_SYNC_ALL;
    return g;
  };
  const D3D12_GLOBAL_BARRIER none_g = global(D3D12_BARRIER_SYNC_NONE);
  const D3D12_GLOBAL_BARRIER all_g = global(D3D12_BARRIER_SYNC_ALL);
  D3D12_BUFFER_BARRIER buffer{};
  buffer.SyncBefore = D3D12_BARRIER_SYNC_NONE;
  buffer.SyncAfter = D3D12_BARRIER_SYNC_ALL;
  buffer.AccessBefore = D3D12_BARRIER_ACCESS_COMMON;
  buffer.AccessAfter = D3D12_BARRIER_ACCESS_COMMON;
  buffer.pResource = buf;
  buffer.Offset = 0;
  buffer.Size = ~u64{0};
  const auto g = [](D3D12_BARRIER_TYPE t, u32 n, const void* p) {
    D3D12_BARRIER_GROUP group{};
    group.Type = t;
    group.NumBarriers = n;
    group.pGlobalBarriers = static_cast<const D3D12_GLOBAL_BARRIER*>(p);
    return group;
  };
  std::vector<D3D12_BARRIER_GROUP> groups;
  switch (v) {
    case 0:
      break;
    case 1:
      groups.push_back(g(D3D12_BARRIER_TYPE_GLOBAL, 1, &none_g));
      break;
    case 2:
      groups.push_back(g(D3D12_BARRIER_TYPE_GLOBAL, 1, &all_g));
      break;
    case 3:
      groups.push_back(g(D3D12_BARRIER_TYPE_TEXTURE, 0, nullptr));
      break;
    case 4:
      groups.push_back(g(D3D12_BARRIER_TYPE_BUFFER, 1, &buffer));
      break;
    default:
      groups.push_back(g(D3D12_BARRIER_TYPE_BUFFER, 0, nullptr));
      groups.push_back(g(D3D12_BARRIER_TYPE_GLOBAL, 1, &all_g));
      break;
  }
  list->Barrier(static_cast<UINT32>(groups.size()), groups.data());
}

void line(std::string_view text) {
  std::string s(text);
  if (const usize at = s.find("(method table 0x"); at != std::string::npos) s = s.substr(0, at) + "(method table)";
  std::printf("%s\n", s.c_str());
}

int gpu_passes_cases(u64 n) {
  ps::detail::set_line_sink(&line);
  void* const* const list_table = table(ps::slot::kWords);
  void* const* const other_table = table(ps::slot::kWords);
  void* const* const res_table = table(kResourceWords);
  void* const* const obj_table = table(3);
  std::array<ID3D12GraphicsCommandList7*, 3> lists{};
  for (auto& l : lists) l = fake<ID3D12GraphicsCommandList7>(list_table, 0);
  auto* const other = fake<ID3D12GraphicsCommandList>(other_table, 0);
  auto* const buf = fake<ID3D12Resource>(res_table, D3D12_RESOURCE_DIMENSION_BUFFER);
  auto* const tex = fake<ID3D12Resource>(res_table, D3D12_RESOURCE_DIMENSION_TEXTURE2D);
  auto* const heap = fake<ID3D12QueryHeap>(obj_table, 0);
  auto* const alloc = fake<ID3D12CommandAllocator>(obj_table, 0);
  std::array<ID3D12CommandSignature*, 4> sigs{};
  for (auto& s : sigs) s = fake<ID3D12CommandSignature>(obj_table, 0);

  namespace sl = ps::slot;
  std::printf(
      "slots words %zu close %zu reset %zu draw %zu indexed %zu dispatch %zu copy_buffer %zu copy_texture %zu "
      "copy_resource %zu resolve %zu resource_barrier %zu targets %zu clear_depth %zu clear_colour %zu clear_uint %zu "
      "clear_float %zu begin_query %zu end_query %zu resolve_query %zu execute_indirect %zu write_immediate %zu build "
      "%zu rays %zu mesh %zu barrier %zu\n",
      sl::kWords, sl::kClose, sl::kReset, sl::kDrawInstanced, sl::kDrawIndexedInstanced, sl::kDispatch,
      sl::kCopyBufferRegion, sl::kCopyTextureRegion, sl::kCopyResource, sl::kResolveSubresource, sl::kResourceBarrier,
      sl::kOMSetRenderTargets, sl::kClearDepthStencilView, sl::kClearRenderTargetView,
      sl::kClearUnorderedAccessViewUint, sl::kClearUnorderedAccessViewFloat, sl::kBeginQuery, sl::kEndQuery,
      sl::kResolveQueryData, sl::kExecuteIndirect, sl::kWriteBufferImmediate, sl::kBuildRaytracingAccelerationStructure,
      sl::kDispatchRays, sl::kDispatchMesh, sl::kBarrier);
  std::printf("resource get_desc %zu\n", kGetDesc);

  ps::signature(sigs[0], D3D12_INDIRECT_ARGUMENT_TYPE_DRAW);
  ps::signature(sigs[1], D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH);
  ps::signature(sigs[2], D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH_RAYS);
  ps::watch(reinterpret_cast<ID3D12GraphicsCommandList*>(lists[0]));
  ps::watch(reinterpret_cast<ID3D12GraphicsCommandList*>(lists[1]));
  ps::watch(other);

  Mix m{9091};
  for (u64 c_ = 0; c_ < n; ++c_) {
    std::vector<Op> ops;
    const u32 kd = m.below(4);
    for (u32 i = 0; i < kd; ++i) {
      const u32 y = 1 + m.below(4);
      for (u32 k = 0; k <= i; ++k) {
        const usize list = m.below(3);
        ops.push_back({100, list, i + 1, y, 1});
      }
    }
    const u32 kt = m.below(5);
    for (u32 j = 0; j < kt; ++j)
      for (u32 k = 0; k <= j; ++k) {
        const usize list = m.below(3);
        ops.push_back({101, list, j, 0, 0});
      }
    const u32 r = 10 + m.below(50);
    for (u32 k = 0; k < r; ++k) {
      const u32 kind = m.below(24);
      const usize list = m.below(3);
      const u32 a = static_cast<u32>(m.next());
      const u32 b = static_cast<u32>(m.next());
      const u32 c = static_cast<u32>(m.next());
      ops.push_back({kind, list, a, b, c});
    }
    for (usize i = ops.size(); i-- > 1;) {
      const usize j = m.below(static_cast<u32>(i) + 1);
      std::swap(ops[i], ops[j]);
    }
    for (const Op& op : ops) {
      ID3D12GraphicsCommandList7* const l = lists[op.list];
      const u32 a = op.a, b = op.b, c = op.c;
      switch (op.kind) {
        case 0:
          l->DrawInstanced(3, 1, 0, 0);
          break;
        case 1:
          l->DrawIndexedInstanced(3, 1, 0, 0, 0);
          break;
        case 2:
          l->DispatchMesh(1, 1, 1);
          break;
        case 3: {
          const D3D12_DISPATCH_RAYS_DESC desc{};
          l->DispatchRays(&desc);
          break;
        }
        case 4:
          l->ExecuteIndirect(sigs[a % 4], 1, buf, 0, nullptr, 0);
          break;
        case 5:
          l->CopyBufferRegion(buf, 0, buf, 0, 16);
          break;
        case 6: {
          const D3D12_TEXTURE_COPY_LOCATION loc{};
          l->CopyTextureRegion(&loc, 0, 0, 0, &loc, nullptr);
          break;
        }
        case 7:
          l->CopyResource(tex, tex);
          break;
        case 8:
          l->ResolveSubresource(tex, 0, tex, 0, DXGI_FORMAT_R8G8B8A8_UNORM);
          break;
        case 9: {
          const u32 count = a % 4;
          const bool one_range = b % 2 == 1;
          const bool with_depth = (b >> 1) % 2 == 1;
          const usize base = 0x1000 * (1 + c % 3);
          const std::array<D3D12_CPU_DESCRIPTOR_HANDLE, 3> handles = {cpu(base), cpu(base + 0x20), cpu(base + 0x40)};
          const D3D12_CPU_DESCRIPTOR_HANDLE depth = cpu(0x9000 + ((c >> 2) % 2) * 0x20);
          l->OMSetRenderTargets(count, count == 0 ? nullptr : handles.data(), one_range ? TRUE : FALSE,
                                with_depth ? &depth : nullptr);
          break;
        }
        case 10:
          l->ClearDepthStencilView(cpu(std::array<usize, 4>{0x9000, 0x9020, 0x1000, 0x5000}[a % 4]),
                                   D3D12_CLEAR_FLAG_DEPTH, 1.0f, 0, 0, nullptr);
          break;
        case 11: {
          const FLOAT colour[4] = {};
          l->ClearRenderTargetView(cpu(std::array<usize, 5>{0x1000, 0x1020, 0x2000, 0x2001, 0x5000}[a % 5]), colour, 0,
                                   nullptr);
          break;
        }
        case 12: {
          const UINT values[4] = {};
          l->ClearUnorderedAccessViewUint(D3D12_GPU_DESCRIPTOR_HANDLE{0}, cpu(0x7000), buf, values, 0, nullptr);
          break;
        }
        case 13: {
          const FLOAT values[4] = {};
          l->ClearUnorderedAccessViewFloat(D3D12_GPU_DESCRIPTOR_HANDLE{0}, cpu(0x7000), buf, values, 0, nullptr);
          break;
        }
        case 14:
          l->BeginQuery(heap, D3D12_QUERY_TYPE_OCCLUSION, 0);
          break;
        case 15:
          l->EndQuery(heap, D3D12_QUERY_TYPE_OCCLUSION, 0);
          break;
        case 16:
          l->ResolveQueryData(heap, D3D12_QUERY_TYPE_OCCLUSION, 0, 1, buf, 0);
          break;
        case 17: {
          const D3D12_WRITEBUFFERIMMEDIATE_PARAMETER p{0, 0};
          l->WriteBufferImmediate(1, &p, nullptr);
          break;
        }
        case 18: {
          const D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC desc{};
          l->BuildRaytracingAccelerationStructure(&desc, 0, nullptr);
          break;
        }
        case 19:
          barrier(l, a % 6, buf);
          break;
        case 20:
          ps::by(std::array<usize, 8>{15, 16, 17, 18, 19, 20, 24, 3}[a % 8]);
          if (b % 2 == 0) {
            barrier(l, 2, buf);
          } else {
            const D3D12_RESOURCE_BARRIER rb = resource_barrier(0, buf, tex);
            l->ResourceBarrier(1, &rb);
          }
          break;
        case 21:
          l->Close();
          break;
        case 22:
          l->Reset(alloc, nullptr);
          break;
        case 23: {
          const usize queue = std::array<usize, 2>{0x1000, 0x2000}[a % 2];
          const u32 kind = std::array<u32, 5>{0, 2, 3, ~u32{0}, 7}[b % 5];
          std::vector<uptr> picked;
          for (usize i = 0; i < 3; ++i)
            if (((c % 8) >> i) & 1) picked.push_back(reinterpret_cast<uptr>(lists[i]));
          ps::submitted(queue, kind, picked);
          break;
        }
        case 100:
          l->Dispatch(a, b, c);
          break;
        default: {
          const D3D12_RESOURCE_BARRIER rb = resource_barrier(a, buf, tex);
          l->ResourceBarrier(1, &rb);
          break;
        }
      }
    }
    const f64 frames = std::array<f64, 4>{1.0, 2.0, 4.0, 0.5}[m.below(4)];
    std::printf("case %llu frames %s\n", static_cast<unsigned long long>(c_), std::format("{}", frames).c_str());
    ps::report(frames);
  }
  ps::detail::set_line_sink(nullptr);
  return 0;
}

}  // namespace

// The modes of this file; -1 where `argv[1]` is none of them.
int gpu_passes_run(int argc, char** argv) {
  if (argc < 3) return -1;
  if (std::strcmp(argv[1], "gpu-passes") == 0) return gpu_passes_cases(std::strtoull(argv[2], nullptr, 10));
  return -1;
}
