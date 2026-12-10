// `refdiff gpu-resource-diag <n>` (refdiff-rs gpu_resource_diag: resource.rs
// and object.rs as they are, built with the diagnostics feature, in
// stand-ins of the modules they reach; its src/resource/driver.rs draws the
// same): title textures made committed (in the driver's allocator's memory
// above 40 bits), at addresses in the alias pool, outside it and above 40
// bits, placed in two heaps, and for placed views (with filler words); their
// host copies made on a WARP device (twins of depth textures with unordered
// access asked for or not), held by the driver or not; releases; the list
// write notes; describe_at at the addresses in use; host_made,
// host_copy_fed, title_written, the creation's name, brief and brief_of; the
// census with the title's memory committed or not and the placed textures'
// host copies referenced elsewhere or not; GPU addresses (the 40-bit
// warning: once for a texture, once for a buffer).
//
// The objects' addresses are said as `obj<k>` (the driver's count) and the
// heaps' memory as `heap<k>+<offset>` on both sides. The census's largest
// host copies come in the table's order (the objects' addresses) where their
// bytes tie: both sides sort them by their text, and say a tie the ten end
// inside by its count; its pool lists are sorted.
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_4.h>

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <tuple>
#include <vector>

#include "larp/gpu/regions.h"
#include "larp/gpu/resource.h"

using namespace larp;

namespace {

namespace rs = gpu::resource;
namespace ob = gpu::object;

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

// The title allocator's memory (committed resources): fixed, above 40 bits.
constexpr usize kArena = 0x200'0000'0000;
constexpr usize kArenaSize = usize{256} << 20;
// Title addresses: the alias pool's reservation, outside it, above 40 bits.
constexpr u64 kPool = 0x40'0000'0000;
constexpr u64 kPoolLen = 0x4000'0000;
constexpr u64 kOutside = 0x41'0000'0000;
constexpr u64 kHigh = 0x300'0000'0000;
constexpr u64 kSpan = 0x400'0000;
constexpr u32 kSlots = 8;
constexpr u64 kHandle = (u64{1} << 62) | 0x1234;
const ob::This kDevice = reinterpret_cast<ob::This>(uptr{0x10});
// Two heaps of 16 MiB, placed at 2 MiB slots.
constexpr u64 kHeapSize = u64{16} << 20;
constexpr u64 kHeapSlot = u64{2} << 20;
constexpr usize kBufferDesc = ~usize{0};

struct Desc {
  u32 dimension;
  u64 width;
  u32 height;
  u16 depth;
  u16 mips;
  u32 format;
  u32 flags;
  u32 samples;
};
constexpr std::array<Desc, 16> kDescs = {{
    {3, 64, 64, 1, 7, 28, 0, 1},
    {3, 128, 128, 1, 1, 28, 1, 1},
    {3, 256, 128, 1, 1, 10, 4, 1},
    {3, 128, 128, 1, 1, 40, 2, 1},
    {3, 1024, 512, 1, 2, 40, 6, 1},
    {3, 64, 64, 1, 1, 45, 6, 1},
    {3, 64, 64, 1, 1, 118, 6, 1},
    {3, 64, 64, 1, 1, 40, 6, 4},
    {3, 64, 64, 1, 1, 71, 1, 1},
    {3, 128, 128, 1, 1, 28, 1, 4},
    {4, 32, 32, 8, 3, 28, 0, 1},
    {3, 64, 64, 4, 1, 28, 0, 1},
    {3, 512, 512, 1, 1, 28, 0, 1},
    {3, 1024, 1024, 1, 1, 28, 1, 1},
    {3, 2048, 2048, 1, 1, 28, 0, 1},
    {3, 4096, 4096, 1, 1, 28, 0, 1},
}};
// The descriptions views are placed with (texture_at; kBufferDesc: a
// buffer's); host copies are made of the first only (so the census's
// every-16th sample of placed textures the title fills sees one size).
constexpr std::array<usize, 8> kPlaced = {0, 0, 0, 1, 10, 11, 2, kBufferDesc};
// Slots of views placed in memory, in the pool and outside it.
constexpr u32 kPlacedSlots = 24;
constexpr std::array<u32, 4> kFillers = {0, 0, 7, 0x55};

rs::Words words(usize d, u32 filler) {
  const Desc& e = kDescs[d];
  rs::Words k{};
  k[0] = e.dimension;
  k[1] = filler;
  k[4] = static_cast<u32>(e.width);
  k[5] = static_cast<u32>(e.width >> 32);
  k[6] = e.height;
  k[7] = u32{e.depth} | u32{e.mips} << 16;
  k[8] = e.format;
  k[9] = e.samples;
  k[12] = e.flags;
  k[13] = filler ^ (filler << 4);
  return k;
}

rs::Words buffer_words(u64 size) {
  rs::Words k{};
  k[0] = 1;
  k[4] = static_cast<u32>(size);
  k[5] = static_cast<u32>(size >> 32);
  k[6] = 1;
  k[7] = 1 | 1 << 16;
  k[9] = 1;
  k[11] = 1;
  return k;
}

// A placed view's description: words, or a buffer's with the same filler.
rs::Words placed_words(usize d, u32 filler) {
  if (d != kBufferDesc) return words(d, filler);
  rs::Words k = buffer_words(0x1'0000);
  k[1] = filler;
  k[13] = filler ^ (filler << 4);
  return k;
}

rs::ResourceDesc desc_of(const rs::Words& k) {
  rs::ResourceDesc d;
  std::memcpy(&d, k.data(), sizeof d);
  return d;
}

rs::ResourceDesc1 desc1_of(const rs::Words& k) {
  std::array<u32, 16> w{};
  std::memcpy(w.data(), k.data(), 13 * sizeof(u32));
  rs::ResourceDesc1 d;
  std::memcpy(&d, w.data(), sizeof d);
  return d;
}

// The state a texture of these flags is created in, and the layout.
std::pair<u32, u32> state_for(u32 flags) {
  if ((flags & 2) != 0) return {0x10, 4};
  if ((flags & 1) != 0) return {0x4, 2};
  return {0, 0};
}

// ---- The title's allocator: first fit in the arena ----

std::vector<std::pair<usize, usize>> g_free;
std::map<usize, usize> g_used;

void* arena_alloc(usize size, u64 attributes) {
  const usize align = std::max<usize>(usize{1} << ((attributes >> 24) & 0x1f), 0x1'0000);
  for (usize i = 0; i < g_free.size(); ++i) {
    const auto [s, e] = g_free[i];
    const usize at = (s + align - 1) / align * align;
    if (at + size <= e) {
      g_free.erase(g_free.begin() + static_cast<std::ptrdiff_t>(i));
      if (at > s) g_free.insert(g_free.begin() + static_cast<std::ptrdiff_t>(i), {s, at});
      if (at + size < e) {
        const usize j = at > s ? i + 1 : i;
        g_free.insert(g_free.begin() + static_cast<std::ptrdiff_t>(j), {at + size, e});
      }
      g_used[at] = size;
      return reinterpret_cast<void*>(at);
    }
  }
  return nullptr;
}

void arena_free(void* p, u64) {
  const usize at = reinterpret_cast<usize>(p);
  const auto it = g_used.find(at);
  if (it == g_used.end()) return;
  const usize size = it->second;
  g_used.erase(it);
  g_free.emplace_back(at, at + size);
  std::ranges::sort(g_free);
  std::vector<std::pair<usize, usize>> merged;
  for (const auto& [s, e] : g_free) {
    if (!merged.empty() && merged.back().second == s)
      merged.back().second = e;
    else
      merged.emplace_back(s, e);
  }
  g_free = std::move(merged);
}

// ---- The driver's registry: objects and heaps, for the lines ----

std::map<usize, u32> g_objects;
std::vector<std::tuple<usize, usize, u32>> g_heaps;
std::set<usize> g_host_wrote;
bool g_committed = true;
ID3D12Device* g_device = nullptr;
ID3D12Device10* g_device10 = nullptr;

bool is_hex(char c) { return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F'); }
bool is_alnum(char c) { return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z'); }

// `line` with every hex number that is an object of the driver's as `obj<k>`
// and every one inside a heap's memory as `heap<k>+<offset>`.
std::string rewrite(std::string_view line) {
  std::string out;
  usize i = 0;
  while (i < line.size()) {
    if (line[i] == '0' && i + 1 < line.size() && line[i + 1] == 'x' && (i == 0 || !is_alnum(line[i - 1]))) {
      usize j = i + 2;
      while (j < line.size() && is_hex(line[j])) ++j;
      if (j > i + 2) {
        const usize v = std::strtoull(std::string(line.substr(i + 2, j - i - 2)).c_str(), nullptr, 16);
        if (const auto it = g_objects.find(v); it != g_objects.end()) {
          out += std::format("obj{}", it->second);
          i = j;
          continue;
        }
        const auto heap = std::ranges::find_if(
            g_heaps, [&](const auto& h) { return std::get<0>(h) <= v && v < std::get<0>(h) + std::get<1>(h); });
        if (heap != g_heaps.end()) {
          out += std::format("heap{}+{:#x}", std::get<2>(*heap), v - std::get<0>(*heap));
          i = j;
          continue;
        }
      }
      out += line.substr(i, j - i);
      i = j;
      continue;
    }
    out += line[i];
    ++i;
  }
  return out;
}

void line(std::string_view s) { std::printf("%s\n", rewrite(s).c_str()); }

template <class... A>
void say(std::format_string<A...> f, A&&... a) {
  std::printf("%s\n", std::format(f, std::forward<A>(a)...).c_str());
}

bool warp_device() {
  const HMODULE dxgi = LoadLibraryExW(L"dxgi.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
  const HMODULE d3d12 = LoadLibraryExW(L"d3d12.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
  if (dxgi == nullptr || d3d12 == nullptr) return false;
  using MakeFactory = HRESULT(WINAPI*)(REFIID, void**);
  using Create = HRESULT(WINAPI*)(IUnknown*, D3D_FEATURE_LEVEL, REFIID, void**);
  const auto make_factory =
      reinterpret_cast<MakeFactory>(reinterpret_cast<void*>(GetProcAddress(dxgi, "CreateDXGIFactory1")));
  const auto create = reinterpret_cast<Create>(reinterpret_cast<void*>(GetProcAddress(d3d12, "D3D12CreateDevice")));
  if (make_factory == nullptr || create == nullptr) return false;
  IDXGIFactory4* factory = nullptr;
  if (FAILED(make_factory(__uuidof(IDXGIFactory4), reinterpret_cast<void**>(&factory)))) return false;
  IDXGIAdapter* warp = nullptr;
  const HRESULT found = factory->EnumWarpAdapter(__uuidof(IDXGIAdapter), reinterpret_cast<void**>(&warp));
  factory->Release();
  if (FAILED(found)) return false;
  const HRESULT made =
      create(warp, D3D_FEATURE_LEVEL_11_0, __uuidof(ID3D12Device), reinterpret_cast<void**>(&g_device));
  warp->Release();
  if (FAILED(made) || g_device == nullptr) return false;
  return SUCCEEDED(g_device->QueryInterface(__uuidof(ID3D12Device10), reinterpret_cast<void**>(&g_device10)));
}

// A committed resource of the WARP device's (null: refused).
ID3D12Resource* committed_of(const D3D12_RESOURCE_DESC& d, D3D12_RESOURCE_STATES state) {
  D3D12_HEAP_PROPERTIES heap{};
  heap.Type = D3D12_HEAP_TYPE_DEFAULT;
  ID3D12Resource* made = nullptr;
  if (FAILED(g_device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &d, state, nullptr,
                                               __uuidof(ID3D12Resource), reinterpret_cast<void**>(&made))))
    return nullptr;
  return made;
}

rs::ResourceHooks hooks() {
  rs::ResourceHooks h;
  h.host_device = [] { return g_device; };
  h.host_device10 = [] { return g_device10; };
  h.host_uav_buffer = [](u64 bytes) {
    D3D12_RESOURCE_DESC d{};
    d.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    d.Width = std::max<u64>(bytes, 1);
    d.Height = 1;
    d.DepthOrArraySize = 1;
    d.MipLevels = 1;
    d.SampleDesc.Count = 1;
    d.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    d.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    return committed_of(d, D3D12_RESOURCE_STATE_COMMON);
  };
  h.texheap_texture = [](const rs::ResourceDesc* desc, u32 state) {
    D3D12_RESOURCE_DESC d;
    std::memcpy(&d, desc, sizeof d);
    return committed_of(d, static_cast<D3D12_RESOURCE_STATES>(state));
  };
  h.texevents_object_made = [](ob::This, const std::shared_ptr<rs::HostTexture>& host) { host->feed(); };
  h.texevents_seen = [](ob::This resource) { return std::format("seen {:#x}", reinterpret_cast<uptr>(resource)); };
  h.texture_host_wrote = [](usize resource) { return g_host_wrote.contains(resource); };
  h.texture_committed = [](const u8*, usize) { return g_committed; };
  // A loaded handle: a 16x16 texture of the host's, resting in the common state.
  h.mips_object_asked = [](u64, const rs::Words&, u32) {
    D3D12_RESOURCE_DESC d{};
    d.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    d.Width = 16;
    d.Height = 16;
    d.DepthOrArraySize = 1;
    d.MipLevels = 1;
    d.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    d.SampleDesc.Count = 1;
    ID3D12Resource* t = committed_of(d, D3D12_RESOURCE_STATE_COMMON);
    return t == nullptr ? rs::AtHandle{rs::AtHandle::Refused} : rs::AtHandle{rs::AtHandle::Loaded, t, 0};
  };
  return h;
}

// ---- The driver's objects ----

enum class Kind : u8 { Committed, Address, Heap, Placed, Buffer };

struct Live {
  ob::This self;
  u32 id;
  Kind kind;
  usize d;
  u64 address;
};

template <class F>
F method(ob::This self, usize slot) {
  return reinterpret_cast<F>(self->table()[slot]);
}

// Releases the driver's reference; at the last, the object leaves the
// registry (its address may be another's next).
u32 release_ref(ob::This self) {
  const u32 left = method<u32 (*)(ob::This)>(self, 2)(self);
  if (left == 0) g_objects.erase(reinterpret_cast<usize>(self));
  return left;
}

u64 address_of(ob::This self) { return method<u64 (*)(ob::This)>(self, 11)(self); }

rs::ResourceDesc desc_of_object(ob::This self) {
  rs::ResourceDesc d{};
  method<void (*)(ob::This, rs::ResourceDesc*)>(self, 10)(self, &d);
  return d;
}

// Where a resource's memory starts (as resource.rs's data()), without its
// GPU address.
u64 data_of(ob::This self) {
  if (const auto t = rs::texture_memory(self)) return reinterpret_cast<u64>(t->first);
  if (const auto b = rs::buffer_bytes(self)) return reinterpret_cast<u64>(b->first);
  return 0;
}

std::string dname(usize d) { return d == kBufferDesc ? std::string("buffer") : std::to_string(d); }
std::string hr(ob::Hresult h) { return std::format("{:#x}", static_cast<u32>(h)); }
std::string some(std::optional<bool> v) { return v ? std::format("Some({})", *v) : std::string("None"); }
std::string some(std::optional<u64> v) { return v ? std::format("Some({})", *v) : std::string("None"); }
std::string tuple_text(const rs::Brief& b) {
  return std::format("({}, {}, {}, {}, {})", std::get<0>(b), std::get<1>(b), std::get<2>(b), std::get<3>(b),
                     std::get<4>(b));
}
template <class A>
std::string list(const A& a) {
  std::string s = "[";
  for (usize i = 0; i < a.size(); ++i) s += std::format("{}{}", i ? ", " : "", a[i]);
  return s + "]";
}

constexpr rs::HeapProperties kDefaultHeap = {1, 0, 0, 1, 1};

struct Driver {
  Mix m{0x5eed'0000'7e50ull};
  u32 next_id = 0;
  std::vector<Live> live;
  std::array<ob::This, 2> heaps{};
  std::vector<std::pair<u32, std::shared_ptr<rs::HostTexture>>> held;
  std::vector<u64> addresses;

  u32 enrol(ob::This self) {
    const u32 id = next_id++;
    g_objects[reinterpret_cast<usize>(self)] = id;
    return id;
  }

  void note(u64 address) {
    if (std::ranges::find(addresses, address) == addresses.end()) addresses.push_back(address);
  }

  std::optional<Live> committed(usize d) {
    const rs::Words k = words(d, 0);
    const rs::ResourceDesc desc = desc_of(k);
    const u32 state = state_for(desc.flags).first;
    ob::This out = nullptr;
    const ob::Hresult h =
        rs::create_committed(kDevice, &kDefaultHeap, 0, &desc, state, nullptr, &rs::kResourceIids[0], &out);
    if (out == nullptr) {
      say("  committed d{}: {}", d, hr(h));
      return std::nullopt;
    }
    const u32 id = enrol(out);
    const Live l{out, id, Kind::Committed, d, data_of(out)};
    line(std::format("  committed d{}: obj{} {}", d, id, hr(h)));
    return l;
  }

  std::optional<Live> at_address(usize d, u64 address) {
    const rs::Words k = d == kBufferDesc ? buffer_words(0x1'0000) : words(d, 0);
    const rs::ResourceDesc1 desc1 = desc1_of(k);
    const u32 layout = d == kBufferDesc ? 0 : state_for(kDescs[d].flags).second;
    ob::This out = nullptr;
    const ob::Hresult h = rs::create_at_address(kDevice, address, &desc1, layout, nullptr, &rs::kResourceIids[0], &out);
    if (out == nullptr) {
      say("  at {:#x} d{}: {}", address, dname(d), hr(h));
      return std::nullopt;
    }
    const u32 id = enrol(out);
    const Kind kind = d == kBufferDesc ? Kind::Buffer : Kind::Address;
    say("  at {:#x} d{}: obj{} {}", address, dname(d), id, hr(h));
    return Live{out, id, kind, d, address};
  }

  std::optional<Live> placed(usize heap, u64 slot, usize d) {
    const rs::Words k = d == kBufferDesc ? buffer_words(0x1'0000) : words(d, 0);
    const rs::ResourceDesc desc = desc_of(k);
    const u32 state = d == kBufferDesc ? 0 : state_for(kDescs[d].flags).first;
    ob::This out = nullptr;
    const ob::Hresult h =
        rs::create_placed(kDevice, heaps[heap], slot * kHeapSlot, &desc, state, nullptr, &rs::kResourceIids[0], &out);
    if (out == nullptr) {
      say("  placed heap{} slot{} d{}: {}", heap, slot, dname(d), hr(h));
      return std::nullopt;
    }
    const u32 id = enrol(out);
    const Kind kind = d == kBufferDesc ? Kind::Buffer : Kind::Heap;
    line(std::format("  placed heap{} slot{} d{}: obj{} {}", heap, slot, dname(d), id, hr(h)));
    return Live{out, id, kind, d, data_of(out)};
  }

  std::optional<Live> pick(bool textures_only) {
    std::vector<Live> candidates;
    for (const Live& l : live)
      if (!textures_only || l.kind != Kind::Buffer) candidates.push_back(l);
    if (candidates.empty()) return std::nullopt;
    const usize i = m.below(static_cast<u32>(candidates.size()));
    return candidates[i];
  }

  // A texture whose host copy may be made: none placed for views but the
  // first description's.
  std::optional<Live> pick_makeable() {
    std::vector<Live> candidates;
    for (const Live& l : live)
      if (l.kind != Kind::Buffer && (l.kind != Kind::Placed || l.d == 0)) candidates.push_back(l);
    if (candidates.empty()) return std::nullopt;
    const usize i = m.below(static_cast<u32>(candidates.size()));
    return candidates[i];
  }

  u64 title_address() {
    const u32 region = m.below(3);
    const u32 slot = m.below(kSlots);
    return std::array{kPool, kOutside, kHigh}[region] + u64{slot} * kSpan;
  }

  void census() {
    const bool committed = m.below(2) == 0;
    const bool referenced = m.below(2) == 0;
    g_committed = committed;
    std::vector<ID3D12Resource*> clones;
    if (referenced)
      for (const Live& l : live)
        if (l.kind == Kind::Placed)
          if (ID3D12Resource* t = rs::host_made(l.self)) {
            t->AddRef();
            clones.push_back(t);
          }
    const rs::Census c = rs::census();
    for (ID3D12Resource* t : clones) t->Release();
    say("  census committed={} referenced={}", committed, referenced);
    say("    counts {}", list(c.counts));
    say("    twins {}", list(c.twins));
    say("    unmade [{}, {}]", list(c.unmade[0]), list(c.unmade[1]));
    for (usize place = 0; place < c.by.size(); ++place)
      for (usize kind = 0; kind < c.by[place].size(); ++kind)
        for (usize size = 0; size < c.by[place][kind].size(); ++size) {
          const auto& cell = c.by[place][kind][size];
          if (cell[0] != 0 || cell[1] != 0)
            say("    by {} {} {}: {} {}", place, rs::kKinds[kind], rs::kSizes[size], cell[0], cell[1]);
        }
    // (Ties in bytes come in the table's order, the objects' addresses:
    // sorted by their text; where the ten end inside a tie, that tie is said
    // by its count.)
    std::vector<std::pair<u64, std::string>> largest;
    for (const auto& [b, s] : c.largest) largest.emplace_back(b, rewrite(s));
    std::ranges::sort(largest, [](const auto& a, const auto& b) {
      return a.first != b.first ? a.first > b.first : a.second < b.second;
    });
    const bool full = largest.size() == 10;
    const u64 last = largest.empty() ? 0 : largest.back().first;
    usize tied = 0;
    for (const auto& [b, s] : largest) {
      if (full && b == last)
        ++tied;
      else
        say("    largest {}: {}", b, s);
    }
    if (tied > 0) say("    largest {}: {} of the ten", last, tied);
    auto in_pool = c.in_pool;
    std::ranges::sort(in_pool);
    for (const auto& [s, e, b] : in_pool) say("    in pool {:#x}..{:#x} {}", s, e, b);
    auto pool_all = c.pool_all;
    std::ranges::sort(pool_all);
    for (const auto& [s, e, b, k] : pool_all) say("    pool all {:#x}..{:#x} {} {}", s, e, b, rs::kKinds[k]);
  }

  void info(const Live& l) {
    ID3D12Resource* const made = rs::host_made(l.self);
    const auto host = rs::host_copy_made(l.self);
    ID3D12Resource* const copy = host != nullptr ? host->texture : nullptr;
    const std::optional<bool> fed = rs::host_copy_fed(l.self);
    const std::optional<bool> title_written =
        host != nullptr ? std::optional<bool>(host->title_written()) : std::nullopt;
    const rs::ResourceDesc d = desc_of_object(l.self);
    const rs::Brief brief = rs::brief(d);
    rs::Words w;
    std::memcpy(w.data(), &d, sizeof w);
    w[1] = 0;
    w[13] = 0;
    const rs::Brief brief_of = rs::brief_of(w);
    const std::string_view name = l.kind == Kind::Buffer ? "a buffer" : rs::name(rs::creation(l.self));
    say("  info obj{}: made {} same {} fed {} title_written {} {} brief {} {}", l.id, made != nullptr, made == copy,
        some(fed), some(title_written), name, tuple_text(brief), tuple_text(brief_of));
  }
};

int cases(u64 n) {
  rs::detail::set_diagnostics(true);
  rs::detail::reset_diagnostics();
  rs::detail::set_line_sink([](std::string_view l) { line(l); });
  void* const arena =
      VirtualAlloc(reinterpret_cast<void*>(kArena), kArenaSize, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
  if (reinterpret_cast<usize>(arena) != kArena) {
    std::fprintf(stderr, "the arena's address is taken\n");
    return 1;
  }
  g_free = {{kArena, kArena + kArenaSize}};
  rs::detail::reset_allocator();
  rs::use_allocator(&arena_alloc, &arena_free);
  gpu::regions::detail::reset();
  gpu::regions::reserved(kPool, kPoolLen, 0x2040'2000, 0x23, 0x2404, false);
  if (!warp_device()) {
    std::fprintf(stderr, "no WARP device\n");
    return 1;
  }
  const rs::ResourceHooks before = rs::resource_hooks();
  rs::set_resource_hooks(hooks());

  Driver dr;
  // The 40-bit warning: an object at a loaded handle (none), a texture and a
  // buffer below 40 bits (none), then a committed texture and a buffer above
  // (one each; none after).
  say("setup");
  const Live handle = *dr.at_address(0, kHandle);
  say("  address {:#x}", address_of(handle.self));
  const Live low = *dr.at_address(0, kOutside);
  say("  address {:#x}", address_of(low.self));
  const Live first = *dr.committed(0);
  line(std::format("  address {:#x}", address_of(first.self)));
  const Live second = *dr.committed(1);
  line(std::format("  address {:#x}", address_of(second.self)));
  const Live low_buffer = *dr.at_address(kBufferDesc, kOutside + kSpan);
  say("  address {:#x}", address_of(low_buffer.self));
  const Live high_buffer = *dr.at_address(kBufferDesc, kHigh);
  say("  address {:#x}", address_of(high_buffer.self));
  const Live high = *dr.at_address(1, kHigh + kSpan);
  say("  address {:#x}", address_of(high.self));
  for (const Live& l : {handle, low, first, second, low_buffer, high_buffer, high})
    say("  release obj{}: {}", l.id, release_ref(l.self));
  // The heaps; their memory by a buffer placed at each one's start.
  for (usize i = 0; i < 2; ++i) {
    const rs::HeapDesc desc{kHeapSize, kDefaultHeap, 0, 0};
    ob::This heap = nullptr;
    const ob::Hresult h = rs::create_heap(kDevice, &desc, &rs::kHeapIids[0], &heap);
    if (heap == nullptr) {
      std::fprintf(stderr, "heap %s\n", hr(h).c_str());
      return 1;
    }
    dr.heaps[i] = heap;
    const Live b = *dr.placed(i, 0, kBufferDesc);
    const usize base = address_of(b.self);
    g_heaps.emplace_back(base, kHeapSize, static_cast<u32>(i));
    line(std::format("  heap{} at {:#x}", i, base));
    dr.live.push_back(b);
  }

  for (u64 c = 0; c < n; ++c) {
    u32 op = dr.m.below(16);
    // (At 32 live resources of the title's own, a creation is a release.)
    const bool creating = std::ranges::count_if(dr.live, [](const Live& l) { return l.kind != Kind::Placed; }) < 32;
    if (!creating && op <= 4) op = 9;
    say("case {} op {}", c, op);
    switch (op) {
      case 0:
      case 1: {
        const usize d = dr.m.below(13);
        if (const auto l = dr.committed(d)) {
          dr.note(l->address);
          dr.live.push_back(*l);
        }
        break;
      }
      case 2:
      case 3: {
        const usize d = dr.m.below(16);
        const u64 address = dr.title_address();
        const bool buffer = dr.m.below(8) == 0;
        if (const auto l = dr.at_address(buffer ? kBufferDesc : d, address)) {
          dr.note(address);
          dr.live.push_back(*l);
        }
        break;
      }
      case 4: {
        const usize heap = dr.m.below(2);
        const u64 slot = u64{dr.m.below(7)} + 1;
        const usize d = dr.m.below(12);
        if (const auto l = dr.placed(heap, slot, d)) {
          dr.note(l->address);
          dr.live.push_back(*l);
        }
        break;
      }
      case 5: {
        const u32 region = dr.m.below(2);
        const u32 slot = dr.m.below(kPlacedSlots);
        const u64 address = std::array{kPool, kOutside}[region] + u64{slot} * kSpan;
        const usize p = dr.m.below(static_cast<u32>(kPlaced.size()));
        const usize f = dr.m.below(static_cast<u32>(kFillers.size()));
        const rs::Words k = placed_words(kPlaced[p], kFillers[f]);
        if (const ob::This self = rs::texture_at(address, k)) {
          u32 id = 0;
          if (const auto it = g_objects.find(reinterpret_cast<usize>(self)); it != g_objects.end()) {
            id = it->second;
          } else {
            id = dr.enrol(self);
            dr.live.push_back(Live{self, id, Kind::Placed, kPlaced[p], address});
          }
          say("  texture_at {:#x} d{} filler {}: obj{} twins {}", address, dname(kPlaced[p]), kFillers[f], id,
              rs::placed_filler_twins());
          if (kPlaced[p] == 0 && dr.m.below(3) != 0) {
            const auto host = rs::host_copy(self);
            say("  host obj{}: {}", id, some(host != nullptr ? std::optional<u64>(host->bytes()) : std::nullopt));
          }
        } else {
          say("  texture_at {:#x} d{} filler {}: none twins {}", address, dname(kPlaced[p]), kFillers[f],
              rs::placed_filler_twins());
        }
        dr.note(address);
        break;
      }
      case 6:
      case 7: {
        if (const auto l = dr.pick_makeable()) {
          const rs::Made side = rs::host_side(l->self);
          const bool hold = dr.m.below(3) == 0;
          if (side) {
            const auto& t = side.twin;
            say("  host obj{}: {} bytes twin {} plane {} through {} hold {}", l->id, side.host->bytes(), t != nullptr,
                t != nullptr && t->plane != nullptr, t != nullptr && t->through != nullptr, hold);
            if (hold) dr.held.emplace_back(l->id, side.host);
          } else {
            say("  host obj{}: none", l->id);
          }
        }
        break;
      }
      case 8: {
        if (const auto l = dr.pick_makeable()) {
          const bool plane = dr.m.below(2) == 0;
          const bool t = plane ? rs::twin_plane_resource(l->self) != nullptr : rs::twin_resource(l->self) != nullptr;
          say("  twin obj{} plane {}: {}", l->id, plane, t);
        }
        break;
      }
      case 9: {
        // (The heaps' first buffers stay, and the textures for placed views.)
        std::vector<usize> candidates;
        for (usize i = 2; i < dr.live.size(); ++i)
          if (dr.live[i].kind != Kind::Placed) candidates.push_back(i);
        if (!candidates.empty()) {
          const usize i = candidates[dr.m.below(static_cast<u32>(candidates.size()))];
          const Live l = dr.live[i];
          dr.live.erase(dr.live.begin() + static_cast<std::ptrdiff_t>(i));
          g_host_wrote.erase(reinterpret_cast<usize>(l.self));
          say("  release obj{}: {}", l.id, release_ref(l.self));
        }
        break;
      }
      case 10: {
        if (!dr.held.empty()) {
          const usize i = dr.m.below(static_cast<u32>(dr.held.size()));
          switch (dr.m.below(4)) {
            case 0: {
              const u32 id = dr.held[i].first;
              dr.held.erase(dr.held.begin() + static_cast<std::ptrdiff_t>(i));
              say("  let go obj{}", id);
              break;
            }
            case 1:
              dr.held[i].second->note_list_write();
              say("  note obj{}", dr.held[i].first);
              break;
            default:
              say("  take obj{}: {}", dr.held[i].first, dr.held[i].second->take_list_write());
              break;
          }
        }
        break;
      }
      case 11: {
        u64 address = 0;
        if (dr.addresses.empty() || dr.m.below(6) == 0) {
          address = dr.title_address() + 0x100;
        } else {
          const usize i = dr.m.below(static_cast<u32>(dr.addresses.size()));
          address = dr.addresses[i];
        }
        std::optional<ob::This> viewed;
        if (dr.m.below(3) != 0)
          if (const auto l = dr.pick(false)) viewed = l->self;
        line(std::format("  describe {:#x}: {}", address, rs::describe_at(address, viewed)));
        break;
      }
      case 12: {
        if (const auto l = dr.pick(false)) dr.info(*l);
        break;
      }
      case 13:
        dr.census();
        break;
      case 14: {
        if (const auto l = dr.pick(true)) {
          const usize at = reinterpret_cast<usize>(l->self);
          const bool now = !g_host_wrote.contains(at);
          if (now)
            g_host_wrote.insert(at);
          else
            g_host_wrote.erase(at);
          say("  host wrote obj{}: {}", l->id, now);
        }
        break;
      }
      default: {
        if (const auto l = dr.pick(false)) line(std::format("  address obj{}: {:#x}", l->id, address_of(l->self)));
        break;
      }
    }
  }
  say("end");
  dr.census();
  say("  filler twins {}", rs::placed_filler_twins());
  dr.held.clear();
  for (const Live& l : std::exchange(dr.live, {}))
    if (l.kind != Kind::Placed) say("  release obj{}: {}", l.id, release_ref(l.self));
  for (const ob::This heap : dr.heaps) say("  release heap: {}", release_ref(heap));
  std::fflush(stdout);
  rs::set_resource_hooks(before);
  rs::detail::set_line_sink(nullptr);
  rs::detail::set_diagnostics(std::nullopt);
  return 0;
}

}  // namespace

int gpu_resource_diag_run(int argc, char** argv) {
  if (argc < 3 || std::strcmp(argv[1], "gpu-resource-diag") != 0) return -1;
  return cases(std::strtoull(argv[2], nullptr, 10));
}
