// `refdiff gpu-texevents-diag <n>` (refdiff-rs gpu_texevents_diag: texevents.rs
// as it is, built with its diagnostics feature, in stand-ins of the modules it
// reads; its src/texevents/driver.rs draws the same): views placed in the
// driver's title memory (ten descriptions, twenty places and their middles,
// several first levels), records of slots made, held and freed, mip handles'
// textures exchanged and sent, drains and finished submissions, lingering
// slots, releases, writes of ours, pages not there and bytes changed with no
// event, stage binds' picks, the mip counts' detours over the driver's title
// globals, counts added as they come, and the report. The host is a WARP
// device on both sides; the texture thread is held at its start, so the
// drains read every upload. texlevels' calls are printed, the return chains
// are the driver's count. The report's times and the bytes of the host
// textures alive (the device's) are said as `T` and `-` on both sides.
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_4.h>

#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <memory>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include "larp/gpu/descriptor.h"
#include "larp/gpu/resource.h"
#include "larp/gpu/texevents.h"

using namespace larp;

namespace {

namespace tx = gpu::texevents;
namespace td = gpu::texevents::detail;
namespace ts = gpu::texevents::stats;
namespace rs = gpu::resource;
namespace ds = gpu::descriptor;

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

struct Desc {
  u32 dimension;
  u64 width;
  u32 height;
  u16 depth;
  u16 mips;
  u32 format;
  u32 layout;
};
constexpr std::array<Desc, 10> kDescs = {{
    {3, 64, 64, 1, 7, 28, 0},
    {3, 128, 128, 1, 8, 28, 0},
    {3, 256, 256, 1, 9, 28, 0},
    {3, 128, 64, 1, 8, 61, 0},
    {3, 64, 48, 1, 7, 28, 0},
    {3, 128, 128, 1, 8, 28, 0x100 | 27},
    {3, 64, 64, 1, 7, 999, 0},
    {3, 64, 64, 1, 7, 10, 1},
    {4, 32, 32, 8, 4, 28, 0},
    {3, 64, 64, 4, 7, 28, 0},
}};
constexpr u32 kPlaces = 20;
constexpr u64 kSpan = 0x8'0000;
constexpr u32 kHandles = 4;
constexpr u32 kSlots = 12;
constexpr std::array<f64, 4> kFrames = {1.0, 2.0, 4.0, 0.5};
constexpr std::array<f32, 3> kClamps = {0.0f, 1.0f, 2.5f};

// The driver's title memory: one region at kBase, its 4 KiB pages there or
// not; the frame, the submissions, the return chains.
constexpr u64 kBase = 0x10'0000'0000;
constexpr usize kSize = usize{16} << 20;
std::vector<u8> g_memory;
std::vector<bool> g_pages;
u64 g_frame = 0, g_started = 0, g_finished = 0, g_chain = 0;
ID3D12Device* g_device = nullptr;

std::optional<usize> offset_of(u64 at, usize len) {
  if (at < kBase) return std::nullopt;
  const u64 o = at - kBase;
  if (o + len > kSize) return std::nullopt;
  return static_cast<usize>(o);
}

u64 there(u64 at, usize len) {
  const auto o = offset_of(at, len);
  if (!o) return 0;
  u64 n = 0;
  usize p = *o;
  while (p < *o + len) {
    const usize end = std::min((p / 4096 + 1) * 4096, *o + len);
    if (g_pages[p / 4096]) n += end - p;
    p = end;
  }
  return n;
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
  return SUCCEEDED(made) && g_device != nullptr;
}

bool upload_buffer(u64 bytes, ID3D12Resource** buffer, u8** data) {
  D3D12_HEAP_PROPERTIES heap{};
  heap.Type = D3D12_HEAP_TYPE_UPLOAD;
  D3D12_RESOURCE_DESC d{};
  d.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
  d.Width = bytes;
  d.Height = 1;
  d.DepthOrArraySize = 1;
  d.MipLevels = 1;
  d.SampleDesc.Count = 1;
  d.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
  ID3D12Resource* made = nullptr;
  if (FAILED(g_device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &d, D3D12_RESOURCE_STATE_GENERIC_READ,
                                               nullptr, __uuidof(ID3D12Resource), reinterpret_cast<void**>(&made))))
    return false;
  void* at = nullptr;
  if (FAILED(made->Map(0, nullptr, &at))) {
    made->Release();
    return false;
  }
  *buffer = made;
  *data = static_cast<u8*>(at);
  return true;
}

rs::Words key_of(usize d, u32 filler) {
  const Desc& s = kDescs[d];
  rs::Words k{};
  k[0] = s.dimension;
  k[1] = filler;
  k[4] = static_cast<u32>(s.width);
  k[5] = static_cast<u32>(s.width >> 32);
  k[6] = s.height;
  k[7] = u32{s.depth} | u32{s.mips} << 16;
  k[8] = s.format;
  k[9] = 1;
  k[11] = s.layout;
  k[13] = filler ^ 0x55;
  return k;
}

// A view: (description, address, first level, count, clamp).
struct V {
  usize d = 0;
  u64 address = 0;
  u32 first = 0;
  u32 count = 0;
  f32 clamp = 0;
};

ds::View view_of(const V& v, u32 filler) {
  const Desc& s = kDescs[v.d];
  ds::Placed p;
  p.resource = key_of(v.d, filler);
  auto& w = p.desc;
  w[0] = s.format;
  usize clamp_at = 7;
  if (s.dimension == 4) {
    w[1] = 8;
    clamp_at = 6;
  } else if (s.depth > 1) {
    w[1] = 5;
    w[6] = 0;
    w[7] = s.depth;
    clamp_at = 9;
  } else {
    w[1] = 4;
  }
  w[4] = v.first;
  w[5] = v.count;
  std::memcpy(&w[clamp_at], &v.clamp, 4);
  w[10] = static_cast<u32>(v.address);
  w[11] = static_cast<u32>(v.address >> 32);
  return p;
}

u64 place(u32 p, bool middle) { return kBase + u64{p} * kSpan + (middle ? kSpan / 2 : 0); }
u64 handle(u32 i) { return (u64{1} << 62) | (0x100 + u64{i}); }
u64 slot(u32 i) { return 0x9000'0000 + u64{i} * 0x20; }

const char* miss_name(tx::Miss m) {
  switch (m) {
    case tx::Miss::NoEntry:
      return "no-entry";
    case tx::Miss::Other:
      return "other";
    case tx::Miss::NoMemory:
      return "no-memory";
    case tx::Miss::Creation:
      break;
  }
  return "creation";
}

std::string found_text(const tx::Found& f) {
  if (!f.ok()) return std::format("miss {}", miss_name(f.miss));
  const auto& w = f.words;
  return std::format("ok {} {:x} {:x} {:x}/{:x}/{:x}", f.hosted->ready(), w[4], w[5], w[6], w[7], w[9]);
}

std::string option_text(std::optional<bool> v) { return v ? std::format("Some({})", *v) : std::string("None"); }

// The report's lines as both programs print them: the times (a figure before
// " ms") and the host textures' bytes alive (the device's) said as `T` and `-`.
void line(std::string_view text) {
  std::string out;
  std::string_view rest = text;
  for (usize i = rest.find(" ms"); i != std::string_view::npos; i = rest.find(" ms")) {
    const std::string_view head = rest.substr(0, i);
    usize start = head.size();
    while (start > 0 && ((head[start - 1] >= '0' && head[start - 1] <= '9') || head[start - 1] == '.')) --start;
    out.append(head.substr(0, start));
    if (start < head.size()) out += 'T';
    out += " ms";
    rest = rest.substr(i + 3);
  }
  out.append(rest);
  constexpr std::string_view open = "host textures alive (";
  const usize a = out.find(open), b = out.find(" uploads waiting");
  if (a != std::string::npos && b != std::string::npos) {
    const usize from = a + open.size();
    const usize c = std::string_view(out).substr(from, b - from).rfind("), ");
    if (c != std::string_view::npos) out.replace(from, c, "-");
  }
  std::printf("%s\n", out.c_str());
}

template <typename T>
void put(usize at, T v) {
  std::memcpy(reinterpret_cast<void*>(at), &v, sizeof v);
}

V pick(Mix& m, const std::vector<V>& history) {
  if (!history.empty() && m.below(4) != 0) {
    const usize k = m.below(static_cast<u32>(history.size()));
    V v = history[k];
    switch (m.below(6)) {
      case 0:
        v.first = m.below(std::min<u32>(kDescs[v.d].mips, 4));
        break;
      case 1:
        v.address = place(m.below(kPlaces), false);
        break;
      case 2:
        v.address = handle(m.below(kHandles));
        break;
      default:
        break;
    }
    return v;
  }
  const usize d = m.below(static_cast<u32>(kDescs.size()));
  const u32 p = m.below(kPlaces);
  const u32 first = m.below(std::min<u32>(kDescs[d].mips, 4));
  return V{d, place(p, false), first, ~u32{0}, 0.0f};
}

void hold_once(u32 s, u64 key, const V& v, bool for_draw, bool made) {
  const ds::View view = view_of(v, 2);
  tx::Hold decided = tx::hold(slot(s), key, view, for_draw);
  if (decided.keep) {
    std::printf("  hold %u %llu d%zu %s %u: keep\n", s, static_cast<unsigned long long>(key), v.d,
                std::format("{:#x}", v.address).c_str(), v.first);
    return;
  }
  const std::string mk = decided.making
                             ? std::format("{} {}", decided.making->showed, option_text(decided.making->early))
                             : std::string("none");
  decided.found.take();
  const std::string f = found_text(decided.found);
  std::printf("  hold %u %llu d%zu %s %u: make %s %s\n", s, static_cast<unsigned long long>(key), v.d,
              std::format("{:#x}", v.address).c_str(), v.first, mk.c_str(), f.c_str());
  if (decided.making) {
    if (made)
      tx::slot_made(*decided.making);
    else
      tx::unshown(slot(s));
  }
}

int cases(u64 n) {
  if (!warp_device()) {
    std::printf("no WARP device\n");
    return 1;
  }
  g_memory.assign(kSize, 0);
  g_pages.assign(kSize / 4096, true);
  for (usize i = 0; i < kSize; ++i) g_memory[i] = static_cast<u8>((i * 31) ^ (i >> 8));

  rs::ResourceHooks resource;
  resource.host_device = [] { return g_device; };
  // (texheap's place: a committed texture of its own; one 48 rows high is
  // refused.)
  resource.texheap_texture = [](const rs::ResourceDesc* desc, u32 state) -> ID3D12Resource* {
    if (desc->height == 48) return nullptr;
    D3D12_HEAP_PROPERTIES heap{};
    heap.Type = D3D12_HEAP_TYPE_DEFAULT;
    ID3D12Resource* made = nullptr;
    const HRESULT hr = g_device->CreateCommittedResource(
        &heap, D3D12_HEAP_FLAG_NONE, reinterpret_cast<const D3D12_RESOURCE_DESC*>(desc),
        static_cast<D3D12_RESOURCE_STATES>(state), nullptr, __uuidof(ID3D12Resource), reinterpret_cast<void**>(&made));
    return SUCCEEDED(hr) ? made : nullptr;
  };
  rs::set_resource_hooks(resource);
  tx::TexeventsHooks hooks;
  hooks.host_device = [] { return g_device; };
  hooks.host_retire = [](ID3D12Resource* texture) { texture->Release(); };
  hooks.host_finished = [] { return g_finished; };
  hooks.host_started = [] { return g_started; };
  hooks.host_upload_buffer = &upload_buffer;
  // The texture thread: held here, so the drains read every upload.
  hooks.host_frame_thread = [] {
    for (;;) std::this_thread::sleep_for(std::chrono::hours(1));
  };
  hooks.host_read_title = [](const u8* from, u8* to, usize len) {
    const u64 at = reinterpret_cast<u64>(from);
    if (there(at, len) != len) return false;
    const auto o = offset_of(at, len);
    if (!o) return false;
    std::memcpy(to, g_memory.data() + *o, len);
    return true;
  };
  hooks.host_copy_mapped = [](u8* to, const u8* from, usize len) {
    const auto o = offset_of(reinterpret_cast<u64>(from), len);
    if (!o) return;
    for (usize i = 0; i < len; ++i)
      if (g_pages[(*o + i) / 4096]) to[i] = g_memory[*o + i];
  };
  hooks.frame_current = [] { return g_frame; };
  hooks.texture_mapped_bytes = [](const u8* at, usize len) { return there(reinterpret_cast<u64>(at), len); };
  hooks.writers_title_chain = [] {
    const u64 k = g_chain++;
    std::array<u64, 6> chain{};
    for (usize i = 0; i < static_cast<usize>(k % 4); ++i) chain[i] = 0x1'4000'0000 + k * 0x100 + i;
    return chain;
  };
  hooks.texlevels_bound = [](usize kind, bool clamped, const tx::LevelsTex& t, u32 first, u32 end, u32 held,
                             u32 present) {
    std::printf("%s\n", std::format("  texlevels bound {} {} {:#x} {} {}x{}x{} {} {} {} {}-{} {} {}", kind, clamped,
                                    t.address, t.bytes, t.width, t.height, t.slices, t.mips, t.format, t.registry,
                                    first, end, held, present)
                            .c_str());
  };
  hooks.texlevels_exposed = [](usize showed, bool held, std::optional<bool> moved, u8 before, bool in_flight,
                               const std::function<std::string()>& name) {
    std::printf("%s\n", std::format("  texlevels exposed {} {} {} {} {} {}", showed, held, option_text(moved),
                                    u32{before}, in_flight, name())
                            .c_str());
  };
  hooks.texlevels_in_flight = [](u64 h, u64 before) { return ((h ^ before) & 1) == 1; };
  hooks.texlevels_report = [](f64 frames) {
    std::printf("%s\n", std::format("  texlevels report {}", frames).c_str());
  };
  tx::set_texevents_hooks(hooks);
  td::set_diagnostics(true);
  td::set_line_sink(&line);

  // The mip counts' world: globals, 8 slots of 16 bytes, 8 textures of 0x48.
  std::vector<u64> globals(64, 0);
  std::vector<u8> slots(16 * 8, 0), textures(0x48 * 8, 0), texinfo(16, 0), job(0x100, 0), classes(56 * 4, 0);
  const usize g = reinterpret_cast<usize>(globals.data());
  put(g, reinterpret_cast<usize>(slots.data()));
  for (usize i = 0; i < 8; ++i) {
    const usize t = reinterpret_cast<usize>(textures.data()) + 0x48 * i;
    put(reinterpret_cast<usize>(slots.data()) + 16 * i, t);
    put(t + 0x38, static_cast<u16>(64u << (i % 3)));
    put(t + 0x3A, static_cast<u16>(32u << (i % 2)));
    put(t + 0x3F, static_cast<u8>(70 + i));
    put(t + 0x42, static_cast<u8>(5 + i % 4));
  }
  tx::mips::Globals at;
  at.slots = g;
  at.classes = reinterpret_cast<usize>(classes.data());
  at.limits = g + 8 * 2;
  at.starved = g + 8 * 4;
  at.pressure = g + 8 * 5;
  at.reserve = g + 8 * 6;
  at.used = g + 8 * 7;
  at.budget = g + 8 * 8;
  at.step = g + 8 * 9;
  at.view = g + 8 * 10;
  at.scales = g + 8 * 12;
  at.mip_bias = g + 8 * 14;
  at.motion = g + 8 * 16;
  put(at.limits, 3u);
  put(at.limits + 4, 40u);
  put(at.limits + 8, 100u);
  put(at.reserve, u64{48} << 20);
  put(at.used, u64{700} << 20);
  put(at.budget, u64{1024} << 20);
  put(at.view, 1.2f);
  put(at.view + 4, 1.777f);
  put(at.view + 8, 1920u);
  put(at.scales, 0.5f);
  put(at.scales + 4, 0.25f);
  put(at.scales + 8, 1.0f);
  put(at.scales + 12, 1.0f);
  put(at.mip_bias, -0.5f);
  put(at.motion + 0x30, 12.5f);
  bool hooked = false;

  Mix m{0x7e7e'0001};
  std::vector<V> history;
  std::vector<std::optional<std::pair<u64, V>>> records(kSlots);
  std::vector<u64> written(kSlots, 0);
  std::vector<std::pair<u64, std::shared_ptr<tx::Hosted>>> unsent;
  std::vector<std::shared_ptr<tx::Hosted>> extra;
  const auto hx = [](u64 v) { return std::format("{:#x}", v); };
  for (u64 c = 0; c < n; ++c) {
    std::printf("case %llu\n", static_cast<unsigned long long>(c));
    const u32 ops = 4 + m.below(10);
    for (u32 o = 0; o < ops; ++o) {
      const u32 op = m.below(32);
      if (op <= 5) {
        const bool again = !history.empty() && m.below(3) == 0;
        V v;
        u32 filler = 0;
        bool zero = false;
        if (again) {
          // A view placed before, again (at another first level).
          const usize k = m.below(static_cast<u32>(history.size()));
          v = history[k];
          v.first = m.below(std::min<u32>(kDescs[v.d].mips, 4));
          filler = m.below(4);
        } else {
          const usize d = m.below(static_cast<u32>(kDescs.size()));
          const u32 p = m.below(kPlaces);
          const bool middle = m.below(6) == 0;
          const u32 mips = kDescs[d].mips;
          const u32 first = m.below(std::min<u32>(mips, 4));
          u32 count = ~u32{0};
          if (m.below(3) == 0) count = 1 + m.below(3);
          const f32 clamp = kClamps[m.below(3)];
          filler = m.below(4);
          v = V{d, place(p, middle), first, count, clamp};
          zero = m.below(20) == 0;
          if (zero) v.address = 0;
        }
        std::printf("  placed d%zu at %s first %u\n", v.d, hx(v.address).c_str(), v.first);
        tx::placed(view_of(v, filler));
        if (!zero) {
          history.push_back(v);
          if (history.size() > 40) history.erase(history.begin());
        }
        if (m.below(2) == 0) {
          const u32 s = m.below(kSlots);
          const u64 key = u64{m.below(5)} + 1;
          tx::slot_writing(slot(s), key);
          tx::slot_written(slot(s));
          written[s] = key;
          records[s] = std::pair{key, v};
          std::printf("  record %llu at slot %u\n", static_cast<unsigned long long>(key), s);
        }
      } else if (op <= 7) {
        const V v = pick(m, history);
        const u32 filler = m.below(4);
        std::printf("  lookup %s\n", found_text(tx::lookup(view_of(v, filler))).c_str());
        std::printf("  peek %s\n", option_text(tx::peek_ready(view_of(v, filler))).c_str());
      } else if (op <= 12) {
        const u32 s = m.below(kSlots);
        const u32 how = m.below(6);
        V v;
        // The record again, at another first level, or at another place.
        if (records[s] && how == 0) {
          v = records[s]->second;
        } else if (records[s] && how == 1) {
          // A swap-in: the view placed again at another first level, then
          // the slot's record.
          v = records[s]->second;
          v.first = m.below(std::min<u32>(kDescs[v.d].mips, 4));
          std::printf("  placed d%zu at %s first %u\n", v.d, hx(v.address).c_str(), v.first);
          tx::placed(view_of(v, 3));
        } else if (records[s] && how == 2) {
          // Another place with a view of the same description.
          v = records[s]->second;
          std::vector<u64> same;
          for (const V& h : history)
            if (h.d == v.d && h.address != v.address) same.push_back(h.address);
          if (same.empty())
            v.address = place(m.below(kPlaces), false);
          else
            v.address = same[m.below(static_cast<u32>(same.size()))];
        } else {
          v = pick(m, history);
        }
        u64 key = 0;
        if (m.below(3) != 0)
          key = written[s];
        else
          key = u64{m.below(5)} + 1;
        const bool for_draw = m.below(2) == 0;
        const bool made = m.below(5) != 0;
        hold_once(s, key, v, for_draw, made);
        records[s] = std::pair{key, v};
      } else if (op <= 14) {
        const u64 number = g_started + 1;
        const std::vector<u64> due_now = tx::due();
        std::optional<tx::Drained> t = tx::take();
        if (!t) {
          std::printf("  drain %llu: nothing\n", static_cast<unsigned long long>(number));
        } else {
          std::string copies, mirrors, unbind;
          for (const tx::Upload& u : t->uploads) {
            const auto cs = u.copies();
            copies += (copies.empty() ? "" : " ") + (cs ? std::to_string(cs->size()) : std::string("-"));
          }
          for (const u64 h : t->mirrors) mirrors += (mirrors.empty() ? "" : " ") + hx(h);
          for (const auto& u : t->unbind) unbind += (unbind.empty() ? "" : " ") + hx(u.first);
          std::printf("  drain %llu: uploads [%s] mirrors [%s] unbind [%s]\n", static_cast<unsigned long long>(number),
                      copies.c_str(), mirrors.c_str(), unbind.c_str());
          for (const tx::Upload& u : t->uploads) u.hosted->set_sent(number);
          for (auto& [h, hosted] : t->unbind) tx::linger(h, std::move(hosted), number);
        }
        g_started = number;
        std::string due_text;
        for (const u64 h : due_now) due_text += (due_text.empty() ? "" : " ") + hx(h);
        std::printf("  due [%s]\n", due_text.c_str());
        for (const u64 h : due_now) {
          const u32 s = static_cast<u32>((h - 0x9000'0000) / 0x20);
          if (records[s] && m.below(4) != 0) hold_once(s, records[s]->first, records[s]->second, false, true);
          tx::tried(h);
        }
        tx::flips_took(m.below(50));
      } else if (op <= 16) {
        const u64 back = m.below(3);
        g_finished = g_started > back ? g_started - back : 0;
        const auto over = tx::lingered(g_finished);
        for (const auto& [h, hosted] : over) {
          const bool o2 = tx::linger_over(h);
          std::printf("  lingered %s over %s\n", hx(h).c_str(), o2 ? "true" : "false");
          if (o2) {
            tx::nulled();
            const usize s = static_cast<usize>((h - 0x9000'0000) / 0x20);
            if (records[s]) {
              const ds::View view = view_of(records[s]->second, 0);
              tx::nulled_naming(&view);
            } else {
              tx::nulled_naming(nullptr);
            }
          }
        }
      } else if (op <= 19) {
        const u32 k = 1 + m.below(8);
        g_frame += k;
      } else if (op == 20) {
        const u32 p = m.below(kPlaces);
        const u32 k = 1 + m.below(2);
        const u64 start = place(p, m.below(4) == 0);
        const u64 len = u64{k} * kSpan / 2;
        switch (m.below(3)) {
          case 0:
            std::printf("  released %s+%s\n", hx(start).c_str(), hx(len).c_str());
            tx::released(start, len);
            break;
          case 1:
            std::printf("  unmapped %s+%s\n", hx(start).c_str(), hx(len).c_str());
            tx::unmapped(start, len);
            break;
          default: {
            const u64 h = handle(m.below(kHandles));
            std::printf("  handle released %s\n", hx(h).c_str());
            tx::handle_released(h);
          }
        }
      } else if (op == 21) {
        const u32 p = m.below(kPlaces);
        const u64 off = m.below(0x4'0000);
        const usize len = 1 + m.below(0x2000);
        std::printf("  ours %s+%s\n", hx(place(p, false) + off).c_str(), hx(len).c_str());
        tx::ours(place(p, false) + off, len);
      } else if (op <= 23) {
        const u32 s = m.below(kSlots);
        switch (m.below(5)) {
          case 0:
          case 1:
            std::printf("  slot freed %u\n", s);
            tx::slot_freed(slot(s));
            written[s] = 0;
            break;
          case 2:
            std::printf("  slot returning %u\n", s);
            tx::slot_returning(slot(s));
            break;
          default: {
            const bool with_view = m.below(4) == 0;
            const bool for_draw = m.below(2) == 0;
            const V v = pick(m, history);
            const ds::View view = view_of(v, 0);
            const bool held = tx::freed_held(slot(s), with_view ? &view : nullptr, for_draw);
            std::printf("  freed held %u %s\n", s, held ? "true" : "false");
          }
        }
      } else if (op == 24) {
        const u64 s = slot(m.below(kSlots));
        switch (m.below(3)) {
          case 0:
            tx::not_shown(s);
            break;
          case 1:
            tx::not_held(s);
            break;
          default:
            tx::record_as_made(s);
            break;
        }
      } else if (op == 25) {
        V v;
        if (m.below(3) == 0) {
          // A mip handle's view.
          v.d = m.below(4);
          v.address = handle(m.below(kHandles));
          v.first = m.below(3);
          v.count = ~u32{0};
        } else {
          v = pick(m, history);
        }
        tx::picked(view_of(v, 1));
      } else if (op == 26) {
        const u32 i = m.below(kHandles);
        constexpr std::array<usize, 4> kHandleDescs = {0, 1, 2, 3};
        const usize d = kHandleDescs[m.below(4)];
        const u32 first = m.below(3);
        const rs::Words key = key_of(d, 0);
        const bool loaded = m.below(4) == 0;
        if (const auto shape = tx::handle_shape(key, first)) {
          std::shared_ptr<tx::Hosted> hosted = loaded ? tx::Hosted::for_loaded(*shape) : tx::Hosted::for_handle(*shape);
          if (hosted) {
            if (m.below(3) == 0) hosted->set_sent(g_started + 1);
            std::printf("  handle %u shows d%zu first %u\n", i, d, first);
            tx::handle_shows(handle(i), key, first, shape, hosted);
            unsent.emplace_back(handle(i), hosted);
          }
        }
      } else if (op == 27) {
        if (!unsent.empty()) {
          const usize k = m.below(static_cast<u32>(unsent.size()));
          auto [h, hosted] = unsent[k];
          unsent.erase(unsent.begin() + static_cast<std::ptrdiff_t>(k));
          hosted->set_sent(g_started + 1);
          std::printf("  handle sent %s\n", hx(h).c_str());
          tx::handle_sent(h, hosted);
          extra.push_back(hosted);
          if (extra.size() > 8) extra.erase(extra.begin());
        }
      } else if (op == 28) {
        // Pages not there, or there again.
        const u32 p = m.below(kPlaces);
        const usize off = usize{m.below(64)} * 4096;
        const usize pages = 1 + m.below(16);
        const bool on = m.below(3) == 0;
        const usize first = (static_cast<usize>(place(p, false) - kBase) + off) / 4096;
        for (usize q = first; q < std::min(first + pages, g_pages.size()); ++q) g_pages[q] = on;
        std::printf("  pages %zu+%zu %s\n", first, pages, on ? "true" : "false");
      } else if (op == 29) {
        // Bytes changed with no event.
        const u32 p = m.below(kPlaces);
        const usize off = m.below(0x1000);
        const u8 b = static_cast<u8>(m.below(256));
        const usize o2 = static_cast<usize>(place(p, false) - kBase) + off;
        g_memory[o2] = static_cast<u8>(g_memory[o2] + (b | 1));
        std::printf("  changed %s\n", hx(kBase + o2).c_str());
      } else if (op == 30) {
        // The mip counts' detours.
        if (!hooked) {
          tx::mips::hooked(at);
          hooked = true;
        }
        const u16 index = static_cast<u16>(m.below(8));
        put(reinterpret_cast<usize>(texinfo.data()) + 6, index);
        const usize s = reinterpret_cast<usize>(slots.data()) + 16 * usize{index};
        const usize info = reinterpret_cast<usize>(texinfo.data());
        switch (m.below(8)) {
          case 0: {
            const u8 target = static_cast<u8>(m.below(12));
            const u8 queued = tx::mips::queued(info);
            const u32 outcome = m.below(3);
            tx::mips::asked(info, target, queued, outcome);
            put(s + 13, target);
            break;
          }
          case 1: {
            const u32 class_index = m.below(4);
            put(reinterpret_cast<usize>(classes.data()) + 56 * usize{class_index} + 4, m.below(8) << 24);
            put(reinterpret_cast<usize>(job.data()) + 0x90, m.below(5));
            put(reinterpret_cast<usize>(job.data()) + 0x70, m.below(60));
            put(reinterpret_cast<usize>(job.data()) + 0x74, m.below(150));
            put(s + 12, static_cast<u8>(m.below(3)));
            const u8 target = static_cast<u8>(m.below(12));
            const bool force = m.below(4) == 0;
            const bool passed = m.below(3) == 0;
            tx::mips::eligible(class_index, index, reinterpret_cast<usize>(job.data()), target, force, passed);
            break;
          }
          case 2:
          case 3: {
            const u8 wanted = static_cast<u8>(m.below(12));
            put(s + 14, wanted);
            tx::mips::swapped(info, wanted);
            break;
          }
          case 4: {
            const i64 shortfall = static_cast<i64>(m.below(1 << 20)) - (1 << 18);
            const i64 delta = static_cast<i64>(m.below(1 << 19)) - (1 << 18);
            tx::mips::lowered(shortfall, delta);
            break;
          }
          case 5: {
            const bool entering = m.below(2) == 0;
            tx::mips::expiring(entering);
            tx::mips::released();
            tx::mips::record_made();
            break;
          }
          case 6: {
            const u8 old = static_cast<u8>(m.below(5));
            const u8 fresh = static_cast<u8>(m.below(5));
            tx::mips::band_set(old, fresh);
            break;
          }
          default:
            put(at.starved, static_cast<u8>(m.below(2)));
            put(at.pressure, static_cast<u8>(m.below(2)));
            put(at.step, 10 + m.below(30));
            put(at.motion + 0x10, static_cast<f32>(m.below(40)) * 0.5f);
            put(at.motion + 0x1D, static_cast<u8>(m.below(2)));
            break;
        }
      } else if (m.below(5) == 0) {
        constexpr std::array<tx::VideoSkip, 3> kWhy = {tx::VideoSkip::NoTextures, tx::VideoSkip::NotPlaying,
                                                       tx::VideoSkip::SetIndex};
        tx::video_skipped(kWhy[m.below(3)]);
      } else {
        // Counts added as they come (the report's every field).
        const u32 k = 1 + m.below(6);
        for (u32 j = 0; j < k; ++j) {
          const usize i = m.below(static_cast<u32>(ts::COUNTS));
          const u64 v = m.below(5000);
          td::add(i, v);
        }
      }
    }
    if (c % 8 == 7) {
      const f64 frames = kFrames[m.below(4)];
      std::printf("%s\n", std::format("  report {}", frames).c_str());
      tx::report(frames);
    }
  }
  std::fflush(stdout);
  // (The texture thread is held: the process ends here.)
  std::_Exit(0);
}

}  // namespace

int gpu_texevents_diag_run(int argc, char** argv) {
  if (argc < 3 || std::strcmp(argv[1], "gpu-texevents-diag") != 0) return -1;
  return cases(std::strtoull(argv[2], nullptr, 10));
}
