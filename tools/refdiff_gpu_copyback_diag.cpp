// refdiff mode gpu-copyback-diag: the diagnostics of copyback.rs, copyback/buffers.rs and copyback/readbacks.rs
// (larp-gpu 06c7b857), with the diagnostics kept, against the release's files built with their diagnostics feature
// (refdiff-rs-copyback). Per case 1-8 calls over ten textures and eight readback objects' starts: a texture's
// buffer, its release, a read Map, the copies behind a submission (0-3 lists, each 0-3 textures written and 0-2
// readback writes over shadows' card copies), the run of the oldest flight (ran, land), an item's block, its copy or
// release, the check's reads (read_buffer, read_views over a query object of the driver's, read_water), an object's
// creation with a card copy over it (copy_made or not), its release, read and write locks, a lock's close, a CPU
// write, an upload, the frame and the finished submission moving. Every 16th case the frame lines (report). The
// counts of the three modules and the read-back buffers' references close the line. Title memory is a model (a base
// byte per address and the bytes written since); read-back buffers have memory of the driver's (0xCD until written);
// the cards' bytes move where the lists declare a GPU write. Every call the modules make outside themselves with an
// effect says itself; so do their lines. Never two draws of the Mix in one expression.
// The order: shadow_copy.h before windows.h (rpcndr.h defines `small`, a field name of it), d3d12.h after it.
// clang-format off
#include "larp/gpu/shadow_copy.h"

#include <windows.h>
#include <d3d12.h>
// clang-format on

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <format>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "larp/gpu/copyback.h"

using namespace larp;

namespace {

namespace cb = larp::gpu::copyback;
namespace rbs = larp::gpu::copyback::readbacks;
namespace rs = larp::gpu::resource;

// A host texture's stand-in resource: its id (GetDesc for HostTexture's making only).
class Fake final : public ID3D12Resource {
 public:
  explicit Fake(u64 id) : id_(id) {}
  u64 id() const { return id_; }
  HRESULT STDMETHODCALLTYPE QueryInterface(REFIID, void** out) override {
    *out = nullptr;
    return E_NOINTERFACE;
  }
  ULONG STDMETHODCALLTYPE AddRef() override { return ++refs_; }
  ULONG STDMETHODCALLTYPE Release() override { return --refs_; }
  HRESULT STDMETHODCALLTYPE GetPrivateData(REFGUID, UINT*, void*) override { return E_NOTIMPL; }
  HRESULT STDMETHODCALLTYPE SetPrivateData(REFGUID, UINT, const void*) override { return E_NOTIMPL; }
  HRESULT STDMETHODCALLTYPE SetPrivateDataInterface(REFGUID, const IUnknown*) override { return E_NOTIMPL; }
  HRESULT STDMETHODCALLTYPE SetName(LPCWSTR) override { return E_NOTIMPL; }
  HRESULT STDMETHODCALLTYPE GetDevice(REFIID, void** out) override {
    *out = nullptr;
    return E_NOINTERFACE;
  }
  HRESULT STDMETHODCALLTYPE Map(UINT, const D3D12_RANGE*, void**) override { return E_NOTIMPL; }
  void STDMETHODCALLTYPE Unmap(UINT, const D3D12_RANGE*) override {}
  D3D12_RESOURCE_DESC STDMETHODCALLTYPE GetDesc() override {
    D3D12_RESOURCE_DESC d{};
    d.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    d.Width = 4;
    d.Height = 4;
    d.DepthOrArraySize = 1;
    d.MipLevels = 1;
    d.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    d.SampleDesc.Count = 1;
    return d;
  }
  D3D12_GPU_VIRTUAL_ADDRESS STDMETHODCALLTYPE GetGPUVirtualAddress() override { return 0; }
  HRESULT STDMETHODCALLTYPE WriteToSubresource(UINT, const D3D12_BOX*, const void*, UINT, UINT) override {
    return E_NOTIMPL;
  }
  HRESULT STDMETHODCALLTYPE ReadFromSubresource(void*, UINT, UINT, UINT, const D3D12_BOX*) override {
    return E_NOTIMPL;
  }
  HRESULT STDMETHODCALLTYPE GetHeapProperties(D3D12_HEAP_PROPERTIES*, D3D12_HEAP_FLAGS*) override { return E_NOTIMPL; }

 private:
  u64 id_;
  ULONG refs_ = 1;
};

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

Mix g_mix{0};
std::string g_out;
u64 g_frame = 0;
u64 g_finished = 0;
bool g_host = true;
u64 g_epoch = 0;
u64 g_next = 1;

u32 r(u32 n) { return g_mix.below(n); }
template <class... A>
void said(std::format_string<A...> f, A&&... a) {
  g_out += std::format(f, std::forward<A>(a)...);
}

// ----- The textures' answers -----

struct Attrs {
  bool is_res, tex;
  u32 flags, samples, console, swz, eb, pitch;
  bool made, copy, fills, wrote;
  u64 w;
  u32 h, mips, doa;
  bool volume;
};
u32 row_pitch(u64 w) { return (static_cast<u32>(w) * 4 + 255) / 256 * 256; }

Attrs attrs(u64 id) {
  Mix m{(id * 0x9e37'79b9ull) ^ (g_epoch << 32)};
  Attrs a{};
  a.is_res = m.below(10) != 0;
  a.tex = m.below(8) != 0;
  a.flags = m.below(9) == 0 ? 2 : 1;
  a.samples = m.below(11) == 0 ? 4 : 1;
  a.console = m.below(6);
  a.swz = m.below(4) == 0 ? 2 : 0;
  constexpr std::array<u32, 4> kEb{1, 2, 4, 8};
  a.eb = kEb[m.below(4)];
  const bool odd = m.below(3) == 0;
  const u32 odd_pitch = m.below(300);
  a.made = m.below(3) == 0;
  const u32 c5 = m.below(5);
  a.fills = m.below(2) == 0;
  a.wrote = m.below(2) == 0;
  constexpr std::array<u64, 9> kWidths{3, 13, 14, 26, 64, 100, 256, 27, 1};
  a.w = kWidths[m.below(9)];
  a.h = m.below(16) + 1;
  a.mips = m.below(3) + 1;
  a.doa = m.below(3) + 1;
  a.volume = m.below(4) == 0;
  a.pitch = odd ? odd_pitch : row_pitch(a.w) / a.eb;
  a.copy = a.made || c5 != 0;
  return a;
}

cb::Footprints footprints_of(u64 id, u32 sub) {
  const Attrs a = attrs(id);
  cb::Footprints f{};
  if (a.w % 13 == 0) return f;
  const u32 mip = sub % std::max(a.mips, 1u);
  const u32 w = static_cast<u32>(std::max<u64>(a.w >> mip, 1));
  const u32 h = std::max<u32>(a.h >> mip, 1);
  const u32 depth = a.volume ? std::max<u32>(a.doa >> mip, 1) : 1;
  const u32 pitch = row_pitch(w);
  f.footprint = rs::PlacedFootprint{0, 28, w, h, depth, pitch};
  f.rows = h;
  f.total = a.w % 13 == 1 ? ~u64{0} : u64{pitch} * u64{h * depth - 1} + u64{w} * 4;
  return f;
}

// The host copies, by texture id (made once, kept; leaked at the exit).
std::map<u64, std::shared_ptr<rs::HostTexture>>* g_copies = nullptr;
std::shared_ptr<rs::HostTexture> copy_of(u64 id) {
  auto& c = (*g_copies)[id];
  if (!c) c = rs::detail::texture_for_tests(new Fake(id), 0, std::nullopt);
  return c;
}
u64 tex_id(const rs::HostTexture& t) { return static_cast<const Fake*>(t.texture)->id(); }
u64 id_of_copy(usize at) {
  for (const auto& [id, c] : *g_copies) {
    if (reinterpret_cast<usize>(c.get()) == at) return id;
  }
  return 0;
}
u64 res_id(rs::This r) { return static_cast<u64>(reinterpret_cast<usize>(r)); }

// ----- Title memory and the cards -----

std::map<usize, u8> g_title;
u8 title_byte(usize a) {
  const auto it = g_title.find(a);
  if (it != g_title.end()) return it->second;
  return static_cast<u8>((static_cast<u64>(a) * 13) ^ (static_cast<u64>(a) >> 6));
}
std::vector<u8> title_bytes(usize start, usize len) {
  std::vector<u8> v(len);
  for (usize i = 0; i < len; ++i) v[i] = title_byte(start + i);
  return v;
}
void title_put(usize at, std::span<const u8> bytes) {
  for (usize i = 0; i < bytes.size(); ++i) g_title[at + i] = bytes[i];
}
bool read_title(usize start, std::span<u8> into) {
  if (r(16) == 0) {
    said(" rt!{:x}", start);
    return false;
  }
  for (usize i = 0; i < into.size(); ++i) into[i] = title_byte(start + i);
  return true;
}
std::map<u64, std::vector<u8>> g_cards;

// ----- Read-back buffers: ids, references, memory (never freed) -----

struct Buf {
  u64 id = 0;
  i64 refs = 1;
  std::vector<u8> mem;
};
std::vector<Buf*>* g_bufs = nullptr;
ID3D12Resource* make_buffer(u64 id, usize len) {
  auto* b = new Buf{id, 1, std::vector<u8>(std::max<usize>(len, 1), 0xCD)};
  g_bufs->push_back(b);
  return reinterpret_cast<ID3D12Resource*>(b);
}
Buf& buf(ID3D12Resource* p) { return *reinterpret_cast<Buf*>(p); }
std::string bid(usize at) {
  for (const Buf* b : *g_bufs) {
    if (reinterpret_cast<usize>(b->mem.data()) == at) return std::format("b{}", b->id);
  }
  return "b?";
}
i64 refs() {
  i64 n = 0;
  for (const Buf* b : *g_bufs) n += b->refs;
  return n;
}

// ----- Host lists of the driver's -----

struct Run {
  u64 id = 0;
  std::vector<std::pair<usize, std::shared_ptr<rs::HostTexture>>> wrote;
  std::vector<rbs::Writes> writes;
  std::vector<cb::Back> texture_backs;
  std::vector<rbs::Back> readback_backs;
};
const gpu::list::HostList* as_list(const Run* r) { return reinterpret_cast<const gpu::list::HostList*>(r); }
Run* as_run(const gpu::list::HostList* l) { return const_cast<Run*>(reinterpret_cast<const Run*>(l)); }
ID3D12GraphicsCommandList* as_cmd(u64 id) {
  return reinterpret_cast<ID3D12GraphicsCommandList*>(static_cast<usize>(id));
}
u64 cmd_id(ID3D12GraphicsCommandList* l) { return static_cast<u64>(reinterpret_cast<usize>(l)); }

// ----- The stand-ins -----

void line(char level, std::string_view text) { said(" [{}:{}]", level, text); }

void install() {
  cb::CopybackCalls k;
  k.is_resource = [](usize res) { return attrs(res).is_res; };
  k.texture = [](usize res) -> std::optional<cb::TextureFacts> {
    const Attrs a = attrs(res);
    if (!a.tex) return std::nullopt;
    cb::TextureFacts f{a.flags, a.samples, std::nullopt};
    if (a.console >= 3) f.console = std::pair<bool, u64>(a.swz == 0, u64{a.pitch} * u64{a.eb});
    return f;
  };
  k.host_copy_made = [](usize res) { return attrs(res).made ? copy_of(res) : nullptr; };
  k.host_copy = [](usize res) { return attrs(res).copy ? copy_of(res) : nullptr; };
  k.title_fills = [](usize res) { return attrs(res).fills; };
  k.host_wrote = [](usize res) { return attrs(res).wrote; };
  k.host_present = [] { return g_host; };
  k.shape = [](const rs::HostTexture& copy) {
    const Attrs a = attrs(tex_id(copy));
    return cb::CopyShape{a.mips, a.volume, a.doa};
  };
  k.footprints = [](const rs::HostTexture& copy, u32 sub) { return footprints_of(tex_id(copy), sub); };
  k.create_readback = [](u64 size) -> ID3D12Resource* {
    const u64 width = std::max<u64>(size, 1);
    if (r(12) == 0) {
      said(" create{}!", width);
      return nullptr;
    }
    const u64 id = g_next++;
    said(" create{}={}", width, id);
    return make_buffer(id, static_cast<usize>(width));
  };
  k.map = [](ID3D12Resource* b) -> u8* {
    if (r(15) == 0) {
      said(" map{}!", buf(b).id);
      return nullptr;
    }
    said(" map{}", buf(b).id);
    return buf(b).mem.data();
  };
  k.zero = [](u8* data, usize size) { std::memset(data, 0, size); };
  k.committed = [](ID3D12Resource* b) { said(" committed{}h3", buf(b).id); };
  k.add_ref = [](ID3D12Resource* b) { buf(b).refs += 1; };
  k.release = [](ID3D12Resource* b) { buf(b).refs -= 1; };
  k.retire = [](ID3D12Resource* b) {
    said(" retire{}", buf(b).id);
    buf(b).refs -= 1;
  };
  k.copy_region = [](ID3D12GraphicsCommandList* list, ID3D12Resource* b, const rs::PlacedFootprint& f,
                     ID3D12Resource* texture) {
    said(" copy L{} b{} {} {}x{}x{} p{} f{} <- t{} s0", cmd_id(list), buf(b).id, f.offset, f.width, f.height, f.depth,
         f.row_pitch, f.format, static_cast<const Fake*>(texture)->id());
  };
  k.frame_current = [] { return g_frame; };
  k.copy_into_block = [](usize list, usize res, u32 sub, ID3D12Resource* b, const rs::PlacedFootprint& f) {
    const bool ok = r(5) != 0;
    said(" block L{} r{} s{} b{} {}x{}x{} p{} ={}", list, res, sub, buf(b).id, f.width, f.height, f.depth, f.row_pitch,
         ok ? 1 : 0);
    return ok;
  };
  k.warn = [](std::string_view t) { line('W', t); };
  k.debug = [](std::string_view t) { line('D', t); };
  cb::set_copyback_calls(k);

  rbs::ReadbacksCalls rb;
  rb.finished = [] { return g_finished; };
  rb.read_back_buffer = [](u64 len) -> ID3D12Resource* {
    if (r(12) == 0) {
      said(" rbb!{}", len);
      return nullptr;
    }
    const u64 id = g_next++;
    said(" rbb{},{}", id, len);
    return make_buffer(id, static_cast<usize>(len));
  };
  rb.name = [](ID3D12Resource* b, std::string_view text) { said(" name{}<{}>", buf(b).id, text); };
  rb.add_ref = [](ID3D12Resource* b) { buf(b).refs += 1; };
  rb.release = [](ID3D12Resource* b) { buf(b).refs -= 1; };
  rb.read_title = read_title;
  rb.frame_current = [] { return g_frame; };
  rb.uav_barrier = [](ID3D12GraphicsCommandList* l) { said(" uav{},1,2", cmd_id(l)); };
  rb.copy_buffer = [](ID3D12GraphicsCommandList* l, ID3D12Resource* dst, u64 doff, const gpu::shadow::Shadow& src,
                      u64 soff, u64 n) {
    said(" cbr{},{},{},{},{},{}", cmd_id(l), buf(dst).id, doff, src.id, soff, n);
    const std::vector<u8>& card = g_cards.at(src.id);
    for (u64 i = 0; i < n; ++i) buf(dst).mem[static_cast<usize>(doff + i)] = card[static_cast<usize>(soff + i)];
  };
  rb.map = [](ID3D12Resource* b, usize begin, usize end) -> u8* {
    if (r(20) == 0) {
      said(" map{}!", buf(b).id);
      return nullptr;
    }
    said(" map{},{},{}", buf(b).id, begin, end);
    return buf(b).mem.data();
  };
  rb.unmap = [](ID3D12Resource* b) { said(" unmap{}", buf(b).id); };
  rb.our_write = [](usize at, usize len, const u8* from) {
    said(" ow{:x},{}", at, len);
    said(" wm{:x},{}", at, len);
    title_put(at, std::span<const u8>(from, len));
  };
  rb.readback_written = [](u64 start) {
    const bool v = r(2) == 0;
    said(" rw{:x}={}", start, v ? 1 : 0);
    return v;
  };
  rb.readback_writes = [](const gpu::list::HostList* l) { return as_run(l)->writes; };
  rb.defer_backs = [](const gpu::list::HostList* last, std::vector<rbs::Back> backs) {
    Run* run = as_run(last);
    said(" dr{},{}", run->id, backs.size());
    for (rbs::Back& b : backs) run->readback_backs.push_back(std::move(b));
  };
  rb.warn = [](std::string_view t) { line('W', t); };
  rb.debug = [](std::string_view t) { line('D', t); };
  rbs::set_readbacks_calls(rb);

  cb::CopiesCalls c;
  c.read_title = read_title;
  c.title_fills = [](rs::This res) { return attrs(res_id(res)).fills; };
  c.host_wrote = [](rs::This res) { return attrs(res_id(res)).wrote; };
  c.written = [](std::span<const gpu::list::HostList* const> runs) {
    std::vector<std::vector<std::pair<usize, std::shared_ptr<rs::HostTexture>>>> wrote;
    for (const gpu::list::HostList* l : runs) wrote.push_back(as_run(l)->wrote);
    return cb::written_from(wrote);
  };
  c.frame_current = [] { return g_frame; };
  c.bracket = [](const rs::HostTexture& copy, u32 access) {
    const u64 id = tex_id(copy);
    const u64 n = r(3);
    said(" br{},{:x}={}", id, access, n);
    std::pair<std::vector<gpu::barriers::Texture>, std::vector<gpu::barriers::Texture>> out;
    for (u64 i = 0; i < n; ++i) {
      gpu::barriers::Texture t{};
      t.resource = reinterpret_cast<void*>(static_cast<usize>(id * 10 + i));
      out.first.push_back(t);
    }
    for (u64 i = 0; i < n; ++i) {
      gpu::barriers::Texture t{};
      t.resource = reinterpret_cast<void*>(static_cast<usize>(id * 10 + 5 + i));
      out.second.push_back(t);
    }
    return out;
  };
  c.record_textures = [](ID3D12GraphicsCommandList* l, std::span<const gpu::barriers::Texture> textures) {
    said(" bar{}:", cmd_id(l));
    for (const gpu::barriers::Texture& t : textures) said("{},", reinterpret_cast<usize>(t.resource));
  };
  c.record_behind = [](const gpu::list::HostList& last,
                       const std::function<void(ID3D12GraphicsCommandList*)>& record) -> ID3D12GraphicsCommandList* {
    const Run* run = as_run(&last);
    if (r(5) == 0) {
      said(" behind{}!", run->id);
      return nullptr;
    }
    ID3D12GraphicsCommandList* const list = as_cmd(100 + run->id);
    said(" behind{}[", run->id);
    record(list);
    said(" ]");
    return list;
  };
  c.defer_texture_backs = [](const gpu::list::HostList& last, std::vector<cb::Back> backs) {
    Run* run = as_run(&last);
    said(" dt{},{}", run->id, backs.size());
    for (cb::Back& b : backs) run->texture_backs.push_back(std::move(b));
  };
  c.warn = [](std::string_view t) { line('W', t); };
  c.debug = [](std::string_view t) { line('D', t); };
  cb::set_copies_calls(c);
}

// ----- The driver -----

constexpr std::array<usize, 8> kStarts{0x10000, 0x10040, 0x10100, 0x10180, 0x10200, 0x10400, 0x10800, 0x11000};
constexpr std::array<usize, 8> kLens{0x40, 0x80, 0x100, 0x200, 0x30, 0x400, 0, 0xC0};
constexpr std::array<u8, 8> kModes{1, 1, 1, 1, 2, 3, 4, 0};
constexpr usize kLock = 0x20000;
constexpr usize kRead = 0x40000;

struct Flight {
  std::vector<cb::Back> textures;
  std::vector<rbs::Back> readbacks;
  u64 number = 0;
};

struct State {
  std::array<std::shared_ptr<gpu::shadow::Shadow>, 8> shadows;
  std::deque<Flight> flights;
  std::vector<usize> known;
  usize known_n = 0;
  std::vector<usize> items;
  u64 number = 1;
  u64 sid = 1;
  u64 version = 0;
  // The start of the object the last write declared was of.
  usize last = kStarts[0];
  std::array<u8, 256>* query = new std::array<u8, 256>{};  // leaked: read by address

  // An object's start: one of the eight, or the last written's (2 in 10).
  usize object_start() const {
    const usize k = r(10);
    return k >= 8 ? last : kStarts[k];
  }

  void remember(usize at) {
    if (std::find(known.begin(), known.end(), at) != known.end()) return;
    if (known.size() < 12) {
      known.push_back(at);
    } else {
      known[known_n % 12] = at;
    }
    known_n += 1;
  }

  usize pick() {
    const u32 k = static_cast<u32>(known.size());
    const u32 i = r(k + 2);
    if (i == k) return 0;
    if (i == k + 1) return 0x1234'5600;
    return known[i];
  }

  void texture_buffer() {
    const usize res = 1 + r(10);
    const u32 c = r(5);
    said(" T{},{}", res, c);
    const auto got = cb::texture_buffer(res, static_cast<cb::Case>(c));
    if (got) {
      said("={}", bid(*got));
      remember(*got);
    } else {
      said("!{}", got.error());
    }
  }

  void mapped(u32 kase) {
    const u32 kind = std::min(r(8), 5u);
    const u32 mode_i = r(8);
    const u32 rkind = r(4);
    const u32 off = r(4) + 1;
    const usize res = 1 + r(10);
    said(" M{},{},{},{}", kind, mode_i, rkind, res);
    const usize object = 0x30000 + res * 0x80;
    if (kind >= 2) {
      std::array<u8, 64> bytes{};
      for (usize i = 0; i < bytes.size(); ++i) bytes[i] = static_cast<u8>(static_cast<u32>(i) * 7 + kase);
      const usize o = kind == 2 ? 0 : object;
      std::memcpy(&bytes[0x30], &o, 8);
      bytes[0x3C] = kModes[mode_i];
      title_put(kLock, bytes);
    }
    if (kind == 4) {
      const usize v = res + 1;
      title_put(object + 0x20, std::span<const u8>(reinterpret_cast<const u8*>(&v), 8));
    } else if (kind == 5) {
      title_put(object + 0x20, std::span<const u8>(reinterpret_cast<const u8*>(&res), 8));
    }
    const usize read = rkind == 0 ? 0 : kRead;
    if (rkind >= 2) {
      const usize begin = rkind == 2 ? 0 : static_cast<usize>(off) * 0x100;
      title_put(kRead, std::span<const u8>(reinterpret_cast<const u8*>(&begin), 8));
    }
    const usize out = kind == 0 ? 0 : kLock;
    const std::optional<u8*> answer =
        cb::mapped(reinterpret_cast<rs::This>(res), reinterpret_cast<const void*>(read), reinterpret_cast<u8**>(out));
    if (answer) {
      said(" =>{}", bid(reinterpret_cast<usize>(*answer)));
      remember(reinterpret_cast<usize>(*answer));
    } else {
      said(" =>-");
    }
  }

  // The GPU writes `ranges` of shadow `s`'s object: its card bytes there move.
  void gpu_write(const gpu::shadow::Shadow& s, std::span<const std::pair<usize, usize>> ranges) const {
    std::vector<u8>& card = g_cards.at(s.id);
    const usize start = static_cast<usize>(s.start);
    for (const auto& [from, to] : ranges) {
      for (usize a = from; a < to; ++a) {
        if (a >= start && a - start < card.size())
          card[a - start] = static_cast<u8>(static_cast<u64>(a) * 7 + version * 31);
      }
    }
  }

  void behind() {
    const u32 nr = r(4);
    version += 1;
    std::vector<std::unique_ptr<Run>> lists;
    for (u32 j = 0; j < nr; ++j) {
      const u32 nw = r(4);
      auto run = std::make_unique<Run>();
      run->id = j + 1;
      for (u32 w = 0; w < nw; ++w) {
        const u64 res = 1 + r(10);
        run->wrote.emplace_back(static_cast<usize>(res), copy_of(res));
      }
      const u32 nb = r(3);
      for (u32 b = 0; b < nb; ++b) {
        const usize slot = r(8);
        const u32 nrng = r(3) + 1;
        std::vector<std::pair<usize, usize>> ranges;
        for (u32 k = 0; k < nrng; ++k) {
          const usize base = kStarts[r(8)];
          const usize lo = r(0x300);
          const usize from = base + lo - 0x40;
          const usize span = r(0x200);
          ranges.emplace_back(from, from + span);
        }
        if (const std::shared_ptr<gpu::shadow::Shadow> s = shadows[slot]) {
          rbs::Writes w{s, {}};
          for (const auto& [from, to] : ranges) w.insert(from, to);
          said(" w{}:", s->id);
          for (const auto& [from, to] : w.ranges) said("{:x}-{:x},", from, to);
          gpu_write(*s, w.ranges);
          if (s->readback_object) last = std::static_pointer_cast<rbs::Readback>(s->readback_object)->start;
          run->writes.push_back(std::move(w));
        }
      }
      said(" l{}:{},{}", j + 1, nw, run->writes.size());
      lists.push_back(std::move(run));
    }
    std::vector<const gpu::list::HostList*> runs;
    for (const auto& l : lists) runs.push_back(as_list(l.get()));
    const u64 n = number;
    said(" B{}#{}", nr, n);
    std::vector<usize> moved;
    ID3D12GraphicsCommandList* const list = cb::behind(runs, n, moved);
    number += 1;
    if (list != nullptr) {
      said(" =>L{}", cmd_id(list));
    } else {
      said(" =>-");
    }
    said(" mv:");
    for (const usize m : moved) said("{},", id_of_copy(m));
    Flight f;
    f.number = n;
    for (const auto& l : lists) {
      for (cb::Back& b : l->texture_backs) f.textures.push_back(std::move(b));
      for (rbs::Back& b : l->readback_backs) f.readbacks.push_back(std::move(b));
    }
    if (!f.textures.empty() || !f.readbacks.empty()) flights.push_back(std::move(f));
    runs.clear();
    lists.clear();
    const u32 adv = r(4);
    if (adv == 0) g_frame += 1;
  }

  void run_flight() {
    if (flights.empty()) {
      said(" R-");
      return;
    }
    Flight f = std::move(flights.front());
    flights.pop_front();
    g_finished = std::max(g_finished, f.number);
    said(" R{},{},{}", f.number, f.textures.size(), f.readbacks.size());
    cb::ran(std::move(f.textures));
    rbs::land(std::move(f.readbacks));
  }

  void item_block() {
    const usize res = 1 + r(10);
    const u32 level = r(3);
    const u32 slice = r(3);
    constexpr std::array<u32, 5> kPitches{0, 256, 512, 300, 1024};
    const u32 pitch = kPitches[r(5)];
    constexpr std::array<u32, 3> kSizes{0, 64, 4096};
    const u32 size = kSizes[r(3)];
    said(" I{},{},{},{},{}", res, level, slice, pitch, size);
    const auto got = cb::item_block(res, level, slice, pitch, size);
    if (got) {
      said("={}", bid(*got));
      if (items.size() < 6) items.push_back(*got);
      remember(*got);
    } else {
      said("!{}", got.error());
    }
  }

  void item_use() {
    if (items.empty()) {
      said(" J-");
      return;
    }
    const usize i = r(static_cast<u32>(items.size()));
    const usize at = items[i];
    const bool free = r(3) == 0;
    if (free) {
      const bool v = cb::item_free(at);
      said(" Jf={}", v ? 1 : 0);
      items.erase(items.begin() + static_cast<std::ptrdiff_t>(i));
    } else {
      const usize list = 7 + r(3);
      said(" Jc{}", list);
      const bool v = cb::item_copy(list, at);
      said("={}", v ? 1 : 0);
    }
  }

  void check() {
    const u32 kind = r(3);
    if (kind == 0) {
      const usize at = pick();
      said(" Xb");
      cb::check::read_buffer(at);
    } else if (kind == 1) {
      const bool none = r(6) == 0;
      if (none) {
        said(" Xv0");
        cb::check::read_views(0);
        return;
      }
      const u32 count = r(5);
      std::memcpy(query->data() + 12, &count, 4);
      for (usize k = 0; k < 3; ++k) {
        const usize a1 = pick();
        const usize a2 = pick();
        std::memcpy(query->data() + 24 + 32 * k, &a1, 8);
        std::memcpy(query->data() + 120 + 32 * k, &a2, 8);
      }
      said(" Xv{}", count);
      cb::check::read_views(reinterpret_cast<usize>(query->data()));
    } else {
      const u32 set = r(2);
      const u32 n = r(3);
      std::vector<usize> cpus;
      for (u32 i = 0; i < n; ++i) {
        const usize at = pick();
        cpus.push_back(at);
      }
      const u32 w = r(3);
      const std::optional<bool> written = w == 0 ? std::nullopt : std::optional<bool>(w == 2);
      said(" Xw{},{},{}", set, n, w);
      cb::check::read_water(set == 0 ? cb::check::WaterSet::A : cb::check::WaterSet::B, cpus, written);
    }
  }

  void create() {
    const usize k = r(8);
    const bool odd = r(4) == 0;
    const usize start = kStarts[k] + (odd ? 0x10 : 0);
    const usize len = kLens[r(8)];
    const bool coherent = r(2) == 1;
    said(" N{:x},{},{}", start, len, coherent ? 1 : 0);
    rbs::created(start, len, coherent);
    const usize slot = r(8);
    std::shared_ptr<rbs::Readback> rb = rbs::of(start, len);
    const u64 id = sid++;
    said(" S{}={},{}", slot, id, rb ? 1 : 0);
    g_cards[id] = title_bytes(start, len);
    auto s = std::make_shared<gpu::shadow::Shadow>();
    s->id = id;
    s->start = start;
    s->len = len;
    s->readback = rb != nullptr;
    s->readback_object = rb;
    if (rb) {
      const bool made = r(3) != 0;
      if (made) {
        said(" cm");
        rbs::copy_made(*rb, s);
      }
    }
    shadows[slot] = std::move(s);
  }

  void release() {
    const usize start = kStarts[r(8)];
    const bool was = rbs::released(start);
    said(" D{:x}={}", start, was ? 1 : 0);
  }

  void lock() {
    const usize start = object_start();
    const bool read = r(4) != 0;
    if (const auto rb = rbs::at(start)) {
      said(" K{:x},{}", start, read ? 1 : 0);
      rbs::locked(*rb, read);
    } else {
      said(" K-");
    }
  }

  void close() {
    const usize start = object_start();
    if (const auto rb = rbs::at(start)) {
      said(" Z{:x}", start);
      rbs::closing(*rb);
    } else {
      said(" Z-");
    }
  }

  void cpu_write() {
    const usize start = object_start();
    const usize off = r(0x100);
    const usize len = static_cast<usize>(r(16)) + 1;
    const u8 v = static_cast<u8>(r(256));
    said(" P{:x},{}", start + off, len);
    std::vector<u8> bytes(len);
    for (usize i = 0; i < len; ++i) bytes[i] = static_cast<u8>(v + static_cast<u8>(i));
    title_put(start + off, bytes);
  }

  void upload() {
    const usize slot = r(8);
    const std::shared_ptr<gpu::shadow::Shadow> s = shadows[slot];
    if (!s || !s->readback_object) {
      said(" U-");
      return;
    }
    const auto rb = std::static_pointer_cast<rbs::Readback>(s->readback_object);
    const std::vector<u8> bytes = title_bytes(rb->start, rb->len);
    g_cards[s->id] = bytes;
    said(" U{}", s->id);
    rbs::sent_up(*rb, bytes);
  }

  void advance() {
    const u32 kind = r(3);
    if (kind == 0) {
      g_frame += 1;
    } else if (kind == 1) {
      g_frame += 2;
    } else {
      const u64 back = r(4);
      g_finished = std::max(g_finished, number > back ? number - back : 0);
    }
    said(" f{},{}", g_frame, g_finished);
  }
};

void run(u32 n) {
  const cb::CopybackCalls saved_k = cb::copyback_calls();
  const rbs::ReadbacksCalls saved_rb = rbs::readbacks_calls();
  const cb::CopiesCalls saved_c = cb::copies_calls();
  cb::detail::set_diagnostics(true);
  g_copies = new std::map<u64, std::shared_ptr<rs::HostTexture>>;
  g_bufs = new std::vector<Buf*>;
  install();
  auto* st = new State;  // leaked: what it holds goes at the exit unsaid
  for (u32 kase = 0; kase < n; ++kase) {
    g_mix = Mix{0x5eed'cb0dull ^ (static_cast<u64>(kase) << 20)};
    g_epoch = kase / 128;
    g_host = r(20) != 0;
    said("c{}:", kase);
    if (!g_host) said(" nohost");
    const u32 ops = r(8) + 1;
    for (u32 o = 0; o < ops; ++o) {
      const u32 op = r(24);
      switch (op) {
        case 0:
        case 1:
          st->texture_buffer();
          break;
        case 2: {
          const usize res = 1 + r(10);
          said(" F{}", res);
          cb::forget(res);
          break;
        }
        case 3:
        case 4:
          st->mapped(kase);
          break;
        case 5:
        case 6:
        case 7:
          st->behind();
          break;
        case 8:
        case 9:
          st->run_flight();
          break;
        case 10:
          st->item_block();
          break;
        case 11:
          st->item_use();
          break;
        case 12:
        case 13:
          st->check();
          break;
        case 14:
          st->create();
          break;
        case 16:
          st->release();
          break;
        case 15:
        case 17:
        case 18:
        case 19:
          st->lock();
          break;
        case 20:
          st->close();
          break;
        case 21:
          st->cpu_write();
          break;
        case 22:
          st->upload();
          break;
        default:
          st->advance();
          break;
      }
    }
    if (kase % 16 == 15) {
      const usize fi = r(6);
      constexpr std::array<f64, 6> kFrames{1.0, 2.0, 3.0, 60.0, 0.5, 7.0};
      said(" report{}", fi);
      cb::report(kFrames[fi]);
    }
    said(" E");
    for (usize i = 0; i < cb::kMapCounts; ++i) said(",{}", cb::map_ever(i));
    said(" |");
    for (usize i = 0; i < cb::kBufferDiagCounts; ++i) said(",{}", cb::ever(i));
    said(" |");
    for (usize i = 0; i < rbs::kReadbackCounts; ++i) said(",{}", rbs::ever(i));
    said(" refs{}", refs());
    g_out += '\n';
    std::fwrite(g_out.data(), 1, g_out.size(), stdout);
    g_out.clear();
  }
  std::fflush(stdout);
  // The modules' state goes while the stand-ins are in (the driver's state is leaked).
  cb::detail::reset_buffers();
  rbs::detail::reset_readbacks();
  cb::detail::set_diagnostics(std::nullopt);
  cb::set_copies_calls(saved_c);
  rbs::set_readbacks_calls(saved_rb);
  cb::set_copyback_calls(saved_k);
}

}  // namespace

// The mode's entry: -1 where the mode is not its.
int gpu_copyback_diag_run(int argc, char** argv) {
  if (argc < 3 || std::string_view(argv[1]) != "gpu-copyback-diag") return -1;
  run(static_cast<u32>(std::strtoul(argv[2], nullptr, 10)));
  return 0;
}
