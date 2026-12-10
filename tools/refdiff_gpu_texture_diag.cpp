// refdiff gpu-texture-diag <n>: texture.rs's diagnostics (gpu/texture.h) against the Rust's lines (refdiff-rs runs
// texture.rs as it is, with its diagnostics feature, on stand-ins of the modules it calls, of QueryWorkingSetEx and
// of the host's resources). Both sides run the same stand-ins, each saying what it is asked and drawing its answer
// from the case's stream at the ask. A case: 1-4 operations of
// - used of a title texture 1-16 (texevents::serves " sv<r>" one time in eight, resource::host_wrote " hw<r>" one
//   time in eight, texture_memory " tm": none " tm-" one time in eight, null memory one time in sixteen, else one of
//   64 places 64 KiB apart, a description drawn; frame::current " fr" 0-999; describe_at "at <address> of <r>");
// - unfed_line of 1, 2, 3, 4, 8, 0.5, 0 or 60 frames;
// - title_written of host texture 1-16 (the real one, on a COM object whose GetDesc draws);
// - mapped_bytes of a range by the low 4 GiB, at the top of the address space, of 0, 1-16 bytes, up to 1 MiB or up
//   to 32 MiB (QueryWorkingSetEx " q<n>@<first address>": no answer one time in eight, else flags 0-3 an entry; the
//   one-byte read " rb<page>": done three times in four);
// - alias of a view 1-8 on a texture 1-8 (resource::host_resource " hr<r>" none one time in sixteen, host() " ho"
//   none one time in 32, GetDesc " gd<r>" as refdiff gpu-texture-alias's and flags 0-15, GetCopyableFootprints
//   " fp<parts>", Host::uav_buffer " ub<bytes>" none one time in eight else buffer 1000-1999, host::name " nm<text>",
//   HostList::first_use " fu<key>", resource::host_side " hs<r>" none one time in eight, HostList::uses
//   " us<r>.<state>", list::uses " lu<r>.<state>", formatviews::add " fv", the ops line " op[<line>]",
//   host::timing_run " tr" one time in two, copystat::where_wanted " ww<op>" none one time in three else k0-k3,
//   copystat::where_note " wn<key>[<text>]", host::heap_kind heap<r % 3>, ResourceBarrier
//   " br<buffer>.<before>.<after>", CopyTextureRegion " ct<dst><<src>", HostList::keep " kp<buffer>", a buffer's
//   release " rl<buffer>");
// - forget of 1-8.
// Debug lines are " L<line>". The tables live over the whole run, as the Rust's statics. Never two draws in one
// expression.
#include <d3d12.h>
#include <windows.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <map>
#include <optional>
#include <string>
#include <utility>

#include "larp/gpu/texture.h"

using namespace larp;
namespace tx = larp::gpu::texture;

namespace {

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
u32 r(u32 n) { return g_mix.below(n); }

std::string g_said;
template <class... T>
void say(std::format_string<T...> f, T&&... args) {
  g_said += std::format(f, std::forward<T>(args)...);
}

// A host resource: a COM object whose GetDesc draws (the only method called; a buffer's release is let_go's).
struct Fake {
  void* const* vtable;
  usize id;
};

D3D12_RESOURCE_DESC* STDMETHODCALLTYPE get_desc(Fake* self, D3D12_RESOURCE_DESC* out) {
  say(" gd{}", self->id);
  D3D12_RESOURCE_DESC d{};
  d.Dimension = r(4) == 0 ? D3D12_RESOURCE_DIMENSION_TEXTURE3D : D3D12_RESOURCE_DIMENSION_TEXTURE2D;
  const u32 wk = r(8);
  d.Width = wk == 0 ? 128 : 64;
  const u32 hk = r(8);
  d.Height = hk == 0 ? 128 : 64;
  d.Format = static_cast<DXGI_FORMAT>(10 + r(4));
  const u32 m = r(16);
  if (m == 0) {
    d.MipLevels = 0;
    d.DepthOrArraySize = 1;
  } else if (m == 1) {
    d.MipLevels = 9;
    d.DepthOrArraySize = 7;
  } else {
    const u32 a = 1 + r(2);
    const u32 b = 1 + r(2);
    d.MipLevels = static_cast<u16>(a);
    d.DepthOrArraySize = static_cast<u16>(b);
  }
  d.Flags = static_cast<D3D12_RESOURCE_FLAGS>(r(16));
  *out = d;
  return out;
}

void* const* vtable() {
  static void* v[16] = {};
  v[10] = reinterpret_cast<void*>(&get_desc);
  return v;
}

std::map<usize, Fake>& fakes() {
  static std::map<usize, Fake> f;
  return f;
}

ID3D12Resource* fake(usize id) {
  Fake& f = fakes().try_emplace(id, Fake{vtable(), id}).first->second;
  return reinterpret_cast<ID3D12Resource*>(&f);
}

usize id(ID3D12Resource* p) { return reinterpret_cast<const Fake*>(p)->id; }

std::string loc(const tx::CopyPlace& p) {
  if (!p.placed) return std::format("s{}.{}", id(p.resource), p.index);
  return std::format("f{}.{:x}.{}.{}.{}.{}.{}", id(p.resource), p.at.offset, p.at.width, p.at.height, p.at.depth,
                     p.at.row_pitch, static_cast<i32>(p.at.format));
}

constexpr u64 kWidths[3] = {64, 256, 4096};
constexpr u32 kHeights[3] = {1, 64, 2048};
constexpr u32 kDepths[2] = {1, 6};
constexpr u32 kFormats[2] = {28, 77};
constexpr f64 kFrames[8] = {1.0, 2.0, 3.0, 4.0, 8.0, 0.5, 0.0, 60.0};

struct Asks {
  bool serves(tx::This resource) {
    ::say(" sv{}", reinterpret_cast<usize>(resource));
    return r(8) == 0;
  }
  bool host_wrote(tx::This resource) {
    ::say(" hw{}", reinterpret_cast<usize>(resource));
    return r(8) == 0;
  }
  std::optional<std::pair<const u8*, tx::Words>> texture_memory(tx::This) {
    ::say(" tm");
    if (r(8) == 0) {
      ::say("-");
      return std::nullopt;
    }
    usize at = 0;
    if (r(16) != 0) {
      const u32 k = r(64);
      at = 0x1'0000'0000ull + usize{k} * 0x10000;
    }
    const u32 wi = r(3);
    u64 width = kWidths[wi];
    if (r(16) == 0) width |= u64{1} << 32;
    const u32 hi = r(3);
    const u32 di = r(2);
    const u32 levels = 1 + r(3);
    const u32 fi = r(2);
    tx::Words w{};
    w[0] = 3;
    w[4] = static_cast<u32>(width);
    w[5] = static_cast<u32>(width >> 32);
    w[6] = kHeights[hi];
    w[7] = kDepths[di] | (levels << 16);
    w[8] = kFormats[fi];
    return std::pair(reinterpret_cast<const u8*>(at), w);
  }
  u64 frame() {
    ::say(" fr");
    return r(1000);
  }
  std::string describe_at(u64 address, tx::This viewed) {
    return std::format("at {:#x} of {}", address, reinterpret_cast<usize>(viewed));
  }
  void line(const std::string& text) { ::say(" L{}", text); }
  bool query(const usize* addresses, u64* flags, usize n) {
    ::say(" q{}@{:x}", n, addresses[0]);
    if (r(8) == 0) return false;
    for (usize i = 0; i < n; ++i) flags[i] = r(4);
    return true;
  }
  bool read_byte(usize address) {
    ::say(" rb{:x}", address >> 12);
    return r(4) != 0;
  }
};

tx::AliasCalls stand_ins() {
  tx::AliasCalls c = tx::real_alias_calls();  // its desc: GetDesc
  c.host_resource = [](usize resource) -> ID3D12Resource* {
    say(" hr{}", resource);
    if (r(16) == 0) return nullptr;
    return fake(resource);
  };
  c.host_present = [] {
    say(" ho");
    return r(32) != 0;
  };
  c.footprints = [](const gpu::resource::ResourceDesc& desc, u32 parts, tx::Footprint* rows, u64* bytes) {
    say(" fp{}", parts);
    for (u32 i = 0; i < parts; ++i) {
      const u32 k = r(8);
      const u32 w = static_cast<u32>(desc.width);
      rows[i] = tx::Footprint{
          u64{i} * 0x10000 + (k == 0 ? 0x100 : 0), desc.format, w, desc.height, 1, (w * 4 + 255) & ~u32{255}};
    }
    const u32 z = r(16);
    *bytes = z == 0 ? 0 : u64{parts} * 0x10000;
  };
  c.uav_buffer = [](u64 bytes) -> ID3D12Resource* {
    say(" ub{:x}", bytes);
    if (r(8) == 0) return nullptr;
    const u32 n = 1000 + r(1000);
    return fake(n);
  };
  c.let_go = [](ID3D12Resource* buffer) { say(" rl{}", id(buffer)); };
  c.name = [](ID3D12Resource*, const std::string& text) { say(" nm{}", text); };
  c.say = [](usize placed, usize source, const gpu::resource::ResourceDesc& from, u32 parts,
             const gpu::resource::ResourceDesc& to) {
    say(" Lalias copies: a view placed in the memory of a texture the host writes, in another format, is read from "
        "that texture by a copy on the host view={:#x} texture={:#x} width={} height={} parts={} written_as={} "
        "read_as={}",
        placed, source, from.width, from.height, parts, static_cast<i32>(from.format), static_cast<i32>(to.format));
  };
  c.first_use = [](const gpu::list::HostList*, usize key) {
    say(" fu{}", key);
    return r(2) == 0;
  };
  c.source_used = [](const gpu::list::HostList*, usize source, u32 wanted) {
    say(" hs{}", source);
    if (r(8) == 0) return false;
    say(" us{}.{:x}", source, wanted);
    return r(2) == 0;
  };
  c.list_uses = [](const gpu::list::HostList*, usize resource, u32 state) { say(" lu{}.{:x}", resource, state); };
  c.formatviews_copies = [] { say(" fv"); };
  c.barrier = [](const gpu::list::HostList*, ID3D12Resource* buffer, u32 before, u32 after) {
    say(" br{}.{:x}.{:x}", id(buffer), before, after);
  };
  c.copy = [](const gpu::list::HostList*, const tx::CopyPlace& dst, const tx::CopyPlace& src) {
    say(" ct{}<{}", loc(dst), loc(src));
  };
  c.keep = [](const gpu::list::HostList*, ID3D12Resource* buffer) { say(" kp{}", id(buffer)); };
  c.host_list_note_op = [](const gpu::list::HostList*, const std::function<std::string()>& line) {
    say(" op[{}]", line());
  };
  c.host_timing_run = [] {
    say(" tr");
    return r(2) == 0;
  };
  c.copystat_where_wanted = [](std::string_view op) -> std::optional<std::string> {
    say(" ww{}", op);
    if (r(3) == 0) return std::nullopt;
    const u32 k = r(4);
    return std::format("k{}", k);
  };
  c.copystat_where_note = [](std::string key, std::string text) { say(" wn{}[{}]", key, text); };
  c.host_heap_kind = [](ID3D12Resource* resource) { return std::format("heap{}", id(resource) % 3); };
  return c;
}

tx::Held g_held;

std::pair<usize, usize> span() {
  const u32 k = r(16);
  if (k == 0) {
    const u32 hi = r(1 << 24);
    const usize at = ~usize{0} - usize{hi};
    const usize len = 1 + usize{r(1 << 26)};
    return {at, len};
  }
  const u32 block = r(1 << 16);
  const u32 off = r(1 << 16);
  const usize at = usize{block} * 0x10000 + usize{off};
  usize len = 0;
  if (k == 1) {
    len = 0;
  } else if (k == 2) {
    len = 1 + usize{r(1 << 25)};
  } else if (k < 8) {
    len = 1 + usize{r(16)};
  } else {
    len = 1 + usize{r(1 << 20)};
  }
  return {at, len};
}

void one_case(const tx::AliasCalls& calls) {
  Asks a;
  const u32 ops = 1 + r(4);
  for (u32 o = 0; o < ops; ++o) {
    const u32 k = r(16);
    if (k <= 3) {
      const usize res = 1 + usize{r(16)};
      say(" |U{}", res);
      tx::used_by(a, g_held, reinterpret_cast<tx::This>(res));
    } else if (k == 4) {
      const f64 f = kFrames[r(8)];
      say(" |N");
      tx::unfed_line_by(a, g_held, f);
    } else if (k <= 6) {
      const usize t = 1 + usize{r(16)};
      say(" |W{}", t);
      const bool w = tx::title_written(fake(t));
      say(" ={}", w ? 1 : 0);
    } else if (k <= 9) {
      const auto [at, len] = span();
      say(" |M{:x}.{:x}", at, len);
      const u64 n = tx::mapped_bytes_by(a, reinterpret_cast<const u8*>(at), len);
      say(" ={}", n);
    } else if (k <= 13) {
      const usize placed = 1 + usize{r(8)};
      const usize source = 1 + usize{r(8)};
      say(" |A{}.{}", placed, source);
      const bool done = tx::alias_with(calls, g_held, nullptr, placed, source);
      say(" ={}", done ? 1 : 0);
    } else {
      const usize res = 1 + usize{r(8)};
      say(" |F{}", res);
      tx::forget_by(g_held, res);
    }
  }
}

}  // namespace

int gpu_texture_diag_run(int argc, char** argv) {
  if (argc < 2 || std::string(argv[1]) != "gpu-texture-diag") return -1;
  const u64 n = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 2000;
  tx::detail::set_diagnostics(true);
  const tx::AliasCalls calls = stand_ins();
  g_mix = Mix{0x7e47'd1a6};
  for (u64 c = 0; c < n; ++c) {
    g_said.clear();
    one_case(calls);
    std::printf("%llu:%s\n", static_cast<unsigned long long>(c), g_said.c_str());
  }
  return 0;
}
