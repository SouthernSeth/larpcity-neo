// texture.rs's diagnostics (gpu/texture.h): what refdiff_gpu_texture_diag does not reach. Off (a release build's
// default) used asks nothing and counts nothing, unfed_line says nothing, and alias says no ops line and asks no
// timing; the real used and unfed_line through TextureHooks and the line sink (served, not a texture, the count since
// the last line and since the start, no frames); a width past 32 bits; title_written by flags and on a COM object;
// mapped_bytes on memory of ours by 64 KiB block, none where neither end is there. The rest against the Rust is the
// refdiff's.
#include <d3d12.h>
#include <windows.h>

#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "check.h"
#include "larp/gpu/texture.h"

using namespace larp;
namespace tx = larp::gpu::texture;
namespace td = larp::gpu::texture::detail;
using larp::gpu::resource::ResourceDesc;

#define CK(...) CHECK((__VA_ARGS__))

namespace {

std::vector<std::string> g_lines;
void sink(std::string_view line) { g_lines.emplace_back(line); }

struct Asks {
  int asked = 0;
  bool fed = false;
  u64 width = 64;
  bool serves(tx::This) {
    ++asked;
    return fed;
  }
  bool host_wrote(tx::This) {
    ++asked;
    return false;
  }
  std::optional<std::pair<const u8*, tx::Words>> texture_memory(tx::This) {
    ++asked;
    tx::Words w{};
    w[4] = static_cast<u32>(width);
    w[5] = static_cast<u32>(width >> 32);
    w[6] = 32;
    w[7] = 6 | (3u << 16);
    w[8] = 77;
    return std::pair(reinterpret_cast<const u8*>(usize{0x20000}), w);
  }
  u64 frame() { return 7; }
  std::string describe_at(u64, tx::This) { return "d"; }
  void line(const std::string& text) { g_lines.push_back(text); }
};

std::vector<std::string> g_did;

tx::AliasCalls calls() {
  tx::AliasCalls c;
  c.host_resource = [](usize r) { return reinterpret_cast<ID3D12Resource*>(r); };
  c.host_present = [] { return true; };
  c.desc = [](ID3D12Resource*) {
    ResourceDesc d{};
    d.dimension = 3;
    d.width = 64;
    d.height = 32;
    d.depth_or_array_size = 1;
    d.mip_levels = 1;
    d.format = 28;
    return d;
  };
  c.footprints = [](const ResourceDesc& d, u32 parts, tx::Footprint* rows, u64* bytes) {
    for (u32 i = 0; i < parts; ++i) rows[i] = tx::Footprint{u64{i} * 0x2000, d.format, 64, 32, 1, 256};
    *bytes = u64{parts} * 0x2000;
  };
  c.uav_buffer = [](u64) { return reinterpret_cast<ID3D12Resource*>(usize{500}); };
  c.let_go = [](ID3D12Resource*) {};
  c.name = [](ID3D12Resource*, const std::string&) {};
  c.say = [](usize, usize, const ResourceDesc&, u32, const ResourceDesc&) {};
  c.first_use = [](const gpu::list::HostList*, usize) { return true; };
  c.source_used = [](const gpu::list::HostList*, usize, u32) { return false; };
  c.list_uses = [](const gpu::list::HostList*, usize, u32) {};
  c.barrier = [](const gpu::list::HostList*, ID3D12Resource*, u32, u32) {};
  c.copy = [](const gpu::list::HostList*, const tx::CopyPlace&, const tx::CopyPlace&) {};
  c.keep = [](const gpu::list::HostList*, ID3D12Resource*) {};
  c.host_list_note_op = [](const gpu::list::HostList*, const std::function<std::string()>& line) {
    g_did.push_back(line());
  };
  c.host_timing_run = [] {
    g_did.emplace_back("tr");
    return true;
  };
  c.copystat_where_wanted = [](std::string_view) -> std::optional<std::string> {
    g_did.emplace_back("ww");
    return std::nullopt;
  };
  return c;
}

D3D12_RESOURCE_FLAGS g_flags = D3D12_RESOURCE_FLAG_NONE;
D3D12_RESOURCE_DESC* STDMETHODCALLTYPE get_desc(void*, D3D12_RESOURCE_DESC* out) {
  *out = D3D12_RESOURCE_DESC{};
  out->Flags = g_flags;
  return out;
}

}  // namespace

TEST(texture_diagnostics_off_keep_nothing) {
  td::set_diagnostics(false);
  td::set_line_sink(&sink);
  g_lines.clear();
  tx::Held h;
  Asks a;
  tx::used_by(a, h, reinterpret_cast<tx::This>(usize{1}));
  tx::unfed_line_by(a, h, 1.0);
  CK(a.asked == 0 && h.unfed[0] == 0 && h.unfed[1] == 0 && h.seen.empty() && g_lines.empty());
  tx::used(nullptr);
  tx::unfed_line(1.0);
  CK(g_lines.empty());
  g_did.clear();
  CK(tx::alias_with(calls(), h, nullptr, 1, 2) && g_did.empty());
  td::set_line_sink(nullptr);
  td::set_diagnostics(std::nullopt);
}

TEST(texture_diagnostics_used_and_unfed_line) {
  td::set_diagnostics(true);
  td::set_line_sink(&sink);
  td::reset_diagnostics();
  g_lines.clear();
  // Served by the title's events: not counted, nothing asked of its memory.
  tx::TextureHooks hooks;
  hooks.texevents_serves = [](tx::This) { return true; };
  tx::set_texture_hooks(hooks);
  tx::used(nullptr);
  // Not served, no texture there (null): counted, not named.
  tx::set_texture_hooks(tx::TextureHooks{});
  tx::used(nullptr);
  tx::used(nullptr);
  tx::unfed_line(4.0);
  tx::unfed_line(1.0);
  tx::unfed_line(0.0);
  tx::used(nullptr);
  tx::unfed_line(0.0);
  const std::string head =
      "  textures used before any statement of the title's or copy on the card reached them (a table's read, a "
      "copy's source, the upscaler's input; their host copies hold zeros) per frame: ";
  CK((g_lines == std::vector<std::string>{head + "0.50, since the start 2", head + "0.00, since the start 2",
                                          head + "NaN, since the start 2", head + "inf, since the start 3"}));
  // A width past 32 bits, and the description named once.
  g_lines.clear();
  tx::Held h;
  Asks a;
  a.width = (u64{1} << 32) | 64;
  tx::used_by(a, h, nullptr);
  tx::used_by(a, h, nullptr);
  CK(g_lines.size() == 1 && h.unfed[1] == 2);
  CK(g_lines[0] ==
     "a texture used before any statement of the title's or copy on the card reached it, of a description not named "
     "yet: 4294967360x32x6, 3 levels, format 77 frame=7 address=0x20000 texture=d");
  // Alias's ops line; the timing run asked, no note where copystat wants none.
  g_did.clear();
  CK(tx::alias_with(calls(), h, nullptr, 1, 2));
  CK((g_did == std::vector<std::string>{"alias copy of 0x2 into 0x1", "tr", "ww"}));
  td::reset_diagnostics();
  td::set_line_sink(nullptr);
  td::set_diagnostics(std::nullopt);
}

TEST(texture_title_written) {
  CK(tx::title_written_flags(0) && tx::title_written_flags(0x8) && tx::title_written_flags(0x40));
  CK(!tx::title_written_flags(0x1) && !tx::title_written_flags(0x2) && !tx::title_written_flags(0x4));
  // Through GetDesc, on an object whose only method is that.
  void* vtable[16] = {};
  vtable[10] = reinterpret_cast<void*>(&get_desc);
  void* object = vtable;
  auto* texture = reinterpret_cast<ID3D12Resource*>(&object);
  g_flags = D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE;
  CK(tx::title_written(texture));
  g_flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
  CK(!tx::title_written(texture));
  g_flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
  CK(!tx::title_written(texture));
}

TEST(texture_mapped_bytes) {
  constexpr usize kBlock = tx::kMappedBlock;
  auto* base = static_cast<u8*>(VirtualAlloc(nullptr, 4 * kBlock, MEM_RESERVE, PAGE_NOACCESS));
  CK(base != nullptr);
  CK(tx::mapped_bytes(base, 0) == 0);
  CK(tx::mapped_bytes(base, 4 * kBlock) == 0);
  // The middle block only: neither end there, none without a look between.
  CK(VirtualAlloc(base + kBlock, kBlock, MEM_COMMIT, PAGE_READWRITE) != nullptr);
  CK(tx::mapped_bytes(base, 3 * kBlock) == 0);
  // The first and third: by block, from a byte into the first to a byte into the fourth.
  CK(VirtualFree(base + kBlock, kBlock, MEM_DECOMMIT));
  CK(VirtualAlloc(base, kBlock, MEM_COMMIT, PAGE_READWRITE) != nullptr);
  CK(VirtualAlloc(base + 2 * kBlock, kBlock, MEM_COMMIT, PAGE_READWRITE) != nullptr);
  base[2 * kBlock] = 1;  // in the working set
  CK(tx::mapped_bytes(base + 0x100, 3 * kBlock) == (kBlock - 0x100) + kBlock);
  CK(tx::mapped_bytes(base + 2 * kBlock + 8, 16) == 16);
  VirtualFree(base, 0, MEM_RELEASE);
}
