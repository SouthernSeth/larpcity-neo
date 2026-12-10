// mips.rs's diagnostics: what refdiff_gpu_mips_diag does not reach. Off (a
// release build's default) nothing is counted, the line says only the
// premises, and LARP_KEPT_CHECK is off with them; the counts at their sites
// on the host's device; the check of a found texture read again, with the
// same bytes and with others; a loaded handle's counts. The lines and the
// comparisons against the Rust are the refdiff's.
#include <windows.h>
#include <d3d12.h>

#include <array>
#include <cstring>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "check.h"
#include "larp/gpu/formats.h"
#include "larp/gpu/mips.h"
#include "larp/gpu/texevents.h"

using namespace larp;
namespace mp = larp::gpu::mips;
namespace md = larp::gpu::mips::detail;
namespace tx = larp::gpu::texevents;
namespace rs = larp::gpu::resource;

#define CK(...) CHECK((__VA_ARGS__))

namespace {

ID3D12Device* g_device = nullptr;
std::vector<std::string> g_lines;
void sink(std::string_view line) { g_lines.emplace_back(line); }

bool host_device() {
  if (g_device != nullptr) return true;
  const HMODULE module = LoadLibraryExW(L"d3d12.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
  if (module == nullptr) return false;
  using Create = HRESULT(WINAPI*)(IUnknown*, D3D_FEATURE_LEVEL, REFIID, void**);
  const auto create = reinterpret_cast<Create>(reinterpret_cast<void*>(GetProcAddress(module, "D3D12CreateDevice")));
  if (create == nullptr) return false;
  return SUCCEEDED(
             create(nullptr, D3D_FEATURE_LEVEL_11_0, __uuidof(ID3D12Device), reinterpret_cast<void**>(&g_device))) &&
         g_device != nullptr;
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

// The hooks of a host with the device and a card with room, the diagnostics
// kept and their lines in g_lines; false: this machine has none.
bool with_host() {
  if (!host_device()) return false;
  rs::ResourceHooks resource;
  resource.host_device = [] { return g_device; };
  resource.texheap_texture = [](const rs::ResourceDesc* desc, u32 state) -> ID3D12Resource* {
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
  hooks.host_upload_buffer = &upload_buffer;
  tx::set_texevents_hooks(hooks);
  mp::MipsHooks card;
  card.cardmem_figures = [](mp::CardFigures* out) {
    *out = mp::CardFigures{u64{1} << 30, u64{7680} << 20, u64{512} << 20, u64{8192} << 20};
    return true;
  };
  mp::set_mips_hooks(card);
  md::reset();
  tx::detail::reset();
  md::set_diagnostics(true);
  md::set_line_sink(&sink);
  g_lines.clear();
  return true;
}

void without_host() {
  md::reset();
  tx::detail::reset();
  md::set_diagnostics(std::nullopt);
  md::set_kept_check(std::nullopt);
  md::set_line_sink(nullptr);
  mp::set_mips_hooks({});
  tx::set_texevents_hooks({});
  rs::set_resource_hooks({});
}

rs::Words tex2d(u64 width, u32 height, u32 format, u16 mips) {
  rs::ResourceDesc d{};
  d.dimension = gpu::formats::kTexture2d;
  d.width = width;
  d.height = height;
  d.depth_or_array_size = 1;
  d.mip_levels = mips;
  d.format = format;
  d.sample_count = 1;
  rs::Words w;
  std::memcpy(w.data(), &d, sizeof d);
  return w;
}

std::vector<u8> pattern(usize n, u8 salt) {
  std::vector<u8> bytes(n);
  for (usize i = 0; i < n; ++i) bytes[i] = static_cast<u8>((i * 31) ^ (i >> 8) ^ salt);
  return bytes;
}

// One read of `handle` for [offset, offset + len) of `memory`, landed whole.
void read_whole(u64 handle, const std::vector<u8>& memory, u64 offset, u64 len) {
  u8* const at = mp::read_into(handle, offset, len);
  mp::Destination d = mp::destination(reinterpret_cast<usize>(at), static_cast<usize>(len));
  if (d.kind != mp::Destination::Kind::Buffer) return;
  std::memcpy(d.hold.data(), memory.data() + offset, static_cast<usize>(len));
  mp::landed(std::move(d), true);
}

usize lines_with(std::string_view text) {
  usize n = 0;
  for (const std::string& l : g_lines) n += l.find(text) != std::string::npos ? 1 : 0;
  return n;
}

}  // namespace

TEST(gpu_mips_diagnostics_off_keep_nothing) {
  without_host();
  md::set_diagnostics(false);
  md::set_kept_check(true);
  md::set_line_sink(&sink);
  g_lines.clear();
  CK(!mp::diagnostics() && !mp::kept_check());
  md::add(md::kReads, 5);
  mp::not_read(100);
  mp::remade(3);
  mp::given_up(10, 20, 0);
  mp::release(mp::kHandle | 0x40);
  for (usize i = 0; i < md::kCounts; ++i) CK(md::frame_count(i) == 0);
  // The premise said, and the line says the premises only, once their count
  // moved.
  CK(g_lines.size() == 1 && g_lines[0].starts_with("mip handles: a premise is wrong: a handle not known"));
  mp::line(1.0);
  CK(g_lines.size() == 2 && g_lines[1].starts_with("mip handles: premises found wrong") &&
     lines_with("a handle not known 1") == 1);
  mp::line(1.0);
  CK(g_lines.size() == 2);
  // On, the check follows the tests' word, and the launch's when they give none.
  md::set_diagnostics(true);
  CK(mp::diagnostics() && mp::kept_check());
  md::set_kept_check(false);
  CK(!mp::kept_check());
  md::add(md::kCounts, 1);
  CK(md::frame_count(md::kCounts) == 0);
  without_host();
}

TEST(gpu_mips_diagnostics_line_and_counts_reset) {
  without_host();
  md::set_diagnostics(true);
  md::set_line_sink(&sink);
  g_lines.clear();
  md::add(md::kHandedWhole, 3);
  md::add(md::kReadBytes, 4'000'000);
  mp::not_read(2'000'000);
  // Two frames: half of each; the counts start again after the line.
  md::line_at(2.0, md::Sizes{3, 1, 2, 1, 5'000'000});
  REQUIRE(g_lines.size() == 3);
  CK(g_lines[0].starts_with("mip handles per frame: handed out 1.50 whole, 0.00 in place;") &&
     g_lines[0].find("reads into transient buffers 0.00, 2.00 MB;") != std::string::npos &&
     g_lines[0].ends_with("now 3 handles, 1 buffers waiting for bytes"));
  CK(g_lines[1].starts_with("loaded handles per frame: handed out 0.00,") &&
     g_lines[1].find("(waited 0.000 ms each)") != std::string::npos);
  // (No card's figures given: not reported.)
  CK(g_lines[2].find("reads not made 0.50, 1.00 MB;") != std::string::npos &&
     g_lines[2].ends_with("now 1 kept textures, 5.0 MB, 1 shown; the card: not reported"));
  CK(md::frame_count(md::kHandedWhole) == 0);
  // Nothing counted and nothing kept: no line.
  md::line_at(1.0, md::Sizes{});
  CK(g_lines.size() == 3);
  md::add(md::kDropped, 1);
  md::reset();
  CK(md::frame_count(md::kDropped) == 0);
  without_host();
}

TEST(gpu_mips_diagnostics_count_at_their_sites) {
  if (!with_host()) return;
  const rs::Words desc = tex2d(64, 64, 28, 7);
  const rs::Words key = rs::placed_desc_key(desc);
  const auto layout = rs::placed_layout(key);
  REQUIRE(layout.has_value());
  const usize size = static_cast<usize>(layout->size);
  const std::vector<u8> memory = pattern(size, 3);
  mp::Range range;
  range.texinfo = 0x1000;
  range.desc = desc;
  range.size = size;
  range.cpu_read = true;
  const u64 handle = mp::hand_out(range);
  read_whole(handle, memory, 0, size);
  mp::issued(handle);
  CK(md::frame_count(md::kHandedWhole) == 1 && md::frame_count(md::kHandedInPlace) == 0);
  CK(md::frame_count(md::kReads) == 1 && md::frame_count(md::kReadBytes) == size);
  CK(md::frame_count(md::kDetiledBytes) > 0 && md::frame_count(md::kExchanged) == 1);
  std::array<u32, 16> view{};
  view[10] = static_cast<u32>(handle);
  view[11] = static_cast<u32>(handle >> 32);
  mp::view_of(key, view, 0, false);
  mp::view_of(key, view, 0, true);
  CK(md::frame_count(md::kViews) == 1 && md::frame_count(md::kViewsDevice) == 1);
  mp::release(handle);
  CK(md::frame_count(md::kReleased) == 1);
  mp::given_up(10, 20, 0);
  CK(md::frame_count(md::kDiscardedBytes) == 10 && md::frame_count(md::kResetBytes) == 20);
  // A loaded handle: handed out, detiled at the place, named by nothing.
  mp::Loaded loaded;
  loaded.texture = 0x4000;
  loaded.desc = desc;
  loaded.memory = reinterpret_cast<usize>(memory.data());
  loaded.size = size;
  const u64 l = mp::hand_out_loaded(loaded);
  CK(md::frame_count(md::kLoadedHanded) == 1 && md::frame_count(md::kLoadedBytes) > 0);
  // Its range lies outside the arena (no pager here).
  CK(mp::placed_pages({}).empty() && md::frame_count(md::kOutsideArena) == 1 &&
     md::frame_count(md::kOutsideBytes) == size);
  CK(mp::object_asked(mp::kHandle | 0x40, desc, 0).kind == rs::AtHandle::Mip &&
     md::frame_count(md::kObjectsAsked) == 1);
  mp::field_names(l, false);
  CK(md::frame_count(md::kUnnamed) == 1 && md::frame_count(md::kLoadedReleased) == 1 && !mp::is_loaded(l));
  without_host();
}

TEST(gpu_mips_kept_check_reads_a_found_texture_again_and_compares) {
  if (!with_host()) return;
  md::set_kept_check(true);
  const rs::Words desc = tex2d(64, 64, 28, 7);
  const rs::Words key = rs::placed_desc_key(desc);
  const auto layout = rs::placed_layout(key);
  REQUIRE(layout.has_value());
  const usize size = static_cast<usize>(layout->size);
  const std::vector<u8> memory = pattern(size, 9);
  mp::Range range;
  range.kind = mp::Kind::InPlace;
  range.texinfo = 0x2000;
  range.desc = desc;
  range.first = 3;
  range.size = size;
  range.content = mp::Content{0xABCD, 5};
  const u64 handle = mp::hand_out(range);
  const u64 from3 = md::place(*layout, 3, 0).first;
  read_whole(handle, memory, from3, size - from3);
  mp::issued(handle);
  std::vector<mp::Op> ops = mp::take();
  REQUIRE(ops.size() == 2 && ops[1].kind == mp::Op::Kind::Shows);
  const std::shared_ptr<tx::Hosted> low = ops[1].into;
  REQUIRE(low->texture(tx::Maker::Drain) != nullptr);
  mp::release(handle);
  CK(md::sizes().kept == 1 && md::frame_count(md::kKeptEntered) == 1 && md::frame_count(md::kNotFound) == 1);
  // Found, and read all the same: the same bytes, the same hashes.
  range.texinfo = 0x3000;
  const u64 other = mp::hand_out(range);
  CK(md::frame_count(md::kFromKept) == 1 && mp::wants_reads(other));
  read_whole(other, memory, from3, size - from3);
  mp::issued(other);
  ops = mp::take();
  // (The check's detiling queues no upload: the found texture is shown.)
  REQUIRE(ops.size() == 1 && ops[0].kind == mp::Op::Kind::Shows && ops[0].into == low);
  CK(md::frame_count(md::kCheckCompared) == 4 && md::frame_count(md::kCheckDifferent) == 0 &&
     md::frame_count(md::kCheckUncompared) == 0);
  CK(md::wrong(md::kKeptRead) == 0 && md::wrong(md::kKeptDifferent) == 0);
  mp::release(other);
  // Other bytes under the same name: every piece differs, said with its piece.
  range.texinfo = 0x4000;
  const u64 third = mp::hand_out(range);
  CK(md::frame_count(md::kFromKept) == 2);
  read_whole(third, pattern(size, 10), from3, size - from3);
  mp::issued(third);
  CK(md::frame_count(md::kCheckCompared) == 8 && md::frame_count(md::kCheckDifferent) == 4 &&
     md::wrong(md::kKeptDifferent) == 4);
  CK(lines_with(
         "kept mip textures: the check: Name { path: 43981, index: 5, first: 3 }: level 3 slice 0 read by handle") ==
         1 &&
     lines_with("(InPlace, shifted false) differs from what filled the found texture there (read by a handle InPlace, "
                "shifted false)") == 5 &&
     lines_with("a premise is wrong: a piece of a found texture detiled again differs") == 1);
  mp::release(third);
  // With the check off a found change reads nothing.
  md::set_kept_check(false);
  const u64 fourth = mp::hand_out(range);
  CK(!mp::wants_reads(fourth));
  mp::release(fourth);
  without_host();
}
