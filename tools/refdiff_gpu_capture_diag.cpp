// `refdiff gpu-capture-diag <n>` (refdiff-rs gpu_capture_diag: capture.rs as it is, built with its diagnostics
// feature, on stand-in D3D12 objects and a capture folder in the temp directory; its src/driver.rs draws the same).
// One environment for the run: a capture folder, LARP_CAPTURE_WORLD on, LARP_CAPTURE_FRAMES=3 (frame 3 listed; a
// capture asked for on demand runs 3 frames). A case may end the world first (the next frame of 500 draws or more is
// its first again), may run a stretch of 20 to 25 frames of 310 lines each (the ring before the world fills), then
// runs 4 to 19 of: a present (on by 0 to 2, or back to a frame under 40), the capture key, a file named `now` made,
// a directory made where a frame's ops file goes (its file cannot be made), a burst of operations' lines on one of
// three lists (1 to 4, or 280 to 339), one inside keep_last_op, the draws of a present (frame_drew), a probe of a
// stand-in texture and black of what it read, probeable, listed. At the end of a case, the folder's files made or
// changed since the last case are printed (what was added to the end of a file seen before, or the whole: up to 1500
// bytes as they are; longer, their length, lines, FNV-1a hash, first and last two lines). The folder is kept in
// memory here; the D3D12 calls are said by the stand-ins as the Rust's stand-in objects say them.
// shader_replace.h first: its `interface` names are a macro once windows.h is in (capture.h).
// clang-format off
#include "larp/gpu/shader_replace.h"
#include "larp/gpu/capture.h"
// clang-format on

#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

using namespace larp;

namespace {

namespace cp = gpu::capture;
namespace cd = gpu::capture::detail;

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

constexpr std::array<usize, 3> kLists = {0x1000, 0x7ff6'1234'5678, 0};
constexpr std::array<i32, 10> kFormats = {27, 28, 29, 87, 90, 91, 2, 10, 26, 88};
constexpr std::array<i32, 3> kDimensions = {1, 2, 4};
constexpr std::array<u64, 7> kWidths = {64, 63, 1920, 1280, 640, 0x1'0000'0100, 100};
constexpr std::array<u32, 7> kHeights = {64, 63, 1080, 720, 360, 0, 4000};
constexpr std::array<u32, 4> kBounds = {1, 8, 9, 256};
constexpr std::array<u64, 5> kDrew = {0, 100, 499, 500, 900};

constexpr std::string_view kFolder = "F:\\cap";

void say(const std::string& line) { std::printf("%s\n", line.c_str()); }

// ---- The folder, in memory: its files' bytes, the directories made where a file goes, the file `now`.

std::map<std::string, std::string> g_files;
std::set<std::string> g_dirs;
bool g_now = false;

std::string name_of(std::string_view path) {
  const std::string prefix = std::string(kFolder) + "\\";
  if (!path.starts_with(prefix)) std::abort();
  return std::string(path.substr(prefix.size()));
}

// ---- The stand-in D3D12 objects: numbered (the device 7, the list 9, the texture 1, buffers from 100), each
// resource with its bytes.

struct Fake {
  u64 id = 0;
  std::vector<u8> bytes;
};
std::vector<std::unique_ptr<Fake>> g_fakes;
Fake* make(u64 id) {
  g_fakes.push_back(std::make_unique<Fake>());
  g_fakes.back()->id = id;
  return g_fakes.back().get();
}
u64 id_of(const void* p) { return p == nullptr ? 0 : static_cast<const Fake*>(p)->id; }

u32 g_create = 2;
bool g_map_ok = true;
D3D12_RESOURCE_DESC g_desc{};
u64 g_next_id = 100;
u64 g_presented = 0;

std::optional<std::string> env(std::string_view name) {
  if (name == "LARP_CAPTURE") return std::string(kFolder);
  if (name == "LARP_CAPTURE_FRAMES") return std::string("3");
  return std::nullopt;
}

bool switch_on(std::string_view name) { return name == "LARP_CAPTURE_WORLD"; }

bool remove_file(std::string_view path) {
  if (name_of(path) != "now") return false;
  return std::exchange(g_now, false);
}

std::optional<std::string> write_file(std::string_view path, std::span<const u8> bytes) {
  const std::string name = name_of(path);
  if (g_dirs.contains(name)) return std::string("a directory (stand-in)");
  g_files[name].assign(reinterpret_cast<const char*>(bytes.data()), bytes.size());
  return std::nullopt;
}

void log_line(Level level, std::string_view text) {
  const char* l = level == Level::Warn ? "W" : level == Level::Debug ? "D" : level == Level::Trace ? "T" : "?";
  say(std::format("{}: {}", l, text));
}

// An open file: its name.
struct Open {
  std::string name;
};

void* create_file(std::string_view path) {
  const std::string name = name_of(path);
  if (g_dirs.contains(name)) return nullptr;
  g_files[name].clear();
  return new Open{name};
}
void append_file(void* file, std::string_view text) { g_files[static_cast<Open*>(file)->name] += text; }
void close_file(void* file) { delete static_cast<Open*>(file); }

D3D12_RESOURCE_DESC get_desc(ID3D12Resource* resource) {
  say(std::format("  desc r{}", id_of(resource)));
  return g_desc;
}

HRESULT create_committed(ID3D12Device*, const D3D12_HEAP_PROPERTIES& h, D3D12_HEAP_FLAGS flags,
                         const D3D12_RESOURCE_DESC& d, D3D12_RESOURCE_STATES state, ID3D12Resource** out) {
  std::string line = std::format(
      "  create heap {} {} {} {} {} flags {} dim {} align {} width {} height {} depth {} mips {} format {} samples "
      "{}/{} layout {} rflags {} state {} clear 1 iid 1",
      static_cast<i32>(h.Type), static_cast<i32>(h.CPUPageProperty), static_cast<i32>(h.MemoryPoolPreference),
      h.CreationNodeMask, h.VisibleNodeMask, static_cast<i32>(flags), static_cast<i32>(d.Dimension), d.Alignment,
      d.Width, d.Height, d.DepthOrArraySize, d.MipLevels, static_cast<i32>(d.Format), d.SampleDesc.Count,
      d.SampleDesc.Quality, static_cast<i32>(d.Layout), static_cast<i32>(d.Flags), static_cast<i32>(state));
  if (g_create == 0) {
    say(line + " -> fail");
    *out = nullptr;
    return E_OUTOFMEMORY;
  }
  if (g_create == 1) {
    say(line + " -> none");
    *out = nullptr;
    return S_OK;
  }
  const u64 id = g_next_id++;
  say(line + std::format(" -> r{}", id));
  Fake* f = make(id);
  f->bytes.assign(static_cast<usize>(d.Width), 0);
  *out = reinterpret_cast<ID3D12Resource*>(f);
  return S_OK;
}

void committed(const D3D12_HEAP_PROPERTIES& heap, ID3D12Resource* resource) {
  say(std::format("  committed heap {} r{}", static_cast<i32>(heap.Type), id_of(resource)));
}

std::string location(const D3D12_TEXTURE_COPY_LOCATION& l) {
  const u64 r = id_of(l.pResource);
  if (l.Type == D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT) {
    const D3D12_SUBRESOURCE_FOOTPRINT& f = l.PlacedFootprint.Footprint;
    return std::format("r{} placed {} f{} {}x{}x{} p{}", r, l.PlacedFootprint.Offset, static_cast<i32>(f.Format),
                       f.Width, f.Height, f.Depth, f.RowPitch);
  }
  return std::format("r{} type {} sub {}", r, static_cast<i32>(l.Type), l.SubresourceIndex);
}

void copy_texture_box(ID3D12GraphicsCommandList* list, const D3D12_TEXTURE_COPY_LOCATION& to,
                      const D3D12_TEXTURE_COPY_LOCATION& from, const D3D12_BOX& b) {
  say(std::format("  copy l{} to {} at 0,0,0 from {} box {},{},{},{},{},{}", id_of(list), location(to), location(from),
                  b.left, b.top, b.front, b.right, b.bottom, b.back));
}

HRESULT map(ID3D12Resource* resource, void** data) {
  say(std::format("  map r{} 0 1 -> {}", id_of(resource), g_map_ok ? 1 : 0));
  if (!g_map_ok) return E_OUTOFMEMORY;
  *data = reinterpret_cast<Fake*>(resource)->bytes.data();
  return S_OK;
}

void unmap(ID3D12Resource* resource) { say(std::format("  unmap r{} 0 1", id_of(resource))); }

cp::CaptureCalls stand_ins() {
  cp::CaptureCalls c;
  c.env = &env;
  c.switch_on = &switch_on;
  c.presented = [] { return g_presented; };
  c.remove_file = &remove_file;
  c.write_file = &write_file;
  c.log = &log_line;
  c.get_desc = &get_desc;
  c.create_committed = &create_committed;
  c.committed = &committed;
  c.map = &map;
  c.unmap = &unmap;
  c.create_file = &create_file;
  c.append_file = &append_file;
  c.close_file = &close_file;
  c.copy_texture_box = &copy_texture_box;
  return c;
}

u64 fnv(std::string_view bytes) {
  u64 h = 0xcbf2'9ce4'8422'2325ull;
  for (const char b : bytes) h = (h ^ static_cast<u8>(b)) * 0x100'0000'01b3ull;
  return h;
}

std::vector<std::string_view> split_lines(std::string_view text) {
  std::vector<std::string_view> out;
  for (;;) {
    const usize at = text.find('\n');
    out.push_back(text.substr(0, at));
    if (at == std::string_view::npos) return out;
    text.remove_prefix(at + 1);
  }
}

void say_files(std::map<std::string, std::string>& seen) {
  for (const auto& [name, bytes] : g_files) {
    const auto old = seen.find(name);
    if (old != seen.end() && old->second == bytes) continue;
    // Lines added to the end of what was seen: those alone.
    std::string said;
    usize from = 0;
    if (old != seen.end() && bytes.starts_with(old->second)) {
      said = std::format("+{} of ", bytes.size() - old->second.size());
      from = old->second.size();
    }
    const std::string_view text = std::string_view(bytes).substr(from);
    const std::vector<std::string_view> lines = split_lines(text);
    if (text.size() <= 1500) {
      say(std::format(" file {} {}{} bytes", name, said, bytes.size()));
      for (const std::string_view l : lines) say(std::format("  | {}", l));
    } else {
      say(std::format(" file {} {}{} bytes {} lines hash {:016x}", name, said, bytes.size(), lines.size(), fnv(text)));
      for (usize i = 0; i < 2; ++i) say(std::format("  | {}", lines[i]));
      say("  ...");
      for (usize i = lines.size() - 2; i < lines.size(); ++i) say(std::format("  | {}", lines[i]));
    }
    seen[name] = bytes;
  }
}

std::string levels() {
  std::string out = "[";
  for (const u8 l : cp::recent_levels()) {
    if (out.size() > 1) out += ", ";
    out += std::to_string(l);
  }
  return out + "]";
}

int cases(u64 n) {
  const cp::CaptureCalls saved = cp::capture_calls();
  cp::set_capture_calls(stand_ins());
  cd::forget_for_tests();
  cd::forget_diagnostics_for_tests();
  cd::set_diagnostics(true);
  auto* const device = reinterpret_cast<ID3D12Device*>(make(7));
  auto* const list = reinterpret_cast<ID3D12GraphicsCommandList*>(make(9));
  auto* const texture = reinterpret_cast<ID3D12Resource*>(make(1));

  Mix m{0xca97'00d1};
  u64 drawn = 0;
  u64 whats = 0;
  std::map<std::string, std::string> seen;
  for (u64 c = 0; c < n; ++c) {
    say(std::format("case {}", c));
    if (m.below(4) == 0) {
      say(" world over");
      cd::set_world(~u64{0});
    }
    if (m.below(16) == 0) {
      // A stretch of frames before the world, 310 lines each: the ring fills.
      const u32 frames = 20 + m.below(6);
      const u64 before = whats;
      for (u32 f = 0; f < frames; ++f) {
        g_presented += 1;
        for (u32 k = 0; k < 310; ++k) cp::op(kLists[0], [&] { return std::format("draw {}", ++whats); });
      }
      say(std::format(" stretch {} to {}: {} made, last_op {}", frames, g_presented, whats - before, cp::last_op()));
    }
    const u32 steps = 4 + m.below(16);
    for (u32 s = 0; s < steps; ++s) {
      const u32 what = m.below(21);
      if (what <= 2) {
        const u32 k = m.below(8);
        if (k == 0) {
          g_presented = m.below(40);
        } else {
          g_presented += k % 3;
        }
        say(std::format(" presented {}", g_presented));
      } else if (what == 3) {
        say(" key");
        cp::key();
      } else if (what == 4) {
        say(" now file");
        g_now = true;
      } else if (what == 5) {
        const u64 frame = g_presented + 1 + m.below(4);
        say(std::format(" block {}", frame));
        // As std::fs::create_dir: nothing where a file or directory of the name is.
        const std::string name = std::format("frame-{}-ops.txt", frame);
        if (!g_files.contains(name)) g_dirs.insert(name);
      } else if (what <= 11) {
        const usize l = kLists[m.below(3)];
        const u32 count = m.below(12) == 0 ? 280 + m.below(60) : 1 + m.below(4);
        const u64 before = whats;
        for (u32 k = 0; k < count; ++k) cp::op(l, [&] { return std::format("draw {}", ++whats); });
        say(std::format(" ops {:#x} {}: {} made, last_op {}", l, count, whats - before, cp::last_op()));
      } else if (what == 12) {
        const usize l = kLists[m.below(3)];
        const u64 before = cp::last_op();
        const u64 r = cp::keep_last_op([&] {
          cp::op(l, [&] { return std::format("wait {}", ++whats); });
          return cp::last_op();
        });
        say(std::format(" keep {:#x}: last_op {} {} {}", l, before, r, cp::last_op()));
      } else if (what <= 14) {
        drawn += kDrew[m.below(5)];
        say(std::format(" drew {} {}", g_presented, drawn));
        cp::frame_drew(g_presented, drawn);
      } else if (what <= 17) {
        const i32 format = kFormats[m.below(10)];
        const u32 samples = m.below(8) == 0 ? 4 : 1;
        const i32 dimension = m.below(8) == 0 ? kDimensions[m.below(3)] : 3;
        const u64 width = kWidths[m.below(7)];
        const u32 height = kHeights[m.below(7)];
        const u32 create = m.below(6);
        say(std::format(" probe f{} s{} d{} {}x{} create {}", format, samples, dimension, width, height, create));
        g_desc = D3D12_RESOURCE_DESC{};
        g_desc.Dimension = static_cast<D3D12_RESOURCE_DIMENSION>(dimension);
        g_desc.Width = width;
        g_desc.Height = height;
        g_desc.DepthOrArraySize = 1;
        g_desc.MipLevels = 1;
        g_desc.Format = static_cast<DXGI_FORMAT>(format);
        g_desc.SampleDesc = DXGI_SAMPLE_DESC{samples, 0};
        g_create = create;
        ID3D12Resource* const buffer = cp::probe(device, list, texture);
        if (buffer == nullptr) {
          say("  probe none");
        } else {
          say(std::format("  probe r{}", id_of(buffer)));
          const u32 bound = kBounds[m.below(4)];
          std::vector<u8>& bytes = reinterpret_cast<Fake*>(buffer)->bytes;
          for (usize i = 0; i < 16; ++i) {
            for (usize k = 0; k < 4; ++k) {
              const u8 v = static_cast<u8>(m.below(bound));
              bytes[i * 512 + k] = v;
            }
            bytes[i * 512 + 4] = 0xc8;
          }
          const u32 ok = m.below(6);
          g_map_ok = ok != 0;
          const bool black = cp::black(buffer);
          say(std::format("  black {} levels {}", black ? 1 : 0, levels()));
        }
      } else if (what == 18) {
        const i32 format = kFormats[m.below(10)];
        const u32 samples = 1 + m.below(2);
        const auto dimension = static_cast<i32>(m.below(5));
        const u64 width = kWidths[m.below(7)];
        const u64 height = kHeights[m.below(7)];
        const bool p = cd::probeable(format, samples, dimension, width, height);
        say(std::format(" probeable f{} s{} d{} {}x{} {}", format, samples, dimension, width, height, p ? 1 : 0));
      } else if (what == 19) {
        const u64 frame = g_presented + m.below(4);
        const bool l = cp::listed(frame);
        say(std::format(" listed {} {}", frame, l ? 1 : 0));
      } else {
        say(std::format(" last_op {}", cp::last_op()));
      }
    }
    say(std::format(" now file {}", g_now ? 1 : 0));
    say_files(seen);
  }
  cd::forget_diagnostics_for_tests();
  cd::forget_for_tests();
  cd::set_diagnostics(std::nullopt);
  cp::set_capture_calls(saved);
  return 0;
}

}  // namespace

// The mode of this file; -1 where `argv[1]` is not it.
int gpu_capture_diag_run(int argc, char** argv) {
  if (argc >= 3 && std::strcmp(argv[1], "gpu-capture-diag") == 0) return cases(std::strtoull(argv[2], nullptr, 10));
  return -1;
}
