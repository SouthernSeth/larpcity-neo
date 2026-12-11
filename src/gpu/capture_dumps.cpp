// capture.rs's diagnostics, second part (larp-gpu at 06c7b857; gpu/capture.h): the target dumps (dumped, note_target,
// dump_targets, dump_one, stencil_values, to_rgba with half and small_float), the cells (probe_cells, cells_of_draw,
// dump_cells) and the bytes (LARP_DUMP_DRAW_BYTES: its parser, bytes_wanted, draw_bytes, dump_bytes). Built always,
// kept when diagnostics(). What they ask of host, resource and barriers goes through CaptureCalls' entries.
// shader_replace.h first: its `interface` names are a macro once windows.h is in (capture.h).
// clang-format off
#include "larp/gpu/shader_replace.h"
#include "larp/gpu/capture.h"
// clang-format on

#include <algorithm>
#include <atomic>
#include <bit>
#include <charconv>
#include <cmath>
#include <format>
#include <limits>
#include <mutex>
#include <tuple>
#include <unordered_map>
#include <utility>

#include "larp/core/switch.h"
#include "larp/gpu/resource.h"

namespace larp::gpu::capture {

namespace {

constexpr u64 kNone = ~u64{0};
constexpr f32 kF32Max = std::numeric_limits<f32>::max();

// The grid probe_cells reads: cells across and down; the readback buffer's slots (512 bytes each).
constexpr u32 kCellsX = 8;
constexpr u32 kCellsY = 6;
constexpr u64 kSlot = 512;
constexpr u64 kCellSlots = u64{1} << 20;
// Slots of draw_bytes' readback buffer (8 MiB).
constexpr u64 kBytesSlots = u64{1} << 12;
// barriers.rs's ACCESS_COPY_SOURCE; a bound target's legacy state (RENDER_TARGET).
constexpr u32 kAccessCopySource = 0x800;
constexpr u32 kRenderTarget = 0x4;

const CaptureCalls& C() { return capture_calls(); }

void debug(std::string text) { C().log(Level::Debug, text); }
void warn(std::string text) { C().log(Level::Warn, text); }

// std::env::var(name).ok(): the value if set and UTF-8.
std::optional<std::string> var(std::string_view name) {
  std::optional<std::string> v = C().env(name);
  if (v && !shader_replace::wpath::is_str(*v)) return std::nullopt;
  return v;
}

// Rust's f32::min and f32::max as built for x86-64 (a NaN gives the other; between equal values, signed zeros
// included, `other`: minss/maxss).
f32 rmin(f32 self, f32 other) noexcept {
  if (std::isnan(self)) return other;
  if (std::isnan(other)) return self;
  return self < other ? self : other;
}
f32 rmax(f32 self, f32 other) noexcept {
  if (std::isnan(self)) return other;
  if (std::isnan(other)) return self;
  return self > other ? self : other;
}
// Rust's `as u8` of an f32: saturating, NaN 0.
u8 as_u8(f32 v) noexcept {
  if (std::isnan(v) || v <= 0.0f) return 0;
  if (v >= 255.0f) return 255;
  return static_cast<u8>(v);
}
// Rust's f32::clamp (a NaN stays one).
f32 clamp01(f32 v) noexcept {
  if (v < 0.0f) v = 0.0f;
  if (v > 1.0f) v = 1.0f;
  return v;
}

u16 u16_at(std::span<const u8> b, usize i) { return static_cast<u16>(b[2 * i] | (b[2 * i + 1] << 8)); }
u32 u32_at(std::span<const u8> b, usize i) {
  return static_cast<u32>(b[4 * i]) | (static_cast<u32>(b[4 * i + 1]) << 8) | (static_cast<u32>(b[4 * i + 2]) << 16) |
         (static_cast<u32>(b[4 * i + 3]) << 24);
}
f32 f32_at(std::span<const u8> b, usize i) { return std::bit_cast<f32>(u32_at(b, i)); }

// Rust's `{:?}` of a slice of what `each` says.
template <class T, class F>
std::string debug_list(std::span<const T> items, F&& each) {
  std::string out = "[";
  for (usize i = 0; i < items.size(); ++i) {
    if (i != 0) out += ", ";
    out += each(items[i]);
  }
  return out + "]";
}

// ---- the target dumps

std::mutex g_targets_mu;
// Title textures a dumped frame renders to or writes, in first-use order, with their host copies.
std::vector<std::pair<usize, std::shared_ptr<resource::HostTexture>>> g_targets;

// LARP_DUMP_TARGETS, read once (forget_dumps_for_tests: again).
std::mutex g_all_mu;
std::optional<bool> g_all;
bool all_targets() {
  const std::lock_guard guard(g_all_mu);
  if (!g_all) g_all = C().switch_on("LARP_DUMP_TARGETS");
  return *g_all;
}

// LARP_DUMP_DRAW_BYTES, parsed once; the old value is left alive when forgotten (a caller may hold it).
std::mutex g_switch_mu;
std::atomic<const std::vector<BytesWanted>*> g_switch{nullptr};
const std::vector<BytesWanted>& bytes_switch() {
  if (const auto* v = g_switch.load(std::memory_order_acquire)) return *v;
  const std::lock_guard guard(g_switch_mu);
  if (const auto* v = g_switch.load(std::memory_order_relaxed)) return *v;
  const auto* made = new std::vector<BytesWanted>(detail::parse_bytes(var("LARP_DUMP_DRAW_BYTES").value_or("")));
  g_switch.store(made, std::memory_order_release);
  return *made;
}

// Whether the entries a dump's list needs are there.
bool lists_there() {
  const CaptureCalls& c = C();
  return c.new_list != nullptr && c.list_commands != nullptr && c.close_list != nullptr && c.execute != nullptr;
}
std::pair<std::vector<barriers::Texture>, std::vector<barriers::Texture>> bracket(const resource::HostTexture& copy) {
  if (C().bracket == nullptr) return {};
  return C().bracket(copy, kAccessCopySource);
}
void record_on(ID3D12GraphicsCommandList* list, std::span<const barriers::Texture> barriers) {
  if (C().record_textures != nullptr) C().record_textures(list, barriers);
}
ID3D12Device* host_device() { return C().host_device == nullptr ? nullptr : C().host_device(); }

D3D12_RESOURCE_DESC readback_desc(u64 width) {
  D3D12_RESOURCE_DESC desc{};
  desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
  desc.Width = width;
  desc.Height = 1;
  desc.DepthOrArraySize = 1;
  desc.MipLevels = 1;
  desc.SampleDesc = DXGI_SAMPLE_DESC{1, 0};
  desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
  return desc;
}
D3D12_HEAP_PROPERTIES readback_heap() {
  D3D12_HEAP_PROPERTIES heap{};
  heap.Type = D3D12_HEAP_TYPE_READBACK;
  return heap;
}

// The values of a map, the most common first (ties in the order first seen), as `(count of values, first 12)`.
std::string most(const std::vector<std::pair<u32, u32>>& seen) {
  std::vector<std::pair<u32, u32>> v = seen;
  std::ranges::stable_sort(v, [](const auto& a, const auto& b) { return a.second > b.second; });
  if (v.size() > 12) v.resize(12);
  return std::format("({}, {})", seen.size(), debug_list(std::span<const std::pair<u32, u32>>(v), [](const auto& e) {
                       return std::format("({}, {})", e.first, e.second);
                     }));
}
// An insertion-ordered count of values (the Rust's map, by insertion order: see the refdiff).
struct Counts {
  std::vector<std::pair<u32, u32>> order;
  std::unordered_map<u32, usize> at;
  void add(u32 key) {
    const auto [it, made] = at.try_emplace(key, order.size());
    if (made) order.emplace_back(key, 0);
    order[it->second].second += 1;
  }
};

void stencil_values(ID3D12Resource* buffer, const D3D12_PLACED_SUBRESOURCE_FOOTPRINT& footprint, u64 frame,
                    usize resource) {
  const D3D12_SUBRESOURCE_FOOTPRINT& f = footprint.Footprint;
  const usize w = f.Width, h = f.Height, pitch = f.RowPitch;
  if (h == 0 || w == 0) return;
  void* data = nullptr;
  if (FAILED(C().map(buffer, &data))) return;
  const std::span<const u8> rows(static_cast<const u8*>(data), pitch * (h - 1) + w);
  std::array<u32, 256> values{};
  std::array<u32, 8> bits{};
  // Left, top, right, bottom of the texels with bit 3.
  std::array<u32, 4> inside = {~u32{0}, ~u32{0}, 0, 0};
  for (usize y = 0; y < h; ++y) {
    for (usize x = 0; x < w; ++x) {
      const u8 v = rows[y * pitch + x];
      values[v] += 1;
      for (usize bit = 0; bit < 8; ++bit) bits[bit] += (v >> bit) & 1;
      if ((v & 8) != 0) {
        inside = {std::min(inside[0], static_cast<u32>(x)), std::min(inside[1], static_cast<u32>(y)),
                  std::max(inside[2], static_cast<u32>(x)), std::max(inside[3], static_cast<u32>(y))};
      }
    }
  }
  std::vector<std::pair<usize, u32>> top;
  for (usize v = 0; v < values.size(); ++v)
    if (values[v] != 0) top.emplace_back(v, values[v]);
  std::ranges::stable_sort(top, [](const auto& a, const auto& b) { return a.second > b.second; });
  if (top.size() > 16) top.resize(16);
  const auto number = [](u32 n) { return std::to_string(n); };
  debug(std::format(
      "capture: a stencil plane's values (value, texels) frame={} resource={:#x} width={} height={} values={} "
      "texels_with_bit={} bit3_box={}",
      frame, resource, w, h,
      debug_list(std::span<const std::pair<usize, u32>>(top),
                 [](const auto& e) { return std::format("({}, {})", e.first, e.second); }),
      debug_list(std::span<const u32>(bits), number), debug_list(std::span<const u32>(inside), number)));
  C().unmap(buffer);
}

void dump_one(ID3D12Device* device, const resource::HostTexture& copy, u64 frame, usize i, usize resource,
              const D3D12_RESOURCE_DESC& d) {
  if (!lists_there()) return;
  list::HostList* const list = C().new_list();
  if (list == nullptr) return;
  // The list is dropped last, as the Rust's.
  struct Drop {
    list::HostList* list;
    ~Drop() {
      if (C().drop_list != nullptr) C().drop_list(list);
    }
  } drop{list};
  ID3D12Resource* const texture = copy.texture;
  ID3D12GraphicsCommandList* const commands = C().list_commands(list);
  // Every submission has run: the texture is in the layouts they left, and the dump's list takes it to where a copy
  // reads it and back.
  const auto [there, back] = bracket(copy);
  record_on(commands, there);
  const std::optional<ReadBack> read = read_back(device, commands, texture);
  // The stencil plane of a depth-stencil target: the plane after the depth plane of a one-level, one-slice texture.
  const i32 format = d.Format;
  const bool depth_stencil = (format >= 19 && format <= 22) || (format >= 44 && format <= 47);
  std::optional<ReadBack> stencil;
  if (depth_stencil && d.MipLevels == 1 && d.DepthOrArraySize == 1) {
    stencil = detail::read_back_of(device, commands, texture, 1);
  }
  record_on(commands, back);
  C().close_list(list);
  C().execute(list);
  if (stencil) {
    stencil_values(stencil->buffer, stencil->footprint, frame, resource);
    stencil->buffer->Release();
  }
  if (!read) return;
  const D3D12_SUBRESOURCE_FOOTPRINT& f = read->footprint.Footprint;
  void* data = nullptr;
  if (FAILED(C().map(read->buffer, &data))) {
    read->buffer->Release();
    return;
  }
  const usize pitch = f.RowPitch;
  const std::span<const u8> rows(static_cast<const u8*>(data), pitch * f.Height);
  // A 24-bit depth plane comes back as 32-bit words: which depth values (low 24 bits) and which top bytes it holds,
  // the most common first.
  if (format >= 44 && format <= 47) {
    Counts depths, tops;
    for (usize y = 0; y < f.Height; ++y) {
      for (usize x = 0; x < f.Width; ++x) {
        const u32 w = u32_at(rows.subspan(y * pitch + x * 4, 4), 0);
        depths.add(w & 0xff'ffff);
        tops.add(w >> 24);
      }
    }
    debug(std::format("capture: a 24-bit depth plane's values (value, texels) resource={:#x} depths={} top_bytes={}",
                      resource, most(depths.order), most(tops.order)));
  }
  if (const std::optional<std::vector<u8>> rgba =
          detail::to_rgba(static_cast<u32>(f.Format), f.Width, f.Height, pitch, rows)) {
    const std::string name = std::format("frame-{}-{:02}-{:#x}-{}x{}-f{}", frame, i, resource, d.Width, d.Height,
                                         static_cast<i32>(d.Format));
    detail::save_as(name, f.Width, f.Height, static_cast<usize>(f.Width) * 4, false, *rgba);
  } else {
    debug(std::format("capture: a target not dumped, for its format format={} resource={:#x}",
                      static_cast<i32>(f.Format), resource));
  }
  C().unmap(read->buffer);
  read->buffer->Release();
}

// ---- the cells

// What the draws of the dumped frames did to a grid of pixels of their first target.
struct Cells {
  ID3D12Resource* buffer = nullptr;  // a reference of this
  // Slots handed out.
  u64 next = 0;
  // Per draw: frame, its line in the frame's operations, the target, the grid's first slot before the draw and
  // after it.
  std::vector<std::tuple<u64, u64, usize, u64, u64>> draws;
  // Draws not read for want of slots.
  u64 full = 0;
};
std::mutex g_cells_mu;
std::optional<Cells> g_cells;

void dump_cells(u64 frame) {
  const std::lock_guard guard(g_cells_mu);
  const std::optional<std::string>& folder_path = folder();
  if (!g_cells || !folder_path) return;
  Cells& cells = *g_cells;
  std::vector<std::tuple<u64, u64, usize, u64, u64>> mine, later;
  for (auto& d : cells.draws) (std::get<0>(d) <= frame ? mine : later).push_back(d);
  cells.draws = std::move(later);
  const u64 full = std::exchange(cells.full, 0);
  const u64 used = cells.next;
  if (cells.draws.empty()) cells.next = 0;
  if (mine.empty()) return;
  void* const file =
      C().create_file(shader_replace::wpath::join(*folder_path, std::format("frame-{}-cells.txt", frame)));
  if (file == nullptr) return;
  void* data = nullptr;
  if (FAILED(C().map(cells.buffer, &data))) {
    C().close_file(file);
    return;
  }
  const std::span<const u8> bytes(static_cast<const u8*>(data), kSlot * used);
  const auto at = [&](u64 slot) {
    const usize o = kSlot * slot;
    return (static_cast<u32>(bytes[o]) << 24) | (static_cast<u32>(bytes[o + 1]) << 16) |
           (static_cast<u32>(bytes[o + 2]) << 8) | static_cast<u32>(bytes[o + 3]);
  };
  C().append_file(file, std::format("grid {}x{} of each draw's first target; {} draws read, {} not for want of slots\n",
                                    kCellsX, kCellsY, mine.size(), full));
  for (const auto& [f, op, target, before, after] : mine) {
    std::string changed;
    for (u64 i = 0; i < u64{kCellsX} * kCellsY; ++i) {
      if (at(before + i) == at(after + i)) continue;
      if (!changed.empty()) changed += ' ';
      changed += std::format("{}:{:08x}>{:08x}", i, at(before + i), at(after + i));
    }
    if (!changed.empty()) C().append_file(file, std::format("{} {:#x} {}\n", op, target, changed));
  }
  C().unmap(cells.buffer);
  C().close_file(file);
}

// ---- the bytes

// A view as read: the title's bytes (none: unreadable), and the host's slot and bytes copied there with what the
// buffer is, or why not.
struct ByteRead {
  std::string label;
  u64 address = 0;
  u64 len = 0;
  std::string note;
  std::optional<std::vector<u8>> title;
  std::expected<std::tuple<u64, u64, std::string>, std::string> host;
};
struct ByteDraw {
  u64 frame = 0;
  u64 op = 0;
  std::string stage;
  std::vector<std::string> notes;
  std::vector<ByteRead> reads;
};
// The draws of the named programs in the dumped frames.
struct Bytes {
  ID3D12Resource* buffer = nullptr;  // a reference of this
  // Slots handed out.
  u64 next = 0;
  std::vector<ByteDraw> draws;
  // Views whose host bytes were not read for want of slots.
  u64 full = 0;
};
std::mutex g_bytes_mu;
std::optional<Bytes> g_bytes;

// The bytes as 32-bit little-endian words, each after a space (a short end as its bytes).
std::string words(std::span<const u8> b) {
  std::string s;
  for (usize at = 0; at < b.size(); at += 4) {
    const std::span<const u8> w = b.subspan(at, std::min<usize>(4, b.size() - at));
    if (w.size() == 4) {
      s += std::format(" {:08x}", u32_at(w, 0));
    } else {
      s += ' ';
      for (const u8 byte : w) s += std::format("{:02x}", byte);
    }
  }
  return s;
}

void dump_bytes(u64 frame) {
  const std::lock_guard guard(g_bytes_mu);
  const std::optional<std::string>& folder_path = folder();
  if (!g_bytes || !folder_path) return;
  Bytes& bytes = *g_bytes;
  std::vector<ByteDraw> mine, later;
  for (ByteDraw& d : bytes.draws) (d.frame <= frame ? mine : later).push_back(std::move(d));
  bytes.draws = std::move(later);
  const u64 full = std::exchange(bytes.full, 0);
  const u64 used = bytes.next;
  if (bytes.draws.empty()) bytes.next = 0;
  if (mine.empty()) return;
  std::ranges::stable_sort(mine, {}, &ByteDraw::op);
  void* data = nullptr;
  if (FAILED(C().map(bytes.buffer, &data))) {
    warn(std::format("LARP_DUMP_DRAW_BYTES: the readback buffer could not be mapped frame={}", frame));
    return;
  }
  const std::span<const u8> host(static_cast<const u8*>(data), kBytesSlot * used);
  u64 views = 0, unread = 0, untitled = 0, differ = 0;
  std::string text;
  for (const ByteDraw& d : mine) {
    text += std::format("op {} stage {}\n", d.op, d.stage);
    for (const std::string& n : d.notes) text += std::format("  {}\n", n);
    for (const ByteRead& r : d.reads) {
      views += 1;
      std::optional<std::span<const u8>> ours;
      if (r.host) ours = host.subspan(std::get<0>(*r.host) * kBytesSlot, std::get<1>(*r.host));
      text += std::format("  {} {:#x} {} bytes", r.label, r.address, r.len);
      if (!r.note.empty()) text += std::format(" ({})", r.note);
      if (r.title && ours) {
        const std::vector<u8>& title = *r.title;
        const std::string& what = std::get<2>(*r.host);
        const usize common = std::min(title.size(), ours->size());
        usize different = 0;
        for (usize i = 0; i < common; ++i) different += title[i] != (*ours)[i] ? 1 : 0;
        if (different == 0) {
          const char* cut = ours->size() < title.size() ? " (host cut at the end of what it holds)" : "";
          text += std::format(" host {}: same{}\n    both {}\n", what, cut, words(title));
        } else {
          differ += 1;
          text += std::format(" host {}: DIFFERS ({} of {} bytes)\n    title{}\n    host {}\n", what, different, common,
                              words(title), words(*ours));
        }
      } else {
        std::string host_what;
        if (r.host) {
          host_what = std::format("host {}", std::get<2>(*r.host));
        } else {
          unread += 1;
          host_what = std::format("host not read: {}", r.host.error());
        }
        if (!r.title) untitled += 1;
        text += std::format(" {}; title {}\n", host_what, r.title ? "read" : "unreadable");
        if (r.title) text += std::format("    title{}\n", words(*r.title));
        if (ours) text += std::format("    host {}\n", words(*ours));
      }
    }
  }
  C().unmap(bytes.buffer);
  const usize draws = mine.size();
  debug(std::format(
      "draw bytes (LARP_DUMP_DRAW_BYTES): draws and views recorded, views whose host bytes could not be read, whose "
      "title bytes could not, and whose two copies differ frame={} draws={} views={} host_not_read={} "
      "title_unreadable={} differ={} no_room={}",
      frame, draws, views, unread, untitled, differ, full));
  void* const file =
      C().create_file(shader_replace::wpath::join(*folder_path, std::format("frame-{}-bytes.txt", frame)));
  if (file == nullptr) return;
  C().append_file(
      file,
      std::format(
          "draw bytes (LARP_DUMP_DRAW_BYTES): per draw (its line in frame-{}-ops.txt), the first bytes of each "
          "buffer its program reads: title memory when the draw was recorded, the host copy read back on the draw's "
          "list before it; words are 32-bit little-endian. The host copy is the one the layer's lookup gives now: a "
          "host slot made earlier from another copy, or left null, is not seen here. A `slot@` line says what the "
          "host's view heap slot at an index the title's words give holds when the draw is recorded (NULL: no "
          "resource, reads zeros); slots waiting for a texture's host copy are made later, at submission\n{} draws, "
          "{} views, {} host not read, {} title unreadable, {} differ, {} not read for want of room\n",
          frame, draws, views, unread, untitled, differ, full));
  C().append_file(file, text);
  C().close_file(file);
}

// ---- LARP_DUMP_DRAW_BYTES' parser

std::optional<std::pair<std::string_view, std::string_view>> split_once(std::string_view s, std::string_view by) {
  const usize at = s.find(by);
  if (at == std::string_view::npos) return std::nullopt;
  return std::pair{s.substr(0, at), s.substr(at + by.size())};
}
std::optional<std::pair<std::string_view, std::string_view>> rsplit_once(std::string_view s, char by) {
  const usize at = s.rfind(by);
  if (at == std::string_view::npos) return std::nullopt;
  return std::pair{s.substr(0, at), s.substr(at + 1)};
}
// Rust's `str::parse` of an unsigned integer of at most `max`: an optional `+`, then decimal digits only.
std::optional<u64> parse_uint(std::string_view s, u64 max) {
  if (!s.empty() && s[0] == '+') s.remove_prefix(1);
  if (s.empty()) return std::nullopt;
  u64 n = 0;
  for (const char ch : s) {
    if (ch < '0' || ch > '9') return std::nullopt;
    const auto d = static_cast<u64>(ch - '0');
    if (n > (max - d) / 10) return std::nullopt;
    n = n * 10 + d;
  }
  return n;
}
std::optional<u64> parse_u64(std::string_view s) { return parse_uint(s, kNone); }
std::optional<u32> parse_u32(std::string_view s) {
  const std::optional<u64> n = parse_uint(s, 0xffff'ffffu);
  if (!n) return std::nullopt;
  return static_cast<u32>(*n);
}

bool number(std::string_view n) {
  return !n.empty() && std::ranges::all_of(n, [](char c) { return c >= '0' && c <= '9'; });
}
// A view named as in the op record: `s<slot>+<dword>`, `root<slot>` or `u<index>`.
bool view(std::string_view v) {
  if (v.starts_with("root") && number(v.substr(4))) return true;
  if (v.starts_with('u') && number(v.substr(1))) return true;
  if (v.starts_with('s')) {
    if (const auto ab = split_once(v.substr(1), "+")) return number(ab->first) && number(ab->second);
  }
  return false;
}

std::optional<Follow> follow(std::string_view f) {
  u64 count = 1, stride = 0;
  if (const auto fr = split_once(f, "^")) {
    const auto cs = split_once(fr->second, "/");
    if (!cs) return std::nullopt;
    const std::optional<u64> c = parse_u64(cs->first);
    if (!c || *c == 0) return std::nullopt;
    const std::optional<u64> s = parse_u64(cs->second);
    if (!s) return std::nullopt;
    f = fr->first;
    count = std::min(*c, kFollowElements);
    stride = *s;
  }
  u64 len = 64;
  if (const auto fl = split_once(f, "#")) {
    const std::optional<u64> l = parse_u64(fl->second);
    if (!l || *l == 0) return std::nullopt;
    f = fl->first;
    len = std::min(*l, kFollowMost);
  }
  const auto tr = split_once(f, "@");
  if (!tr) return std::nullopt;
  const std::string_view target = tr->first;
  std::string_view rest = tr->second;
  if (target == "heap") {
    std::string_view scale = "1";
    if (const auto rs = split_once(rest, "*")) std::tie(rest, scale) = *rs;
    if (!rest.starts_with('u')) return std::nullopt;
    const auto ur = split_once(rest.substr(1), "&");
    if (!ur) return std::nullopt;
    const auto [user, after_user] = *ur;
    const auto sr = split_once(after_user, ">>");
    if (!sr) return std::nullopt;
    const auto [slot_mask, after_mask] = *sr;
    const auto se = split_once(after_mask, "&");
    if (!se) return std::nullopt;
    const auto [shift, element_mask] = *se;
    if (count != 1) return std::nullopt;
    Follow out;
    out.target = std::string(target);
    out.source = std::format("u{}", user);
    out.word = 0;
    out.shift = 0;
    out.mask = 0xffff'ffffu;
    const std::optional<u64> sc = parse_u64(scale);
    if (!sc) return std::nullopt;
    out.scale = *sc;
    out.len = len;
    out.count = count;
    out.stride = stride;
    const std::optional<u32> u = parse_u32(user);
    const std::optional<u64> sm = parse_u64(slot_mask);
    const std::optional<u32> sh = parse_u32(shift);
    const std::optional<u64> em = parse_u64(element_mask);
    if (!u || !sm || !sh || *sh >= 32 || !em) return std::nullopt;
    out.pick = Pick{*u, *sm, *sh, *em};
    return out;
  }
  const auto sr = rsplit_once(rest, '.');
  if (!sr) return std::nullopt;
  const std::string_view source = sr->first;
  rest = sr->second;
  std::string_view scale = "1";
  if (const auto rs = split_once(rest, "*")) std::tie(rest, scale) = *rs;
  u64 mask = 0xffff'ffffu;
  if (const auto rm = split_once(rest, "&")) {
    const std::optional<u64> m = parse_u64(rm->second);
    if (!m) return std::nullopt;
    rest = rm->first;
    mask = *m;
  }
  std::string_view word = rest;
  u32 shift = 0;
  if (const auto ws = split_once(rest, ">>")) {
    const std::optional<u32> s = parse_u32(ws->second);
    if (!s || *s >= 32) return std::nullopt;
    word = ws->first;
    shift = *s;
  }
  Follow out;
  out.target = std::string(target);
  out.source = std::string(source);
  const std::optional<u64> w = parse_u64(word);
  if (!w) return std::nullopt;
  out.word = *w;
  out.shift = shift;
  out.mask = mask;
  const std::optional<u64> sc = parse_u64(scale);
  if (!sc) return std::nullopt;
  out.scale = *sc;
  out.len = len;
  out.count = count;
  out.stride = stride;
  if (!((target == "slot" || view(target)) && view(source))) return std::nullopt;
  return out;
}

}  // namespace

bool detail::dumped(u64 window) {
  // `recorded` first: its `listed` is what finds the file.
  const std::optional<u64> frame = detail::recorded(window);
  if (!frame) return false;
  return folder().has_value() && (detail::on_demand(*frame) || all_targets());
}

void note_target(object::This resource) {
  if (!diagnostics()) return;
  if (resource == nullptr || !detail::dumped(C().presented() + 1)) return;
  const auto r = reinterpret_cast<usize>(resource);
  const std::lock_guard guard(g_targets_mu);
  if (std::ranges::any_of(g_targets, [r](const auto& t) { return t.first == r; })) return;
  if (C().host_copy == nullptr) return;
  if (std::shared_ptr<resource::HostTexture> copy = C().host_copy(resource)) g_targets.emplace_back(r, std::move(copy));
}

void dump_targets(u64 frame) {
  if (!diagnostics()) return;
  std::vector<std::pair<usize, std::shared_ptr<resource::HostTexture>>> targets;
  {
    const std::lock_guard guard(g_targets_mu);
    targets.swap(g_targets);
  }
  ID3D12Device* const device = host_device();
  if (device == nullptr) return;
  for (usize i = 0; i < targets.size(); ++i) {
    const auto& [resource, copy] = targets[i];
    const D3D12_RESOURCE_DESC d = C().get_desc(copy->texture);
    if (d.SampleDesc.Count > 1 || d.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D) continue;
    dump_one(device, *copy, frame, i, resource, d);
  }
  dump_cells(frame);
  dump_bytes(frame);
}

const std::vector<BytesWanted>* bytes_wanted() {
  if (!diagnostics()) return nullptr;
  const std::vector<BytesWanted>& wanted = bytes_switch();
  if (wanted.empty() || !detail::dumped(C().presented() + 1)) return nullptr;
  return &wanted;
}

void draw_bytes(const list::HostList* list, u64 op, std::string stage, std::vector<std::string> notes,
                std::vector<ByteView> views) {
  if (!diagnostics()) return;
  const u64 window = C().presented() + 1;
  const u64 frame = detail::recorded(window).value_or(window);
  const std::lock_guard guard(g_bytes_mu);
  if (!g_bytes) {
    const D3D12_RESOURCE_DESC desc = readback_desc(kBytesSlot * kBytesSlots);
    const D3D12_HEAP_PROPERTIES heap = readback_heap();
    ID3D12Device* const device = host_device();
    if (device == nullptr) return;
    ID3D12Resource* buffer = nullptr;
    const HRESULT made =
        C().create_committed(device, heap, D3D12_HEAP_FLAG_NONE, desc, D3D12_RESOURCE_STATE_COPY_DEST, &buffer);
    if (buffer == nullptr || FAILED(made)) {
      if (buffer != nullptr) buffer->Release();
      warn("LARP_DUMP_DRAW_BYTES: the readback buffer could not be made");
      return;
    }
    C().committed(heap, buffer);
    g_bytes = Bytes{buffer, 0, {}, 0};
  }
  Bytes& bytes = *g_bytes;
  bool barrier = false;
  std::vector<ByteRead> reads;
  reads.reserve(views.size());
  for (ByteView& v : views) {
    const u64 len = std::min(v.len, kBytesSlot);
    std::vector<u8> title_bytes(static_cast<usize>(len));
    std::optional<std::vector<u8>> title;
    if (v.address != 0 && C().read_title != nullptr && C().read_title(v.address, title_bytes)) {
      title = std::move(title_bytes);
    }
    std::expected<std::tuple<u64, u64, std::string>, std::string> host = std::unexpected(std::string());
    if (!v.host) {
      host = std::unexpected(std::move(v.host.error()));
    } else {
      const ByteView::Host& h = *v.host;
      const u64 width = C().get_desc(h.buffer).Width;
      // No further than the buffer, nor than what it holds of the view's memory (past that are another copy's
      // bytes).
      const u64 n = std::min({len, width > h.offset ? width - h.offset : 0, h.held});
      if (n == 0) {
        host = std::unexpected(
            std::format("{}: offset {:#x} past its end ({:#x}), or nothing held there", h.what, h.offset, width));
      } else if (bytes.next >= kBytesSlots) {
        bytes.full += 1;
        host = std::unexpected(std::format("{}: no room left in the readback buffer", h.what));
      } else {
        const u64 slot = bytes.next++;
        // What shaders of the list wrote before, first.
        if (!barrier) {
          if (C().wait_dump != nullptr) C().wait_dump(list);
          barrier = true;
        }
        ID3D12GraphicsCommandList* const commands = C().list_commands == nullptr ? nullptr : C().list_commands(list);
        if (C().copy_buffer_region != nullptr) {
          C().copy_buffer_region(commands, bytes.buffer, slot * kBytesSlot, h.buffer, h.offset, n);
        }
        host = std::tuple{slot, n, std::format("{}+{:#x}", h.what, h.offset)};
      }
    }
    reads.push_back(ByteRead{std::move(v.label), v.address, len, std::move(v.note), std::move(title), std::move(host)});
  }
  bytes.draws.push_back(ByteDraw{frame, op, std::move(stage), std::move(notes), std::move(reads)});
}

std::optional<u64> probe_cells(ID3D12GraphicsCommandList* list, ID3D12Resource* texture) {
  if (!diagnostics()) return std::nullopt;
  if (!detail::dumped(C().presented() + 1)) return std::nullopt;
  const D3D12_RESOURCE_DESC d = C().get_desc(texture);
  const i32 format = d.Format;
  if (!((format >= 27 && format <= 29) || format == 87 || format == 90 || format == 91) || d.SampleDesc.Count != 1 ||
      d.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D || d.Width < 64 || d.Height < 64) {
    return std::nullopt;
  }
  constexpr u64 n = u64{kCellsX} * kCellsY;
  ID3D12Resource* buffer = nullptr;
  u64 base = 0;
  {
    const std::lock_guard guard(g_cells_mu);
    if (!g_cells) {
      const D3D12_RESOURCE_DESC desc = readback_desc(kSlot * kCellSlots);
      const D3D12_HEAP_PROPERTIES heap = readback_heap();
      ID3D12Device* const device = host_device();
      if (device == nullptr) return std::nullopt;
      ID3D12Resource* made = nullptr;
      const HRESULT hr =
          C().create_committed(device, heap, D3D12_HEAP_FLAG_NONE, desc, D3D12_RESOURCE_STATE_COPY_DEST, &made);
      if (FAILED(hr)) {
        if (made != nullptr) made->Release();
        return std::nullopt;
      }
      if (made == nullptr) return std::nullopt;
      C().committed(heap, made);
      g_cells = Cells{made, 0, {}, 0};
    }
    Cells& cells = *g_cells;
    if (cells.next + n > kCellSlots) {
      cells.full += 1;
      return std::nullopt;
    }
    cells.next += n;
    buffer = cells.buffer;
    base = cells.next - n;
  }
  // The target is bound, so in the render target layout.
  const std::optional<std::array<barriers::Texture, 2>> around =
      C().read_first == nullptr ? std::nullopt : C().read_first(texture, kRenderTarget, false);
  if (!around) return std::nullopt;
  record_on(list, std::span<const barriers::Texture>(&(*around)[0], 1));
  // The Rust's arithmetic: u32, the width cut to 32 bits.
  const auto width = static_cast<u32>(d.Width);
  for (u32 i = 0; i < kCellsX * kCellsY; ++i) {
    const u32 x = (2 * (i % kCellsX) + 1) * width / (2 * kCellsX);
    const u32 y = (2 * (i / kCellsX) + 1) * d.Height / (2 * kCellsY);
    D3D12_TEXTURE_COPY_LOCATION to{};
    to.pResource = buffer;
    to.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
    to.PlacedFootprint.Offset = kSlot * (base + i);
    to.PlacedFootprint.Footprint = D3D12_SUBRESOURCE_FOOTPRINT{d.Format, 1, 1, 1, 256};
    D3D12_TEXTURE_COPY_LOCATION from{};
    from.pResource = texture;
    from.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
    from.SubresourceIndex = 0;
    const D3D12_BOX pixel{x, y, 0, x + 1, y + 1, 1};
    C().copy_texture_box(list, to, from, pixel);
  }
  record_on(list, std::span<const barriers::Texture>(&(*around)[1], 1));
  return base;
}

void cells_of_draw(u64 op, usize target, u64 before, u64 after) {
  if (!diagnostics()) return;
  const u64 window = C().presented() + 1;
  const u64 frame = detail::recorded(window).value_or(window);
  const std::lock_guard guard(g_cells_mu);
  if (g_cells) g_cells->draws.emplace_back(frame, op, target, before, after);
}

std::vector<BytesWanted> detail::parse_bytes(std::string_view text) {
  std::vector<BytesWanted> out;
  std::string_view all = text;
  for (;;) {
    const usize comma = all.find(',');
    const std::string_view entry = switches::detail::trimmed(all.substr(0, comma));
    if (!entry.empty()) {
      std::vector<std::string_view> parts;
      for (std::string_view rest = entry;;) {
        const usize colon = rest.find(':');
        parts.push_back(rest.substr(0, colon));
        if (colon == std::string_view::npos) break;
        rest.remove_prefix(colon + 1);
      }
      BytesWanted wanted;
      for (const char ch : parts[0]) wanted.hash += (ch >= 'A' && ch <= 'Z') ? static_cast<char>(ch + ('a' - 'A')) : ch;
      for (usize p = 1; p < parts.size(); ++p) {
        const std::string_view f = parts[p];
        if (std::optional<Follow> made = follow(f)) {
          wanted.follows.push_back(std::move(*made));
        } else {
          warn(std::format(
              "LARP_DUMP_DRAW_BYTES: a follow is "
              "<view or slot>@<view>.<word>[>><shift>][&<mask>][*<scale>][#<bytes>][^<count>/<stride>], views "
              "s<slot>+<dword>, root<slot> or u<index>, or heap@u<index>&<slot mask>>><shift>&<element "
              "mask>[*<scale>][#<bytes>] (numbers decimal); this one is left out entry={} follow={}",
              entry, f));
        }
      }
      out.push_back(std::move(wanted));
    }
    if (comma == std::string_view::npos) break;
    all.remove_prefix(comma + 1);
  }
  if (!out.empty()) {
    debug(std::format(
        "LARP_DUMP_DRAW_BYTES: in dumped frames, the draws of these programs get the first bytes of each buffer they "
        "read, host copy and title memory, in frame-<n>-bytes.txt programs={}",
        out.size()));
  }
  return out;
}

f32 detail::half(u16 h) noexcept {
  const u32 sign = h >> 15;
  const i32 exp = (h >> 10) & 0x1f;
  const auto man = static_cast<f32>(h & 0x3ff);
  f32 v = 0;
  if (exp == 0) {
    v = man * std::ldexp(1.0f, -24);
  } else if (exp == 31) {
    v = man == 0.0f ? std::numeric_limits<f32>::infinity() : std::numeric_limits<f32>::quiet_NaN();
  } else {
    v = (1.0f + man / 1024.0f) * std::ldexp(1.0f, exp - 15);
  }
  return sign == 1 ? -v : v;
}

f32 detail::small_float(u32 bits, u32 man) noexcept {
  const u32 exp = (bits >> man) & 0x1f;
  const auto m = static_cast<f32>(bits & ((u32{1} << man) - 1));
  const auto one = static_cast<f32>(u32{1} << man);
  if (exp == 0) return m / one * std::ldexp(1.0f, -14);
  if (exp == 31) return m == 0.0f ? std::numeric_limits<f32>::infinity() : std::numeric_limits<f32>::quiet_NaN();
  return (1.0f + m / one) * std::ldexp(1.0f, static_cast<i32>(exp) - 15);
}

namespace {

// A float's digits in scientific form (no sign, no point) and its exponent: v = d1.d2d3... * 10^exp.
std::pair<std::string, int> scientific(f32 v, std::optional<int> precision) {
  std::array<char, 256> buf{};
  const auto r = precision
                     ? std::to_chars(buf.data(), buf.data() + buf.size(), v, std::chars_format::scientific, *precision)
                     : std::to_chars(buf.data(), buf.data() + buf.size(), v, std::chars_format::scientific);
  const std::string_view sci(buf.data(), static_cast<usize>(r.ptr - buf.data()));
  const usize e_at = sci.find('e');
  int exp = 0;
  (void)std::from_chars(sci.data() + e_at + 1 + (sci[e_at + 1] == '+' ? 1 : 0), sci.data() + sci.size(), exp);
  std::string digits;
  for (const char c : sci.substr(0, e_at))
    if (c != '.') digits += c;
  return {digits, exp};
}

// The shortest digits of a finite f32 that read back (no sign, no point) and the place of the point after the
// first: v = 0.d1d2... * 10^(point). Where two shortest ones are as near (the value halfway between them), Rust's
// shortest (Grisu, Dragon4 where that cannot decide) takes the upper one; to_chars the even one.
std::pair<std::string, int> shortest(f32 v) {
  v = std::fabs(v);
  auto [digits, exp] = scientific(v, std::nullopt);
  // The exact value (a float's decimal expansion ends within 112 digits).
  const auto [exact, exact_exp] = scientific(v, 150);
  const usize k = digits.size();
  if (exact_exp == exp && exact.size() > k && exact.compare(0, k, digits) == 0 && exact[k] == '5' &&
      exact.find_first_not_of('0', k + 1) == std::string::npos) {
    // A tie, rounded down: the one above, if it reads back.
    std::string up = digits;
    int up_exp = exp;
    usize i = k;
    while (i > 0 && up[i - 1] == '9') up[--i] = '0';
    if (i == 0) {
      up.insert(up.begin(), '1');
      up.pop_back();
      up_exp += 1;
    } else {
      up[i - 1] = static_cast<char>(up[i - 1] + 1);
    }
    const std::string text = std::format("{}.{}e{}", up.substr(0, 1), up.size() > 1 ? up.substr(1) : "0", up_exp);
    f32 back = 0;
    const auto parsed = std::from_chars(text.data(), text.data() + text.size(), back);
    if (parsed.ec == std::errc() && back == v) {
      while (up.size() > 1 && up.back() == '0') up.pop_back();
      digits = up;
      exp = up_exp;
    }
  }
  return {digits, 1 + exp};
}

}  // namespace

std::string detail::f32_display(f32 v) {
  if (std::isnan(v)) return "NaN";
  if (std::isinf(v)) return v < 0 ? "-inf" : "inf";
  std::string out = std::signbit(v) ? "-" : "";
  const auto [digits, point] = shortest(v);
  if (point <= 0) {
    out += "0.";
    out.append(static_cast<usize>(-point), '0');
    out += digits;
  } else if (static_cast<usize>(point) >= digits.size()) {
    out += digits;
    out.append(static_cast<usize>(point) - digits.size(), '0');
  } else {
    out += digits.substr(0, static_cast<usize>(point));
    out += '.';
    out += digits.substr(static_cast<usize>(point));
  }
  return out;
}

std::string detail::f32_debug(f32 v) {
  if (std::isnan(v)) return "NaN";
  if (std::isinf(v)) return v < 0 ? "-inf" : "inf";
  const f32 abs = std::fabs(v);
  if ((abs != 0.0f && abs < 1e-4f) || abs >= 1e16f) {
    std::string out = std::signbit(v) ? "-" : "";
    const auto [digits, point] = shortest(v);
    out += digits.substr(0, 1);
    if (digits.size() > 1) out += "." + digits.substr(1);
    return out + std::format("e{}", point - 1);
  }
  std::string out = f32_display(v);
  if (out.find('.') == std::string::npos) out += ".0";
  return out;
}

std::optional<std::vector<u8>> detail::to_rgba(u32 format, usize w, usize h, usize pitch, std::span<const u8> rows) {
  std::vector<u8> out;
  out.reserve(w * h * 4);
  const auto px = [&](usize x, usize y, usize n) { return rows.subspan(y * pitch + x * n, n); };
  const auto in = [format](u32 a, u32 b) { return format >= a && format <= b; };
  if (in(27, 32)) {
    for (usize y = 0; y < h; ++y)
      for (usize x = 0; x < w; ++x) {
        const auto p = px(x, y, 4);
        out.insert(out.end(), {p[0], p[1], p[2], 255});
      }
    return out;
  }
  // B8G8R8A8 and B8G8R8X8 (89 is R10G10B10_XR_BIAS_A2, below).
  if (format == 87 || format == 88 || in(90, 93)) {
    for (usize y = 0; y < h; ++y)
      for (usize x = 0; x < w; ++x) {
        const auto p = px(x, y, 4);
        out.insert(out.end(), {p[2], p[1], p[0], 255});
      }
    return out;
  }
  // B5G6R5, B5G5R5A1 and B4G4R4A4 store blue in the low bits.
  if (format == 85 || format == 86 || format == 115) {
    const u32 rb_bits = format == 115 ? 4 : 5;
    const u32 green_bits = format == 85 ? 6 : format == 86 ? 5 : 4;
    const auto unorm8 = [](u16 value, u32 bits) {
      const auto max = static_cast<u16>((1u << bits) - 1);
      return static_cast<u8>(static_cast<u16>(static_cast<u16>((value & max) * 255 + max / 2) / max));
    };
    for (usize y = 0; y < h; ++y)
      for (usize x = 0; x < w; ++x) {
        const u16 word = u16_at(px(x, y, 2), 0);
        out.insert(out.end(), {unorm8(static_cast<u16>(word >> (rb_bits + green_bits)), rb_bits),
                               unorm8(static_cast<u16>(word >> rb_bits), green_bits), unorm8(word, rb_bits), 255});
      }
    return out;
  }
  // Channel values as floats, then scaled.
  using Decode = std::array<f32, 3> (*)(std::span<const u8>);
  usize n = 0;
  Decode decode = nullptr;
  if (in(23, 25) || format == 89) {
    n = 4;
    decode = [](std::span<const u8> b) {
      const u32 v = u32_at(b, 0);
      return std::array<f32, 3>{static_cast<f32>(v & 0x3ff), static_cast<f32>((v >> 10) & 0x3ff),
                                static_cast<f32>((v >> 20) & 0x3ff)};
    };
  } else if (format == 26) {
    n = 4;
    decode = [](std::span<const u8> b) {
      const u32 v = u32_at(b, 0);
      return std::array<f32, 3>{small_float(v & 0x7ff, 6), small_float((v >> 11) & 0x7ff, 6), small_float(v >> 22, 5)};
    };
  } else if (in(9, 10)) {
    n = 8;
    decode = [](std::span<const u8> b) {
      return std::array<f32, 3>{half(u16_at(b, 0)), half(u16_at(b, 1)), half(u16_at(b, 2))};
    };
  } else if (in(11, 14)) {
    n = 8;
    decode = [](std::span<const u8> b) {
      return std::array<f32, 3>{static_cast<f32>(u16_at(b, 0)), static_cast<f32>(u16_at(b, 1)),
                                static_cast<f32>(u16_at(b, 2))};
    };
  } else if (in(33, 34)) {
    n = 4;
    decode = [](std::span<const u8> b) { return std::array<f32, 3>{half(u16_at(b, 0)), half(u16_at(b, 1)), 0.0f}; };
  } else if (in(1, 2)) {
    n = 16;
    decode = [](std::span<const u8> b) { return std::array<f32, 3>{f32_at(b, 0), f32_at(b, 1), f32_at(b, 2)}; };
  } else if (in(15, 16)) {
    n = 8;
    decode = [](std::span<const u8> b) { return std::array<f32, 3>{f32_at(b, 0), f32_at(b, 1), 0.0f}; };
  } else if (in(35, 38)) {
    n = 4;
    decode = [](std::span<const u8> b) {
      return std::array<f32, 3>{static_cast<f32>(u16_at(b, 0)), static_cast<f32>(u16_at(b, 1)), 0.0f};
    };
  } else if (in(48, 52)) {
    n = 2;
    decode = [](std::span<const u8> b) {
      return std::array<f32, 3>{static_cast<f32>(b[0]), static_cast<f32>(b[1]), 0.0f};
    };
  } else if (in(39, 43)) {
    // Single channels (and depth planes): shown as grey.
    n = 4;
    decode = [](std::span<const u8> b) {
      const f32 v = f32_at(b, 0);
      return std::array<f32, 3>{v, v, v};
    };
  } else if (in(19, 22)) {
    n = 8;
    decode = [](std::span<const u8> b) {
      const f32 v = f32_at(b, 0);
      return std::array<f32, 3>{v, v, v};
    };
  } else if (in(44, 47)) {
    n = 4;
    decode = [](std::span<const u8> b) {
      const auto v = static_cast<f32>(u32_at(b, 0) & 0xff'ffff);
      return std::array<f32, 3>{v, v, v};
    };
  } else if (in(53, 54)) {
    n = 2;
    decode = [](std::span<const u8> b) {
      const f32 v = half(u16_at(b, 0));
      return std::array<f32, 3>{v, v, v};
    };
  } else if (in(55, 59)) {
    n = 2;
    decode = [](std::span<const u8> b) {
      const auto v = static_cast<f32>(u16_at(b, 0));
      return std::array<f32, 3>{v, v, v};
    };
  } else if (in(60, 65)) {
    n = 1;
    decode = [](std::span<const u8> b) {
      const auto v = static_cast<f32>(b[0]);
      return std::array<f32, 3>{v, v, v};
    };
  } else {
    return std::nullopt;
  }
  std::vector<std::array<f32, 3>> values;
  values.reserve(w * h);
  for (usize y = 0; y < h; ++y)
    for (usize x = 0; x < w; ++x) values.push_back(decode(px(x, y, n)));
  const bool grey = in(19, 22) || in(39, 47) || in(53, 65);
  f32 low = 0.0f, high = 0.0f;
  if (grey) {
    low = kF32Max;
    high = -kF32Max;
  }
  for (const auto& v : values)
    for (const f32 c : v) {
      if (!std::isfinite(c)) continue;
      if (grey) {
        low = rmin(low, c);
        high = rmax(high, c);
      } else {
        high = rmax(high, c);
      }
    }
  const f32 range = rmax(high - low, 1e-20f);
  // How much of the target holds anything: a lit scene and one bright lamp on black have the same highest value.
  usize above = 0;
  for (const auto& v : values)
    above += std::ranges::any_of(v, [low](f32 c) { return std::isfinite(c) && c > low; }) ? 1 : 0;
  const auto count = static_cast<f32>(std::max<usize>(values.size(), 1));
  const f32 nonzero_percent = static_cast<f32>(above) * 100.0f / count;
  // Texels with a channel that is no number, and with an infinite one.
  usize nans = 0, infinites = 0;
  for (const auto& v : values) {
    nans += std::ranges::any_of(v, [](f32 c) { return std::isnan(c); }) ? 1 : 0;
    infinites += std::ranges::any_of(v, [](f32 c) { return std::isinf(c); }) ? 1 : 0;
  }
  const f32 nan_percent = static_cast<f32>(nans) * 100.0f / count;
  const f32 infinite_percent = static_cast<f32>(infinites) * 100.0f / count;
  debug(
      std::format("capture: a target's values format={} low={} high={} nonzero_percent={} nan_percent={} "
                  "infinite_percent={}",
                  format, f32_display(low), f32_display(high), f32_display(nonzero_percent), f32_display(nan_percent),
                  f32_display(infinite_percent)));
  // Small float colour targets (the 1x1 luminance and exposure targets): every texel's four channels as numbers.
  if ((in(1, 2) || in(9, 10)) && w * h <= 16) {
    for (usize y = 0; y < h; ++y)
      for (usize x = 0; x < w; ++x) {
        const auto b = px(x, y, n);
        std::array<f32, 4> texel{};
        for (usize i = 0; i < 4; ++i) texel[i] = n == 16 ? f32_at(b, i) : half(u16_at(b, i));
        debug(std::format("capture: a target's texel format={} x={} y={} texel={}", format, x, y,
                          debug_list(std::span<const f32>(texel), [](f32 c) { return f32_debug(c); })));
      }
  }
  // R32_UINT targets hold packed light (the title reads them back as R9G9B9E5).
  if (format == 42) {
    usize set = 0;
    f32 packed_high = 0.0f;
    for (usize y = 0; y < h; ++y)
      for (usize x = 0; x < w; ++x) {
        const u32 v = u32_at(px(x, y, 4), 0);
        set += v != 0 ? 1 : 0;
        const f32 scale = std::ldexp(1.0f, static_cast<i32>(v >> 27) - 24);
        for (u32 k = 0; k < 3; ++k) packed_high = rmax(packed_high, static_cast<f32>((v >> (9 * k)) & 0x1ff) * scale);
      }
    const f32 nonzero_bits_percent = static_cast<f32>(set) * 100.0f / static_cast<f32>(std::max<usize>(w * h, 1));
    debug(std::format("capture: a target's values as packed light format={} nonzero_bits_percent={} packed_high={}",
                      format, f32_display(nonzero_bits_percent), f32_display(packed_high)));
    // The same words as plain numbers, by class.
    std::array<usize, 6> classes{};
    u32 highest_below_ones = 0;
    for (usize y = 0; y < h; ++y)
      for (usize x = 0; x < w; ++x) {
        const u32 v = u32_at(px(x, y, 4), 0);
        const usize c = v == 0 ? 0 : v <= 15 ? 1 : v <= 255 ? 2 : v <= 0x00ff'ffff ? 3 : v == ~u32{0} ? 5 : 4;
        classes[c] += 1;
        if (v != ~u32{0}) highest_below_ones = std::max(highest_below_ones, v);
      }
    debug(std::format(
        "capture: a target's values as words format={} width={} height={} zero={} one_to_15={} "
        "to_255={} to_24_bits={} larger={} all_ones={} highest_below_ones={}",
        format, w, h, classes[0], classes[1], classes[2], classes[3], classes[4], classes[5], highest_below_ones));
  }
  // Float colours (scene light) go through a cube root: scaled linearly, a night scene under one lamp of 50 units
  // came out all black.
  const bool curved = in(1, 2) || in(9, 10) || format == 26;
  for (const auto& v : values) {
    // What is no number is shown in a colour no scaled value takes beside its neighbours: magenta for a texel with a
    // NaN, cyan for one with an infinity.
    if (std::ranges::any_of(v, [](f32 c) { return std::isnan(c); })) {
      out.insert(out.end(), {255, 0, 255, 255});
      continue;
    }
    if (std::ranges::any_of(v, [](f32 c) { return std::isinf(c); })) {
      out.insert(out.end(), {0, 255, 255, 255});
      continue;
    }
    std::array<u8, 3> c{};
    for (usize i = 0; i < 3; ++i) {
      const f32 t = clamp01((v[i] - low) / range);
      c[i] = as_u8((curved ? std::cbrt(t) : t) * 255.0f);
    }
    out.insert(out.end(), {c[0], c[1], c[2], 255});
  }
  return out;
}

void detail::forget_dumps_for_tests() {
  {
    const std::lock_guard guard(g_targets_mu);
    g_targets.clear();
  }
  {
    const std::lock_guard guard(g_cells_mu);
    if (g_cells) g_cells->buffer->Release();
    g_cells.reset();
  }
  {
    const std::lock_guard guard(g_bytes_mu);
    if (g_bytes) g_bytes->buffer->Release();
    g_bytes.reset();
  }
  {
    const std::lock_guard guard(g_all_mu);
    g_all.reset();
  }
  {
    const std::lock_guard guard(g_switch_mu);
    g_switch.store(nullptr, std::memory_order_release);
  }
}

}  // namespace larp::gpu::capture
