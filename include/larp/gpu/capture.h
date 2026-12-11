// Presented frames written to PNG files, to see what reaches the screen (port of larp-gpu capture.rs at 06c7b857,
// lines 1-440 but its diagnostics): with `LARP_CAPTURE=<folder>`, every frame whose number is a power of two is
// saved as `frame-<n>.png` at half size; so are the frames `LARP_CAPTURE_FRAMES` lists, the frames asked for on
// demand (`key`, F7; or a file named `now` in the folder), and with `LARP_CAPTURE_WORLD` frames around the first
// one that ran 500 draws or more (`frame_drew`).
//
// Every call outside the module is a `CaptureCalls` entry (capture_win.cpp fills the real ones): the environment,
// larp_core::switch::on, queue::presented, the files, the compressor, the picture's thread, the log and the D3D12
// calls of read_back_of/save_read_back; with the diagnostics, the ops files and the probe's copies, and what the
// target dumps, cells and bytes ask of host, resource and barriers. The refdiff and the unit tests run on stand-ins.
//
// Known difference: the release compresses the picture with zlib-rs at level 3; the real compressor here writes the
// zlib stream with stored (uncompressed) deflate blocks (`zlib_stored`): the PNGs are valid and larger. The level-3
// encoder is a later step (gpu-mods-d-6).
//
// The Rust's `diagnostics` feature's operations' lines (`op`, `last_op`, `keep_last_op`; `frame-<n>-ops.txt`), the
// ring of lines before the world (`before-world-ops.txt`, written by `frame_drew`), and the probe of a shown picture
// (`probe`, `black`, `recent_levels`) are built always and kept when `diagnostics()` (LARP_DIAGNOSTICS builds, or as
// the tests set it); off, they do nothing. So are the rest of what that feature builds (capture_dumps.cpp): the
// target dumps (`dumped`, `note_target`, `dump_targets`, `dump_one`, `stencil_values`, `to_rgba` with `half` and
// `small_float`), the cells (`probe_cells`, `cells_of_draw`, `dump_cells`) and the bytes (`LARP_DUMP_DRAW_BYTES`:
// `bytes_wanted`, `draw_bytes`, `dump_bytes`). Their callers (queue's present, draw) are not wired yet.
//
// Known difference: Host::execute is not ported (host-17), so its entry stays null in the real table and a target
// dump does nothing until it lands (its list could not run). barriers' Wait::Dump is not a list::Wait here: the real
// `wait_dump` records barriers::wait's CopyBefore, the same global barrier (ALL to COPY, COMMON to COMMON).
//
// This header brings in windows.h, whose `interface` macro breaks gpu/shader_replace.h: a file that needs both
// includes that one first.
#pragma once

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <d3d12.h>

#include <array>
#include <expected>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "larp/core/base.h"
#include "larp/core/log.h"
#include "larp/gpu/barriers.h"
#include "larp/gpu/object.h"

namespace larp::hle {
struct GpuHooks;
}
namespace larp::gpu::resource {
class HostTexture;
}
namespace larp::gpu::list {
struct HostList;
}

namespace larp::gpu::capture {

// Every call capture.rs makes outside itself. set_capture_calls fills null entries with the real ones.
struct CaptureCalls {
  // std::env::var_os (WTF-8; nullopt: unset). std::env::var is this when the value is UTF-8.
  std::optional<std::string> (*env)(std::string_view name) = nullptr;
  // larp_core::switch::on(name).
  bool (*switch_on)(std::string_view name) = nullptr;
  // queue::presented.
  u64 (*presented)() = nullptr;
  // std::fs::remove_file(path).is_ok().
  bool (*remove_file)(std::string_view path) = nullptr;
  // std::fs::write(path, bytes): nullopt, or the io::Error's Display.
  std::optional<std::string> (*write_file)(std::string_view path, std::span<const u8> bytes) = nullptr;
  // The zlib stream of `raw` (the release: zlib_rs::compress_slice at level 3; the real one here: zlib_stored).
  std::vector<u8> (*compress)(std::span<const u8> raw) = nullptr;
  // std::thread::Builder::new().name(name).spawn(work): nullopt (`work` runs on that thread), or the io::Error's
  // Display (`work` is dropped unrun).
  std::optional<std::string> (*spawn)(std::string_view name, std::function<void()> work) = nullptr;
  // The module's tracing lines (target larp_gpu::capture): Warn, Debug or Trace; the text is the message with its
  // fields after it (" key=value").
  void (*log)(Level level, std::string_view text) = nullptr;
  // ID3D12Resource::GetDesc.
  D3D12_RESOURCE_DESC (*get_desc)(ID3D12Resource* resource) = nullptr;
  // ID3D12Device::GetCopyableFootprints(desc, sub, 1, 0, &footprint, null, null, &total).
  void (*copyable_footprints)(ID3D12Device* device, const D3D12_RESOURCE_DESC& desc, u32 sub,
                              D3D12_PLACED_SUBRESOURCE_FOOTPRINT& footprint, u64& total) = nullptr;
  // ID3D12Device::CreateCommittedResource(heap, flags, desc, state, no clear value): its HRESULT; `out` is the
  // resource made (a reference the caller owns), or null.
  HRESULT (*create_committed)(ID3D12Device* device, const D3D12_HEAP_PROPERTIES& heap, D3D12_HEAP_FLAGS flags,
                              const D3D12_RESOURCE_DESC& desc, D3D12_RESOURCE_STATES state,
                              ID3D12Resource** out) = nullptr;
  // hostmem::committed(Pool::Diagnostics, heap, resource).
  void (*committed)(const D3D12_HEAP_PROPERTIES& heap, ID3D12Resource* resource) = nullptr;
  // ID3D12GraphicsCommandList::CopyTextureRegion(to, 0, 0, 0, from, no box).
  void (*copy_texture_region)(ID3D12GraphicsCommandList* list, const D3D12_TEXTURE_COPY_LOCATION& to,
                              const D3D12_TEXTURE_COPY_LOCATION& from) = nullptr;
  // ID3D12Resource::Map(0, no range, &data) and Unmap(0, no range).
  HRESULT (*map)(ID3D12Resource* resource, void** data) = nullptr;
  void (*unmap)(ID3D12Resource* resource) = nullptr;
  // Diagnostics. std::fs::File::create(path): the file, or null (an error); writeln!'s bytes into it (errors
  // ignored); the File dropped.
  void* (*create_file)(std::string_view path) = nullptr;
  void (*append_file)(void* file, std::string_view text) = nullptr;
  void (*close_file)(void* file) = nullptr;
  // ID3D12GraphicsCommandList::CopyTextureRegion(to, 0, 0, 0, from, box).
  void (*copy_texture_box)(ID3D12GraphicsCommandList* list, const D3D12_TEXTURE_COPY_LOCATION& to,
                           const D3D12_TEXTURE_COPY_LOCATION& from, const D3D12_BOX& box) = nullptr;
  // Diagnostics: the target dumps, cells and bytes. Null: not there (as the Rust's host() being None, or a
  // Host::new_list that fails).
  // host::host()'s device (borrowed); null: no host.
  ID3D12Device* (*host_device)() = nullptr;
  // Host::new_list: an open list, the caller's (let go through `drop_list`); null: an error.
  list::HostList* (*new_list)() = nullptr;
  // HostList::list (borrowed), HostList::close, Host::execute(&[list]), and the list dropped.
  ID3D12GraphicsCommandList* (*list_commands)(const list::HostList* list) = nullptr;
  void (*close_list)(const list::HostList* list) = nullptr;
  void (*execute)(const list::HostList* list) = nullptr;
  void (*drop_list)(list::HostList* list) = nullptr;
  // host::read_title(at, out): out.size() bytes of title memory at `at`; false: not all readable.
  bool (*read_title)(u64 at, std::span<u8> out) = nullptr;
  // resource::host_copy(resource): the title texture's host copy, shared; null: none.
  std::shared_ptr<resource::HostTexture> (*host_copy)(object::This resource) = nullptr;
  // barriers::bracket(copy, access), read_first(texture, last, depth), record_textures(list, barriers) and
  // wait(list, Wait::Dump).
  std::pair<std::vector<barriers::Texture>, std::vector<barriers::Texture>> (*bracket)(
      const resource::HostTexture& copy, u32 access) = nullptr;
  std::optional<std::array<barriers::Texture, 2>> (*read_first)(ID3D12Resource* texture, u32 last,
                                                                bool depth) = nullptr;
  void (*record_textures)(ID3D12GraphicsCommandList* list, std::span<const barriers::Texture> barriers) = nullptr;
  void (*wait_dump)(const list::HostList* list) = nullptr;
  // ID3D12GraphicsCommandList::CopyBufferRegion(to, to_offset, from, from_offset, bytes).
  void (*copy_buffer_region)(ID3D12GraphicsCommandList* list, ID3D12Resource* to, u64 to_offset, ID3D12Resource* from,
                             u64 from_offset, u64 bytes) = nullptr;
};

[[nodiscard]] const CaptureCalls& capture_calls() noexcept;
// Replaces the table (null entries: the real ones). Save and put back.
void set_capture_calls(const CaptureCalls& calls) noexcept;
// The real entries (capture_win.cpp).
[[nodiscard]] CaptureCalls real_capture_calls();

// The folder frames go to, if capturing (`LARP_CAPTURE`, read once; WTF-8, as the Rust's PathBuf).
[[nodiscard]] const std::optional<std::string>& folder();
// The capture key was pressed: the frame three presents ahead is captured (warns and does nothing without a
// folder).
void key();
// Whether frame `n` is one `LARP_CAPTURE_FRAMES` lists, one asked for on demand, or (`LARP_CAPTURE_WORLD`) the
// 2nd, 6th, 30th or 80th after the world's first. At a new `n`, a file named `now` in the folder (removed here)
// asks for frame n + 2.
[[nodiscard]] bool listed(u64 n);
// At the present of `frame`: the draws run on the host so far (`QueueHooks::capture_frame_drew`). With the
// diagnostics, at the world's first frame, the ring of lines before it is written out (`op`).
void frame_drew(u64 frame, u64 drawn);
// Whether frame `n` is saved.
[[nodiscard]] bool wanted(u64 n);
// Saves 8-bit RGBA or BGRA rows (`pitch` bytes apart; rows[(height - 1) * pitch + width * 4) at least) as frame
// `n`, at half size; compressed and written on a thread of its own.
void save(u64 n, u32 width, u32 height, usize pitch, bool bgra, std::span<const u8> rows);

// A readback buffer and where in it the texture's rows land.
struct ReadBack {
  // A reference the caller owns (the Rust's ID3D12Resource, released when dropped).
  ID3D12Resource* buffer = nullptr;
  D3D12_PLACED_SUBRESOURCE_FOOTPRINT footprint{};
};
// Records a copy of `texture` (in the copy-source state) into a readback buffer.
[[nodiscard]] std::optional<ReadBack> read_back(ID3D12Device* device, ID3D12GraphicsCommandList* list,
                                                ID3D12Resource* texture);
// Saves a frame read back by `read_back` (8-bit colour only).
void save_read_back(u64 frame, ID3D12Resource* buffer, const D3D12_PLACED_SUBRESOURCE_FOOTPRINT& footprint);

// A zlib (RFC 1950) stream of `raw` in stored deflate blocks of at most 65535 bytes: header 78 01, the blocks,
// Adler-32. The real compressor until the level-3 encoder (gpu-mods-d-6).
[[nodiscard]] std::vector<u8> zlib_stored(std::span<const u8> raw);

// Fills queue's QueueHooks::capture_frame_drew and the runtime's hle::GpuHooks::capture_key (each table read
// first, the other entries kept).
void install();
// The runtime's entry alone, into a table being made (as watch::fill_gpu_hooks).
void fill_gpu_hooks(hle::GpuHooks& hooks);

// ---- Diagnostics ----

// Whether they are kept.
[[nodiscard]] bool diagnostics() noexcept;
// With a capture folder, for the frames `listed` (`recorded`): `what` is added to the frame's `frame-<n>-ops.txt`
// as "<n> list <list:#x> <what>", one line per draw, dispatch, copy, clear or drop in the order recorded (the three
// newest frames' files stay open). Before the world (LARP_CAPTURE_WORLD, its first frame not yet seen): at most 300
// lines of a frame go to a ring of the last 6000, "frame <n> list <list:#x> <what>", written out as
// `before-world-ops.txt` when the world starts (`frame_drew`). `what` is called only where a line is kept.
void op(usize list, const std::function<std::string()>& what);
// The number, in the frame's `frame-<n>-ops.txt`, of the last line this thread added.
[[nodiscard]] u64 last_op() noexcept;
namespace detail {
void set_last_op(u64 n) noexcept;
}  // namespace detail
// Runs `f`, whose lines `last_op` does not name: the number stays the line before them (a wait recorded for a draw
// already noted).
template <class F>
decltype(auto) keep_last_op(F&& f) {
  struct Restore {
    u64 last;
    ~Restore() { detail::set_last_op(last); }
  } restore{last_op()};
  return std::forward<F>(f)();
}
// Records copies of a grid of 4x4 pixels of `texture` (8-bit colour, in the copy-source state) into a readback
// buffer made on `device`, to tell black frames: the buffer (a reference the caller owns), or null (a texture of
// another shape or format, or no buffer made).
[[nodiscard]] ID3D12Resource* probe(ID3D12Device* device, ID3D12GraphicsCommandList* list, ID3D12Resource* texture);
// Whether every pixel `probe` read into `buffer` is (near) black: the brightest channel under 8. That brightest
// channel is kept, the last 12 (`recent_levels`). False if the buffer cannot be mapped.
[[nodiscard]] bool black(ID3D12Resource* buffer);
// The brightest probed channel of the last frames, oldest first: a fade darkens over several, a glitch drops at
// once.
[[nodiscard]] std::vector<u8> recent_levels();

// Notes a title texture the frame being built renders to or writes, in a frame whose targets are dumped (`dumped`):
// its host copy is held, in first-use order, and saved at the frame's present (`dump_targets`).
void note_target(object::This resource);
// At the present of frame `frame` (queue: when `listed(frame)`): saves the noted targets as
// `frame-<n>-<i>-<resource>-<w>x<h>-f<format>.png` (formats normalized to show structure), with what their values
// and stencil planes hold in debug lines; then the cells (`frame-<n>-cells.txt`) and the bytes
// (`frame-<n>-bytes.txt`). Nothing without a host.
void dump_targets(u64 frame);

// One follow of an entry of `LARP_DUMP_DRAW_BYTES` (capture.rs's Follow):
// `target@source.word[>>shift][&mask][*scale][#len][^count/stride]`, or `slot@...`, or a heap pick
// `heap@u<index>&<slot mask>>><shift>&<element mask>[*scale][#len]` (`pick`).
struct Pick {
  u32 user = 0;
  u64 slot_mask = 0;
  u32 shift = 0;
  u64 element_mask = 0;
};
struct Follow {
  std::string target;
  std::string source;
  u64 word = 0;
  u32 shift = 0;
  u64 mask = 0;
  u64 scale = 0;
  u64 len = 0;
  // Elements of `source` and the bytes between them (1, 0 unless given).
  u64 count = 0;
  u64 stride = 0;
  std::optional<Pick> pick;
};
// An entry of `LARP_DUMP_DRAW_BYTES`: a shader hash (a prefix of it, lower case) and its follows.
struct BytesWanted {
  std::string hash;
  std::vector<Follow> follows;
};
// The most elements one follow repeats over, and the most bytes it reads over all of them.
inline constexpr u64 kFollowElements = u64{1} << 16;
inline constexpr u64 kFollowMost = u64{1} << 20;
// Bytes read of a view, at most.
inline constexpr u64 kBytesSlot = 2048;
// The entries of `LARP_DUMP_DRAW_BYTES` (parsed once), in a frame whose targets are dumped; null otherwise (and
// always with the switch unset).
[[nodiscard]] const std::vector<BytesWanted>* bytes_wanted();
// A view `draw_bytes` is to read: its name and kind (`s1+8 srv`), the title address and the bytes to read there,
// what else to say of it, and where the host holds the bytes (buffer, borrowed for the call; offset; what the
// buffer is; the bytes of the view's memory it holds from there) or why that is not read.
struct ByteView {
  struct Host {
    ID3D12Resource* buffer = nullptr;
    u64 offset = 0;
    std::string what;
    u64 held = 0;
  };
  std::string label;
  u64 address = 0;
  u64 len = 0;
  std::string note;
  std::expected<Host, std::string> host;
};
// With `LARP_DUMP_DRAW_BYTES`, before a draw (line `op` of the frame's operations) of `stage`: reads each of
// `views` in title memory now, and records on `list` copies of the host's bytes into a readback buffer, for
// `frame-<n>-bytes.txt`. `notes`: lines to print with the draw.
void draw_bytes(const list::HostList* list, u64 op, std::string stage, std::vector<std::string> notes,
                std::vector<ByteView> views);
// In a frame whose targets are dumped: records copies of a grid of 8x6 pixels of `texture` (a bound render target
// of 8-bit colour, level 0) into a readback buffer, and gives the grid's first slot (none: not read). Called before
// and after a draw, the two say which pixels the draw changed (`cells_of_draw`).
[[nodiscard]] std::optional<u64> probe_cells(ID3D12GraphicsCommandList* list, ID3D12Resource* texture);
// Notes a draw (line `op` of the frame's operations) into `target` whose grid was read into the slots from `before`
// and, after it, from `after`.
void cells_of_draw(u64 op, usize target, u64 before, u64 after);

namespace detail {
// The PNG writer's pieces (capture.rs chunk, crc32).
[[nodiscard]] u32 crc32(std::span<const u8> bytes) noexcept;
void chunk(std::vector<u8>& png, const char (&kind)[5], std::span<const u8> data);
// save's `save_as`: `<name>.png`.
void save_as(std::string_view name, u32 width, u32 height, usize pitch, bool bgra, std::span<const u8> rows);
// read_back of subresource `sub`.
[[nodiscard]] std::optional<ReadBack> read_back_of(ID3D12Device* device, ID3D12GraphicsCommandList* list,
                                                   ID3D12Resource* texture, u32 sub);
// capture.rs's on_demand and world_on.
[[nodiscard]] bool on_demand(u64 frame);
[[nodiscard]] bool world_on();
// NOW (the frame asked for on demand) and WORLD (the world's first frame); u64 max for none.
[[nodiscard]] u64 now() noexcept;
[[nodiscard]] u64 world() noexcept;
// Starts afresh, for tests: the variables are read again, NOW/WORLD none, frame_drew's last count 0, listed's
// last frame none.
void forget_for_tests() noexcept;
// Diagnostics. The capture that what is recorded now belongs to, `window` being the frame the next present shows
// (capture.rs's recorded): that frame if `listed`, or the one after it when that one was asked for on demand.
[[nodiscard]] std::optional<u64> recorded(u64 window);
// Whether `probe` may copy from a resource: a single-sampled TEXTURE2D of 8-bit colour, 64 pixels on a side or more.
[[nodiscard]] bool probeable(i32 format, u32 samples, i32 dimension, u64 width, u64 height) noexcept;
// frame_drew's diagnostics, at the world's first frame: the ring of op's lines before it, taken, written to the
// folder as `before-world-ops.txt` (one line break between lines; an error is let be).
void write_ring();
// Tests and refdiff: keep the diagnostics or not (none: LARP_DIAGNOSTICS decides); WORLD set (u64 max: the world
// is over, its next first frame is found again); the ring's lines; the ops files closed, the ring, its count of a
// frame's lines and the levels emptied, this thread's last line 0.
void set_diagnostics(std::optional<bool> on) noexcept;
void set_world(u64 frame) noexcept;
[[nodiscard]] std::vector<std::string> ring();
void forget_diagnostics_for_tests();
// The target dumps, cells and bytes (capture_dumps.cpp). Whether the targets, cells and bytes of what is recorded
// now are dumped, `window` being the frame the next present shows: a capture asked for on demand, or with
// LARP_DUMP_TARGETS on every captured frame (capture.rs's dumped).
[[nodiscard]] bool dumped(u64 window);
// `LARP_DUMP_DRAW_BYTES`'s text parsed (capture.rs's bytes_switch without its OnceLock): the entries, with a warning
// for each follow left out and a debug line if any entry is kept.
[[nodiscard]] std::vector<BytesWanted> parse_bytes(std::string_view text);
// Rows of a host format as 8-bit RGBA (`pitch` bytes apart; rows[(h - 1) * pitch + w * n) at least, n the format's
// bytes a texel), with what the values hold in debug lines; none for formats not handled.
[[nodiscard]] std::optional<std::vector<u8>> to_rgba(u32 format, usize w, usize h, usize pitch,
                                                     std::span<const u8> rows);
// A half float; a float of 5 exponent bits and `man` mantissa bits (R11G11B10's).
[[nodiscard]] f32 half(u16 h) noexcept;
[[nodiscard]] f32 small_float(u32 bits, u32 man) noexcept;
// Rust's Display of an f32 (the shortest digits that read back, never an exponent) and its Debug (".0" on whole
// numbers; an exponent below 1e-4 and from 1e16 on).
[[nodiscard]] std::string f32_display(f32 v);
[[nodiscard]] std::string f32_debug(f32 v);
// The dumps' state let go (the targets held, the cells' and bytes' buffers and draws), and LARP_DUMP_TARGETS and
// LARP_DUMP_DRAW_BYTES read again; called by forget_diagnostics_for_tests.
void forget_dumps_for_tests();
}  // namespace detail

}  // namespace larp::gpu::capture
