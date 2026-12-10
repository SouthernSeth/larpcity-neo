// texture.rs (gpu-mods-a-3, -4): what the host GPU writes into the host
// copies of the title's textures by a copy or resolve (host_written), where
// those textures lie in title memory (HOST_WRITTEN_AT, a debug line for a
// texture the title places in that memory: placed_in_host_written), whether
// title memory is there to be read (committed, readable), and the copy that
// brings a view the title placed in another format up to date with the
// texture the host writes in its memory (alias, through a buffer). detile_into
// and Part are texevents' (gpu/texevents.h).
//
// The decisions run as templates over what they ask (`A`), or (alias) over an
// AliasCalls table, on a `Held` of their own, so the refdiff runs the same
// code with stand-ins.
//
// What the Rust's `diagnostics` feature builds is built always and kept when
// `diagnostics()` (LARP_DIAGNOSTICS builds, or as the tests set it): the uses
// of title textures no statement fed and no list wrote (UNFED, used,
// unfed_line), whether a host texture is the title's to fill (title_written),
// how much of a range of title memory is mapped (mapped_bytes), and alias's
// ops line and its note for the timing run's slowest programs. What they ask
// of modules not ported (texevents' serves, resource's describe_at, the host
// list's ops lines, the timing run, copystat, the heaps) goes through
// TextureHooks and AliasCalls (null: not there). Their callers (list's and
// dlss's uses of title textures, draw's, the host's frame report, texevents'
// reads) are not ported yet.
#pragma once

#include <algorithm>
#include <atomic>
#include <format>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <unordered_map>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "larp/core/base.h"
#include "larp/gpu/object.h"
#include "larp/gpu/resource.h"

struct ID3D12Resource;

namespace larp::gpu::list {
struct HostList;
}

namespace larp::gpu::texture {

using object::This;
using resource::Words;

// Where a texture the host copied into lies in title memory: its bytes and
// description words 4, 6, 7 and 8 (width, height, layers and levels, format),
// and the texture (HOST_WRITTEN_AT's value).
struct WrittenAt {
  u64 bytes = 0;
  u32 width = 0, height = 0, layers_levels = 0, format = 0;
  usize resource = 0;
};

// Where a subresource lies in a buffer for a copy (the fields of
// D3D12_PLACED_SUBRESOURCE_FOOTPRINT).
struct Footprint {
  u64 offset = 0;
  u32 format = 0, width = 0, height = 0, depth = 0, row_pitch = 0;
};

// The most levels times layers alias copies (a cube of nine levels).
inline constexpr u32 kAliasParts = 54;

// The buffer a texture the host writes is copied through into the texture of a
// view the title placed in its memory in another format (alias): every level
// of every layer as each of the two formats lays it out for a copy (the same
// bytes: the texels are as wide), the written texture's layout first.
struct Through {
  ID3D12Resource* buffer = nullptr;  // a reference of its own, let go of with it
  std::vector<std::pair<Footprint, Footprint>> parts;
  void (*let_go)(ID3D12Resource* buffer) = nullptr;
  Through() = default;
  Through(const Through&) = delete;
  Through& operator=(const Through&) = delete;
  ~Through() {
    if (let_go != nullptr && buffer != nullptr) let_go(buffer);
  }
};

// The module's tables: HOST_WRITTEN_AT by address, THROUGH by the placed
// view's texture, and the count of placed_in_host_written's lines.
struct Held {
  std::mutex written_mu;
  std::map<u64, WrittenAt> written;
  std::mutex through_mu;
  std::unordered_map<usize, std::shared_ptr<Through>> through;
  std::atomic<u64> said{0};
  // Diagnostics: UNFED (since the last line, since the start), and the
  // descriptions used has named (its SEEN, the first 64).
  std::atomic<u64> unfed[2] = {0, 0};
  std::mutex seen_mu;
  std::vector<std::string> seen;
};
// The process's (never freed: alias's buffers are not released at exit).
[[nodiscard]] Held& held() noexcept;

// Whether the diagnostics are kept.
[[nodiscard]] bool diagnostics() noexcept;

// What the diagnostics ask of modules not ported (null: not there).
struct TextureHooks {
  // texevents::serves: whether the title's events feed `resource`'s host copy
  // (counted there; null: none is).
  bool (*texevents_serves)(This resource) = nullptr;
  // resource::describe_at: what is known of the textures at `address` and of
  // `viewed` (null: empty).
  std::string (*resource_describe_at)(u64 address, std::optional<This> viewed) = nullptr;
};
void set_texture_hooks(const TextureHooks& hooks) noexcept;
[[nodiscard]] const TextureHooks& texture_hooks() noexcept;

// ResourceDesc::brief of a description as words: width, height, depth or
// slices, levels and format.
struct Brief {
  u64 width = 0;
  u32 height = 0, slices = 0, levels = 0, format = 0;
};
[[nodiscard]] constexpr Brief brief_of(const Words& w) noexcept {
  return Brief{u64{w[4]} | (u64{w[5]} << 32), w[6], w[7] & 0xffff, w[7] >> 16, w[8]};
}

// The most descriptions used names.
inline constexpr usize kSeenNamed = 64;

// used, if diagnostics(). `a`: serves(resource) -> bool (texevents::serves),
// host_wrote(resource) -> bool, texture_memory as host_written_by's,
// frame() -> u64 (frame::current), describe_at(address, resource) ->
// std::string, line(std::string) (a debug line).
template <class A>
void used_by(A& a, Held& h, This resource) {
  if (!diagnostics()) return;
  if (a.serves(resource) || a.host_wrote(resource)) return;
  for (auto& n : h.unfed) n.fetch_add(1, std::memory_order_relaxed);
  const std::optional<std::pair<const u8*, Words>> memory = a.texture_memory(resource);
  if (!memory) return;
  const Brief b = brief_of(memory->second);
  std::string shape = std::format("{}x{}x{}, {} levels, format {}", b.width, b.height, b.slices, b.levels, b.format);
  {
    std::lock_guard lock(h.seen_mu);
    if (h.seen.size() >= kSeenNamed || std::ranges::find(h.seen, shape) != h.seen.end()) return;
    h.seen.push_back(shape);
  }
  const u64 frame = a.frame();
  const usize address = reinterpret_cast<usize>(memory->first);
  const std::string texture = a.describe_at(u64{address}, resource);
  a.line(
      std::format("a texture used before any statement of the title's or copy on the card reached it, of a "
                  "description not named yet: {} frame={} address={:#x} texture={}",
                  shape, frame, address, texture));
}

// A number as the Rust's `{:.2}` says it.
[[nodiscard]] inline std::string fixed2(f64 v) {
  if (v != v) return "NaN";
  return std::format("{:.2f}", v);
}

// unfed_line, if diagnostics(). `a`: line(std::string).
template <class A>
void unfed_line_by(A& a, Held& h, f64 frames) {
  if (!diagnostics()) return;
  const u64 last = h.unfed[0].exchange(0, std::memory_order_relaxed);
  const u64 all = h.unfed[1].load(std::memory_order_relaxed);
  a.line(
      std::format("  textures used before any statement of the title's or copy on the card reached them (a table's "
                  "read, a copy's source, the upscaler's input; their host copies hold zeros) per frame: {}, since "
                  "the start {}",
                  fixed2(static_cast<f64>(last) / frames), all));
}

// Whether a host texture's contents are the title's to state (it fills them
// itself), by its description's flags: one the host GPU does not render to
// or write (no target, depth or unordered access).
[[nodiscard]] constexpr bool title_written_flags(u32 flags) noexcept { return (flags & 0x7) == 0; }

// host_written. `a`: note_host_written(resource) -> bool (new),
// texture_memory(resource) -> std::optional<std::pair<const u8*, Words>>,
// placed_bytes(words) -> std::optional<u64>.
template <class A>
void host_written_by(A& a, Held& h, This resource) {
  const bool fresh = a.note_host_written(resource);
  // Diagnostics: where its title memory is, for placed views the title reads
  // that memory through (placed_in_host_written).
  if (!fresh) return;
  const std::optional<std::pair<const u8*, Words>> memory = a.texture_memory(resource);
  if (!memory) return;
  const Words& words = memory->second;
  const u64 bytes = a.placed_bytes(words).value_or(0);
  if (memory->first != nullptr && bytes > 0) {
    std::lock_guard lock(h.written_mu);
    h.written.insert_or_assign(reinterpret_cast<u64>(memory->first),
                               WrittenAt{bytes, words[4], words[6], words[7], words[8], reinterpret_cast<usize>(resource)});
  }
}

// placed_in_host_written. `a`: say(address, desc, at, written), the debug
// line (the first 200 of the Held).
template <class A>
void placed_in_host_written_by(A& a, Held& h, u64 address, const Words& desc) {
  std::optional<std::pair<u64, WrittenAt>> hit;
  {
    std::lock_guard lock(h.written_mu);
    auto it = h.written.upper_bound(address);
    if (it != h.written.begin()) {
      --it;
      if (address < it->first + it->second.bytes) hit = *it;
    }
  }
  if (hit && h.said.fetch_add(1, std::memory_order_relaxed) < 200) a.say(address, desc, hit->first, hit->second);
}

// forget: the title released `resource`.
inline void forget_by(Held& h, usize resource) {
  // Its memory may be given to other textures now.
  {
    std::lock_guard lock(h.written_mu);
    std::erase_if(h.written, [&](const auto& e) { return e.second.resource == resource; });
  }
  std::lock_guard lock(h.through_mu);
  h.through.erase(resource);
}

// The size of a kernel page.
inline constexpr usize kKernelPage = 4096;
// The pages one question to the kernel asks about.
inline constexpr usize kReadableBatch = 256;

// readable: of the kernel's pages that hold [at, at + len) (len > 0), how
// many can be read, and how many there are; with `all`, it stops at the first
// that cannot. `a`: query(addresses, flags out, n) -> bool (the kernel
// answered; QueryWorkingSetEx: bit 0 of each page's flags, in the working
// set), read_byte(address) -> bool (a one-byte read through the kernel).
template <class A>
[[nodiscard]] std::pair<usize, usize> readable_by(A& a, usize at, usize len, bool all) {
  const usize end_byte = at > ~usize{0} - (len - 1) ? ~usize{0} : at + (len - 1);
  const usize first = at / kKernelPage;
  const usize last = end_byte / kKernelPage;
  const usize of = last - first + 1;
  usize there = 0;
  usize addresses[kReadableBatch] = {};
  u64 flags[kReadableBatch] = {};
  usize page = first;
  while (page <= last) {
    const usize n = std::min(last - page + 1, kReadableBatch);
    for (usize i = 0; i < n; ++i) addresses[i] = (page + i) * kKernelPage;
    const bool asked = a.query(addresses, flags, n);
    for (usize i = 0; i < n; ++i) {
      const bool valid = asked && (flags[i] & 1) != 0;
      if (valid || a.read_byte((page + i) * kKernelPage)) {
        ++there;
      } else if (all) {
        return {there, of};
      }
    }
    page += n;
  }
  return {there, of};
}

// committed. `a`: as readable_by's.
template <class A>
[[nodiscard]] bool committed_by(A& a, const u8* at, usize len) {
  if (len == 0) return true;
  const auto [there, of] = readable_by(a, reinterpret_cast<usize>(at), len, true);
  return there == of;
}

// The title's memory is mapped in blocks of this size (the console's page).
inline constexpr usize kMappedBlock = usize{64} << 10;

// mapped_bytes. `a`: as readable_by's.
template <class A>
[[nodiscard]] u64 mapped_bytes_by(A& a, const u8* at, usize len) {
  if (len == 0) return 0;
  const usize start = reinterpret_cast<usize>(at);
  const auto saturating_add = [](usize x, usize y) { return x > ~usize{0} - y ? ~usize{0} : x + y; };
  const usize end = saturating_add(start, len);
  if (!committed_by(a, at, 1) && !committed_by(a, reinterpret_cast<const u8*>(end - 1), 1)) return 0;
  // By 64 KiB block, one page asked of each: the answer is a measure of how
  // much of a texture has arrived, not a promise that every byte can be read.
  const usize last_byte = saturating_add(start, len - 1);
  const usize first = start / kMappedBlock;
  const usize last = last_byte / kMappedBlock;
  usize addresses[kReadableBatch] = {};
  u64 flags[kReadableBatch] = {};
  u64 there = 0;
  usize block = first;
  while (block <= last) {
    const usize n = std::min(last - block + 1, kReadableBatch);
    for (usize i = 0; i < n; ++i) addresses[i] = std::max((block + i) * kMappedBlock, start) & ~(kKernelPage - 1);
    const bool asked = a.query(addresses, flags, n);
    for (usize i = 0; i < n; ++i) {
      const usize base = (block + i) * kMappedBlock;
      const usize lo = std::max(base, start);
      const usize hi = std::min(saturating_add(base, kMappedBlock), end);
      const bool valid = asked && (flags[i] & 1) != 0;
      if (valid || a.read_byte(lo & ~(kKernelPage - 1))) there += u64{hi - lo};
    }
    block += n;
  }
  return there;
}

// A host copy or resolve writes `resource`: its contents are on the host, not
// in title memory, which stays as it was (resource::note_host_written).
void host_written(This resource);
// A texture the title placed at `address` (description words `desc`) was
// made: a debug line (the first 200) if it lies in the memory of a texture the
// host copied into.
void placed_in_host_written(u64 address, const Words& desc);
// Whether the host GPU wrote `resource` by a copy or resolve (a live
// resource).
[[nodiscard]] bool host_wrote(usize resource);
// The title released a resource.
void forget(usize resource);
// Whether [at, at + len) is committed memory that can be read (streamed
// textures may be unmapped until their pages arrive).
[[nodiscard]] bool committed(const u8* at, usize len);

// Diagnostics (kept if diagnostics()): a use of title texture `resource`, one
// the title fills (title_written): a table's read, a copy's source, the
// upscaler's input (not the making of a slot). A host copy the title's events
// feed is counted by them (texevents::serves); one no statement fed and no
// list wrote holds zeros, and is counted here and named once per description
// (the first 64) in a debug line: what it is, how it came to be and whether
// the title's events reach it (resource::describe_at). ListHooks'
// texture_used.
void used(This resource);
// Diagnostics: the line of used, per frame since the last.
void unfed_line(f64 frames);
// Whether a host texture's contents are the title's to state (it fills them
// itself): a texture the host GPU does not render to or write (a live
// resource). ListHooks' texture_title_written.
[[nodiscard]] bool title_written(ID3D12Resource* texture);
// How many bytes of [at, at + len) are committed memory: all of a texture
// that is there, some of one streaming in (its smaller mips lie at the start
// of its memory, and their pages are mapped first), none of one not there. By
// 64 KiB block, one page asked of each; with neither the first nor the last
// page committed the answer is none without a look at the pages between.
// TexeventsHooks' texture_mapped_bytes.
[[nodiscard]] u64 mapped_bytes(const u8* at, usize len);

// One side of a texture copy: subresource `index` of `resource`, or
// (`placed`) the footprint `at` in buffer `resource`.
struct CopyPlace {
  ID3D12Resource* resource = nullptr;
  bool placed = false;
  u32 index = 0;
  Footprint at{};
};

// Legacy states alias moves its buffer through and names its uses with.
inline constexpr u32 kStateCommon = 0;
inline constexpr u32 kStateCopyDest = 0x400;
inline constexpr u32 kStateCopySource = 0x800;

// What alias asks and records, outside this module.
struct AliasCalls {
  // resource::host_resource (borrowed; null: none).
  ID3D12Resource* (*host_resource)(usize resource) = nullptr;
  // Whether there is a host (host::host()).
  bool (*host_present)() = nullptr;
  // ID3D12Resource::GetDesc.
  resource::ResourceDesc (*desc)(ID3D12Resource* resource) = nullptr;
  // The host device's GetCopyableFootprints of `parts` subresources from the first, at offset 0: their layouts into
  // `rows` and the bytes they take into `bytes`.
  void (*footprints)(const resource::ResourceDesc& desc, u32 parts, Footprint* rows, u64* bytes) = nullptr;
  // Host::uav_buffer(Pool::Textures, bytes) (the caller's reference; null: none).
  ID3D12Resource* (*uav_buffer)(u64 bytes) = nullptr;
  // Lets go of a buffer uav_buffer gave (Release).
  void (*let_go)(ID3D12Resource* buffer) = nullptr;
  // host::name(buffer, text).
  void (*name)(ID3D12Resource* buffer, const std::string& text) = nullptr;
  // The debug line of a copy buffer made: the view, the texture written, the written texture's description, the
  // parts, the view's texture's description.
  void (*say)(usize placed, usize source, const resource::ResourceDesc& from, u32 parts,
              const resource::ResourceDesc& to) = nullptr;
  // HostList::first_use(key).
  bool (*first_use)(const list::HostList* list, usize key) = nullptr;
  // resource::host_side(source), and if there is one HostList::uses(source, its copy, wanted): whether the use is
  // another than the list's last of it.
  bool (*source_used)(const list::HostList* list, usize source, u32 wanted) = nullptr;
  // list::uses(list, resource, state).
  void (*list_uses)(const list::HostList* list, usize resource, u32 state) = nullptr;
  // formatviews::add(N::Copies, 1) (null: nothing; formatviews::install() fills it; only diagnostics read the
  // count).
  void (*formatviews_copies)() = nullptr;
  // ResourceBarrier on the list of host::transition(buffer, before, after).
  void (*barrier)(const list::HostList* list, ID3D12Resource* buffer, u32 before, u32 after) = nullptr;
  // CopyTextureRegion on the list, to `dst` at 0, 0, 0 from all of `src`.
  void (*copy)(const list::HostList* list, const CopyPlace& dst, const CopyPlace& src) = nullptr;
  // HostList::keep(buffer).
  void (*keep)(const list::HostList* list, ID3D12Resource* buffer) = nullptr;
  // --- diagnostics (not ported modules: null in the real table, nothing) ---
  // HostList::note_op: the list's ops line.
  void (*host_list_note_op)(const list::HostList* list, const std::function<std::string()>& line) = nullptr;
  // host::timing_run (null: not one).
  bool (*host_timing_run)() = nullptr;
  // copystat::where_wanted: the key if the command `op` is one of the last
  // report's slowest programs (null: none).
  std::optional<std::string> (*copystat_where_wanted)(std::string_view op) = nullptr;
  // copystat::where_note: what that command binds.
  void (*copystat_where_note)(std::string key, std::string text) = nullptr;
  // host::heap_kind: the heap a host resource was made in (null: empty).
  std::string (*host_heap_kind)(ID3D12Resource* resource) = nullptr;
};
[[nodiscard]] const AliasCalls& alias_calls() noexcept;
// Sets the table: the entries given over the real ones (an unset entry: the real one).
void set_alias_calls(const AliasCalls& calls) noexcept;
[[nodiscard]] AliasCalls real_alias_calls() noexcept;

// alias over `c` and `h`.
bool alias_with(const AliasCalls& c, Held& h, const list::HostList* list, usize placed, usize source);
// Brings `placed`, the texture of a view the title placed in the memory of
// `source` in another format (resource::alias_of), up to date with what the
// host wrote to `source`: the texels of every level and layer are copied as
// they are, through a buffer (the host copies between two formats of one
// texel width in no other way). Recorded the first time the list reads the
// view and again whenever the list used `source` in another way since (wrote
// it). False if the copy cannot be made: the view shows what `placed`'s own
// host copy holds. DrawHooks::texture_alias.
bool alias(const list::HostList* list, usize placed, usize source);

// texture.rs in the tables that ask it: ListHooks texture_host_written and
// texture_committed, MemoryCalls texture_committed, ResourceHooks
// texture_forget and texture_placed_in_host_written, DrawHooks::
// texture_alias. Each table read first, its other entries kept. The resource
// hooks are set before any resource is made.
void install() noexcept;

namespace detail {
// Tests: whether the diagnostics are kept (none: the build decides), where
// used's and unfed_line's lines go (null: the log, at debug), and held()'s
// diagnostics back to the start.
void set_diagnostics(std::optional<bool> on) noexcept;
void set_line_sink(void (*sink)(std::string_view line)) noexcept;
void reset_diagnostics();
// A line of used's or unfed_line's: to the sink, else the log at debug.
void emit(std::string_view line);
}  // namespace detail

}  // namespace larp::gpu::texture
