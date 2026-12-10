// Textures driven by the title's events: placed views, and texture objects
// the title fills (port of larp-gpu texevents.rs, in parts).
//
// A texture the title places in memory and views with device method 0x230
// changes only at an event of the title's: the view's creation, its rewrite
// with another first level, and the release of its memory. The registry of
// those textures, their uploads, the holds of slots and the objects the title
// fills are texevents.rs's; this header has, so far, the part with no host
// and no registry:
//
// - the shape of a texture of one description from one first level (how its
//   levels go from title memory to the host: `Shape`, `shape`, `handle_shape`,
//   texevents.rs's make_shape and runs), without the host's footprints;
// - `takes`: whether a view is the registry's;
// - the comparisons a slot's hold is decided by (`same_texture`,
//   `same_but_place`) and the move of a view's levels to a host texture that
//   starts at another level (`from_level`);
// - the runs of several textures at one address as one list, their hash, and
//   the size classes of the report.
//
// and the registry with what hangs on it: the host textures (`Hosted`), the
// entries by address (`placed`, `lookup`, the releases, a mip handle's
// entries), what each title slot shows and the holds of slots (`hold`, `due`,
// `linger`, the freed slots), and the uploads with their queue and the drain's
// `take`.
//
// Then the texture objects the title fills: an object's memory goes to its
// host copy at the title's statements (an unmap of a lock that may write, a
// video plane written back, the making of a host copy the title stated
// before), queued for the drain as `ObjectUpload`s.
//
// What the Rust builds with its `diagnostics` feature is built always and
// kept when `diagnostics()` (LARP_DIAGNOSTICS builds, or as the tests set
// it): the per-frame counts (`stats`), the times, the waits of copies and the
// stage binds' picks, the check (each entry's bytes hashed at its read and
// again round robin once a frame; a fed texture object's at its uses), the
// doubts followed until a later event or a release settles them, the levels
// not there at a read, what is seen of each texture object, the mip counts'
// detours (`mips`), and `report`'s lines. What they ask of modules not ported
// (texlevels, writers, texture's mapped_bytes, resource's describe_at and
// list writes, descriptor's makings) goes through TexeventsHooks (null: not
// there). Their callers (host's frame report, draw's readable, texture's
// used, the front end's mip detours) are not ported yet.
#pragma once

#include <array>
#include <atomic>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "larp/core/base.h"
#include "larp/formats/texture.h"
#include "larp/gpu/descriptor.h"
#include "larp/gpu/object.h"
#include "larp/gpu/resource.h"

struct ID3D12Device;
struct ID3D12Resource;

namespace larp::gpu::texevents {

// The most upload bytes that wait for a submission; past it an event's bytes
// are read and detiled at the drain instead.
inline constexpr u64 kBound = u64{256} << 20;
// Upload memory is cut from buffers of this size; a request over kOwnUpload
// gets a buffer of its own.
inline constexpr u64 kArena = u64{32} << 20;
inline constexpr u64 kOwnUpload = u64{8} << 20;
// D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT.
inline constexpr u64 kPlacement = 512;
// The host's shader-read state for textures (pixel and non-pixel shader
// resource).
inline constexpr u32 kShaderRead = 0x80 | 0x40;

// How an event found the registry: no entry at its address, the same
// description with another first level, another description, the same
// description and first level; and the kind of a host texture made for a
// mip handle in the registry's counts (no event's kind is kAgain).
inline constexpr usize kNew = 0, kLevels = 1, kOther = 2, kAgain = 3, kMipHandle = 3;

// D3D12_PLACED_SUBRESOURCE_FOOTPRINT, in its layout.
struct PlacedFootprint {
  u64 offset = 0;
  u32 format = 0;
  u32 width = 0;
  u32 height = 0;
  u32 depth = 0;
  u32 row_pitch = 0;
};

// A counted reference to a host resource (null: none).
class ResourceRef {
 public:
  ResourceRef() noexcept = default;
  // Takes the caller's reference.
  static ResourceRef adopt(ID3D12Resource* resource) noexcept;
  // A reference of its own to a borrowed resource.
  static ResourceRef share(ID3D12Resource* resource) noexcept;
  ResourceRef(const ResourceRef& other) noexcept;
  ResourceRef(ResourceRef&& other) noexcept : p_(other.p_) { other.p_ = nullptr; }
  ResourceRef& operator=(ResourceRef other) noexcept {
    std::swap(p_, other.p_);
    return *this;
  }
  ~ResourceRef();
  [[nodiscard]] ID3D12Resource* get() const noexcept { return p_; }
  // Hands the reference to the caller.
  [[nodiscard]] ID3D12Resource* take() noexcept {
    ID3D12Resource* const p = p_;
    p_ = nullptr;
    return p;
  }
  explicit operator bool() const noexcept { return p_ != nullptr; }

 private:
  ID3D12Resource* p_ = nullptr;
};

namespace detail {
// One host subresource of an upload (texture.rs's Part): the title's level
// and slice, where it goes in the upload memory, and its rows.
struct Part {
  u32 mip = 0;
  u32 slice = 0;
  PlacedFootprint footprint;
  u32 rows = 0;
};
// Where the levels a shape uploads go: the parts, the host subresource of
// each, and the bytes of upload memory they take together.
struct Footprints {
  std::vector<Part> parts;
  std::vector<u32> subresources;
  u64 total = 0;
};
struct FootprintsCell {
  std::once_flag once;
  std::atomic<bool> asked{false};
  std::optional<Footprints> value;
};
}  // namespace detail

// How the levels of a texture of one description, from one first level, go
// from title memory to the host.
struct Shape {
  // The console layout of the full description, plane 0.
  tex::Layout layout;
  // The title level that is the host texture's level 0.
  u32 base = 0;
  // The first title level uploaded: the view's first level, or 0 where the
  // layout does not put the levels from it at the start.
  u32 held = 0;
  // The host texture's levels.
  u32 levels = 0;
  // The bytes from the address that hold the uploaded levels: what the
  // detiling is handed.
  usize size = 0;
  // The pieces of those bytes read from title memory, (offset, length): one
  // run from 0. The rest of the `size` bytes is not read.
  std::vector<std::pair<u64, u64>> runs;
  // The bytes of the levels shown: the entry's range.
  u64 len = 0;
  // The host texture's description (the title's from `base` on).
  resource::Words desc{};
  // Where each level goes in an upload, worked out at the first ask
  // (Shape::footprints in the Rust).
  std::shared_ptr<detail::FootprintsCell> footprints_cell;

  // Whether the levels it shows, at `start`, meet [from, to).
  [[nodiscard]] bool meets(u64 start, u64 from, u64 to) const noexcept;
  // The footprints of the levels uploaded, in a host texture of description
  // `host` (D3D12_RESOURCE_DESC's layout); null: no host.
  [[nodiscard]] const detail::Footprints* footprints(const resource::ResourceDesc& host) const;
  // The footprints if they were worked out.
  [[nodiscard]] const detail::Footprints* footprints_made() const noexcept;
};

// Who needed a registry texture first and so made it.
enum class Maker : u8 { Thread = 0, Drain = 1, Slot = 2 };

// A host texture of the registry. The event that makes it only describes it;
// the texture itself is made by the first that needs it (texture()): the
// texture thread before it reads the bytes, the drain that sends the upload,
// or a bind or copy that makes a slot showing it.
class Hosted {
 public:
  // For the levels of a mip handle's `shape` (mips.rs): described, not made
  // yet. Null: the description is no texture's, or there is no host.
  [[nodiscard]] static std::shared_ptr<Hosted> for_handle(const Shape& shape);
  // For a loaded handle's texture: as for_handle, resting in the shader-read
  // and copy-source states together.
  [[nodiscard]] static std::shared_ptr<Hosted> for_loaded(const Shape& shape);
  // (The registry's own: `kind` is the event's, or kMipHandle.)
  [[nodiscard]] static std::shared_ptr<Hosted> make(const Shape& shape, usize kind);
  ~Hosted();
  Hosted(const Hosted&) = delete;
  Hosted& operator=(const Hosted&) = delete;

  // The state each drain leaves it in.
  [[nodiscard]] u32 rest() const noexcept { return rest_; }
  // Diagnostics: the first title level from which every level's bytes were
  // there at its last read that went into a copy (kNeverRead, kNoneThere),
  // and that read: `missing` bytes of `shape`'s levels at `address` were not
  // there.
  [[nodiscard]] u32 present() const noexcept { return present_.load(std::memory_order_relaxed); }
  void read_for_copy(u64 address, const Shape& shape, u64 missing);
  // The host's description of it (D3D12_RESOURCE_DESC's layout).
  [[nodiscard]] const resource::ResourceDesc& desc() const noexcept { return desc_; }
  // A drain moved it to the shader-read state, ahead of a submission that is
  // not yet the one readers may rely on.
  void drained() noexcept { ready_.store(true, std::memory_order_relaxed); }
  // The texture (borrowed), made now if none needed it before. Null: the
  // host had no memory for it, and has none at any later ask.
  [[nodiscard]] ID3D12Resource* texture(Maker by);
  // The texture if it was made, and its bytes on the card.
  [[nodiscard]] ID3D12Resource* made() const noexcept;
  [[nodiscard]] std::optional<u64> bytes() const noexcept;
  // The host had no memory for it (it never will).
  [[nodiscard]] bool unmade() const noexcept { return state_.load(std::memory_order_acquire) == 1; }
  // Whether it has had a drain (it is in the shader-read state).
  [[nodiscard]] bool ready() const noexcept { return ready_.load(std::memory_order_relaxed); }
  // Its drain is recorded: its copy went ahead of submission `number`'s
  // lists (the first such number is kept).
  void set_sent(u64 number) noexcept;

  // --- the registry's ---
  // An entry of the registry holds it from now on; an entry that held it
  // left (it has left with the last).
  void enter() noexcept;
  void leave() noexcept;
  [[nodiscard]] bool has_left() const noexcept { return left_.load(std::memory_order_relaxed); }
  [[nodiscard]] u64 sent() const noexcept { return sent_.load(std::memory_order_relaxed); }
  // Whether every list that runs after a write of a slot now is ordered
  // after its first copy.
  [[nodiscard]] bool copied_before_any_reader() const noexcept;
  // Copies into it queued and not drained yet.
  std::atomic<u32> queued{0};

 private:
  Hosted() = default;
  resource::ResourceDesc desc_{};
  resource::Words title_{};
  std::once_flag once_;
  // 0: not asked; 1: the host had no memory; 2: made.
  std::atomic<u32> state_{0};
  ID3D12Resource* texture_ = nullptr;
  u64 bytes_ = 0;
  usize kind_ = 0;
  std::atomic<bool> ready_{false};
  std::atomic<u64> sent_{0};
  std::atomic<bool> left_{false};
  std::atomic<u32> entries_{0};
  u32 rest_ = kShaderRead;
  std::atomic<u32> present_{0xFFFF'FFFF};
};

// Why a view has no texture of the registry.
enum class Miss : u8 {
  // No entry at its address.
  NoEntry,
  // Another description at its address, or no placed texture view.
  Other,
  // The view names no memory (address 0).
  NoMemory,
  // A mip handle with no texture yet: its creation view.
  Creation,
};

// What lookup found: the host texture and the view's words for it, or why
// there is none.
struct Found {
  std::shared_ptr<Hosted> hosted;
  std::array<u32, 10> words{};
  Miss miss = Miss::Other;
  // The count a miss adds to (stats), and whether the view's first level is
  // not the entry's: counted when a slot or view is made of it (take), not
  // when it is only judged (hold). lookup takes it.
  std::optional<usize> count;
  bool clamped = false;
  [[nodiscard]] bool ok() const noexcept { return hosted != nullptr; }
  // Counted (once).
  void take() noexcept;
};

// What the slot showed when it was made (Making's class).
inline constexpr usize kShowedSame = 0, kShowedNothing = 1, kShowedCopied = 2, kShowedOther = 3, kShowedInPlace = 4,
                       kShowedMoved = 5, kShowed = 6;

// Diagnostics (texlevels' exposed): the slot's handle; the first submission
// whose lists the new texture's copy goes ahead of; for "another texture",
// whether the slot's old view is the new one but for its address, and its
// old texture still in the registry; for "nothing", what the slot was made
// from before (kBeforeOwn, kBeforeCopied); the new view's address, first
// level and description, and the address the slot showed.
struct MakingSeen {
  u64 handle = 0;
  u64 before_sub = 0;
  std::optional<bool> moved;
  u8 before = 0;
  u64 address = 0;
  u32 first = 0;
  resource::Words key{};
  std::optional<u64> old_address;
};

// A slot about to be made: what it showed, and whether a list sent before
// the new texture's copy can read it (true: none is running).
struct Making {
  usize showed = 0;
  std::optional<bool> early;
  MakingSeen seen;
};

// What hold decides: the host slot keeps what it shows, or is made of
// `found` (`making`: none where the record has no texture of the registry).
struct Hold {
  bool keep = false;
  std::optional<Making> making;
  Found found;
};

// A piece of upload memory: the buffer, the offset in it and its mapping.
struct Cut {
  ResourceRef buffer;
  u64 offset = 0;
  u8* data = nullptr;
};

// One upload of a drain: the texture, and where its levels' bytes are (none:
// not read, dropped, or not detiled).
struct Upload {
  std::shared_ptr<Hosted> hosted;
  // The upload buffer (borrowed), or null.
  [[nodiscard]] ID3D12Resource* buffer() const noexcept { return from.get(); }
  // The copies: each host subresource and its footprint in the buffer.
  [[nodiscard]] std::optional<std::vector<std::pair<u32, PlacedFootprint>>> copies() const;

  ResourceRef from;
  u64 offset = 0;
  std::shared_ptr<const Shape> shape;
};

// What a submission's drain takes: the slots to unbind with the textures
// they showed, the uploads in event order, and the title slots to make.
struct Drained {
  std::vector<std::pair<u64, std::shared_ptr<Hosted>>> unbind;
  std::vector<Upload> uploads;
  std::vector<u64> mirrors;
};

// ---- Events ----

// The title wrote `view` (device 0x230): its texture enters the registry, at
// the levels the view shows, and its bytes are queued for the next drain.
void placed(const descriptor::View& view);
// The title slot at `handle` is being written by a texture event with the
// record `key`; it was written: the drain makes its host slot.
void slot_writing(u64 handle, u64 key);
void slot_written(u64 handle);
// A view the registry does not take was written (counted only).
void left(const descriptor::View& view);
// The title released [start, start + len); its memory was unmapped.
void released(usize start, usize len);
void unmapped(usize at, usize len);
// The layer wrote [at, at + len) of title memory itself: the entries there
// are uploaded again.
void ours(usize at, usize len);

// ---- Lookups and slots ----

// Whether the texture `view` shows has had a drain; none: no entry for it.
[[nodiscard]] std::optional<bool> peek_ready(const descriptor::View& view);
[[nodiscard]] Found lookup(const descriptor::View& view);
// The title slot at `handle` was not made of the texture hold judged; it
// shows no texture of the registry (and is not held); it is not held.
void unshown(u64 handle);
void not_shown(u64 handle);
void not_held(u64 handle);
// A slot was made as hold said (counted only).
void slot_made(const Making& making);
// Whether the host slot of the title slot at `handle`, about to be made from
// the record `key` naming `view`, keeps showing what it shows instead.
[[nodiscard]] Hold hold(u64 handle, u64 key, const descriptor::View& view, bool for_draw);
// The held slots whose texture's copy now runs before every list that can
// read them, or whose texture left the registry, marked due.
[[nodiscard]] std::vector<u64> due();
// The slot at `handle` shows `hosted`, whose memory the title released, until
// submission `number` has finished; those whose time is over at `finished`.
void linger(u64 handle, std::shared_ptr<Hosted> hosted, u64 number);
[[nodiscard]] std::vector<std::pair<u64, std::shared_ptr<Hosted>>> lingered(u64 finished);
[[nodiscard]] bool linger_over(u64 handle);
void record_as_made(u64 handle);
void tried(u64 handle);
void flips_took(u64 us);
// The title freed the view slot at `handle`; the slot goes back to the
// title's pool; whether the freed slot keeps what it showed.
void slot_freed(u64 handle);
void slot_returning(u64 handle);
[[nodiscard]] bool freed_held(u64 handle, const descriptor::View* view, bool for_draw);
// A slot was made null (counted only).
void nulled();

// ---- Mip handles (mips.rs) ----

void handle_released(u64 handle);
// The handle's texture is `hosted` from now on (behind the entry while no
// drain has sent it); a drain sent its copies.
void handle_shows(u64 handle, const resource::Words& key, u32 first, std::shared_ptr<const Shape> shape,
                  std::shared_ptr<Hosted> hosted);
void handle_sent(u64 handle, const std::shared_ptr<Hosted>& hosted);
// The title slots whose host slot shows the texture at `address`.
[[nodiscard]] std::vector<u64> slots_showing(u64 address);

// ---- Texture objects the title fills ----

// An upload of a texture object's memory into its host copy: the copies are
// each host subresource and its footprint in the buffer.
struct ObjectUpload {
  std::shared_ptr<resource::HostTexture> host;
  ResourceRef buffer;
  std::vector<std::pair<u32, PlacedFootprint>> copies;
};

// The lock mode of the unlock the calling thread is in (the title's lock
// call, the hle's): none outside one. Mode 1 is a read lock.
void unlocking(std::optional<u8> mode);
// resource.rs's events of a texture object.
void object_created(object::This resource, resource::Creation kind);
void object_released(object::This resource);
void object_mapped(object::This resource);
void object_unmapped(object::This resource);
// Its host copy was made: filled now if the title stated its memory before.
void object_made(object::This resource, const std::shared_ptr<resource::HostTexture>& host);
// Whether the title stated the object's memory (its host copy is made at
// the statement, not at a use).
[[nodiscard]] bool object_told(object::This resource);
// The video player wrote planes back: `planes` are (plane, address in the
// player's window), `bound` gives the address the title's textures are at
// (streamed.rs's Windows::bound).
void video_written(const std::function<usize(usize)>& bound, usize player, u32 set,
                   std::span<const std::pair<u32, usize>> planes);
// Why a video write-back was skipped (counted only).
enum class VideoSkip : u8 { NoTextures, NotPlaying, SetIndex };
void video_skipped(VideoSkip why);
// The object uploads that wait for a submission.
[[nodiscard]] std::vector<ObjectUpload> take_objects();

// Fills the hooks of the modules that call into this one: ResourceHooks'
// texevents_object_*, DescriptorHooks' texevents_* and the host slots'
// HostHooks' texevents_*.
void install();

// ---- The drain ----

// `len` bytes of the queue's upload memory.
[[nodiscard]] std::optional<Cut> upload_memory(u64 len);
// What waits for a submission; none: nothing.
[[nodiscard]] std::optional<Drained> take();
[[nodiscard]] constexpr u32 shader_read() noexcept { return kShaderRead; }

// Whether `view` is the registry's: a shader view of a texture placed in
// memory where no texture object lies, or of a mip handle.
[[nodiscard]] bool takes(const descriptor::View& view);

// The shape of a texture of description `key` whose view shows the levels
// from `first` on, kept by key, first level and whether the texture is a mip
// handle's; null: the layout library does not know the description.
[[nodiscard]] std::shared_ptr<const Shape> shape(const resource::Words& key, u32 first, bool handle);
// The shape of a mip handle's texture of description `key` that holds the
// levels from `first` on.
[[nodiscard]] std::shared_ptr<const Shape> handle_shape(const resource::Words& key, u32 first);

// A texture as texlevels' line names it.
struct LevelsTex {
  u64 address = 0;
  u64 bytes = 0;
  u64 width = 0;
  u32 height = 0;
  u32 slices = 0;
  u32 mips = 0;
  u32 format = 0;
  // A registry texture (else a texture object).
  bool registry = false;
};

struct TexeventsHooks {
  // host::host()'s device, borrowed (null: no host).
  ID3D12Device* (*host_device)() = nullptr;
  // host::retire: takes the reference, let go once no running submission may
  // read the texture (null: at once).
  void (*host_retire)(ID3D12Resource* texture) = nullptr;
  // host::finished and host::started: the submissions (null: 0).
  u64 (*host_finished)() = nullptr;
  u64 (*host_started)() = nullptr;
  // Host::upload_buffer(Pool::Upload, bytes): the buffer (a reference of the
  // caller's) and its mapping.
  bool (*host_upload_buffer)(u64 bytes, ID3D12Resource** buffer, u8** data) = nullptr;
  void (*host_name)(ID3D12Resource* object, const char* what) = nullptr;
  // host::frame_thread, on the texture thread as it starts.
  void (*host_frame_thread)() = nullptr;
  // host::read_title: `len` bytes of title memory into `to`; false: not all
  // of them can be read (null: none can).
  bool (*host_read_title)(const u8* from, u8* to, usize len) = nullptr;
  // host::copy_mapped(to, from, len, false): the pages that are there.
  void (*host_copy_mapped)(u8* to, const u8* from, usize len) = nullptr;
  // streamed::alias: the other address of the memory at `at` (0: none).
  usize (*streamed_alias)(usize at) = nullptr;

  // --- diagnostics ---
  // Tests: frame::current (null: frame::current()).
  u64 (*frame_current)() = nullptr;
  // texture::mapped_bytes: the bytes of [at, at + len) there, by 64 KiB
  // block (null: all of them).
  u64 (*texture_mapped_bytes)(const u8* at, usize len) = nullptr;
  // writers::title_chain: the title's return chain (null: none).
  std::array<u64, 6> (*writers_title_chain)() = nullptr;
  // texlevels: bound (a stage bound a view of `tex`, of the levels
  // [first, end)), exposed (`name` made only if it is said), in_flight and
  // report.
  void (*texlevels_bound)(usize kind, bool clamped, const LevelsTex& tex, u32 first, u32 end, u32 held,
                          u32 present) = nullptr;
  void (*texlevels_exposed)(usize showed, bool held, std::optional<bool> moved, u8 before, bool in_flight,
                            const std::function<std::string()>& name) = nullptr;
  bool (*texlevels_in_flight)(u64 handle, u64 before) = nullptr;
  void (*texlevels_report)(f64 frames) = nullptr;
  // HostTexture::take_list_write: a list recorded it in a write state since
  // the last ask (null: none did).
  bool (*resource_take_list_write)(const resource::HostTexture& host) = nullptr;
  // resource::describe_at: the title textures at `address` in a line (null:
  // empty).
  std::string (*resource_describe_at)(u64 address, object::This resource) = nullptr;
  // descriptor's MAKINGS[COPY_AT_STATEMENT]: a host copy was made at a
  // statement.
  void (*descriptor_copy_at_statement)() = nullptr;
};
void set_texevents_hooks(const TexeventsHooks& hooks) noexcept;
[[nodiscard]] const TexeventsHooks& texevents_hooks() noexcept;

// ---- Diagnostics ----

// Whether they are kept.
[[nodiscard]] bool diagnostics() noexcept;

// texlevels.rs's: what a bind found (FULL and the others), the levels of a
// texture never read and of one with none there, and what a slot was made
// from before.
inline constexpr usize kLevelsFull = 0, kLevelsNotDrained = 1, kLevelsNever = 2, kLevelsMissing = 3, kLevelsObjFed = 4,
                       kLevelsObjMissing = 5;
inline constexpr u32 kNeverRead = 0xFFFF'FFFF, kNoneThere = 0xFFFF'FFFE;
inline constexpr u8 kBeforeOwn = 0, kBeforeCopied = 1;

// A stage binds `view` (draw's readable): a registry texture with a copy
// queued and not drained is counted, and its levels told texlevels; a view
// of the texture object `resource`: the same of a fed host copy.
void picked(const descriptor::View& view);
void drawn_object(object::This resource);
// Whether `resource`'s host copy is fed by the title's events, asked at a use
// (texture's used): counted, and with the check its memory is compared, once
// a frame, with its hash at the address's last event.
[[nodiscard]] bool serves(object::This resource);
// A title texture as it was seen (its creation, maps, unmaps, uploads).
[[nodiscard]] std::string seen(object::This resource);
// A slot showing a released texture is made null at the end of its linger,
// its record naming `view` (null: none): counted if that is a view of a mip
// handle the registry has a texture of its description for (must be none).
void nulled_naming(const descriptor::View* view);
// The frame lines (mips' and texlevels' first), counts per frame over
// `frames`.
void report(f64 frames);

// The per-frame counts (texevents.rs's `at`).
namespace stats {
inline constexpr usize EVENTS = 0;  // four, by kNew and the others
inline constexpr usize LEFT_HOST_WRITTEN = 4;
inline constexpr usize LEFT_CREATED = 5;
inline constexpr usize NO_LAYOUT = 6;
inline constexpr usize REFUSED = 7;
inline constexpr usize BYTES_AT_EVENT = 8;
inline constexpr usize BYTES_AT_DRAIN = 9;
inline constexpr usize DEFERRED = 10;
inline constexpr usize MISSING_READS = 11;
inline constexpr usize NOT_DETILED = 12;
inline constexpr usize DRAINS = 13;
inline constexpr usize COPIES = 14;
inline constexpr usize NO_TEXTURE_OTHER = 15;
inline constexpr usize NO_TEXTURE_NONE = 16;
inline constexpr usize CLAMPED = 17;
inline constexpr usize OVERLAPS = 18;
inline constexpr usize OWN_WRITES = 19;
inline constexpr usize RELEASES = 20;
inline constexpr usize UNMAPS = 21;
inline constexpr usize REMOVED = 22;
inline constexpr usize OVERLAP_LEFT = 23;
inline constexpr usize DROPPED = 24;
inline constexpr usize NULLED = 25;
inline constexpr usize CHECK_BYTES = 26;
inline constexpr usize EVENT_US = 27;
inline constexpr usize DRAIN_US = 28;
inline constexpr usize CHECK_US = 29;
inline constexpr usize NO_MEMORY = 30;
inline constexpr usize CREATION_NULL = 34;
inline constexpr usize HANDLE_RELEASES = 35;
inline constexpr usize VIDEO_WRITEBACKS = 39;
inline constexpr usize VIDEO_SAME_SET = 40;
inline constexpr usize VIDEO_PLANES = 41;
inline constexpr usize VIDEO_TEXTURES = 42;  // two each: placed views' textures, the title's objects
inline constexpr usize VIDEO_BYTES = 44;
inline constexpr usize VIDEO_LEFT = 46;
inline constexpr usize VIDEO_NO_TEXTURE = 48;
inline constexpr usize VIDEO_SKIP_NO_TEXTURES = 49;
inline constexpr usize VIDEO_SKIP_NOT_PLAYING = 50;
inline constexpr usize VIDEO_SKIP_SET = 51;
inline constexpr usize SERVED = 52;
inline constexpr usize VIDEO_US = 53;
inline constexpr usize VIDEO_CHECKED = 54;
inline constexpr usize VIDEO_CHANGED = 55;
inline constexpr usize OBJECT_CREATED = 56;  // four each, by resource::Creation
inline constexpr usize OBJECT_MADE = 60;
inline constexpr usize MADE_TEXTURES = 64;  // two each, as the video ones
inline constexpr usize MADE_BYTES = 66;
inline constexpr usize MADE_LEFT = 68;
inline constexpr usize MADE_HOST_WROTE = 70;
inline constexpr usize UNMAPS_SEEN = 71;
inline constexpr usize UNMAP_READ = 72;
inline constexpr usize UNMAP_NO_MODE = 73;  // two: title-filled, host-written
inline constexpr usize UNMAP_NOT_LAST = 75;
inline constexpr usize UNMAP_HOST = 76;
inline constexpr usize UNMAP_NOT_EVENTED = 77;
inline constexpr usize UNMAPS_WRITTEN = 78;
inline constexpr usize UNMAP_NO_HOST = 79;
inline constexpr usize UNMAP_TEXTURES = 80;  // two each, as the video ones
inline constexpr usize UNMAP_BYTES = 82;
inline constexpr usize UNMAP_LEFT = 84;
inline constexpr usize OBJECT_CHECKED = 86;
inline constexpr usize OBJECT_CHANGED = 87;
inline constexpr usize CHECK_MAPPED = 88;
inline constexpr usize CHECK_OVER = 89;
inline constexpr usize UNMAP_KEPT_OPEN = 90;
inline constexpr usize EVENT_LOST = 91;
inline constexpr usize HANDLE_WAITED = 92;
inline constexpr usize HANDLE_SENT = 93;
inline constexpr usize HANDLE_PASSED = 94;
inline constexpr usize HANDLE_MADE_WAITING = 95;
inline constexpr usize VOLUME_SAME = 96;
inline constexpr usize LOCK_TEXTURES = 107;  // two each, as the video ones
inline constexpr usize LOCK_BYTES = 109;
inline constexpr usize LOCK_LEFT = 111;
inline constexpr usize LOCK_NO_HOST = 113;
inline constexpr usize LOCK_EXCLUDED = 114;
inline constexpr usize LOCK_OF_HOST_WROTE = 115;
inline constexpr usize LOCK_GPU_WROTE = 116;
inline constexpr usize SLOT_MADE = 117;  // six each, by what the slot showed
inline constexpr usize EXPOSED = 123;
inline constexpr usize IDLE = 129;
inline constexpr usize HELD_NEWER = 135;
inline constexpr usize FLIPS = 136;
inline constexpr usize HELD_SUBMISSIONS = 137;
inline constexpr usize HELD_FRAMES = 138;
inline constexpr usize GIVEN_UP = 139;  // six, by why
inline constexpr usize HELD_BINDS = 145;
inline constexpr usize FLIP_US = 146;
inline constexpr usize UNREADABLE = 147;  // four, by detail::Reader
inline constexpr usize MISSING_BYTES = 151;
inline constexpr usize READ_RELEASED = 152;
inline constexpr usize LATE_US = 153;
inline constexpr usize DRAIN_READ_US = 154;
inline constexpr usize LINGER_BEGUN = 155;
inline constexpr usize LINGER_MADE = 156;  // two: at once, held
inline constexpr usize LINGER_KEPT = 158;
inline constexpr usize FREED_SHOWING = 159;
inline constexpr usize FREED_HELD = 160;
inline constexpr usize FREED_BEGUN = 161;
inline constexpr usize FREED_RENEWED = 162;
inline constexpr usize FREED_ENDED = 163;
inline constexpr usize FREED_SUBMISSIONS = 164;
inline constexpr usize FREED_FRAMES = 165;
inline constexpr usize FREED_WRITTEN = 166;
inline constexpr usize FREED_BINDS = 168;
inline constexpr usize NULLED_NAMING = 169;
inline constexpr usize COUNTS = 170;
// Why a hold ended without its flip.
inline constexpr usize GAVE_UP_NOTHING = 0, GAVE_UP_OTHER = 1, GAVE_UP_OTHER_VIEW = 2, GAVE_UP_NO_TEXTURE = 3,
                       GAVE_UP_REVERTED = 4, GAVE_UP_NOT_MADE = 5;
}  // namespace stats

// Diagnostics: mip streaming followed per mip slot, and the title's
// stream-memory state, from the detours on the title's mip code (texevents.rs's
// `mips`, the front end's mip_counts). A mip slot is named by the title's
// index (the u16 at texinfo+6). Read in the title's memory.
namespace mips {
// The title's addresses (absolute) the counts read.
struct Globals {
  usize slots = 0, classes = 0, limits = 0;
  usize starved = 0, pressure = 0, reserve = 0, used = 0, budget = 0, step = 0;
  usize view = 0, scales = 0, mip_bias = 0;
  usize motion = 0;
};
// The detours are placed; `at` the title's addresses.
void hooked(const Globals& at);
void asked(usize texinfo, u8 target, u8 queued, u32 outcome);
[[nodiscard]] u8 queued(usize texinfo);
void eligible(u32 class_index, u16 index, usize job, u8 target, bool force, bool passed);
void swapped(usize texinfo, u8 wanted);
void lowered(i64 shortfall, i64 delta);
void expiring(bool entering);
void released();
void record_made();
void band_set(u8 old, u8 fresh);
// Once a frame (the frame's first drain of the texture events).
void frame();
void report(f64 frames);
}  // namespace mips

namespace detail {

// The address a placed view's description names (words 10 and 11).
[[nodiscard]] constexpr u64 address(const std::array<u32, 16>& desc) noexcept {
  return u64{desc[10]} | u64{desc[11]} << 32;
}

// The pieces of a texture's memory laid out as `layout` that hold its levels
// from `first` on, (offset, length), smallest level first in each slice: one
// run from 0 for one slice, one run per slice for several. None where the
// layout's slices are not the title's (3D, thick blocks, several samples)
// and `first` is not 0.
[[nodiscard]] std::optional<std::vector<std::pair<u64, u64>>> runs(const tex::Layout& layout, u32 first);

// Several textures' runs at one address as one list: sorted, joined where
// they meet.
[[nodiscard]] std::vector<std::pair<u64, u64>> union_runs(std::vector<std::pair<u64, u64>> all);

// The BLAKE3 of the runs of `bytes`: of all of them as one when they are a
// single run from 0.
[[nodiscard]] std::array<u8, 32> hash_runs(std::span<const u8> bytes, std::span<const std::pair<u64, u64>> runs);

// The bytes of the 4 KiB pages that lie wholly inside [start, end)
// (placed_in's count for a run of textures).
[[nodiscard]] constexpr u64 whole_pages(u64 start, u64 end) noexcept {
  const u64 last = end & ~u64{0xFFF}, first = (start + 0xFFF) & ~u64{0xFFF};
  return last > first ? last - first : 0;
}

// The bounds of the report's size classes, in bytes, and the class a texture
// of `bytes` is in.
inline constexpr std::array<u64, 7> kSizes = {u64{16} << 10, u64{32} << 10, u64{64} << 10, u64{128} << 10,
                                              u64{256} << 10, u64{1} << 20,  u64{4} << 20};
[[nodiscard]] constexpr usize size_class(u64 bytes) noexcept {
  for (usize i = 0; i < kSizes.size(); ++i)
    if (bytes <= kSizes[i]) return i;
  return kSizes.size();
}

// Whether the host takes block-compressed textures whose top level is no
// multiple of the block (asked once).
[[nodiscard]] bool unaligned_blocks();

// What make_shape decides from the layout alone: the host texture's level 0,
// the first level uploaded, and the bytes from the address that hold the
// uploaded levels. None: a layout whose levels cannot be read (an XOR
// swizzle, no levels).
struct Held {
  u32 base = 0;
  u32 held = 0;
  u64 size = 0;
  friend constexpr bool operator==(const Held&, const Held&) = default;
};
[[nodiscard]] std::optional<Held> held_levels(const tex::Layout& layout, u32 first, bool handle,
                                              bool unaligned_blocks);
// The shape of a texture of description `key` whose view shows the levels
// from `first` on.
[[nodiscard]] std::optional<Shape> make_shape(const resource::Words& key, u32 first, bool handle);

// The footprints of the subresources of a host texture of description `d`
// that hold the levels from `first` on (of the host texture; `base`: the
// title level that is its level 0). None: no host.
[[nodiscard]] std::optional<Footprints> footprints(const resource::ResourceDesc& d, u32 first, u32 base);
// texture.rs's detile_into: every part of `tiled` (laid out as `layout`)
// into the upload memory at `data`, in rows; false: a part was not detiled.
bool detile_into(const tex::Layout& layout, std::span<const u8> tiled, u8* data, std::span<const Part> parts);
// What the registry holds now: entries, entries waiting behind a handle's,
// slots shown, slots held, slots lingering, freed slots that keep a texture.
struct Sizes {
  usize entries = 0, waiting = 0, shown = 0, held = 0, lingering = 0, freed = 0, uploads = 0;
};
[[nodiscard]] Sizes sizes();
// Tests: everything the registry and the queue hold, forgotten.
void reset();
// `size` bytes at `address` with the `runs` of them read from title memory:
// the calling thread's buffer, as it is until the thread's next read.
[[nodiscard]] std::span<const u8> title_runs(u64 address, usize size, std::span<const std::pair<u64, u64>> runs);
// Who reads title memory through title_runs (counted apart where pieces are
// not there): an entry's read by the texture thread, by a drain, a texture
// object's host copy, the check.
enum class Reader : u8 { Thread, Drain, Object, Check };
// title_runs, counting the pieces not there by `reader`; with diagnostics
// the bytes of the runs not there (texture::mapped_bytes) into `missing`.
[[nodiscard]] std::span<const u8> title_runs(u64 address, usize size, std::span<const std::pair<u64, u64>> runs,
                                             Reader reader, u64& missing);

// ---- Diagnostics' own ----
// A count (stats) added to, if diagnostics().
void add(usize counter, u64 n) noexcept;
// A line of the module's (the sink's, else the log at `level`).
void emit(std::string_view line, bool warn = false);
// The frame (frame::current, or the tests' hook).
[[nodiscard]] u64 frame_now() noexcept;
// A return chain as the reports print it, and the title's now (writers').
[[nodiscard]] std::string chain_text(const std::array<u64, 6>& chain);
[[nodiscard]] std::array<u64, 6> title_chain();
// Width, height, slices, levels and format of a description (words).
[[nodiscard]] LevelsTex brief_of(const resource::Words& desc) noexcept;
// A copy drained `frames` after its event (`later`: not the entry's first);
// a stage bind's pick of a registry texture (`queued`: with a copy queued and
// not drained, `ready`: of an entry drained before).
void waited(u64 frames, bool later) noexcept;
void pick_counted(bool queued, bool ready) noexcept;
// The counts since the last report, taken (back to 0).
[[nodiscard]] std::array<u64, stats::COUNTS> take_counts() noexcept;
// The lines of the waits and picks, and of the video planes, the texture
// objects and the check (texevents_objects).
void waits_report(f64 frames);
void objects_lines(const std::array<u64, stats::COUNTS>& c, f64 frames);
// Tests and refdiff: keep the diagnostics or not (none: LARP_DIAGNOSTICS
// decides), where the lines go (null: the log), and everything the
// diagnostics keep back to the start.
void set_diagnostics(std::optional<bool> on) noexcept;
void set_line_sink(void (*sink)(std::string_view line)) noexcept;
void reset_diagnostics();
void reset_objects_seen();
// An object upload for the next drain.
void push_object(ObjectUpload upload);
// What the objects part holds: addresses stated or filled, objects with a
// layout kept, objects mapped.
struct ObjectSizes {
  usize filled = 0, fed = 0, open = 0;
};
[[nodiscard]] ObjectSizes object_sizes();
void reset_objects();

// Moves a texture view's levels (description words) to a host texture whose
// level 0 is the title's level `base`, which has `levels` levels and was
// filled from title level `held` on: the most detailed level and the level
// count, clamped to the levels filled, and the minimum level clamp. False
// for a view that is not of a texture.
bool from_level(std::array<u32, 10>& w, u32 base, u32 held, u32 levels) noexcept;

// Whether a slot's view `old` (its resource description key and view words)
// is `fresh` but for its address: the same description and view (dimension,
// format, slices, first level).
[[nodiscard]] bool same_but_place(const resource::Words& old_key, const std::array<u32, 10>& old,
                                  const resource::Words& new_key, const std::array<u32, 16>& fresh) noexcept;
// Whether a slot's view `old` and the view `fresh` are of the same texture at
// other levels: the same description at another first level, or
// descriptions that differ by a shift of their size and levels.
[[nodiscard]] bool same_texture(const resource::Words& old_key, const std::array<u32, 10>& old,
                                const resource::Words& new_key, const std::array<u32, 16>& fresh) noexcept;

}  // namespace detail

}  // namespace larp::gpu::texevents
