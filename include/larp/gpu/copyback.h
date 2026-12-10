// copyback (port of larp-gpu copyback.rs and copyback/ at 06c7b857): the textures the card writes and the title's
// CPU reads.
//
// buffers.rs (copyback_buffers.cpp): a readback buffer of the layer's per texture, mapped for its life, filled
// behind each submission whose lists moved the texture into a write state (Kept, texture_buffer, forget, written,
// record, sent, not_recorded, ran); an item's block (card_written, item_block, item_copy, item_free). Every call
// outside the module is a CopybackCalls entry (real ones in copyback_buffers_win.cpp). The counts are ever().
//
// readbacks.rs: namespace readbacks below (copyback_readbacks.cpp).
//
// copyback.rs's `writes` is host_list.cpp's (HostListCalls::copyback_writes).
// copyback.rs's read Maps (mapped), the copies behind a submission (behind) and their runs (ran): copyback.cpp,
// every call outside it a CopiesCalls entry; install() sets resource.rs's and shadow's lookup entries.
//
// Diagnostics (what the Rust's `diagnostics` feature builds), built always and kept when diagnostics()
// (LARP_DIAGNOSTICS builds, or as detail::set_diagnostics sets it): the check of the title's reads of readback
// buffers (buffers.rs judge_read, by the buffers' mapped addresses: once a frame per buffer, read before any copy
// had run or with a copy two frames old or more in the air; called by a read Map and by namespace check: the water
// query step's read, the query's views, the water samplers); the check of readback objects at a read lock (title
// memory against what the layer last left there, and every few frames a copy behind the next submission that only
// compares the card's bytes with it: readbacks' check and verify); the objects' own counts; and the frame lines
// (report: copyback.rs's, buffers', readbacks'). Their lines are the modules' warn/debug entries. Their callers
// outside the module (copystat's report, the front end's detours of the water samplers and the query step) are not
// ported yet.
#pragma once

#include <array>
#include <atomic>
#include <deque>
#include <expected>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

#include "larp/core/base.h"
#include "larp/gpu/barriers.h"
#include "larp/gpu/resource.h"

struct ID3D12Resource;
struct ID3D12GraphicsCommandList;

namespace larp::gpu::list {
struct HostList;
}
namespace larp::gpu::shadow {
struct Shadow;
}

namespace larp::gpu::copyback {

// What the title reads a buffer for: counts only, the mechanism is one.
enum class Case : u8 { RegionMap = 0, QueryTarget = 1, WaterTarget = 2, Item = 3, ReadMap = 4 };
inline constexpr usize kCases = 5;

// A texture's description as buffers.rs asks it (resource::texture_memory and texture_layout): its flags and
// samples, and the console layout's (plain, level 0's row pitch in bytes) where texture_layout gives a first plane
// with a first level.
struct TextureFacts {
  u32 flags = 0;
  u32 samples = 1;
  std::optional<std::pair<bool, u64>> console;
};

// A host texture's shape (GetDesc): its levels, whether a volume, its depth or array size.
struct CopyShape {
  u32 mips = 1;
  bool volume = false;
  u32 depth_or_array = 1;
};

// GetCopyableFootprints of one subresource: its placed footprint, rows and total bytes.
struct Footprints {
  resource::PlacedFootprint footprint{};
  u32 rows = 0;
  u64 total = 0;
};

// Every call buffers.rs makes outside itself. Unset (null): the real one (copyback_buffers_win.cpp).
struct CopybackCalls {
  // resource::is_resource, texture_memory (+ texture_layout's answer), host_copy_made, host_copy, title_fills,
  // host_wrote.
  bool (*is_resource)(usize resource) = nullptr;
  std::optional<TextureFacts> (*texture)(usize resource) = nullptr;
  std::shared_ptr<resource::HostTexture> (*host_copy_made)(usize resource) = nullptr;
  std::shared_ptr<resource::HostTexture> (*host_copy)(usize resource) = nullptr;
  bool (*title_fills)(usize resource) = nullptr;
  bool (*host_wrote)(usize resource) = nullptr;
  // host::host() is there.
  bool (*host_present)() = nullptr;
  // The host texture's GetDesc and GetCopyableFootprints of its subresource `sub` (host's device).
  CopyShape (*shape)(const resource::HostTexture& copy) = nullptr;
  Footprints (*footprints)(const resource::HostTexture& copy, u32 sub) = nullptr;
  // CreateCommittedResource of a read-back buffer of `size` bytes (nullptr: failed), its Map (nullptr: failed),
  // zeroing its `size` bytes, hostmem::committed(ReadBack), AddRef, Release, host::retire (takes the reference).
  ID3D12Resource* (*create_readback)(u64 size) = nullptr;
  u8* (*map)(ID3D12Resource* buffer) = nullptr;
  void (*zero)(u8* data, usize size) = nullptr;
  void (*committed)(ID3D12Resource* buffer) = nullptr;
  void (*add_ref)(ID3D12Resource* buffer) = nullptr;
  void (*release)(ID3D12Resource* buffer) = nullptr;
  void (*retire)(ID3D12Resource* buffer) = nullptr;
  // CopyTextureRegion of `texture`'s subresource 0 into `buffer` at `footprint`.
  void (*copy_region)(ID3D12GraphicsCommandList* list, ID3D12Resource* buffer, const resource::PlacedFootprint& footprint,
                      ID3D12Resource* texture) = nullptr;
  // frame::current, list::copy_into_block.
  u64 (*frame_current)() = nullptr;
  bool (*copy_into_block)(usize list, usize resource, u32 subresource, ID3D12Resource* buffer,
                          const resource::PlacedFootprint& footprint) = nullptr;
  // The module's warn and debug lines (larp_gpu::copyback::buffers).
  void (*warn)(std::string_view text) = nullptr;
  void (*debug)(std::string_view text) = nullptr;
};

[[nodiscard]] const CopybackCalls& copyback_calls() noexcept;
// Replaces the table (null entries: the real ones). Tests and the refdiff; save and put back.
void set_copyback_calls(const CopybackCalls& calls) noexcept;

// A texture's buffer (Rust Kept): one per texture, in the readback heap, mapped for its life.
class Kept {
 public:
  Kept(Case c, ID3D12Resource* buffer, usize data, u64 size, const resource::PlacedFootprint& footprint) noexcept
      : case_(c), buffer(buffer), data(data), size(size), footprint(footprint) {}
  Kept(const Kept&) = delete;
  Kept& operator=(const Kept&) = delete;
  ~Kept();  // its reference of the buffer goes (Release)

  const Case case_;
  ID3D12Resource* const buffer;
  const usize data;
  const u64 size;
  // The host texture's subresource 0 in the buffer, at offset 0.
  const resource::PlacedFootprint footprint;
  // The frames the copies in the air were sent in, oldest first.
  std::mutex in_air_lock;
  std::deque<u64> in_air;
  // The frame the last copy that has run was sent in, plus one (0: none has run).
  std::atomic<u64> ran_sent{0};
  // The frame the check last judged a read of it in, plus one (diagnostics).
  std::atomic<u64> checked{0};
};

// A buffer to copy behind a submission: the texture's buffer and its host copy.
using Work = std::pair<std::shared_ptr<Kept>, std::shared_ptr<resource::HostTexture>>;

// The texture `resource` (ours) is read by the title's CPU for `c`: the address of its buffer, made at the first
// ask. The error says why there is none.
[[nodiscard]] std::expected<usize, std::string_view> texture_buffer(usize resource, Case c);
// The title released `resource`: its buffer goes (retired).
void forget(usize resource);
// The buffers to copy behind a submission of `runs` (HostList::wrote of each, in order).
[[nodiscard]] std::vector<Work> written(std::span<const list::HostList* const> runs);
// The same, of the runs' wrote() lists.
[[nodiscard]] std::vector<Work> written_from(
    std::span<const std::vector<std::pair<usize, std::shared_ptr<resource::HostTexture>>>> wrote);
// Records the copies of `work` into `list` (the textures in the copy source state).
void record(ID3D12GraphicsCommandList* list, std::span<const Work> work);
// The copies of `work` were recorded behind a submission sent in `frame`.
void sent(std::span<const Work> work, u64 frame);
// The copies of `work` were not recorded (no list behind): each is owed behind the next submission.
void not_recorded(std::span<const Work> work);
// A copy sent in `frame` has run.
void ran(Kept& k, u64 frame);

// Whether texture `resource` is one the card writes, as an item's block needs it.
[[nodiscard]] bool card_written(usize resource);
// A block for an item over card-written texture `resource` at `level`/`slice`, rows at `pitch`, at least `size`
// bytes: its address.
[[nodiscard]] std::expected<usize, std::string_view> item_block(usize resource, u32 level, u32 slice, u32 pitch,
                                                                u32 size);
// The title records its copy of an item's level into `block` in title list `list`. False: no block of ours.
bool item_copy(usize list, usize block);
// The title frees an item's block. False: no block of ours.
bool item_free(usize block);

// buffers.rs's counts (EVER; read only by the diagnostics report): kBufferCounts of them in every build, the
// check's reads (51-66) besides with the diagnostics.
inline constexpr usize kBufferCounts = 51;
inline constexpr usize kBufferDiagCounts = 67;
[[nodiscard]] u64 ever(usize i) noexcept;

// Diagnostics (buffers.rs). The title reads the buffer at `address` (a reader's pointer: a buffer's start): judged
// once a frame per buffer, as read before any copy into it had run, or with a copy sent two frames ago or more not
// yet run; an address of no buffer is counted (judge_read).
void judge_read(usize address);
// buffers.rs's frame lines (report), the counts since the last call over `frames` frames.
void report_buffers(f64 frames);

// A copy into a texture's readback buffer recorded behind a submission, sent in that frame (copyback.rs Back):
// counted once the submission has run (copyback::ran, gpu-mods-c-7).
struct Back {
  std::shared_ptr<Kept> kept;
  u64 frame = 0;
};

// Whether the diagnostics are kept: in LARP_DIAGNOSTICS builds, unless detail::set_diagnostics says otherwise.
[[nodiscard]] bool diagnostics() noexcept;

namespace detail {
// Tests and the refdiff: lets the module's state go (in the Rust's drop order: textures' buffers by resource, by
// mapped address, the owed first copies, items' blocks by address).
void reset_buffers();
// Tests and the refdiff: keep the diagnostics or not (none: the build decides).
void set_diagnostics(std::optional<bool> on) noexcept;
}  // namespace detail

// readbacks.rs (copyback_readbacks.cpp): readback objects, the buffers the title makes with the readback mark and
// a GPU-write bind. Each is the GPU's from its creation to its release: the ranges the lists of a submission declare
// written in it are copied behind the submission (copies, record, recorded) and land at the title's address once it
// has run (land), as the layer's own write; a read lock waits for nothing (locked); at a lock's close title memory
// differing from what the layer last left there is a CPU write (closing). Every call outside the module is a
// ReadbacksCalls entry (real ones in copyback_readbacks_win.cpp). The check, the compares and the report are
// diagnostics (copyback::diagnostics()).
namespace readbacks {

// What a read lock found (Readback::reads): every copy landed, a newer copy in the air, a copy in the air and none
// landed, no copy ever sent.
inline constexpr usize kFound = 4;

// With the check: title memory's hash at a read with no copy in the air, with the object's seq and sent then (a copy
// that only compares).
struct Verify {
  std::array<u8, 32> hash{};
  u64 seq = 0;
  u64 sent = 0;
};

// A readback object (Rust Readback). Shared: the objects' map, the shadows that copy it, the copies in the air.
struct Readback {
  Readback(usize start, usize len) noexcept : start(start), len(len) {}
  Readback(const Readback&) = delete;
  Readback& operator=(const Readback&) = delete;
  ~Readback();  // its read-back buffers' references go (Release, in order)

  const usize start;
  const usize len;
  // False once released. Holds release off while a landing is writing.
  std::mutex alive_lock;
  bool alive = true;
  // Read-back buffers with the submission that last used each (a reference each).
  std::mutex buffers_lock;
  std::vector<std::pair<ID3D12Resource*, u64>> buffers;
  // The frames the copies in the air were sent in, oldest first.
  std::mutex in_air_lock;
  std::deque<u64> in_air;
  // The frame the last landed copy was sent in, plus one (0: none).
  std::atomic<u64> landed_sent{0};
  // Copies sent.
  std::atomic<u64> sent{0};
  // Odd while the layer writes its title memory (a landing); moved by every landing and every upload.
  std::atomic<u64> seq{0};
  // The hash of its title memory as the layer last left it (a landing) or sent it up (an upload); none before
  // either (or unreadable then).
  std::mutex hash_lock;
  std::optional<std::array<u8, 32>> hash;

  // Diagnostics. In the coherent heap (else the write-combined heap): set at its creation.
  bool coherent = false;
  // Its copy on the card, once made (the check's compares).
  std::mutex copy_lock;
  std::weak_ptr<shadow::Shadow> copy;
  // Landings; read locks by what they found (kFound); CPU writes found at a lock's close.
  std::atomic<u64> landings{0};
  std::array<std::atomic<u64>, kFound> reads{};
  std::atomic<u64> cpu_writes{0};
  // The compare asked for at a read and not yet sent; the frame of the last such read, plus one.
  std::mutex verify_lock;
  std::optional<Verify> verify;
  std::atomic<u64> verified{0};
  // The frame the check last judged a read in, plus one; whether a difference was said.
  std::atomic<u64> checked{0};
  std::atomic<bool> said{false};
};

// The guest-address ranges one list declared written in a card copy (host's Deferred keeps them per list).
struct Writes {
  std::shared_ptr<shadow::Shadow> shadow;
  // Sorted, nonempty intervals. Overlapping and touching intervals are joined.
  std::vector<std::pair<usize, usize>> ranges;
  void insert(usize from, usize to);
};

// One object's ranges to copy behind a submission, sharing a read-back buffer (holds one reference of it).
class Copy {
 public:
  Copy(std::shared_ptr<Readback> rb, std::shared_ptr<shadow::Shadow> shadow, ID3D12Resource* buffer,
       std::vector<std::pair<usize, usize>> ranges, std::optional<Verify> verify = std::nullopt) noexcept
      : rb(std::move(rb)), shadow(std::move(shadow)), buffer(buffer), ranges(std::move(ranges)), verify(verify) {}
  Copy(Copy&& o) noexcept
      : rb(std::move(o.rb)),
        shadow(std::move(o.shadow)),
        buffer(std::exchange(o.buffer, nullptr)),
        ranges(std::move(o.ranges)),
        verify(o.verify) {}
  Copy& operator=(Copy&&) = delete;
  Copy(const Copy&) = delete;
  Copy& operator=(const Copy&) = delete;
  ~Copy();  // in the Rust's field order: the object, the card copy, then the buffer's reference

  [[nodiscard]] u64 bytes() const noexcept;

  std::shared_ptr<Readback> rb;
  // Holds the card buffer until the copy has run.
  std::shared_ptr<shadow::Shadow> shadow;
  ID3D12Resource* buffer = nullptr;
  // Sorted, joined ranges copied, as offsets in the object.
  std::vector<std::pair<usize, usize>> ranges;
  // A copy that only compares (the check, diagnostics): title memory's hash at a read, with the object's seq and
  // sent then.
  std::optional<Verify> verify;
};

// A copy recorded behind a submission, sent in `frame`: landed once it has run (land).
struct Back {
  Copy copy;
  u64 frame = 0;
};

// Every call readbacks.rs makes outside itself. set_readbacks_calls fills null entries with the real ones, except
// the host list's two (readback_writes, defer_backs: host's Deferred, gpu-host-9b2 sets them; null: no writes, and
// backs let go unlanded).
struct ReadbacksCalls {
  // host::finished: the last submission known finished.
  u64 (*finished)() = nullptr;
  // host::host()->read_back_buffer(Pool::ReadBack, size): a reference, null where none (or no host).
  ID3D12Resource* (*read_back_buffer)(u64 size) = nullptr;
  // host::name.
  void (*name)(ID3D12Resource* buffer, std::string_view text) = nullptr;
  void (*add_ref)(ID3D12Resource* buffer) = nullptr;
  void (*release)(ID3D12Resource* buffer) = nullptr;
  // host::read_title: title memory at `start` into `into`; false if not readable.
  bool (*read_title)(usize start, std::span<u8> into) = nullptr;
  // frame::current.
  u64 (*frame_current)() = nullptr;
  // ResourceBarrier of one UAV barrier (all resources); CopyBufferRegion from the card copy's buffer.
  void (*uav_barrier)(ID3D12GraphicsCommandList* list) = nullptr;
  void (*copy_buffer)(ID3D12GraphicsCommandList* list, ID3D12Resource* dst, u64 dst_offset, const shadow::Shadow& src,
                      u64 src_offset, u64 bytes) = nullptr;
  // Map of [begin, end) for reading (null: failed or no pointer), Unmap with nothing written.
  u8* (*map)(ID3D12Resource* buffer, usize begin, usize end) = nullptr;
  void (*unmap)(ID3D12Resource* buffer) = nullptr;
  // watch::our_write(at, len, host::write_mapped(at, from, len)).
  void (*our_write)(usize at, usize len, const u8* from) = nullptr;
  // shadow::readback_written (the table's).
  bool (*readback_written)(u64 start) = nullptr;
  // HostList::readback_writes (a copy of the list's) and HostList::defer_readback_backs.
  std::vector<Writes> (*readback_writes)(const list::HostList* list) = nullptr;
  void (*defer_backs)(const list::HostList* last, std::vector<Back> backs) = nullptr;
  // The module's warn and debug lines (larp_gpu::copyback::readbacks).
  void (*warn)(std::string_view text) = nullptr;
  void (*debug)(std::string_view text) = nullptr;
};

[[nodiscard]] const ReadbacksCalls& readbacks_calls() noexcept;
// Replaces the table (null entries: the real ones, but for readback_writes/defer_backs). Save and put back.
void set_readbacks_calls(const ReadbacksCalls& calls) noexcept;

// The title's creation of [start, start + len), a readback object, was taken as the GPU's. Another one still
// standing over its bytes is let go (counted).
void created(usize start, usize len, bool coherent);
// The readback object that starts at `start`; the one over exactly [start, start + len).
[[nodiscard]] std::shared_ptr<Readback> at(usize start);
[[nodiscard]] std::shared_ptr<Readback> of(usize start, usize len);
// The readback object at `start` is released (or its creation failed): whether one was there.
bool released(usize start);
// Its copy on the card is `copy` (shadow's, when it is made): kept for the check's compares (diagnostics).
void copy_made(Readback& rb, const std::shared_ptr<shadow::Shadow>& copy);

// The ranges of readback objects the lists of `runs` declared written, joined per object, with one read-back
// buffer per object (used by submission `number`); with the check, the compares asked for at reads of objects this
// submission does not write.
[[nodiscard]] std::vector<Copy> copies(std::span<const list::HostList* const> runs, u64 number);
// Records `copies` on `list`, behind what the submission's shaders wrote.
void record(ID3D12GraphicsCommandList* list, std::span<const Copy> copies);
// The list holding `copies` could not be recorded.
void not_recorded(std::span<const Copy> copies);
// `copies` are recorded behind the submission `last` ends, sent in `frame`: deferred on `last` to land with it.
void recorded(const list::HostList* last, std::vector<Copy> copies, u64 frame);
// The copies of a submission that has run: each range written at the title's address as the layer's own write.
void land(std::vector<Back> backs);
// `bytes`, the object's title memory, went up to its card copy (shadow's uploads).
void sent_up(Readback& rb, std::span<const u8> bytes);
// tex_lock returned true on `rb`; `read`: mode 1. Counted by what a read finds; nothing waits.
void locked(Readback& rb, bool read);
// tex_unlock is about to run on a lock of `rb`: a CPU write found is counted (shadow's table sends it up).
void closing(Readback& rb);

// readbacks.rs's counts (EVER; 33-40 are the check's, diagnostics).
inline constexpr usize kReadbackCounts = 41;
[[nodiscard]] u64 ever(usize i) noexcept;

// readbacks.rs's frame lines (report, diagnostics), the counts since the last call over `frames` frames.
void report(f64 frames);

namespace detail {
// Tests and the refdiff: lets the objects go, by start.
void reset_readbacks();
}  // namespace detail

}  // namespace readbacks

// ----- copyback.rs (copyback.cpp; real CopiesCalls in copyback_win.cpp) -----

// What copyback.rs calls outside itself. Unset entries are the real ones (set_copies_calls), except
// defer_texture_backs: host's (gpu-host-9b2: the Deferred's texture_backs; null: the backs are let go).
struct CopiesCalls {
  // host::read_title; resource::title_fills / host_wrote.
  bool (*read_title)(usize start, std::span<u8> into) = nullptr;
  bool (*title_fills)(resource::This resource) = nullptr;
  bool (*host_wrote)(resource::This resource) = nullptr;
  // buffers.rs: texture_buffer, written, record, not_recorded, sent, ran.
  std::expected<usize, std::string_view> (*texture_buffer)(usize resource, Case c) = nullptr;
  std::vector<Work> (*written)(std::span<const list::HostList* const> runs) = nullptr;
  void (*record)(ID3D12GraphicsCommandList* list, std::span<const Work> work) = nullptr;
  void (*not_recorded)(std::span<const Work> work) = nullptr;
  void (*sent)(std::span<const Work> work, u64 frame) = nullptr;
  void (*ran)(Kept& k, u64 frame) = nullptr;
  // readbacks.rs: copies, record, not_recorded, recorded.
  std::vector<readbacks::Copy> (*copies)(std::span<const list::HostList* const> runs, u64 number) = nullptr;
  void (*readbacks_record)(ID3D12GraphicsCommandList* list, std::span<const readbacks::Copy> copies) = nullptr;
  void (*readbacks_not_recorded)(std::span<const readbacks::Copy> copies) = nullptr;
  void (*readbacks_recorded)(const list::HostList* last, std::vector<readbacks::Copy> copies, u64 frame) = nullptr;
  // frame::current; barriers::bracket and record_textures.
  u64 (*frame_current)() = nullptr;
  std::pair<std::vector<barriers::Texture>, std::vector<barriers::Texture>> (*bracket)(
      const resource::HostTexture& texture, u32 access) = nullptr;
  void (*record_textures)(ID3D12GraphicsCommandList* list, std::span<const barriers::Texture> textures) = nullptr;
  // HostList::record_behind (the list behind the submission `last` ends, recorded by `record` and closed; borrowed:
  // the HostList holds it; null: none) and HostList::defer_texture_backs (host's Deferred, gpu-host-9b2).
  ID3D12GraphicsCommandList* (*record_behind)(const list::HostList& last,
                                              const std::function<void(ID3D12GraphicsCommandList*)>& record) = nullptr;
  void (*defer_texture_backs)(const list::HostList& last, std::vector<Back> backs) = nullptr;
  // tracing::warn! (once! says each warning once per process).
  void (*warn)(std::string_view text) = nullptr;
  // Diagnostics: buffers.rs's judge_read and report, readbacks.rs's report; tracing::debug! (the frame lines).
  void (*judge_read)(usize address) = nullptr;
  void (*report_buffers)(f64 frames) = nullptr;
  void (*report_readbacks)(f64 frames) = nullptr;
  void (*debug)(std::string_view text) = nullptr;
};
[[nodiscard]] const CopiesCalls& copies_calls() noexcept;
// Replaces the table (null entries: the real ones, defer_texture_backs aside). Tests and the refdiff; save and put
// back.
void set_copies_calls(const CopiesCalls& calls) noexcept;

// A Map of texture `resource` with read range `read` (a D3D12_RANGE in title memory, or null) and out pointer `out`
// (resource.rs's map, ResourceHooks::copyback_mapped): the address to hand the title in place of the texture's
// memory, if any. A read lock (mode 1, read from tex_lock's lock at `out`) of a texture the host writes or wrote is
// answered with the texture's readback buffer (buffers, Case::ReadMap), unless the read range starts past 0 or
// buffers refuses it (title memory, said once).
[[nodiscard]] std::optional<u8*> mapped(resource::This resource, const void* read, u8** out);

// The list behind submission `number` of `runs` that copies each texture read through a readback buffer that
// their lists wrote into its buffer, and the readback objects' ranges they wrote, leaving each texture in the
// layouts it has (null: nothing to copy, or no list behind). Borrowed: the last run's HostList holds it. The
// textures it takes to the copy layout and back go into `moved` (by host copy).
[[nodiscard]] ID3D12GraphicsCommandList* behind(std::span<const list::HostList* const> runs, u64 number,
                                                std::vector<usize>& moved);

// The copies into textures' readback buffers of a submission that has run: counted (buffers' ran).
void ran(std::vector<Back> backs);

// copyback.rs's counts (EVER: the read Maps' MAP_*; 7-9 are the diagnostics check's).
inline constexpr usize kMapCounts = 10;
[[nodiscard]] u64 map_ever(usize i) noexcept;

// The check (copyback.rs `check`, diagnostics: nothing when they are off): the title's CPU reads readback buffers
// (buffers' judge_read).
namespace check {
// The title reads the readback buffer at `address`: the water query step's read of its target.
void read_buffer(usize address);
// tex_water_region_map_sample_q(query, ..) begins: the views' count is at query+12 (at most 3 judged), their
// addresses at +24 and +120, 32 bytes apart; each a region map's readback buffer. `query` is the title's query
// object, read in place (0: nothing).
void read_views(usize query);
// Which water set a sampler reads: the shallow-water composite (tex_water_query_sample_set_a_q), the compressed
// height fields' ring (tex_water_set_b_sample_cpu).
enum class WaterSet : u8 { A = 0, B = 1 };
// A water sampler of the title's CPU reads the targets at `cpus` (one slot's: set B's ring slot it reads, set A's
// current and previous slots), each a readback buffer; `written` is set B's slot flag (record+0x30 == 1; none for
// set A). Each call is counted; each target judged, unless the title reads zeros by its own rule.
void read_water(WaterSet set, std::span<const usize> cpus, std::optional<bool> written);
}  // namespace check

// The frame lines (copyback.rs `report`, diagnostics; copystat's): copyback.rs's read Maps, buffers', readbacks',
// then the water samplers', the counts since the last call over `frames` frames.
void report(f64 frames);

// Sets resource.rs's copyback entries (ResourceHooks copyback_buffers_forget = forget, copyback_mapped = mapped)
// and shadow's lookup entries of readbacks.rs (LookupHooks readback_of / readback_copy_made / readback_sent_up),
// each table read first and its other entries kept.
void install() noexcept;

}  // namespace larp::gpu::copyback
