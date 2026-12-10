// Port of larp-gpu pieces.rs (rel-src 06c7b857). Its diagnostics (the counts
// of every call, `made_over`, `made_bind`, the askers of `answer`,
// `gpu_written` and `arena_asked`, `ours`, `header`, `copies_waited`,
// `rects_gone`, `sent` and the frame lines of `report`) are built always and
// kept when `diagnostics()`: in LARP_DIAGNOSTICS builds, or as the tests set
// it. Their lines go through PiecesCalls::log as the module's others do; what
// they ask of writers.rs (the title's chain) and sparse.rs (the reserved
// buffers' counts) goes through PiecesCalls, null: not there. A caller the
// Rust tracks (`#[track_caller]`, `Location`) is a std::source_location.
//
// Pieces: a buffer object the title makes over memory in the arena gets an
// address in a reserved range instead (its "piece"), a place in a buffer on
// the card, its bytes sent up at its making and at each fill of its system
// copy; the layer reads a piece's address in its system copy and refuses
// its own writes there. Large buffers of 256 MiB (on 256-byte units, a tail
// left) hold pieces up to 128 MiB; a larger one gets a buffer of its own.
// Released space rests until the submissions started at its release have
// run.
//
// What pieces.rs asks of other modules (host.rs, sparse.rs, shadow.rs,
// descriptor::stage, pager.rs) goes through `PiecesCalls`; `install()`
// (pieces-2) sets the real ones. Resources, reserved buffers and their spans
// are opaque `HostRef`s here.
#pragma once

#include <array>
#include <map>
#include <memory>
#include <optional>
#include <source_location>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "larp/core/base.h"

namespace larp::gpu::shadow {
struct Shadow;
}

namespace larp::gpu::pieces {

using HostRef = std::shared_ptr<void>;
using ShadowRef = std::shared_ptr<shadow::Shadow>;

// A large buffer's bytes, and a slot of the address range.
inline constexpr u64 kLarge = u64{256} << 20;
// A large buffer's bytes no piece takes.
inline constexpr u64 kTail = u64{1} << 20;
// A piece's bytes are on this.
inline constexpr u64 kUnit = 256;
inline constexpr u32 kUnits = static_cast<u32>((kLarge - kTail) / kUnit);
// The most bytes of a piece in a large buffer.
inline constexpr u64 kOwn = kLarge / 2;
// A reserved buffer's chunk.
inline constexpr u64 kChunk = u64{4} << 20;
// An upload buffer's bytes, and the most bytes cut from it (more: a buffer of their own).
inline constexpr u64 kUpload = u64{32} << 20;
inline constexpr u64 kOwnUpload = u64{8} << 20;
// The most upload bytes that wait for a submission before a making waits.
inline constexpr u64 kMost = u64{256} << 20;
// The arena's bytes one entry of the index by system copy stands for.
inline constexpr usize kReach = usize{1} << 16;

// pieces::Reader and pieces::Refused.
enum class Reader : u8 { Fill = 0, Constants = 1, Rects = 2, Header = 3, PackedIndices = 4, Map = 5 };
enum class Refused : u8 { PostBuild = 0, ListWrite = 1, TitleCopy = 2 };
// pieces::Ours (diagnostics): a write of ours into title memory the layer makes for the card's work, a list's
// bottom-of-pipe write (queue.rs) or a title copy carried out in memory (host.rs's copy_mapped).
enum class Ours : u8 { BottomOfPipe = 0, TitleCopy = 1 };

// sparse::Counts of Class::Geometry (diagnostics: the report's second line): the device's tiled resources tier (0:
// none, or not asked yet); reserved buffers alive, their bytes, bytes with memory, chunks mapped; since the start,
// buffers made whole in place of reserved ones and spans refused; since the last report, chunks mapped, unmapped.
struct SparseCounts {
  i32 tier = 0;
  u64 buffers = 0;
  u64 reserved = 0;
  u64 held = 0;
  u64 mapped = 0;
  u64 whole = 0;
  u64 refused = 0;
  u64 maps = 0;
  u64 unmaps = 0;
};

// host.rs's CopyUp of class CopyClass::Pieces (3): `len` bytes of upload buffer `from` at `offset` to `to` at `at`.
inline constexpr u8 kCopyClassPieces = 3;
struct CopyUp {
  u8 copy_class = kCopyClassPieces;
  HostRef to;
  HostRef from;
  u64 offset = 0;
  u64 at = 0;
  u64 len = 0;
};

// A buffer of pieces: a large one (its free units, first unit -> units, apart) or one of its own; a large buffer
// that is a reserved one has its `sparse`.
struct Buffer {
  HostRef resource;
  u32 slots = 0;
  std::optional<std::map<u32, u32>> free;
  HostRef sparse;
};

// What a settle took out of the state, let go off the lock (host::reap_now): a reserved buffer's span, or a buffer.
struct SettledDrop {
  bool is_buffer = false;
  HostRef span;
  Buffer buffer;
};

struct PiecesCalls {
  // host::submissions(): (started, finished). Unset: (0, 0).
  std::pair<u64, u64> (*submissions)() = nullptr;
  // host::host().is_some(). Unset: no host (nothing is made).
  bool (*host_present)() = nullptr;
  // sparse::Sparse::new(size, CHUNK, COMMON, Class::Geometry) (null: none), sparse::whole(Class::Geometry),
  // Sparse::span(offset, len) (null: none), Sparse::resource(). Unset: no reserved buffers.
  HostRef (*sparse_new)(u64 size) = nullptr;
  void (*sparse_whole)() = nullptr;
  HostRef (*sparse_span)(const HostRef& sparse, u64 offset, u64 len) = nullptr;
  HostRef (*sparse_resource)(const HostRef& sparse) = nullptr;
  // host::note_buffer(what, resource, size).
  void (*note_buffer)(const char* what, const HostRef& resource, u64 size) = nullptr;
  // Host::uav_buffer(Pool::Geometry, size) (null: none).
  HostRef (*uav_buffer)(u64 size) = nullptr;
  // Host::upload_buffer(Pool::Upload, size): the buffer and its mapping (nullopt: none).
  std::optional<std::pair<HostRef, u8*>> (*upload_buffer)(u64 size) = nullptr;
  // host::name(resource, name).
  void (*name)(const HostRef& resource, const std::string& name) = nullptr;
  // Shadow::pieces(resource, start, size).
  ShadowRef (*make_shadow)(const HostRef& resource, u64 start, u64 size) = nullptr;
  // descriptor::stage::changed(start, end), left(start, end).
  void (*stage_changed)(u64 start, u64 end) = nullptr;
  void (*stage_left)(u64 start, u64 end) = nullptr;
  // host::reap_now(0, dropped). Unset: dropped here.
  void (*reap_now)(std::vector<SettledDrop>&& dropped) = nullptr;
  // pager::in_arena(at, len). Unset: false.
  bool (*in_arena)(usize at, usize len) = nullptr;
  // host::read_title(src, dst). Unset: false.
  bool (*read_title)(const u8* src, std::span<u8> dst) = nullptr;
  // The module's lines (tracing's debug/warn): `warn` false is a debug line. Unset: core log.
  void (*log)(bool warn, const std::string& text) = nullptr;
  // Diagnostics: writers::chain_text(&writers::title_chain()), the title's frames at a making over a live piece's
  // bytes (null: none, ""); sparse::counts(Class::Geometry), taken at each report (null: all 0). Neither is set yet:
  // writers.rs is not ported, and sparse.cpp keeps its maps and unmaps since the start (detail::counts), where
  // sparse.rs's diagnostics take them at each report.
  std::string (*title_chain_text)() = nullptr;
  SparseCounts (*sparse_counts)() = nullptr;
};

[[nodiscard]] const PiecesCalls& pieces_calls() noexcept;
void set_pieces_calls(const PiecesCalls& calls) noexcept;
// (pieces_install.cpp, Windows) Sets PiecesCalls' real entries and fills pieces.rs's entries in the tables of
// the modules that ask it (draw, host_memory, list, resource, shadow lookup/copy, streamed, pager, descriptor::stage),
// each table read first. Not called at run time yet.
void install();

// The address range `[base, base + len)` was reserved for pieces (whole slots of kLarge).
void open(usize base, usize len);
// The address range could not be reserved (said).
void not_reserved(usize len);
// Whether `[at, at + len)` starts in the range of pieces' addresses.
[[nodiscard]] bool holds(u64 at, u64 len) noexcept;
// The vtables of placed and vertex buffer objects (a piece's kind: diagnostics only).
void classes(usize placed, usize vertex) noexcept;
// The title makes buffer object `object` over `len` bytes at `system`: its piece's address (nullopt: none).
[[nodiscard]] std::optional<u64> make(usize object, usize vtable, usize system, usize len, u16 bind);
// The piece at `address` is not the object's any more (the front end's make failed after).
void unmade(u64 address);
// Buffer object `object` (its memory at `system`) ends.
void ended(usize object, usize system);
// The copies waiting for this submission (host.rs's pieces_send).
[[nodiscard]] std::vector<CopyUp> take();
// The title filled `[system, system + len)`: the pieces meeting it go up again.
void filled(usize system, usize len);
// `[system, system + len)` of the arena was released: the pieces meeting it are released.
void released(usize system, usize len);
// The host copy object of the slot holding `address` (null: none, or not a piece's address). Diagnostics: counted by
// `caller`, and the piece is marked bound.
[[nodiscard]] ShadowRef answer(u64 address, const std::source_location& caller = std::source_location::current());
// The system copy's address of a piece's address.
[[nodiscard]] std::optional<u64> system(u64 address);
// Where the layer reads `[at, at + len)`: a piece's address in its system copy, else `at`.
[[nodiscard]] u64 readable(u64 at, u64 len, Reader reader);
// readable, nullopt where a program was declared to write the piece.
[[nodiscard]] std::optional<u64> readable_unwritten(u64 at, u64 len, Reader reader);
// A program was declared to write `[address, address + len)`. Diagnostics: counted by `caller`, kind and bind.
void gpu_written(u64 address, u64 len, const std::source_location& caller = std::source_location::current());
// A write of the layer's own at a piece's address is refused (said once per kind).
void refused(Refused what, u64 at, u64 len);
// The piece of buffer object `object` (an alias's source).
[[nodiscard]] std::optional<u64> alias_source(usize object, u64 size);

// ---- Diagnostics: counts only (nothing kept when `diagnostics()` is false) ----

// Whether the diagnostics are kept (LARP_DIAGNOSTICS, or as the tests set it).
[[nodiscard]] bool diagnostics() noexcept;
// An address of the arena reached the card with no piece behind it (shadow's `found`): counted with its asker, the
// first 8 blocks of 64 KiB since the last report named.
void arena_asked(u64 address, const std::source_location& caller);
// A write of ours into `[at, at + len)` that meets a live piece's system copy is counted.
void ours(usize at, usize len, Ours kind);
// The ray-tracing input reads the 32 bytes before the vertex buffer at `vb` from `header`: counted when `vb` is a
// piece's and the header lies outside that piece.
void header(u64 header, u64 vb);
// The copy queue was told to wait for tile mappings of the pieces' buffers (Host::copies_behind_tiles).
void copies_waited() noexcept;
// The rectangle expansion found a piece's system copy gone at submission.
void rects_gone() noexcept;
// The copies a submission sent up (Host::pieces_send).
void sent(std::span<const CopyUp> copies) noexcept;
// The frame lines, with the range open (copystat's report; `frames` since the last).
void report(f64 frames);

// pieces.rs's `at` module: where each count is in the counts since the last report.
namespace counts {
inline constexpr usize kMade = 0;  // by kind (placed, vertex copy, other), 3
inline constexpr usize kMadeBytes = 3;
inline constexpr usize kMadeUs = 4;
inline constexpr usize kOverLive = 5;
inline constexpr usize kRefused = 6;
inline constexpr usize kNoSlot = 7;
inline constexpr usize kNoBuffer = 8;
inline constexpr usize kLargeMade = 9;
inline constexpr usize kOwnMade = 10;
inline constexpr usize kReleased = 11;
inline constexpr usize kSettled = 12;
inline constexpr usize kFills = 13;
inline constexpr usize kFillBytes = 14;
inline constexpr usize kFillsNoPiece = 15;
inline constexpr usize kFilledBound = 16;
inline constexpr usize kNoUpload = 17;
inline constexpr usize kUnreadable = 18;
inline constexpr usize kWaits = 19;
inline constexpr usize kWaitTimeouts = 20;
inline constexpr usize kReads = 21;         // by Reader, 6
inline constexpr usize kReadsWritten = 27;  // by Reader, 6
inline constexpr usize kReadNoPiece = 33;
inline constexpr usize kWrites = 34;  // by kind, 3
inline constexpr usize kWriteBytes = 37;
inline constexpr usize kWritesNoPiece = 38;
inline constexpr usize kRefusedWrites = 39;  // by Refused, 3
inline constexpr usize kOurs = 42;           // by Ours, 2
inline constexpr usize kAliasNoPiece = 44;
inline constexpr usize kAliasPastEnd = 45;
inline constexpr usize kHeaderOutside = 46;
inline constexpr usize kVertexConstant = 47;
inline constexpr usize kUploaded = 48;
inline constexpr usize kUploadedBytes = 49;
inline constexpr usize kRemade = 50;
inline constexpr usize kOverBytes = 51;
inline constexpr usize kEnded = 52;
inline constexpr usize kEndedNoPiece = 53;
inline constexpr usize kCopyWaits = 54;
inline constexpr usize kRectsGone = 55;
inline constexpr usize kCounts = 56;
}  // namespace counts

namespace detail {
// Back to the state before `open` (tests and refdiff; the once-per-process lines stay said).
void reset_for_tests();
// `n` units from the first free run that has them; units given back, joined with their neighbours.
[[nodiscard]] std::optional<u32> take_units(std::map<u32, u32>& free, u32 n);
void give(std::map<u32, u32>& free, u32 first, u32 n);
// Tests: keep the diagnostics or not (none: the build decides); the counts since the last report (not taken); every
// diagnostics state back to the start, the once-per-process lines and the named makings too (never in the refdiff,
// as the Rust's never are).
void set_diagnostics(std::optional<bool> on) noexcept;
[[nodiscard]] std::array<u64, counts::kCounts> frame_counts() noexcept;
void reset_diagnostics();
}  // namespace detail

}  // namespace larp::gpu::pieces
