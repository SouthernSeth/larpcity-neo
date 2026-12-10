// larp-gpu's pix module (pix/mod.rs, pix/wire.rs, pix/format.rs,
// pix/events.rs): the title's PIX markers and events on command lists and
// queues (SetMarker, BeginEvent, EndEvent, InsertGpuMarker), decoded from
// their wire formats (UTF-16LE or ANSI strings, PIX3 blobs with their printf
// style format strings and arguments), logged, and passed on to the host's
// lists and queues where a capture is attached or LARP_PIX_MARKERS says so;
// LARP_PIX loads PIX's capture libraries.
//
// What the other modules call (capturing, enabled, forward_enabled, the
// decoders, the loggers) goes through PixHooks, so that their tests can
// stand in for it: with none set no marker is decoded, the marker methods do
// nothing. The module's own functions are in `module`; `install()` puts them
// into PixHooks.
#pragma once

#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "larp/core/base.h"

namespace larp::gpu::pix {

// The kind of a decoded marker (pix/wire.rs's EventKind).
enum class EventKind : u8 { EndEvent, BeginEvent, SetMarker };

// The colour inside a PIX3 blob.
struct MarkerColor {
  enum class Kind : u8 { None, Indexed, Argb } kind = Kind::None;
  u64 value = 0;  // the index, or the ARGB value
  friend constexpr bool operator==(const MarkerColor&, const MarkerColor&) = default;
};

// A decoded marker or event.
struct DecodedMarker {
  EventKind kind = EventKind::EndEvent;
  std::string name;
  MarkerColor color;
  u64 timestamp = 0;
  // An end of event, which carries nothing.
  [[nodiscard]] static DecodedMarker end_event() { return {}; }
  friend bool operator==(const DecodedMarker&, const DecodedMarker&) = default;
};

// The most open BeginEvent scopes kept per title list: a title whose
// markers do not balance cannot grow the list of them without end
// (MAX_LIST_EVENT_DEPTH).
inline constexpr usize kMaxListEventDepth = 1024;

// What became of a queue's BeginEvent on its host queue (pix/events.rs's
// QueueEventStack::begin).
enum class BeginOutcome : u8 {
  // Put on the host queue and on the stack of open scopes.
  Pushed,
  // Not put on the host queue, the stack being full (or the owner having an
  // overflow scope open already); counted for the owner, so that the
  // matching EndEvent is taken in.
  Overflowed,
  // Neither: too many owners overflow on this host queue already.
  Dropped,
};
// Whether the stack now holds something of the owner's that an EndEvent or
// the owner's end must look at.
[[nodiscard]] constexpr bool is_tracked(BeginOutcome o) noexcept { return o != BeginOutcome::Dropped; }

// D3D12 / PIX metadata versions (PIX_EVENT_UNICODE_VERSION, _ANSI_VERSION,
// WINPIX_EVENT_PIX3BLOB_VERSION, WINPIX_EVENT_PIX3BLOB_V2).
inline constexpr u32 kMetadataUnicode = 0;
inline constexpr u32 kMetadataAnsi = 1;
inline constexpr u32 kMetadataPix3Blob = 2;
inline constexpr u32 kMetadataPix3BlobV2 = 6'345'127;
// PIXEventType wire opcodes.
inline constexpr u8 kEventEnd = 0x00;
inline constexpr u8 kEventBegin = 0x01;
inline constexpr u8 kEventMarker = 0x02;
// Bounds of what is read and made: the bytes of a payload, the characters of a name.
inline constexpr usize kMaxWireBytes = 16 * 1024;
inline constexpr usize kMaxOutputChars = 1024;

// A payload `(data, size)` as a bounded span (none where `data` is null or
// `size` 0); `data` must be readable for min(size, kMaxWireBytes) bytes.
[[nodiscard]] std::span<const u8> wire_bytes(const void* data, u32 size) noexcept;
// A SetMarker or BeginEvent payload `(metadata, data)`; `default_kind` (the
// API entry) decides the kind, whatever a PIX3 blob's own header says.
[[nodiscard]] std::optional<DecodedMarker> decode_marker(EventKind default_kind, u32 metadata,
                                                         std::span<const u8> data);
// The console's InsertGpuMarker(opcode, data): the opcode decides the kind;
// none for an unknown opcode.
[[nodiscard]] std::optional<DecodedMarker> decode_gpu_marker(u8 opcode, std::span<const u8> data);

// `text` (UTF-8) as NUL-terminated UTF-16 without NULs inside, at most
// kMaxOutputChars units before the NUL, in the thread's scratch, given to `f`.
std::span<const u16> utf16_nul_scratch(std::string_view text);
template <class F>
decltype(auto) with_utf16_nul(std::string_view text, F&& f) {
  return f(utf16_nul_scratch(text));
}

// The most open BeginEvent scopes kept per host queue, and the most title
// queues overflowing on one (pix/events.rs).
inline constexpr usize kMaxQueueEventDepth = 1024;
inline constexpr usize kMaxQueueOverflowOwners = kMaxQueueEventDepth;

// A host queue's stack of open PIX BeginEvent scopes, each with the title
// queue it is of (its owner): title queues of one kind share a host queue, so
// closing an outer owner's scope, or an owner's end, unwinds the scopes above
// it on the host queue and opens the others' again in order.
class QueueEventStack {
 public:
  // Opens a scope for `owner` (`emit_begin(name)` on the host queue) below
  // kMaxQueueEventDepth and with no overflow of the owner's open; otherwise
  // counts an overflow of the owner's, without emitting.
  template <class Begin>
  BeginOutcome begin(u64 owner, std::string_view name, Begin&& emit_begin) {
    for (auto& [id, count] : overflow_)
      if (id == owner) {
        count = count == ~u32{0} ? count : count + 1;
        return BeginOutcome::Overflowed;
      }
    if (entries_.size() >= kMaxQueueEventDepth) {
      if (overflow_.size() < kMaxQueueOverflowOwners) {
        overflow_.emplace_back(owner, 1);
        return BeginOutcome::Overflowed;
      }
      return BeginOutcome::Dropped;
    }
    emit_begin(name);
    entries_.emplace_back(owner, std::string(name));
    return BeginOutcome::Pushed;
  }

  // Closes the newest open scope of `owner`: an overflow of the owner's
  // first (nothing emitted), else its newest tracked scope, closing and
  // opening again the scopes of other owners above it. False: none of the
  // owner's is open.
  template <class Begin, class End>
  bool end(u64 owner, Begin&& emit_begin, End&& emit_end) {
    for (usize i = 0; i < overflow_.size(); ++i)
      if (overflow_[i].first == owner) {
        if (overflow_[i].second > 1) {
          overflow_[i].second -= 1;
        } else {
          overflow_[i] = overflow_.back();  // swap_remove
          overflow_.pop_back();
        }
        return true;
      }
    usize pos = entries_.size();
    for (usize i = entries_.size(); i-- > 0;)
      if (entries_[i].first == owner) {
        pos = i;
        break;
      }
    if (pos == entries_.size()) return false;
    if (pos + 1 == entries_.size()) {
      emit_end();
      entries_.pop_back();
      return true;
    }
    const usize tail = entries_.size() - pos - 1;
    for (usize i = 0; i <= tail; ++i) emit_end();
    std::vector<std::pair<u64, std::string>> reopened(std::make_move_iterator(entries_.begin() + pos + 1),
                                                      std::make_move_iterator(entries_.end()));
    entries_.resize(pos);
    for (auto& [id, name] : reopened) {
      emit_begin(std::string_view(name));
      entries_.emplace_back(id, std::move(name));
    }
    return true;
  }

  // Clears the owner's overflow and closes every open scope of the owner's
  // (its title queue's end), leaving the others' open on the host queue.
  // Returns the scopes of the owner's closed.
  template <class Begin, class End>
  usize drop_owner(u64 owner, Begin&& emit_begin, End&& emit_end) {
    for (usize i = 0; i < overflow_.size(); ++i)
      if (overflow_[i].first == owner) {
        overflow_[i] = overflow_.back();
        overflow_.pop_back();
        break;
      }
    usize first = entries_.size();
    for (usize i = 0; i < entries_.size(); ++i)
      if (entries_[i].first == owner) {
        first = i;
        break;
      }
    if (first == entries_.size()) return 0;
    const usize unwind = entries_.size() - first;
    for (usize i = 0; i < unwind; ++i) emit_end();
    bool all = true;
    for (usize i = first; i < entries_.size(); ++i) all = all && entries_[i].first == owner;
    if (all) {
      entries_.resize(first);
      return unwind;
    }
    usize closed = 0;
    std::vector<std::pair<u64, std::string>> drained(std::make_move_iterator(entries_.begin() + first),
                                                     std::make_move_iterator(entries_.end()));
    entries_.resize(first);
    for (auto& [id, name] : drained) {
      if (id == owner) {
        closed += 1;
      } else {
        emit_begin(std::string_view(name));
        entries_.emplace_back(id, std::move(name));
      }
    }
    return closed;
  }

  // Tests.
  [[nodiscard]] usize depth() const noexcept { return entries_.size(); }
  [[nodiscard]] u32 overflow_count(u64 owner) const noexcept {
    for (const auto& [id, count] : overflow_)
      if (id == owner) return count;
    return 0;
  }
  [[nodiscard]] usize overflow_owners() const noexcept { return overflow_.size(); }

 private:
  std::vector<std::pair<u64, std::string>> entries_;
  // Per owner, the BeginEvent calls not emitted (the depth reached, or inside
  // an overflow of the owner's).
  std::vector<std::pair<u64, u32>> overflow_;
};

struct PixHooks {
  // pix::capturing: PIX's GPU capture library was loaded.
  bool (*capturing)() = nullptr;
  // pix::enabled: markers are looked at (a capture attached, LARP_PIX_MARKERS
  // on, or trace lines in a diagnostics build).
  bool (*enabled)() = nullptr;
  // pix::forward_enabled: decoded markers go on to the host's lists and queues.
  bool (*forward_enabled)() = nullptr;
  // pix::decode_marker_ptr: a SetMarker or BeginEvent payload `(metadata,
  // data, size)` decoded, where markers are enabled.
  std::optional<DecodedMarker> (*decode_marker_ptr)(EventKind default_kind, u32 metadata, const void* data,
                                                    u32 size) = nullptr;
  // pix::decode_gpu_marker_ptr: the console's InsertGpuMarker(opcode, data, size).
  std::optional<DecodedMarker> (*decode_gpu_marker_ptr)(u8 opcode, const void* data, u32 size) = nullptr;
  // pix::log_marker(source, marker): "list" or "queue".
  void (*log_marker)(std::string_view source, const DecodedMarker& marker) = nullptr;
  // pix::log_timing_marker(source, opcode): the console's InsertTimingMarker.
  void (*log_timing_marker)(std::string_view source, u8 opcode) = nullptr;
};
void set_pix_hooks(const PixHooks& hooks) noexcept;
[[nodiscard]] PixHooks pix_hooks() noexcept;

// The module's functions, through the hooks: false and none with none set.
[[nodiscard]] bool capturing();
[[nodiscard]] bool enabled();
[[nodiscard]] bool forward_enabled();
[[nodiscard]] std::optional<DecodedMarker> decode_marker_ptr(EventKind default_kind, u32 metadata, const void* data,
                                                             u32 size);
[[nodiscard]] std::optional<DecodedMarker> decode_gpu_marker_ptr(u8 opcode, const void* data, u32 size);
void log_marker(std::string_view source, const DecodedMarker& marker);
void log_timing_marker(std::string_view source, u8 opcode);

// The module's own functions (pix/mod.rs), which install() puts into PixHooks.
namespace module {
// Whether PIX's GPU capture library was loaded (`load`).
[[nodiscard]] bool capturing() noexcept;
// A PIX capture library is in this process (PIX launched it, or `load`).
void mark_attached() noexcept;
// Markers are looked at: a capture attached, LARP_PIX_MARKERS on (1, log,
// all), or trace lines in a LARP_DIAGNOSTICS build at the Trace level.
[[nodiscard]] bool enabled() noexcept;
// Decoded markers go on to the host's lists and queues.
[[nodiscard]] bool forward_enabled() noexcept;
// The decoders of `pix`, where markers are enabled (none otherwise).
[[nodiscard]] std::optional<DecodedMarker> decode_marker_ptr(EventKind default_kind, u32 metadata, const void* data,
                                                             u32 size);
[[nodiscard]] std::optional<DecodedMarker> decode_gpu_marker_ptr(u8 opcode, const void* data, u32 size);
// A decoded marker, or the console's InsertTimingMarker opcode, logged with
// LARP_PIX_MARKERS=log or all (at Info), or at Trace in a diagnostics build.
void log_marker(std::string_view source, const DecodedMarker& marker);
void log_timing_marker(std::string_view source, u8 opcode);
// LARP_PIX: loads WinPixGpuCapturer.dll and WinPixTimingCapturer.dll from the
// newest folder of %ProgramFiles%\Microsoft PIX, says which, or why not.
void load();
}  // namespace module

// Puts the module's functions into PixHooks.
void install() noexcept;

namespace detail {
// LARP_PIX_MARKERS's modes, as the variable's value (UTF-8; nullopt: unset) reads.
enum class EnvMode : u8 { Default, Disabled, Forward, LogOnly, ForwardAndLog };
[[nodiscard]] EnvMode parse_env(std::optional<std::string_view> value);
// The fast path's flags of a mode, with a capture attached or not.
inline constexpr u8 kFlagForward = 1 << 0;
inline constexpr u8 kFlagLog = 1 << 1;
inline constexpr u8 kFlagDisabled = 1 << 2;
[[nodiscard]] u8 compute_flags(EnvMode mode, bool attached) noexcept;
// Rust's String::from_utf8_lossy and String::from_utf16_lossy, to UTF-8.
[[nodiscard]] std::string utf8_lossy(std::span<const u8> bytes);
[[nodiscard]] std::string utf16_lossy(std::span<const u16> units);
}  // namespace detail

}  // namespace larp::gpu::pix
