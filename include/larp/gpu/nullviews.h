// larp-gpu nullviews.rs (diagnostics): placed texture views that draws read as
// null, counted per stage bind (a draw's or a dispatch's stage whose tables
// are made): the table entries it reads that hold such a view made null, by
// why and by the stage's program, the first few logged in full. Buffer views
// read as null are counted the same way by their own reasons, on a line of
// their own, and so are the buffer views stages read through raw handles that
// are structured on the host (kMismatch). Apart from the reads: the buffer
// views made, by how, and those made null, by the path that made them and
// why (the title slots as the title writes them, the title slots made for a
// draw, the views of a stage's lists, root views).
//
// The Rust builds it with its `diagnostics` feature only; its callers (the
// descriptor host's view making, draw's binds and root views) are to call it
// in LARP_DIAGNOSTICS builds. It counts whenever it is called, and `line`
// logs at Debug.
#pragma once

#include <string_view>

#include "larp/core/base.h"
#include "larp/gpu/descriptor.h"

namespace larp::gpu::nullviews {

// Why a placed texture view's host slot reads nothing (0: it does not).
// Registry: no entry at the address; an entry of another description; the
// view names address 0 (a mip slot's texture before its levels); the host
// refuses the view (levels, slices, format). Made, but its texture's first
// copy is not drained yet. At an object's memory: no resource made at the
// address; the resource has no host texture; the host refuses the view.
// Registry again: a view of a mip handle with no texture yet (its creation
// view).
inline constexpr u8 kNoEntry = 1;
inline constexpr u8 kOtherDesc = 2;
inline constexpr u8 kNoMemory = 3;
inline constexpr u8 kRefused = 4;
inline constexpr u8 kNotFilled = 5;
inline constexpr u8 kOldNoResource = 6;
inline constexpr u8 kOldNoHost = 7;
inline constexpr u8 kOldRefused = 8;
inline constexpr u8 kCreation = 9;

// descriptor/host.rs's buffer_null: why the buffer view being made reads
// nothing. No host copy; not on an element of its copy (a buffer of its
// own); not on an element, no buffer on the grid; typeless, channels under
// 32 bits; no elements; no element inside its copy; raw, refused by the host;
// refused by the host (format, stride); unordered, copy not writable. Then
// two the view making does not make: a structured view not on 16 bytes (read
// raw, not null: kMismatch), a root view not on 16 bytes whose program adds
// no bias.
namespace buffer_null {
inline constexpr u8 kNoCopy = 10;
inline constexpr u8 kOffElement = 11;
inline constexpr u8 kOffElementNoAlias = 12;
inline constexpr u8 kTypeless = 13;
inline constexpr u8 kNoElements = 14;
inline constexpr u8 kPastEnd = 15;
inline constexpr u8 kRawRefused = 16;
inline constexpr u8 kRefused = 17;
inline constexpr u8 kNotWritable = 18;
inline constexpr u8 kStructuredOff16 = 19;
inline constexpr u8 kRootOff16 = 20;
}  // namespace buffer_null

// Not null: a structured view whose bytes do not start on 16 of its host
// copy, made structured, which translated shaders read through raw handles.
inline constexpr u8 kMismatch = buffer_null::kStructuredOff16;

// The path that makes a buffer view (`path`): a title slot as the title
// writes it; a title slot made for a draw; a view of a stage's lists; a root view.
inline constexpr u8 kPathWritten = 0;
inline constexpr u8 kPathDraw = 1;
inline constexpr u8 kPathList = 2;
inline constexpr u8 kPathRoot = 3;

// Typed buffer views made (count_made): not on an element of their copy, made
// on a buffer of the same bytes on the grid, all and of 12-byte elements;
// typeless typed views made as their float format.
inline constexpr usize kMadeOnGrid = 0;
inline constexpr usize kMadeOnGrid12 = 1;
inline constexpr usize kMadeAsFloat = 2;
// Buffer views made (count_how), by how: a structured view as a raw view from
// the 16 bytes at or below its bytes, by the bytes it begins early (the first
// of four, by shift / 4), and the title's raw view likewise; structured, not
// on 16 bytes; structured for its stride or size; typed.
inline constexpr usize kHowStructuredRaw = 0;
inline constexpr usize kHowRaw = 4;
inline constexpr usize kHowStructuredOff16 = 8;
inline constexpr usize kHowStructuredOther = 9;
inline constexpr usize kHowTyped = 10;

// The view being made reads nothing for `why` (0: it reads its texture).
void made(u8 why) noexcept;
// The buffer view being made reads nothing for `why` (a buffer_null): as
// `made`, and counted for the path making it.
void made_null(u8 why) noexcept;
// The views this thread makes from here on are made by `path` (a kPath).
void path(u8 path) noexcept;
// Before making a view whose outcome `last` is asked for.
void clear() noexcept;
// Why the view made since `clear` reads nothing (0: it does, or none was made).
[[nodiscard]] u8 last() noexcept;
// `why` if it is a buffer view's (buffer_null::kNoCopy and after), else 0.
[[nodiscard]] u8 buffer_why(u8 why) noexcept;
// The words for why `why`.
[[nodiscard]] std::string_view name(u8 why) noexcept;

// The stage bind about to make its tables.
void begin();
// A table entry of the stage bind (root parameter `slot`, dword `offset`)
// holds `view`, whose host slot reads nothing for `why` (0: nothing to count).
void note(u8 why, u8 slot, u32 offset, const descriptor::View& view);
// A view the stage bind of `stage`'s program `hash` binds as a root view was
// made null now (the outcome since `clear`): counted for the program.
void root_made(std::string_view stage, std::string_view hash);
// The stage bind's tables are made: its null entries are counted for
// `stage`'s program `hash` (the first 64, three a program, logged at Warn).
void end(std::string_view stage, std::string_view hash);

// The counts of typed buffer views made (a kMade) and of buffer views made by
// how (a kHow; `unordered`: an unordered access view, else a shader view).
void count_made(usize which) noexcept;
void count_how(bool unordered, usize how) noexcept;

// The lines, per frame (in every report; at Debug).
void line(f64 frames);

namespace detail {
// Tests and refdiff: where the lines go (`warn`: end's lines in full; null: the log).
void set_line_sink(void (*sink)(bool warn, std::string_view line)) noexcept;
}  // namespace detail

}  // namespace larp::gpu::nullviews
