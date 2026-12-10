// Streamed resources' physical chunks (streamed.rs): written once by the
// loader, final from their placement to their release. The mechanism is
// gpu/finals.h (Class::Streamed); this module holds what the pager says.
//
// The front end detours the title's place and release functions and tells
// this module of each placed physical chunk (placed) and each released one
// (released). A placed chunk's range is final with a new generation; a
// placement over a final range replaces it, a release ends it, and so does a
// write of the layer's own. The pages of a placed chunk that hold only
// loaded textures' bytes, which are on the card under their handles from the
// place on, have their content given up.
//
// The map names a chunk by its address in the pager's CPU window (window A);
// the GPU is given the address in window B (Windows::bound), and the
// registry holds ranges there.
#pragma once

#include <optional>
#include <span>
#include <utility>

#include "larp/core/base.h"

namespace larp::gpu::streamed {

// The pager's windows, as the title's globals hold them at a call.
struct Windows {
  // Window A's base.
  usize cpu = 0;
  // The bytes of each window.
  usize size = 0;
  // Window B's base.
  usize gpu = 0;

  // The address the GPU is given for title address `at`: moved from window A
  // to window B; else itself.
  [[nodiscard]] constexpr usize bound(usize at) const noexcept {
    return at >= cpu && at - cpu < size ? at - cpu + gpu : at;
  }
  friend constexpr bool operator==(const Windows&, const Windows&) = default;
};

// The window-B address of title address `at` if it lies in window A (a write
// of ours there meets a chunk's final range at that address).
[[nodiscard]] std::optional<usize> alias(usize at) noexcept;

// The title placed a resource whose physical chunks are `chunks` (address in
// window A as its map names it, bytes): each is final from now on, with a
// new generation, in place of any final range it overlaps. The 4 KiB pages
// that lie wholly inside the place's loaded textures (mips::placed_pages)
// have their content given up to the system, the range left committed.
void placed(Windows windows, std::span<const std::pair<usize, usize>> chunks);

// The title finished writing the vertices of a vertex-buffer editor copy
// whose vertex buffer is `len` bytes at `memory` (0 if the owner has no
// copy): its bytes go up into the buffer's piece.
void filled(Windows windows, usize memory, usize len);

// Which of the title's releases a `released` is.
enum class Release : u8 {
  // The stream's free of a single physical chunk.
  Chunk,
  // A physical chunk of a map released whole.
  InMap,
};

// The title gives the physical chunk at `title` (window A), `size` bytes,
// back to the pager: what is final there stops being so. Called before the
// title's function runs, so before the range can be handed out again.
void released(Windows windows, usize title, usize size, Release how);

// Diagnostics: the frame lines (finals::report calls it): the final ranges
// made, ended and passed over by the copies, the reads inside them and the
// check, per frame, with the placements and releases told.
void report(f64 frames);

struct StreamedHooks {
  // pieces::filled(memory, len) (null: nothing).
  void (*pieces_filled)(usize memory, usize len) = nullptr;
};
void set_streamed_hooks(const StreamedHooks& hooks) noexcept;
[[nodiscard]] const StreamedHooks& streamed_hooks() noexcept;

// Fills the hooks of the modules that call into these two: TexeventsHooks'
// streamed_alias and MipsHooks' finals_in_streamed.
void install();

namespace detail {
// The windows are as at the start (tests).
void reset() noexcept;
}  // namespace detail

}  // namespace larp::gpu::streamed
