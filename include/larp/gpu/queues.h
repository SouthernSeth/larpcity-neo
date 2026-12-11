// queues.rs (gpu-mods-c-1): the host's two queues. The title's graphics queue's submissions run on host queue
// kGraphics, those of its four compute queues on kCompute (one host queue for the four), in the order they are
// submitted; LARP_ONE_QUEUE=1 runs them all on kGraphics. The places of the reasons a queue waits for the other
// (kWhy*), of the layer's sends behind the compute flights (kSend*) and of the title's bottom-of-pipe writes (kWrite*).
// The counts queues.rs keeps of these and its report line, built by the Rust only with its `diagnostics` feature, are
// built always and kept when diagnostics() (LARP_DIAGNOSTICS builds, or as the tests set it); off, the functions that
// count keep nothing and line() says nothing. line() is host.rs's per-second line's (MeterCalls::queues_line). Of the
// callers, host_land's settle (settled), host_touch's order (unordered) and host_relay's sends (untold_send) call
// already; the rest are host.rs's submission's and list.rs's, counted once those call.
#pragma once

#include <array>
#include <optional>
#include <string_view>

#include "larp/core/base.h"

namespace larp::gpu::queues {

// The host queue of the title's graphics queue, of the layer's own sends, presents and synchronous submissions; that
// of the title's compute queues.
inline constexpr usize kGraphics = 0;
inline constexpr usize kCompute = 1;

// The type of host queue kCompute: D3D12_COMMAND_LIST_TYPE_DIRECT (a second direct queue; queues.rs's comment).
inline constexpr u32 kComputeType = 0;

// Whether LARP_ONE_QUEUE's value (nullopt: not set) asks for one queue: "1" with Unicode white space round it.
[[nodiscard]] bool parse_one_queue(std::optional<std::string_view> value) noexcept;
// LARP_ONE_QUEUE=1, read once (said at info level where on).
[[nodiscard]] bool one() noexcept;

// The title's queue kind (D3D12_COMMAND_LIST_TYPE: 2 compute) as the host queue its submissions run on.
[[nodiscard]] inline usize for_kind(u32 kind) noexcept { return kind == 2 && !one() ? kCompute : kGraphics; }

// The other host queue.
[[nodiscard]] constexpr usize other(usize queue) noexcept { return 1 - queue; }

// A host queue's name for the log.
[[nodiscard]] constexpr const char* name(usize queue) noexcept { return queue == kCompute ? "compute" : "graphics"; }

// Why a host queue was told to wait for the other: a value wait of the title's met by a flight's bottom-of-pipe write;
// a texture or range both touch; a send of the layer's touching what a flight names; could not tell; a title list's
// wait for earlier work; the relay's fetch of card copies' pieces.
inline constexpr usize kWhyTitle = 0;
inline constexpr usize kWhyShared = 1;
inline constexpr usize kWhySend = 2;
inline constexpr usize kWhyUntold = 3;
inline constexpr usize kWhySetup = 4;
inline constexpr usize kWhyFetch = 5;

// The kinds of the layer's sends to the graphics queue that go behind the compute flights.
inline constexpr usize kSendReadback = 0;
inline constexpr usize kSendEventTextures = 1;
inline constexpr usize kSendMipHandles = 2;
inline constexpr usize kSendObjectTextures = 3;
inline constexpr usize kSendCopies = 4;
inline constexpr usize kSendTiles = 5;

// Kinds of the title's bottom-of-pipe writes, and what became of a value write.
inline constexpr usize kWriteValue32 = 0;
inline constexpr usize kWriteValue64 = 1;
inline constexpr usize kWriteGpuClock = 2;
inline constexpr usize kWriteSystemClock = 3;
inline constexpr usize kWriteWaited = 4;
inline constexpr usize kWriteEnded = 5;
inline constexpr usize kWriteJoined = 6;
inline constexpr usize kWriteNoList = 7;

// ---- Diagnostics: kept only when diagnostics(), since the last line() ----

// Whether they are kept.
[[nodiscard]] bool diagnostics() noexcept;

// A title list is submitted to host queue `queue` again with no reset since; whether it holds a wait for earlier
// work, and whether its first submission did other work.
void repeated(usize queue, bool syncs, bool worked) noexcept;
// A submission is prepared for host queue `queue`.
void submitted(usize queue) noexcept;
// A submission's lists went to host queue `queue`; `beside`: the other queue had work the card may still run that
// this one was not told to wait for.
void sent(usize queue, bool beside) noexcept;
// Host queue `queue` was told to wait for the other, for `why` (a kWhy place).
void waited(usize queue, usize why) noexcept;
// The textures host's `untold` and `bracketed` found for a submission to host queue `queue`; `waited`: the queue
// was told to wait for kWhyUntold by them.
void untold_textures(usize queue, std::array<u32, 2> found, bool waited) noexcept;
// The graphics queue was told to wait for kWhyUntold by a send of the layer's of `kind` (a kSend place).
void untold_send(usize kind) noexcept;
// A settle waited while compute flights were in the air.
void settled() noexcept;
// Pairs of a submission to host queue `queue` and flights of the other queue that the title's waits leave
// unordered: one writing a texture the other touches, one writing a range of a host copy the other touches, both
// naming a copy of memory the GPU owns or a buffer object.
void unordered(usize queue, std::array<u64, 3> pairs) noexcept;
// A bottom-of-pipe write of the title's, or what became of one (a kWrite place).
void write(usize what) noexcept;
// A submission to host queue `queue` was sent in one more group.
void marked(usize queue) noexcept;
// A wait for a memory value was met by the write of a flight in the air; `early`: from a mark before the flight's
// end.
void met_at(bool early) noexcept;
// The report's lines (the bottom-of-pipe writes', then the host queues'), per frame; the counts start again.
void line(f64 frames);

namespace detail {
// Tests and refdiff: keep the diagnostics or not (none: LARP_DIAGNOSTICS decides), where the lines go (null: the log
// at debug level, as the Rust's tracing::debug!), and the counts back to nothing.
void set_diagnostics(std::optional<bool> on) noexcept;
void set_line_sink(void (*sink)(std::string_view line)) noexcept;
void reset_diagnostics() noexcept;
}  // namespace detail

}  // namespace larp::gpu::queues
