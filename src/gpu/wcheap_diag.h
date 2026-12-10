// What wcheap.cpp (the module) and wcheap_diag.cpp (its diagnostics, the
// release's `diagnostics` feature) ask of each other. Private to larp_gpu.
#pragma once

#include <map>
#include <mutex>

#include "larp/core/base.h"
#include "larp/gpu/wcheap.h"

namespace larp::gpu::wcheap::diag {

// ---- wcheap.cpp's ----

// The table of calls outside the module.
[[nodiscard]] const WcheapCalls& calls() noexcept;

// A write lock seen open, by its pointer.
struct Open {
  usize end = 0;
  // Locks opened on the range and not yet unlocked.
  u32 openers = 0;
};
// The write locks seen open, under their lock.
[[nodiscard]] std::mutex& open_lock() noexcept;
[[nodiscard]] std::map<usize, Open>& open_map() noexcept;

// The bind flags the take is for: unordered access, or a copy destination.
[[nodiscard]] constexpr bool take_bind(u16 bind) noexcept {
  return (bind & 0x80) != 0 || bind == 0x104 || bind == 0x108;
}

// ---- wcheap_diag.cpp's ----

// Why a candidate of the creation under way is not taken.
enum class Left : u8 {
  // A ring member of a ring whose members are not taken.
  Ring,
  // A readback ring.
  Readback,
  // Its range is the GPU's in part already.
  Overlap,
};
inline constexpr usize kLefts = 3;

// Why an unlock in the heap made nothing final.
enum class NotFinal : u8 {
  // No lock was seen open at its pointer (a lock that failed).
  NoLock,
  // Another lock on the range is still open.
  StillOpen,
  // Not a write lock (mode other than 2).
  NotWrite,
  // A texture.
  Texture,
  // Not memory the buffer owns from this heap, or the range lies outside
  // the buffer or the heap.
  NotOwned,
};
inline constexpr usize kNotFinals = 5;

// What a byte of the heap a refresh asked about lies in, by the registry.
enum class Holder : u8 {
  // A ring member with a GPU-write bind (left to title memory: the taken
  // ones are never refreshed).
  GpuWriteRing = 0,
  // Another ring member.
  Ring = 1,
  // A buffer that is no ring member.
  Buffer = 2,
  // No buffer the creation hook saw.
  Nothing = 3,
};
inline constexpr usize kHolders = 4;

namespace counts {
inline constexpr usize LOCKS = 0;
inline constexpr usize UNLOCK_FINAL = 1;
inline constexpr usize UNLOCK_FINAL_BYTES = 2;
// By NotFinal.
inline constexpr usize NOT_FINAL = 3;
inline constexpr usize CREATE_FINAL = NOT_FINAL + kNotFinals;
inline constexpr usize CREATE_FINAL_BYTES = CREATE_FINAL + 1;
inline constexpr usize CREATE_PLAIN = CREATE_FINAL_BYTES + 1;
inline constexpr usize RELEASES = CREATE_PLAIN + 1;
// Refreshes over the heap, and their bytes by class (five: final and held,
// final and not held, inside an open lock, ended by a write of ours, never
// had an event).
inline constexpr usize REFRESHES = RELEASES + 1;
inline constexpr usize REFRESH_BYTES = REFRESHES + 1;
// Refreshes all of whose bytes were final and held; with bytes inside an
// open lock; all of whose bytes never had an event.
inline constexpr usize REFRESHES_HELD = REFRESH_BYTES + 5;
inline constexpr usize REFRESHES_OPEN = REFRESHES_HELD + 1;
inline constexpr usize REFRESHES_NEVER = REFRESHES_OPEN + 1;
// Taken buffers by class (unordered-access bind without initial data, with;
// copy-destination bind without, with): count, then bytes.
inline constexpr usize TAKEN = REFRESHES_NEVER + 1;
inline constexpr usize TAKEN_BYTES = TAKEN + 4;
// Candidates left to the CPU's side, by Left.
inline constexpr usize LEFT = TAKEN_BYTES + 4;
// Takes given back: the creation failed.
inline constexpr usize FAILED = LEFT + kLefts;
// Candidates the layer registered no resource for.
inline constexpr usize UNREGISTERED = FAILED + 1;
// Registrations of other buffers over a buffer being taken, let go; those of
// them with a host copy made.
inline constexpr usize STALE_ENTRIES = UNREGISTERED + 1;
inline constexpr usize STALE_COPIES = STALE_ENTRIES + 1;
// Write locks opened on taken buffers; closed, sending the buffer up (now,
// or when its copy is made); closed with no taken buffer registered.
inline constexpr usize TAKEN_LOCKS = STALE_COPIES + 1;
inline constexpr usize TAKEN_UNLOCKS = TAKEN_LOCKS + 1;
inline constexpr usize TAKEN_UNLOCKS_LOST = TAKEN_UNLOCKS + 1;
// Taken buffers released.
inline constexpr usize TAKEN_RELEASED = TAKEN_UNLOCKS_LOST + 1;
// The asked bytes of the refreshes (inside an open lock, ended by a write of
// ours, never had an event) by the buffer they lie in (Holder, kHolders x
// 3), and the refreshes with asked bytes in each.
inline constexpr usize HOLDER_BYTES = TAKEN_RELEASED + 1;
inline constexpr usize HOLDER_REFRESHES = HOLDER_BYTES + 3 * kHolders;
inline constexpr usize N = HOLDER_REFRESHES + kHolders;
static_assert(N == detail::kCounts);

void add(usize what, u64 n) noexcept;
}  // namespace counts

// A ring member of `len` bytes was taken (counted since the start).
void taken_ring(u64 len) noexcept;
// Notes of ended ranges sharing a byte with [from, to) are gone (an event or
// a lock there).
void forget_ended(usize from, usize to);
// The buffer at `memory` was released: the notes of its ranges from
// `memory` on go.
void released_notes(usize memory);
// A buffer was created at `memory` (the heap's, `len` bytes): the registry's
// buffers meeting it go and it goes in. Whether any buffer was seen is set.
void registered(usize memory, const Buf& buf);
// The check's: the taken ring member at `memory` holds the bytes of its last
// event: hashed now.
void check_now(usize memory);

}  // namespace larp::gpu::wcheap::diag

namespace larp::gpu::wcheap::detail {
// The diagnostics' part of reset_for_tests.
void reset_diagnostics();
}  // namespace larp::gpu::wcheap::detail
