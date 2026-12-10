// larp-gpu passes.rs (diagnostics): what ends the host's render passes,
// counted.
//
// vkd3d-proton records a list's draws into a Vulkan render pass that it opens
// at the first draw and ends when a later call needs it ended: a barrier, a
// compute dispatch, a change of targets, a copy. An ended pass is begun again
// at the next draw. This module watches every call the process makes on a
// host command list (`watch` replaces entries of the host list's method
// table, so no call site is missed, the layer's or anyone else's), keeps the
// state vkd3d-proton keeps (a pass open, suspended or not) by its rules, and
// counts per frame what ended the passes (`report`).
//
// The rules are vkd3d-proton's `command.c`
// (`d3d12_command_list_end_current_render_pass`):
// - ended: Barrier (unless every entry's SyncBefore is NONE and no texture
//   group is in it), ResourceBarrier, OMSetRenderTargets with other targets
//   than the bound ones, every compute and ray dispatch, CopyResource,
//   ResolveSubresource, a clear of a bound target, a clear of an unordered
//   access view, Close;
// - suspended (ended and begun again with no change of the attachments'
//   layouts): CopyBufferRegion, CopyTextureRegion, BeginQuery / EndQuery,
//   ResolveQueryData, WriteBufferImmediate, an acceleration structure build.
// Not modelled: a pipeline whose depth layout differs from the open pass's;
// targets are compared by descriptor handle; a clear through another
// descriptor of a bound image.
//
// The Rust builds it with its `diagnostics` feature only. Its callers (the
// host's list making for `watch`, barriers' sites for `by`, the command
// signatures for `signature`, the title's submissions for `submitted`) are to
// call it in LARP_DIAGNOSTICS builds as they land.
#pragma once

#include <span>
#include <string_view>

#include "larp/core/base.h"

struct ID3D12GraphicsCommandList;

namespace larp::gpu::passes {

// barriers.rs's stats sites (diagnostics) a barrier call is told by (`by`):
// the title's barrier groups, the title's wait for earlier work (0x420),
// ours after the clamp, before, between and after a copy, for a dump.
inline constexpr usize kSiteTitle = 15;
inline constexpr usize kSiteCopyBefore = 16;
inline constexpr usize kSiteCopyBetween = 17;
inline constexpr usize kSiteCopyAfter = 18;
inline constexpr usize kSiteDump = 19;
inline constexpr usize kSiteSync = 20;
inline constexpr usize kSiteClampAfter = 24;

// The entries of ID3D12GraphicsCommandList7's method table that `watch`
// replaces, by slot (the table's words: kWords).
namespace slot {
inline constexpr usize kClose = 9;
inline constexpr usize kReset = 10;
inline constexpr usize kDrawInstanced = 12;
inline constexpr usize kDrawIndexedInstanced = 13;
inline constexpr usize kDispatch = 14;
inline constexpr usize kCopyBufferRegion = 15;
inline constexpr usize kCopyTextureRegion = 16;
inline constexpr usize kCopyResource = 17;
inline constexpr usize kResolveSubresource = 19;
inline constexpr usize kResourceBarrier = 26;
inline constexpr usize kOMSetRenderTargets = 46;
inline constexpr usize kClearDepthStencilView = 47;
inline constexpr usize kClearRenderTargetView = 48;
inline constexpr usize kClearUnorderedAccessViewUint = 49;
inline constexpr usize kClearUnorderedAccessViewFloat = 50;
inline constexpr usize kBeginQuery = 52;
inline constexpr usize kEndQuery = 53;
inline constexpr usize kResolveQueryData = 54;
inline constexpr usize kExecuteIndirect = 59;
inline constexpr usize kWriteBufferImmediate = 66;
inline constexpr usize kBuildRaytracingAccelerationStructure = 72;
inline constexpr usize kDispatchRays = 76;
inline constexpr usize kDispatchMesh = 79;
inline constexpr usize kBarrier = 80;
inline constexpr usize kWords = 81;
}  // namespace slot

// The barrier call this thread records next is of site `site` (barriers.rs's stats).
void by(usize site) noexcept;
// `signature` (an ID3D12CommandSignature of ours) executes arguments of kind
// `kind` (D3D12_INDIRECT_ARGUMENT_TYPE).
void signature(const void* signature, u32 kind);
// The title submits host lists (their addresses) on its queue `queue` of the
// kind `kind` (D3D12_COMMAND_LIST_TYPE; u32 max: no queue).
void submitted(usize queue, u32 kind, std::span<const uptr> lists);
// Counts the calls on `list` and on every host list sharing its method table
// (all of them, under vkd3d-proton): the table's entries for the calls above
// are replaced where the table is.
void watch(ID3D12GraphicsCommandList* list);
// The render pass lines of the diagnostics report, per frame (at Debug).
void report(f64 frames);

namespace detail {
// Tests and refdiff: where the lines go (null: the log).
void set_line_sink(void (*sink)(std::string_view line)) noexcept;
}  // namespace detail

}  // namespace larp::gpu::passes
