// draw.rs's State::execute_indirect (gpu-draw-9c): an indirect execution of
// a one-argument command signature recorded on a host list, the records read
// by the GPU from their title buffer's host copy.
//
// The kinds are the console's numbering: 0 a draw, 1 an indexed draw, 2 a
// dispatch, 10 a mesh dispatch. False where it cannot run on the host: the
// pipeline skipped, a stage of the console's structure builder, no host
// pipeline, a pipeline of another kind, the records or the count outside
// title buffers, no host command signature, not bounded, not prepared. True
// without recording where the quad mask leaves no pixel (not a dispatch).
//
// Rectangles drawn indirectly are completed by the pipeline's geometry
// stage; in a pipeline without it, rectangles with no per-vertex inputs are
// drawn as their first triangle (said once) and any others are refused. One
// dispatch record (no count) whose program takes its first group's number as
// a root constant goes out in indirect.rs's SPLIT parts of PART groups,
// clamped by indirect.rs's bound_split into a scratch buffer, unless
// indirect.rs's bounded exempts the program; the clamp binds a compute
// pipeline and root of its own, so the state's are forgotten. Any other runs
// as the title made it, from the host copy itself.
//
// What the Rust builds only with its `diagnostics` feature is built always
// and kept when `diagnostics()` (draw_diag.h: LARP_DIAGNOSTICS builds, or as
// the tests set it): the drops counted (pipeline.rs's note_drop, and
// note_why with "indirect kind <k>: <why>"); the dispatches of programs with
// a group base counted as made or split (note_based, for split_report); the
// check of a record executed as made (indirect.rs's record_check, which binds
// its own compute pipeline and root, so the state's are forgotten then too);
// the listing's line (HostList::note_op with State::op_text, in place of
// note_program); the record's bytes (draw_bytes), the target's cells
// (cells_before/after, not of a dispatch), the pass recorder (record_before,
// passrec's after) and the views' order (note_views). The shared helpers are
// draw_diag.h's; what they ask of modules not ported goes through DrawHooks.
//
// The template runs over what it asks (`A`) and the state (`St`), so the
// refdiff runs the same code with stand-ins; draw_indirect.cpp instantiates
// it with the layer's modules. indirect.rs's bounded and bound_split and the
// command ExecuteIndirect are DrawHooks.
#pragma once

#include <algorithm>
#include <format>
#include <optional>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>

#include "larp/gpu/draw.h"
#include "larp/gpu/draw_diag.h"
#include "larp/gpu/draw_dispatch.h"
#include "larp/gpu/indirect.h"

namespace larp::gpu::draw {

// The console's numbering of an indirect execution's kind.
inline constexpr u32 kIndirectDraw = 0;
inline constexpr u32 kIndirectIndexed = 1;
inline constexpr u32 kIndirectDispatch = 2;
inline constexpr u32 kIndirectMesh = 10;

// The diagnostics' asks of execute_indirect_by doing nothing: a base for
// stand-ins that do not look at them.
struct IndirectDiagNone {
  using Token = int;
  template <class... T>
  void note_drop(T&&...) const {}
  template <class... T>
  void note_why(T&&...) const {}
  template <class... T>
  bool record_check(T&&...) const {
    return false;
  }
  template <class... T>
  void note_op(T&&...) const {}
  template <class... T>
  std::string op_text(T&&...) const {
    return {};
  }
  template <class... T>
  u64 copy_id(T&&...) const {
    return 0;
  }
  template <class... T>
  std::string_view placement(T&&...) const {
    return {};
  }
  template <class... T>
  void draw_bytes(T&&...) const {}
  template <class... T>
  std::optional<Cells> cells_before(T&&...) const {
    return std::nullopt;
  }
  template <class... T>
  Token record_before(T&&...) const {
    return 0;
  }
  template <class... T>
  void passrec_after(T&&...) const {}
  template <class... T>
  void cells_after(T&&...) const {}
  template <class... T>
  void note_views(T&&...) const {}
};

// State::execute_indirect. `a`: is_skipped, is_builder, host_pipeline,
// once_made_rects, host_signature, group_base, bounded, refresh, bound_split,
// bind, note_program, compute_root_constant, execute_indirect, dispatched,
// drawn; with diagnostics note_drop, note_why, record_check, note_op,
// op_text, copy_id, placement, draw_bytes, cells_before, record_before (and
// the type Token), passrec_after, cells_after, note_views. `st`: pipeline,
// masked_out, topology, memo, host_pipeline, host_roots, prepare,
// prepare_for, sent.
template <class A, class St>
[[nodiscard]] bool execute_indirect_by(A& a, St& st, const HostList* list, u32 kind, u32 stride, u32 max,
                                       u64 arguments, std::optional<u64> count) {
  const bool diag = diagnostics();
  // Skipped before the argument clamp can change the indirect buffer.
  if (a.is_skipped(st.pipeline)) {
    if (diag) a.note_drop(st.pipeline);
    return false;
  }
  if (a.is_builder(st.pipeline)) return false;
  if (kind != kIndirectDispatch && st.masked_out()) return true;
  // Diagnostics: why it is dropped.
  const auto why = [&](std::string_view what) {
    if (diag) a.note_why(std::format("indirect kind {}: {}", kind, what));
  };
  const auto* p = a.host_pipeline(st.pipeline);
  if (p == nullptr) {
    if (diag) a.note_drop(st.pipeline);
    return false;
  }
  bool vertex_inputs = false;
  for (const auto& e : p->inputs) {
    if (!e.per_instance) {
      vertex_inputs = true;
      break;
    }
  }
  const bool made_rects = !p->rects && kind == kIndirectDraw && st.topology == kRectangles && !vertex_inputs;
  if (made_rects) a.once_made_rects();
  bool matches_kind = false;
  switch (kind) {
    case kIndirectDraw:
    case kIndirectIndexed:
      matches_kind = (st.topology != kRectangles || made_rects || p->rects) && !p->compute && !p->mesh;
      break;
    case kIndirectMesh: matches_kind = !p->compute && p->mesh; break;
    case kIndirectDispatch: matches_kind = p->compute; break;
    default: break;
  }
  if (!matches_kind) {
    if (diag) {
      why(std::format("pipeline mismatch (compute {}, mesh {}, topology {})", p->compute, p->mesh, st.topology));
    }
    return false;
  }
  const u64 len = u64{stride} * u64{std::max(max, u32{1})};
  auto args = st.memo.find(arguments, len, Asker::Indirect);
  if (!args) {
    why("arguments outside title buffers");
    return false;
  }
  decltype(args) counter{};
  if (count) {
    counter = st.memo.find(*count, 4, Asker::Indirect);
    if (!counter) {
      why("count outside title buffers");
      return false;
    }
  }
  const bool four = kind == kIndirectDraw || kind == kIndirectIndexed || kind == kIndirectDispatch ||
                    kind == kIndirectMesh;
  auto signature = four ? a.host_signature(kind, stride) : decltype(a.host_signature(kind, stride)){};
  if (!signature) {
    why("no host signature");
    return false;
  }
  const u64 offset = args->offset(arguments);
  // A dispatch by a program that takes the number of its first group: in
  // parts unless bounded exempts it (and why it does).
  std::optional<std::pair<u32, u32>> based;
  if (kind == kIndirectDispatch && max == 1 && !count) based = a.group_base(*p);
  std::optional<indirect::Bound> exempt;
  if (based && !p->stages.empty()) exempt = a.bounded(p->stages.front().shader->hash);
  // (Option::zip: the split signature is asked whatever `based` is.)
  auto split = a.host_signature(kIndirectDispatch, static_cast<u32>(kPartBytes));
  const bool parts = based && !exempt && split;
  a.refresh(args, list, arguments, len);
  if (counter) a.refresh(counter, list, *count, 4);
  using Buf = std::remove_cvref_t<decltype(args->buffer)>;
  std::optional<std::pair<Buf, u64>> bounded;
  if (parts) {
    bounded = a.bound_split(list, args->buffer, offset);
  } else {
    bounded.emplace(args->buffer, offset);
  }
  if (!bounded) {
    why("not bounded (no clamp, or arguments not 4-byte aligned)");
    return false;
  }
  // Diagnostics: counted as made or split; and whether a record executed as
  // made by its count's bound asks more than the host runs.
  bool checked = false;
  if (diag) {
    note_based_by(exempt, parts ? p : nullptr);
    if (exempt) {
      std::optional<u32> tag;
      if (!p->stages.empty()) tag = detail::hash_tag(p->stages.front().shader->hash);
      checked = a.record_check(list, bounded->first, bounded->second, tag.value_or(~u32{0}));
    }
  }
  // (A clamp or a check bound its own compute pipeline and root.)
  if (parts || checked) {
    st.host_pipeline = 0;
    st.host_roots[1] = 0;
  }
  bool ran = false;
  switch (kind) {
    case kIndirectDraw:
    case kIndirectIndexed: ran = st.prepare(list, kind == kIndirectIndexed); break;
    case kIndirectMesh: ran = st.prepare_for(list, false, true); break;
    case kIndirectDispatch: ran = a.bind(st, list, *p, true); break;
    default: break;
  }
  if (!ran) {
    why("prepare failed");
    return false;
  }
  std::optional<Cells> cells;
  typename A::Token recorded{};
  if (diag) {
    a.note_op(list, [&] {
      return a.op_text(st, std::format("indirect kind {} max {} at {:#x}", kind, max, arguments),
                       kind == kIndirectDispatch);
    });
    BasicByteView<Buf> record;
    record.label = "indirect arguments";
    record.address = arguments;
    record.len = len;
    record.note = std::format("kind {}, {} record(s) of {} bytes, as the execution reads them", kind, max, stride);
    if (parts) {
      record.host = std::unexpected(std::string("clamped into the scratch buffer in parts: not read"));
    } else {
      const auto id = a.copy_id(args);
      const auto placement = a.placement(args);
      record.host = typename BasicByteView<Buf>::Host{bounded->first, bounded->second,
                                                      std::format("copy {} {}", id, placement), len};
    }
    a.draw_bytes(st, list, std::optional<BasicByteView<Buf>>(std::move(record)));
    if (kind != kIndirectDispatch) cells = a.cells_before(st, list);
    recorded = a.record_before(st, list, kind == kIndirectDispatch, [&] {
      return std::format("indirect kind {} max {} stride {} at {:#x}{}", kind, max, stride, arguments,
                         parts ? " in parts" : "");
    });
  } else {
    note_program_by(a, st, list, "indirect");
  }
  if (parts) {
    const auto [param, dword] = *based;
    for (u32 part = 0; part < kSplit; ++part) {
      a.compute_root_constant(list, param, part * kPart, dword);
      const u64 at = bounded->second + u64{part} * kPartBytes;
      a.execute_indirect(list, *split, 1, bounded->first, at, static_cast<const Buf*>(nullptr), 0);
    }
    a.compute_root_constant(list, param, 0, dword);
    st.sent.forget(true, param);
  } else {
    const Buf* count_buffer = counter ? &counter->buffer : nullptr;
    const u64 count_offset = counter ? counter->offset(*count) : 0;
    a.execute_indirect(list, *signature, max, bounded->first, bounded->second, count_buffer, count_offset);
  }
  if (diag) {
    a.passrec_after(list, std::move(recorded));
    a.cells_after(st, list, cells);
    std::optional<std::pair<u64, u64>> record;
    if (!parts) record = std::pair<u64, u64>{arguments, len};
    a.note_views(st, list, kind == kIndirectDispatch, std::optional<std::optional<std::pair<u64, u64>>>(record));
  }
  if (kind == kIndirectDispatch) {
    a.dispatched();
  } else {
    a.drawn();
  }
  return true;
}

// With the layer's modules (draw_indirect.cpp).
[[nodiscard]] bool execute_indirect(State& state, const HostList* list, u32 kind, u32 stride, u32 max, u64 arguments,
                                    std::optional<u64> count);

}  // namespace larp::gpu::draw
