// draw.rs's State::dispatch and State::dispatch_mesh (gpu-draw-8c): a
// dispatch of the bound compute pipeline and a mesh dispatch recorded on a
// host list, with State::program_text (what a draw or dispatch runs, for the
// device-removed report of a build without diagnostics) and State::queried
// (a draw counted by the title's open queries).
//
// A dispatch: dropped (counted) where its pipeline is skipped, is a stage of
// the console's ray-tracing structure builder (which never runs) or has no
// host pipeline; not recorded with a graphics pipeline; dropped where bind
// refuses it. Counted in threads (`threads`), it is turned into groups of
// the program's group size. Over indirect.rs's PART groups in x where the
// program takes its first group's number as a root constant, it goes out in
// parts of PART with the number set before each (and 0 after). A mesh
// dispatch: not recorded where the quad mask leaves no pixel; over 65,535
// groups cut to that (said once); prepared as a draw (prepare_for) and
// recorded on the list's ID3D12GraphicsCommandList6 (none: dropped).
//
// The templates run over what they ask (`A`) and the state (`St`), so the
// refdiff runs the same code with stand-ins; draw_dispatch.cpp instantiates
// them with the layer's modules. The commands SetComputeRoot32BitConstant,
// Dispatch and DispatchMesh, host.rs's HostList::note_program and
// queries().open() and query.rs's drawn are DrawHooks.
//
// What the Rust builds only with its `diagnostics` feature is built always
// and kept when `diagnostics()` (draw_diag.h: LARP_DIAGNOSTICS builds, or as
// the tests set it). A dispatch: the drops counted (pipeline.rs's note_drop
// where its pipeline is skipped or has no host pipeline, then its roots
// listed, list_dropped_roots; note_why_of for the structure builder's); in
// threads, the threads and groups counted (list.rs's note_dispatch_x); the
// listing's line (HostList::note_op with State::op_text, in place of
// note_program); the pass recorder (record_before, passrec's after) and the
// views' order (note_views). A mesh dispatch, as a draw (draw_draw.h): its
// trace line, the listing's line, the bytes (draw_bytes), the target's cells
// (cells_before/after), the pass recorder and the views; not recorded, its
// trace line marked dropped (draw.rs's `dropped`). The helpers are
// draw_diag.h's; what they ask of modules not ported goes through
// DrawHooks.
#pragma once

#include <algorithm>
#include <array>
#include <format>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>

#include "larp/gpu/draw.h"
#include "larp/gpu/draw_diag.h"

namespace larp::gpu::draw {

// indirect.rs's PART: the most groups the host runs in one dimension.
inline constexpr u32 kPart = 65'535;
// indirect.rs's SPLIT and PART_BYTES: the parts a clamped dispatch record
// goes out in, and the bytes of one part's record.
inline constexpr u32 kSplit = 2;
inline constexpr u64 kPartBytes = 12;
// The most groups of a mesh dispatch (D3D12's limit).
inline constexpr u32 kMeshMost = 65'535;

// State::program_text: the kind and the bound pipeline's name (its
// programs'), or the kind alone with no host pipeline.
// `a`: host_pipeline. `st`: pipeline.
template <class A, class St>
[[nodiscard]] std::string program_text_by(A& a, const St& st, std::string_view kind) {
  if (const auto* p = a.host_pipeline(st.pipeline)) return std::format("{} {}", kind, p->name);
  return std::string(kind);
}

// HostList::note_program(|| self.program_text(kind)): the text is made only
// where the list asks for it.
template <class A, class St>
void note_program_by(A& a, const St& st, const HostList* list, std::string_view kind) {
  a.note_program(list, [&] { return program_text_by(a, st, kind); });
}

// State::queried: with the title's queries open on the list, the draw (run
// or not) counted by them. `a`: queries_open, query_drawn.
template <class A, class St>
void queried_by(A& a, [[maybe_unused]] const St& st, const HostList* list, bool ran) {
  if (!a.queries_open(list)) return;
  a.query_drawn(list, ran);
}

// The diagnostics' asks of dispatch_by, dispatch_mesh_by, draw_by and
// draw_indexed_by doing nothing: a base for stand-ins that do not look at
// them.
struct DrawDiagNone {
  using Token = int;
  template <class... T>
  void note_drop(T&&...) const {}
  template <class... T>
  void note_why_of(T&&...) const {}
  template <class... T>
  void list_dropped_roots(T&&...) const {}
  template <class... T>
  void note_dispatch_x(T&&...) const {}
  template <class... T>
  void note_op(T&&...) const {}
  template <class... T>
  std::string op_text(T&&...) const {
    return {};
  }
  template <class... T>
  void trace(T&&...) const {}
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
  template <class... T>
  void mark_dropped(T&&...) const {}
};

// State::dispatch. `a`: is_skipped, dropped, is_builder, once_builder,
// host_pipeline, once_no_pipeline, once_graphics, bind, groups_of,
// note_program, group_base, compute_root_constant, dispatch, dispatched;
// with diagnostics note_drop, note_why_of, list_dropped_roots,
// note_dispatch_x, note_op, op_text, record_before (and the type Token),
// passrec_after, note_views. `st`: pipeline, sent.
template <class A, class St>
void dispatch_by(A& a, St& st, const HostList* list, u32 x, u32 y, u32 z, bool threads) {
  const bool diag = diagnostics();
  if (a.is_skipped(st.pipeline)) {
    a.dropped();
    if (diag) a.note_drop(st.pipeline);
    return;
  }
  // The console's structure builder never runs: reached only with its calls
  // not hooked.
  if (a.is_builder(st.pipeline)) {
    a.dropped();
    a.once_builder();
    if (diag) {
      a.note_why_of(st.pipeline,
                    std::string("a stage of the console's ray-tracing structure builder, which never runs"));
    }
    return;
  }
  const auto* p = a.host_pipeline(st.pipeline);
  if (p == nullptr) {
    a.once_no_pipeline(st.pipeline);
    a.dropped();
    if (diag) {
      a.note_drop(st.pipeline);
      a.list_dropped_roots(st, std::array<u32, 3>{x, y, z});
    }
    return;
  }
  if (!p->compute) {
    a.once_graphics();
    return;
  }
  if (!a.bind(st, list, *p, true)) {
    a.dropped();
    return;
  }
  const std::array<u32, 3> asked{x, y, z};
  const std::array<u32, 3> groups = threads ? a.groups_of(*p, asked) : asked;
  x = groups[0];
  y = groups[1];
  z = groups[2];
  // (The products wrap, as the Rust's release build.)
  const auto all = [](const std::array<u32, 3>& n) { return u64{n[0]} * u64{n[1]} * u64{n[2]}; };
  if (diag && threads) a.note_dispatch_x(all(asked), all(groups));
  typename A::Token recorded{};
  if (diag) {
    a.note_op(list, [&] { return a.op_text(st, std::format("dispatch {}x{}x{}", x, y, z), true); });
    recorded = a.record_before(st, list, true, [&] { return std::format("dispatch {}x{}x{}", x, y, z); });
  } else {
    note_program_by(a, st, list, "dispatch");
  }
  const std::optional<std::pair<u32, u32>> at = a.group_base(*p);
  if (at && x > kPart) {
    // More than the host runs in one dimension: in parts.
    const auto [param, dword] = *at;
    u32 base = 0;
    while (base < x) {
      a.compute_root_constant(list, param, base, dword);
      a.dispatch(list, std::min(x - base, kPart), y, z);
      base += kPart;
    }
    a.compute_root_constant(list, param, 0, dword);
    st.sent.forget(true, param);
  } else {
    a.dispatch(list, x, y, z);
  }
  if (diag) {
    a.passrec_after(list, std::move(recorded));
    a.note_views(st, list, true, std::optional<std::optional<std::pair<u64, u64>>>());
  }
  a.dispatched();
}

// State::dispatch_mesh. `a`: once_mesh_cut, mesh_commands, note_program (and
// host_pipeline), dispatch_mesh, drawn, queries_open, query_drawn, dropped;
// with diagnostics trace, note_op, op_text, draw_bytes, cells_before,
// record_before (and the type Token), passrec_after, cells_after,
// note_views, mark_dropped. `st`: masked_out, prepare_for, pipeline.
template <class A, class St>
void dispatch_mesh_by(A& a, St& st, const HostList* list, u32 x) {
  if (st.masked_out()) return;
  // More than 65,535 groups in a dimension is undefined on the host: cut to
  // that, said once.
  if (x > kMeshMost) {
    a.once_mesh_cut(x);
    x = kMeshMost;
  }
  const bool diag = diagnostics();
  if (diag) a.trace(st, std::string_view("mesh"), x, u32{0});
  bool ran = st.prepare_for(list, false, true);
  if (ran) {
    const auto l6 = a.mesh_commands(list);
    if (l6) {
      std::optional<Cells> cells;
      typename A::Token recorded{};
      if (diag) {
        a.note_op(list, [&] { return a.op_text(st, std::format("mesh {}", x), false); });
        a.draw_bytes(st, list, std::nullopt);
        cells = a.cells_before(st, list);
        recorded = a.record_before(st, list, false, [&] { return std::format("mesh {}", x); });
      } else {
        note_program_by(a, st, list, "mesh");
      }
      a.dispatch_mesh(*l6, x, 1, 1);
      if (diag) {
        a.passrec_after(list, std::move(recorded));
        a.cells_after(st, list, cells);
        a.note_views(st, list, false, std::optional<std::optional<std::pair<u64, u64>>>());
      }
      a.drawn();
    } else {
      ran = false;
    }
  }
  queried_by(a, st, list, ran);
  if (!ran) {
    a.dropped();
    if (diag) a.mark_dropped(st.pipeline);
  }
}

// With the layer's modules (draw_dispatch.cpp).
void dispatch(State& state, const HostList* list, u32 x, u32 y, u32 z, bool threads);
void dispatch_mesh(State& state, const HostList* list, u32 x);
[[nodiscard]] std::string program_text(const State& state, std::string_view kind);
void queried(const State& state, const HostList* list, bool ran);

// The diagnostics' asks of dispatch_by through draw_indexed_by with the
// layer's modules: draw_diag.h's helpers, and DrawHooks for pipeline.rs's
// note_drop and note_why_of, list.rs's note_dispatch_x, HostList::note_op
// (not wired: note_program with the line) and State::op_text (not wired:
// program_text). For draw_dispatch.cpp and draw_draw.cpp.
struct DrawDiagCalls {
  using Token = PassToken;
  static void note_drop(usize p) {
    if (const auto f = draw_hooks().pipeline_note_drop) f(reinterpret_cast<object::This>(p));
  }
  static void note_why_of(usize p, std::string why) {
    if (const auto f = draw_hooks().pipeline_note_why_of) f(reinterpret_cast<object::This>(p), std::move(why));
  }
  static void list_dropped_roots(const State& st, std::array<u32, 3> groups) { draw::list_dropped_roots(st, groups); }
  static void note_dispatch_x(u64 threads, u64 groups) {
    if (const auto f = draw_hooks().list_note_dispatch_x) f(threads, groups);
  }
  template <class F>
  static void note_op(const HostList* list, F&& line) {
    const DrawHooks& h = draw_hooks();
    if (h.host_list_note_op != nullptr) {
      h.host_list_note_op(list, std::function<std::string()>(std::forward<F>(line)));
      return;
    }
    if (h.host_list_note_program == nullptr) return;
    using Fn = std::remove_reference_t<F>;
    h.host_list_note_program(list, [](const void* c) -> std::string { return (*static_cast<const Fn*>(c))(); }, &line);
  }
  static std::string op_text(const State& st, std::string kind, bool compute) {
    if (const auto f = draw_hooks().op_text) return f(st, std::move(kind), compute);
    return program_text(st, kind);
  }
  static void trace(const State& st, std::string_view kind, u32 count, u32 first) {
    draw::trace(st, kind, count, first);
  }
  static void draw_bytes(const State& st, const HostList* list, std::optional<ByteView> arguments) {
    draw::draw_bytes(st, list, std::move(arguments));
  }
  static std::optional<Cells> cells_before(const State& st, const HostList* list) {
    return draw::cells_before(st, list);
  }
  template <class F>
  static PassToken record_before(const State& st, const HostList* list, bool compute, F&& what) {
    return draw::record_before(st, list, compute, std::function<std::string()>(std::forward<F>(what)));
  }
  static void passrec_after(const HostList* list, PassToken token) { draw::passrec_after(list, std::move(token)); }
  static void cells_after(const State& st, const HostList* list, std::optional<Cells> cells) {
    draw::cells_after(st, list, cells);
  }
  static void note_views(State& st, const HostList* list, bool compute,
                         std::optional<std::optional<std::pair<u64, u64>>> indirect) {
    draw::note_views(st, list, compute, indirect);
  }
  static void mark_dropped(usize p) { draw::mark_dropped(p); }
};

}  // namespace larp::gpu::draw
