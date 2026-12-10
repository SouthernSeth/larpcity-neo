// draw.rs's diagnostics shared by its draws, dispatches and indirect
// executions (the Rust builds them only with its `diagnostics` feature):
// - note_views and view_keys: the unordered access views a command binds,
//   compared with those bound earlier in its host list (barriers.rs counts
//   an indirect execution's record by what orders it, and a view a command
//   that may store bound earlier with no barrier call between);
// - record_before and record_views: the pass recorder (passrec.rs) told of
//   an execution of the bound pipeline and the views its tables name;
// - cells_before and cells_after: the grid of pixels of a draw's first
//   target read before and after it, for the frame's cells file (capture.rs);
// - draw_bytes: with LARP_DUMP_DRAW_BYTES, the views a named program reads
//   (an indirect execution's record among them), read for the frame's bytes
//   file (capture.rs);
// - note_based and split_report: indirect dispatches of programs that take
//   their first group's number, executed as made (by why) or in parts (by
//   program), and the report's lines of them and of indirect.rs's
//   EXEMPT_ASKED.
//
// Here they are built always and kept when `diagnostics()`: in
// LARP_DIAGNOSTICS builds, or as the tests set it. Their callers check it.
// What they ask of modules not ported yet (capture, passrec, barriers'
// counts, indirect's EXEMPT_ASKED) and of draw.rs's own parts not ported yet
// (State::bytes_of) goes through DrawHooks' diagnostics entries, null meaning
// not there.
//
// The helpers run as templates over what they ask (`A`) and the state
// (`St`), so the refdiff runs the same code with stand-ins; draw_diag_win.cpp
// instantiates them with the layer's modules as the functions at the end,
// for draw_indirect.h now and for the draws' and dispatches' diagnostics
// later.
//
// Not here: draw.rs's report that calls split_report (window_report, with
// the quad and upload-view lines) and `trace`, the first draws' lines.
#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <format>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

#include "larp/gpu/draw.h"
#include "larp/gpu/indirect.h"
#include "larp/shader/emit/sites.h"
#include "larp/shader/native.h"

namespace larp::gpu::draw {

// Whether the diagnostics are kept.
[[nodiscard]] bool diagnostics() noexcept;

namespace detail {
// Tests and refdiff: keep the diagnostics or not (none: LARP_DIAGNOSTICS
// decides), and where their lines go (null: the log, at the Rust's level).
void set_diagnostics(std::optional<bool> on) noexcept;
void set_line_sink(void (*sink)(std::string_view line)) noexcept;
// draw.rs's CELLS_READ: the grid of pixels last read after a draw on this
// thread (the host list's address, the target, the grid's first slot); the
// next draw there takes it as its "before".
[[nodiscard]] std::tuple<usize, usize, u64>& cells_read() noexcept;
// note_based's counts: as made, by indirect::Bound; split, by program hash.
void note_based(std::optional<indirect::Bound> exempt, const std::string* split_hash);
// The tag record_check names a program by: the first eight characters of
// its hash read as hexadecimal (Rust's `u32::from_str_radix(hash.get(..8)?,
// 16)`: a leading '+' taken, none where the eighth byte does not end a
// character).
[[nodiscard]] std::optional<u32> hash_tag(std::string_view hash) noexcept;
}  // namespace detail

// The split lines: indirect dispatches of programs with a group base,
// executed as made or in parts, and the check of those executed as made
// (EXEMPT_ASKED), per frame over `frames`; the counts start again. Lines at
// Debug.
void split_report(f64 frames);

// note_based: an indirect dispatch of a program with a group base executed
// as made by its count's bound (`exempt`), or split (`split`, its pipeline;
// null: not).
template <class P>
void note_based_by(std::optional<indirect::Bound> exempt, const P* split) {
  if (split == nullptr) {
    detail::note_based(exempt, nullptr);
    return;
  }
  static const std::string unknown = "?";
  detail::note_based(exempt, split->stages.empty() ? &unknown : &split->stages.front().shader->hash);
}

// ---- cells_before / cells_after ----

// (the frame's last line of operations, the target, the grid before).
using Cells = std::tuple<u64, usize, u64>;

// State::cells_before: before a draw in a frame whose targets are dumped,
// the grid of pixels of its first target, read now or as the draw before it
// on this list left it, with the draw's line in the frame's operations.
// `a`: host_made, probe_cells, last_op. `st`: targets.
template <class A, class St>
[[nodiscard]] std::optional<Cells> cells_before_by(A& a, const St& st, const HostList* list) {
  if (st.targets.empty()) return std::nullopt;
  const usize target = st.targets.front();
  const auto texture = a.host_made(target);
  if (!texture) return std::nullopt;
  const auto [on, of, slot] = detail::cells_read();
  u64 before = slot;
  if (!(on == reinterpret_cast<usize>(list) && of == target)) {
    const std::optional<u64> probed = a.probe_cells(list, *texture);
    if (!probed) return std::nullopt;
    before = *probed;
  }
  return Cells{a.last_op(), target, before};
}

// State::cells_after: after the draw cells_before was called for, the grid
// read again and the two noted. `a`: host_made, probe_cells, cells_of_draw.
template <class A, class St>
void cells_after_by(A& a, [[maybe_unused]] const St& st, const HostList* list, std::optional<Cells> before) {
  detail::cells_read() = {0, 0, 0};
  if (!before) return;
  const auto [op, target, then] = *before;
  const auto texture = a.host_made(target);
  if (!texture) return;
  const std::optional<u64> after = a.probe_cells(list, *texture);
  if (!after) return;
  a.cells_of_draw(op, target, then, *after);
  detail::cells_read() = {reinterpret_cast<usize>(list), target, *after};
}

// ---- record_before / record_views ----

// State::record_views: the views the tables of `p`'s stages name, as the
// title's records have them now: each table's entries the stage names and
// those it picks by a root constant. `a`: view. `st`: roots_ref,
// user_value.
template <class A, class St, class P>
[[nodiscard]] std::vector<PassNamed> record_views_by(A& a, const St& st, const P& p, bool compute) {
  const auto& roots = st.roots_ref(compute);
  std::vector<PassNamed> out;
  for (const auto& stage : p.stages) {
    for (const auto& table_plan : stage.plan.tables) {
      if (table_plan.slot >= roots.size()) continue;
      const auto* table = std::get_if<RootTable>(&roots[table_plan.slot]);
      if (table == nullptr) continue;
      std::vector<u32> entries;
      for (usize k = 0; k < table_plan.named.size(); ++k) {
        if (table_plan.named[k]) entries.push_back(static_cast<u32>(k));
      }
      for (const auto& index : table_plan.indexed) {
        const u32 constant =
            st.user_value(compute, index.constant_slot, shader::RootType::Constants, index.constant_dword);
        // (u32 << shift as the Rust's release build: the shift masked.)
        entries.push_back((index.byte_offset + (constant << (index.shift & 31u))) / 32);
      }
      std::sort(entries.begin(), entries.end());
      entries.erase(std::unique(entries.begin(), entries.end()), entries.end());
      for (const u32 k : entries) {
        if (k >= kListMost) continue;
        if (auto view = a.view(table->handle + u64{k} * 32)) {
          out.push_back(PassNamed{stage.shader->stage, table_plan.slot, k, std::move(*view)});
        }
      }
    }
  }
  return out;
}

// State::record_before: with the pass recorder on, before an execution of
// the bound pipeline (`what`: the command as recorded), what it reads is
// recorded and what passrec's after copies of what it writes. `a`:
// passrec_on, host_pipeline, passrec_before (and record_views' asks), and
// the type Token. `st`: pipeline, targets, depth, depth_state.
template <class A, class St, class F>
[[nodiscard]] typename A::Token record_before_by(A& a, const St& st, const HostList* list, bool compute, F&& what) {
  if (!a.passrec_on()) return {};
  const auto* p = a.host_pipeline(st.pipeline);
  if (p == nullptr) return {};
  std::span<const usize> targets;
  std::optional<std::pair<usize, bool>> depth;
  if (!compute) {
    targets = st.targets;
    depth = std::pair<usize, bool>{st.depth, st.depth_state != kDepthRead};
  }
  return a.passrec_before(list, *p, std::function<std::string()>(std::forward<F>(what)),
                          std::function<std::vector<PassNamed>()>([&] { return record_views_by(a, st, *p, compute); }),
                          targets, depth);
}

// ---- note_views / view_keys ----

// State::view_keys: the unordered access views the bound pipeline's stages
// name, into `keys`: root views by the title's address and the size its
// setter stored (4 bytes when none), the first view of each table entry the
// program reads as unordered access (buffers by the range they view,
// textures by resource). Whether a stage may store. `a`: host_pipeline,
// view, buffer_range, buffer_bytes. `st`: pipeline, roots_ref.
template <class A, class St>
[[nodiscard]] bool view_keys_by(A& a, const St& st, bool compute, std::vector<ViewKey>& keys) {
  const auto* p = a.host_pipeline(st.pipeline);
  if (p == nullptr) return false;
  const auto& roots = st.roots_ref(compute);
  const auto add_sat = [](u64 x, u64 y) { return x > ~u64{0} - y ? ~u64{0} : x + y; };
  bool stores = false;
  for (const auto& stage : p->stages) {
    const auto& t = stage.translated();
    stores |= t.stores || t.stores_images;
    for (const auto& [slot, host] : stage.root_uavs) {
      if (slot >= ::larp::shader::emit::sites::kSlotRtas) continue;
      if (slot >= roots.size()) continue;
      if (const auto* v = std::get_if<RootView>(&roots[slot])) {
        keys.push_back(ViewKey::range(v->address, add_sat(v->address, std::max(v->size, u64{4}))));
      }
    }
    for (const auto& u : t.used) {
      if (u.root != shader::RootType::Table || u.kind != shader::ResourceType::Uav) continue;
      if (u.slot >= roots.size()) continue;
      const auto* table = std::get_if<RootTable>(&roots[u.slot]);
      if (table == nullptr) continue;
      const std::optional<descriptor::View> view = a.view(table->handle + u64{u.table_offset_dwords} * 4);
      if (!view) continue;
      if (const std::optional<std::pair<u64, u64>> range = a.buffer_range(*view)) {
        keys.push_back(ViewKey::range(range->first, add_sat(range->first, std::max(range->second, u64{1}))));
      } else if (const auto* un = std::get_if<descriptor::Unordered>(&*view)) {
        const std::optional<std::pair<u64, u64>> bytes = a.buffer_bytes(un->resource);
        if (bytes && !un->desc) {
          keys.push_back(ViewKey::range(bytes->first, add_sat(bytes->first, std::max(bytes->second, u64{1}))));
        } else {
          keys.push_back(ViewKey::texture(un->resource));
        }
      } else if (const auto* placed = std::get_if<descriptor::Placed>(&*view); placed != nullptr && placed->unordered) {
        keys.push_back(ViewKey::texture(static_cast<usize>(u64{placed->desc[10]} | u64{placed->desc[11]} << 32)));
      }
    }
  }
  return stores;
}

// State::note_views: a draw, dispatch or indirect execution was recorded
// into `list` (`compute`: with the compute roots). Its unordered access
// views are compared with those bound earlier in the host list:
// - `indirect`, an indirect execution of the title's record: none inside
//   when clamped, else the record's range; told to barriers' execution as
//   bound earlier in the list (and whether a title barrier ordering
//   execute-indirect stands after the last such bind), or bound nowhere
//   earlier in it;
// - whether a command that may store bound one of the views earlier in the
//   list with no barrier call since (barriers' unordered).
// `a`: epochs, list_id, execution, unordered (and view_keys' asks). `st`:
// uav_views (and view_keys').
template <class A, class St>
void note_views_by(A& a, St& st, const HostList* list, bool compute,
                   std::optional<std::optional<std::pair<u64, u64>>> indirect) {
  const auto [calls, ordering] = a.epochs(list);
  const u64 id = a.list_id(list);
  Views& views = st.uav_views;
  if (views.list != id) {
    views.bound.clear();
    views.indirect = false;
    views.list = id;
  }
  views.keys.clear();
  const bool stores = view_keys_by(a, st, compute, views.keys);
  if (indirect) {
    const bool first = !std::exchange(views.indirect, true);
    Execution e;
    if (!*indirect) {
      e.kind = Execution::Kind::Clamped;
    } else {
      const auto [at, len] = **indirect;
      const u64 end = at > ~u64{0} - std::max(len, u64{1}) ? ~u64{0} : at + std::max(len, u64{1});
      const ViewKey r = ViewKey::range(at, end);
      std::optional<u64> last;
      for (const ViewBound& b : views.bound) {
        if (b.key.meets(r) && (!last || b.ordering > *last)) last = b.ordering;
      }
      if (last) {
        e.kind = Execution::Kind::Bound;
        e.ordered = *last < ordering;
      } else {
        e.kind = Execution::Kind::Elsewhere;
      }
    }
    a.execution(e, first);
  }
  bool unordered = false;
  for (const ViewKey& k : views.keys) {
    for (const ViewBound& b : views.bound) {
      if (b.stored == calls && b.key.meets(k)) {
        unordered = true;
        break;
      }
    }
    if (unordered) break;
  }
  if (unordered) a.unordered(indirect.has_value());
  for (const ViewKey& k : views.keys) {
    auto it = std::find_if(views.bound.begin(), views.bound.end(), [&](const ViewBound& b) { return b.key == k; });
    if (it != views.bound.end()) {
      it->ordering = ordering;
      if (stores) it->stored = calls;
    } else {
      views.bound.push_back(ViewBound{k, ordering, stores ? std::optional<u64>(calls) : std::nullopt});
    }
  }
}

// ---- draw_bytes ----

// State::draw_bytes: with LARP_DUMP_DRAW_BYTES, in a frame whose targets are
// dumped, after the draw's line in the frame's operations and before the
// draw: for each stage whose hash the switch names, the views its program
// reads to capture's draw_bytes. `arguments`: an indirect execution's
// record, read with the first named stage. Of a dispatch only that is read.
// `a`: bytes_wanted, host_pipeline, last_op, bytes_of, capture_draw_bytes.
// `st`: pipeline.
template <class A, class St, class BV>
void draw_bytes_by(A& a, const St& st, const HostList* list, std::optional<BV> arguments) {
  const auto* wanted = a.bytes_wanted();
  if (wanted == nullptr) return;
  const auto* p = a.host_pipeline(st.pipeline);
  if (p == nullptr) return;
  // (The draw's line: the dump's own wait adds one.)
  const u64 op = a.last_op();
  for (const auto& stage : p->stages) {
    std::string hash = stage.shader->hash;
    for (char& c : hash) {
      if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    using Follow = typename std::remove_cvref_t<decltype(wanted->front().follows)>::value_type;
    std::vector<Follow> follows;
    bool named = false;
    for (const auto& w : *wanted) {
      if (!hash.starts_with(w.hash)) continue;
      named = true;
      follows.insert(follows.end(), w.follows.begin(), w.follows.end());
    }
    if (!named) continue;
    std::vector<std::string> notes;
    std::vector<BV> views;
    if (p->compute) {
      notes.emplace_back("a dispatch: only its arguments are read");
    } else {
      auto of = a.bytes_of(st, stage, std::span<const Follow>(follows));
      notes = std::move(of.first);
      views = std::move(of.second);
    }
    if (arguments) {
      views.insert(views.begin(), std::move(*arguments));
      arguments.reset();
    }
    a.capture_draw_bytes(list, op, stage.shader->hash, std::move(notes), std::move(views));
  }
}

// ---- With the layer's modules (draw_diag_win.cpp) ----
// Each does nothing (none: returns none) without diagnostics().

[[nodiscard]] std::optional<Cells> cells_before(const State& state, const HostList* list);
void cells_after(const State& state, const HostList* list, std::optional<Cells> before);
[[nodiscard]] PassToken record_before(const State& state, const HostList* list, bool compute,
                                      const std::function<std::string()>& what);
// passrec.rs's after (DrawHooks::passrec_after).
void passrec_after(const HostList* list, PassToken token);
void note_views(State& state, const HostList* list, bool compute,
                std::optional<std::optional<std::pair<u64, u64>>> indirect);
void draw_bytes(const State& state, const HostList* list, std::optional<ByteView> arguments);

}  // namespace larp::gpu::draw
