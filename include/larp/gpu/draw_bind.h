// draw.rs's State::bind (gpu-draw-8b): a draw's or dispatch's pipeline made
// ready and bound on a host list. The view heaps set (when the title's are
// not the host list's), the root signature and the pipeline set where they
// changed (the list keeps them); then for each stage: its ray-tracing
// structures asked for, its tables read through lists (table_lists) or its
// sampler tables (sampler_tables), title memory by address made ready, its
// user-data dwords sent as root constants, its root views bound (the host's
// own: the directory of title memory, the top levels of its structure views,
// the table lists' view, the heap's strides and shifts; the title's: a
// constant view in a block the list handed out or in a host copy, a root SRV
// at a host address or zeros), its root UAVs bound (the host's own: the
// positions' pool or a top level's instance array, the comparison counters,
// the fault notes; the title's: root_uav). False: the draw is dropped.
//
// bind_by is a template over what it asks (`A`), the state (`St`) and the
// pipeline (`P`), so the refdiff runs the same code with stand-ins;
// draw_bind.cpp instantiates it with the layer's modules, and `bind` is what
// DrawHooks::bind is filled with (draw_win.cpp's install_defaults).
//
// What only the Rust's `diagnostics` feature builds (watch_picks,
// heapfeed::Binding, bvh::walker_bound, nullviews' begin/end/clear/root_made,
// drawstat's LIST_NONE, CastUse's reads and formatviews::both_ways) is built
// always and kept when bind_diagnostics() (LARP_DIAGNOSTICS builds, or as the
// tests set it): bind_by asks it of a second stand-in (`D`, none by default:
// NoBindDiag), which draw_bind.cpp fills with the layer's modules and, for
// those not ported yet (pickwatch, descriptor/host.rs's pick keys, heapfeed's
// Binding, bvh, nullviews, drawstat, formatviews' diagnostics), BindDiagHooks.
#pragma once

#include <algorithm>
#include <array>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

#include "larp/gpu/descriptor.h"
#include "larp/gpu/draw.h"
#include "larp/gpu/host_shader.h"

namespace larp::gpu::draw {

// ---- Diagnostics ----

// Whether bind's diagnostics are kept (LARP_DIAGNOSTICS builds, or as the
// tests set it): what the Rust builds only with its `diagnostics` feature.
[[nodiscard]] bool bind_diagnostics() noexcept;
namespace detail {
// Tests and refdiff: keep them or not (none: LARP_DIAGNOSTICS decides).
void set_bind_diagnostics(std::optional<bool> on) noexcept;
}  // namespace detail

// pickwatch.rs's Named (a view as the frame's listing names it: root
// parameter and dword) and Watch (LARP_WATCH_PICKS parsed: the program, a
// prefix of its hash; the user data whose value is the byte offset of the
// table of slot indices in the heap view; the heap view; the byte offsets of
// the indices in the table; a constant or buffer view and the byte in it of
// four floats). The shapes of pickwatch::Named and pickwatch::Watch.
struct PickNamed {
  u8 slot = 0;
  u32 dword = 0;
};
struct PickWatch {
  std::string hash;
  u32 user = 0;
  PickNamed heap_view{};
  std::vector<u32> offsets;
  std::optional<std::pair<PickNamed, u32>> constants;
};
// descriptor/host.rs's HostHeap::pick_key: what describe_pick says of a
// title slot as numbers to tell a change by (the view the host slot was made
// from, the resource it holds, the view the title's slot holds now, its
// texture's state). The shape of HostHeap::PickKey.
struct PickKey {
  u64 made = 0;
  usize kept = 0;
  u64 title = 0;
  u8 ready = 0;
  friend constexpr bool operator==(const PickKey&, const PickKey&) = default;
};

// descriptor/host.rs's drawstat::LIST_NONE: stage binds that read none of
// their tables through lists (drawstat::kListNone).
inline constexpr usize kDrawstatListNone = 21;

// What bind's diagnostics ask of modules not ported yet. Null: not there
// (nothing watched, said or counted).
struct BindDiagHooks {
  // pickwatch.rs: wanted() (the switch, if set and it reads as one), peek
  // (title memory at `at` into `into`; false: not readable), pick_changed,
  // say_pick and floats.
  const PickWatch* (*pickwatch_wanted)() = nullptr;
  bool (*pickwatch_peek)(u64 at, std::span<u8> into) = nullptr;
  bool (*pickwatch_pick_changed)(u64 table, u32 offset, u32 slot, const PickKey& key) = nullptr;
  void (*pickwatch_say_pick)(std::string_view program, u64 table, u32 offset, u32 slot,
                             std::string_view holds) = nullptr;
  void (*pickwatch_floats)(std::string_view program, u64 table, std::array<f32, 4> values) = nullptr;
  // descriptor/host.rs's HostHeap::pick_key and describe_pick of title slot
  // `index` (`handle`: the title's slot). Null: zeros, "".
  PickKey (*host_heap_pick_key)(const descriptor::host::HostHeap& host, u32 index, std::optional<u64> handle) = nullptr;
  std::string (*host_heap_describe_pick)(const descriptor::host::HostHeap& host, u32 index,
                                         std::optional<u64> handle) = nullptr;
  // heapfeed.rs's Binding::stage(stage, hash) and the end of that Binding
  // (the program set before it back).
  void (*heapfeed_binding_stage)(std::string_view stage, std::string_view hash) = nullptr;
  void (*heapfeed_binding_end)() = nullptr;
  // bvh.rs's walker_bound(hash).
  void (*bvh_walker_bound)(std::string_view hash) = nullptr;
  // nullviews.rs's begin, end(stage, hash), clear and root_made(stage, hash).
  void (*nullviews_begin)() = nullptr;
  void (*nullviews_end)(std::string_view stage, std::string_view hash) = nullptr;
  void (*nullviews_clear)() = nullptr;
  void (*nullviews_root_made)(std::string_view stage, std::string_view hash) = nullptr;
  // descriptor/host.rs's drawstat::add(what, n).
  void (*drawstat_add)(usize what, u64 n) = nullptr;
  // formatviews.rs's both_ways(name).
  void (*formatviews_both_ways)(std::string_view name) = nullptr;
};
void set_bind_diag_hooks(const BindDiagHooks& hooks) noexcept;
[[nodiscard]] const BindDiagHooks& bind_diag_hooks() noexcept;

// bind_by's diagnostics when there are none (the default `D`).
struct NoBindDiag {
  static bool on() noexcept { return false; }
  static void cast_use_keep() noexcept {}
  template <class St, class P>
  static void watch_picks(const St&, const P&, bool) noexcept {}
  template <class S>
  static int fed_stage(bool, const S&) noexcept {
    return 0;
  }
  static void walker_bound(const std::string&) noexcept {}
  static void nullviews_begin() noexcept {}
  template <class S>
  static void nullviews_end(const S&) noexcept {}
  static void nullviews_clear() noexcept {}
  template <class S>
  static void nullviews_root_made(const S&) noexcept {}
  static void drawstat_add(usize, u64) noexcept {}
  static bool cast_use_both() noexcept { return false; }
  static void both_ways(const std::string&) noexcept {}
};

// With the layer's modules and BindDiagHooks (draw_bind.cpp): what `bind`
// asks. `on`: bind_diagnostics() when made.
class BindDiag {
 public:
  using Host = const descriptor::host::HostHeap*;
  // The end of a stage's heapfeed::Binding, when it is dropped.
  class Fed {
   public:
    explicit Fed(bool on) noexcept : on_(on) {}
    Fed(const Fed&) = delete;
    Fed& operator=(const Fed&) = delete;
    ~Fed();

   private:
    bool on_;
  };

  BindDiag() noexcept;
  [[nodiscard]] bool on() const noexcept { return on_; }
  // CastUse keeps what it reads (its diagnostics) until it is cleared.
  static void cast_use_keep() noexcept;
  [[nodiscard]] static bool cast_use_both() noexcept;
  template <class St, class P>
  void watch_picks(const St& st, const P& p, bool compute);
  template <class S>
  [[nodiscard]] static Fed fed_stage(bool on, const S& stage) {
    if (on) heapfeed_stage(stage.shader->stage, stage.shader->hash);
    return Fed(on);
  }
  static void walker_bound(std::string_view hash);
  static void nullviews_begin();
  template <class S>
  static void nullviews_end(const S& stage) {
    nullviews_end_of(stage.shader->stage, stage.shader->hash);
  }
  static void nullviews_clear();
  template <class S>
  static void nullviews_root_made(const S& stage) {
    nullviews_root_made_of(stage.shader->stage, stage.shader->hash);
  }
  static void drawstat_add(usize what, u64 n);
  static void both_ways(std::string_view name);

  // watch_picks_by's asks.
  [[nodiscard]] static const PickWatch* pickwatch_wanted();
  [[nodiscard]] static std::optional<Host> pick_host(usize heap);
  [[nodiscard]] static std::optional<u64> heap_handle(usize heap, u32 index);
  [[nodiscard]] static std::optional<descriptor::View> view(u64 handle);
  [[nodiscard]] static std::optional<std::pair<u64, u64>> buffer_range(const descriptor::View& view);
  [[nodiscard]] static std::optional<u32> peek_u32(u64 at);
  [[nodiscard]] static std::optional<std::array<f32, 4>> peek_floats(u64 at);
  [[nodiscard]] static PickKey pick_key(Host host, u32 index, std::optional<u64> handle);
  [[nodiscard]] static bool pick_changed(u64 table, u32 offset, u32 slot, const PickKey& key);
  [[nodiscard]] static std::string describe_pick(Host host, u32 index, std::optional<u64> handle);
  static void say_pick(std::string_view program, u64 table, u32 offset, u32 slot, std::string_view holds);
  static void floats(std::string_view program, u64 table, std::array<f32, 4> values);

 private:
  static void heapfeed_stage(std::string_view stage, std::string_view hash);
  static void nullviews_end_of(std::string_view stage, std::string_view hash);
  static void nullviews_root_made_of(std::string_view stage, std::string_view hash);
  bool on_;
};

// emit/shader.rs's root SRVs of the view heap's element strides and of its
// raw views' shifts.
inline constexpr u8 kSlotStrides = 255;
inline constexpr u8 kSlotShifts = 253;
// rt.rs: the root UAV of the positions' pool (a replacement that declares
// positions) and the first of the top levels' instance arrays, one beside
// each structure view.
inline constexpr u8 kSlotPool = 254;
inline constexpr u8 kSlotInstances = kSlotRtas;

// rt.rs's instances_view: the structure view whose instance array root UAV
// `slot` is.
[[nodiscard]] constexpr std::optional<usize> instances_view(u8 slot) noexcept {
  if (slot < kSlotInstances) return std::nullopt;
  const u8 k = static_cast<u8>(slot - kSlotInstances);
  if (k < kRtasViews) return usize{k};
  return std::nullopt;
}
// rt.rs's is_positions_slot: root UAV `slot` is one of the positions'.
[[nodiscard]] constexpr bool is_positions_slot(u8 slot) noexcept {
  return slot == kSlotPool || instances_view(slot).has_value();
}
// A user-data dword's root that is the host's own (the Rust's RootType::Other).
[[nodiscard]] constexpr bool root_other(shader::RootType root) noexcept {
  using shader::RootType;
  return root != RootType::Constants && root != RootType::Descriptor && root != RootType::Table &&
         root != RootType::ImmediateSampler && root != RootType::ResourceHeap && root != RootType::SamplerHeap;
}

// draw.rs's State::watch_picks (diagnostics, LARP_WATCH_PICKS): for a stage
// of `p` that is the watched program, the slots it picks by the indices in its
// table, each with what the host heap holds there now, and the four floats of
// its constants. `d`: pickwatch_wanted, pick_host, view, peek_u32,
// heap_handle, pick_key, pick_changed, describe_pick, say_pick, buffer_range,
// peek_floats, floats. `st`: heaps, roots_ref, host_word, user_value.
template <class D, class St, class P>
void watch_picks_by(D& d, const St& st, const P& p, bool compute) {
  const PickWatch* w = d.pickwatch_wanted();
  if (w == nullptr) return;
  if (st.heaps[0] == 0) return;
  const usize heap = st.heaps[0];
  const auto host = d.pick_host(heap);
  if (!host) return;
  // The view the listing names `s<slot>+<dword>`.
  const auto named = [&](const PickNamed& n) -> std::optional<descriptor::View> {
    const auto& roots = st.roots_ref(compute);
    if (n.slot >= roots.size()) return std::nullopt;
    const auto* table = std::get_if<RootTable>(&roots[n.slot]);
    if (table == nullptr) return std::nullopt;
    return d.view(table->handle + u64{n.dword} * 4);
  };
  for (const auto& stage : p.stages) {
    const std::string& program = stage.shader->hash;
    if (!program.starts_with(w->hash)) continue;
    const auto& t = stage.translated();
    const auto& users = t.host.user_data;
    const auto u = std::find_if(users.begin(), users.end(), [&](const auto& v) { return v.index == w->user; });
    if (u == users.end()) continue;
    u32 offset = 0;
    if (root_other(u->root)) {
      offset = st.host_word(compute, static_cast<u32>(u->root), u->slot, u->dword, nullptr);
    } else {
      offset = st.user_value(compute, u->slot, u->root, u->dword);
    }
    const std::optional<descriptor::View> heap_view = named(w->heap_view);
    const auto* placed = heap_view ? std::get_if<descriptor::Placed>(&*heap_view) : nullptr;
    if (placed == nullptr) continue;
    const u64 table = (u64{placed->desc[10]} | u64{placed->desc[11]} << 32) + u64{offset};
    for (const u32 at : w->offsets) {
      const std::optional<u32> slot = d.peek_u32(table + u64{at});
      if (!slot) continue;
      const std::optional<u64> handle = d.heap_handle(heap, *slot);
      const PickKey key = d.pick_key(*host, *slot, handle);
      if (d.pick_changed(table, at, *slot, key)) {
        const std::string holds = d.describe_pick(*host, *slot, handle);
        d.say_pick(program, table, at, *slot, holds);
      }
    }
    // The floats' view: constants, or a buffer view (the glass reads them
    // from the first record of a buffer view of its draw).
    std::optional<u64> floats_at;
    if (w->constants) {
      const auto& [view, byte] = *w->constants;
      if (const std::optional<descriptor::View> v = named(view)) {
        std::optional<u64> address;
        if (const auto* constant = std::get_if<descriptor::Constant>(&*v)) {
          address = constant->address;
        } else if (const auto range = d.buffer_range(*v)) {
          address = range->first;
        }
        if (address) floats_at = *address + u64{byte};
      }
    }
    if (floats_at) {
      if (const std::optional<std::array<f32, 4>> values = d.peek_floats(*floats_at)) {
        d.floats(program, table, *values);
      }
    }
  }
}

template <class St, class P>
void BindDiag::watch_picks(const St& st, const P& p, bool compute) {
  watch_picks_by(*this, st, p, compute);
}

// State::bind_root_if_changed's root and the pipeline by their host object.
// `a`: memo_scope, pass_state_left, draws_by_pipeline, mark, pipeline_name,
// id, cast_use_clear, heap_host, keep, descriptor_heaps, root_signature,
// pipeline_state, used_pipeline, walks_bound, heap_structures, walks_unbuilt,
// set_stores, table_lists, sampler_tables, once_lists, once_memory,
// view_bias, rt_structure, heap_buffers, once_strides, view_shifts,
// once_shifts, once_unset_read, root_srv_at, root_srv, root_view, rt_pool,
// once_positions, rt_counters, once_unset_write, root_uav. `st`: heaps,
// host_heaps, host_roots, host_pipeline, targets_key, scratch, sent,
// set_again, targets_name, bind_root_if_changed, memory_ready, host_word,
// user_value, structure_view_address, roots_ref, upload_view. `d`: the
// diagnostics (kept when d.on()): cast_use_keep, watch_picks, fed_stage,
// walker_bound, nullviews_begin, drawstat_add, nullviews_end,
// nullviews_clear, nullviews_root_made, cast_use_both, both_ways.
template <class A, class St, class P, class D = NoBindDiag>
[[nodiscard]] bool bind_by(A& a, St& st, const HostList* list, const P& p, bool compute, D&& d = D{}) {
  const bool diag = d.on();
  // Thread-local weak shadow lookups scoped to this list while it binds.
  [[maybe_unused]] auto memo = a.memo_scope(list);
  // The pass that gave a depth plane what shaders wrote to its twin left
  // the list with state of its own.
  if (a.pass_state_left(list)) st.set_again(list);
  if (compute || a.draws_by_pipeline()) {
    a.mark(list, static_cast<u64>(a.id(p.pso)), [&] { return a.pipeline_name(p); });
  } else {
    a.mark(list, st.targets_key | 2, [&] { return st.targets_name(); });
  }
  a.cast_use_clear();
  if (diag) {
    d.cast_use_keep();
    d.watch_picks(st, p, compute);
  }
  // Heaps first: a root signature with directly indexed heaps must be set
  // after them.
  if (st.host_heaps != st.heaps) {
    using Heap = typename A::Heap;
    std::array<Heap, 2> heaps{};
    usize n = 0;
    for (const usize h : st.heaps) {
      if (h == 0) continue;
      const std::optional<Heap> host = a.heap_host(h);
      if (!host) continue;
      a.keep(list, *host);
      if (n < heaps.size()) {
        heaps[n] = *host;
        ++n;
      }
    }
    a.descriptor_heaps(list, std::span<const Heap>(heaps.data(), n));
    st.host_heaps = st.heaps;
    st.host_roots = {};
  }
  const usize root = a.id(p.root);
  st.bind_root_if_changed(compute, root, [&] { a.root_signature(list, compute, p.root); });
  // By host object: a title pipeline released and another made at its
  // address is another host pipeline (the list keeps the old one).
  if (st.host_pipeline != a.id(p.pso)) {
    a.pipeline_state(list, p.pso);
    st.host_pipeline = a.id(p.pso);
    a.used_pipeline(list, p.name);
    // The title may release the pipeline before it submits the list.
    a.keep(list, p.pso);
    a.keep(list, p.root);
  }
  for (const auto& stage : p.stages) {
    const auto& t = stage.translated();
    const auto& plan = stage.plan;
    const std::string& hash = stage.shader->hash;
    // Diagnostics, with the fed heap's check: what the stage's roots and
    // tables ask of the fed heap is this program's.
    [[maybe_unused]] const auto fed = d.fed_stage(diag, stage);
    if (diag && (plan.memory || plan.structures)) d.walker_bound(hash);
    if (stage.walks_listed) a.walks_bound(hash);
    // Structures it picks from the view heap: kept for the list, or the
    // dispatch is dropped before the host side is ready.
    if (stage.heap_structures && !a.heap_structures(list, hash)) return false;
    // A program that reads title memory by address and traces no host
    // structure walks the console's structures, which nothing builds.
    if (plan.memory && !plan.structures) a.walks_unbuilt(hash);
    a.set_stores(t.stores);
    if (diag) d.nullviews_begin();
    // A stage that reads a view descriptor through a table reads its view
    // tables through lists (t<kSlotTables>).
    std::vector<std::pair<u8, u32>> made = std::move(st.scratch.made);
    st.scratch.made.clear();
    made.clear();
    std::optional<u64> list_view;
    if (plan.lists) {
      list_view = a.table_lists(st, list, t, plan, compute, made);
      if (!list_view) {
        made.clear();
        made.emplace_back(u8{0}, ~u32{0});
      }
    } else {
      if (diag && !plan.table_used.empty()) d.drawstat_add(kDrawstatListNone, 1);
      a.sampler_tables(st, list, plan.table_used, compute);
    }
    if (diag) d.nullviews_end(stage);
    a.set_stores(true);
    if (std::any_of(made.begin(), made.end(), [](const std::pair<u8, u32>& m) { return m.second == ~u32{0}; })) {
      a.once_lists();
      return false;
    }
    // What the shader stores through root views and raw addresses is copied
    // back into title memory afterwards.
    const bool writes = t.stores;
    // Title memory by address: what the shader finds it by.
    std::optional<MemoryReady> memory;
    if (plan.memory) {
      // A shader that stores only through its views declares no copy of
      // title memory by address written.
      const bool by_address = writes && t.stores_by_address;
      memory = st.memory_ready(list, compute, by_address);
      if (!memory) {
        a.once_memory();
        return false;
      }
    }
    if (stage.user_data) {
      const auto [param, dwords] = *stage.user_data;
      std::vector<u32> values = std::move(st.scratch.values);
      st.scratch.values.clear();
      values.clear();
      values.resize(dwords, 0);
      for (const auto& u : t.host.user_data) {
        if (u.root == static_cast<shader::RootType>(kUserViewBias)) {
          values.at(u.index) = a.view_bias(st, compute, u.slot);
          continue;
        }
        if (root_other(u.root)) {
          values.at(u.index) =
              st.host_word(compute, static_cast<u32>(u.root), u.slot, u.dword, memory ? &*memory : nullptr);
          continue;
        }
        const auto listed = std::find_if(made.begin(), made.end(), [&](const std::pair<u8, u32>& m) {
          return m.first == u.slot && u.root == shader::RootType::Table;
        });
        u32 value = 0;
        if (listed != made.end()) {
          value = listed->second;
        } else {
          value = st.user_value(compute, u.slot, u.root, u.dword);
        }
        values.at(u.index) = value;
      }
      st.sent.constants(list, compute, param, values);
      st.scratch.values = std::move(values);
    }
    st.scratch.made = std::move(made);
    // The instance arrays of the top levels bound to the structure views.
    std::array<std::optional<u64>, kRtasViews> arrays{};
    for (const bool srv : {false, true}) {
      const auto& views = srv ? stage.root_srvs : stage.root_cbvs;
      for (const auto& [slot, param] : views) {
        if (srv && slot == kSlotMemory) {
          // Ours: the directory of title memory by address.
          if (memory) st.sent.set(list, compute, param, Arg::Srv, memory->directory);
          continue;
        }
        if (srv && is_rtas_slot(slot)) {
          // Ours: the host top level of the structure view the shader's
          // query traces.
          const u32 k = static_cast<u32>(slot - kSlotRtas);
          std::optional<u64> title;
          if (const auto& user = plan.structure_user[k]) {
            title = st.structure_view_address(compute, user->first, user->second);
          }
          const std::optional<std::pair<u64, u64>> top = a.rt_structure(list, title, hash, k);
          if (!top) return false;
          arrays[k] = top->second;
          st.sent.set(list, compute, param, Arg::Srv, top->first);
          continue;
        }
        if (srv && slot == kSlotTables) {
          // Ours: the stage's table lists, a one-view table of the scratch
          // chunk that holds them.
          if (list_view) st.sent.set(list, compute, param, Arg::Table, *list_view);
          continue;
        }
        if (srv && slot == kSlotStrides) {
          // Ours: the shader picks buffers from the view heap by an index
          // it computes.
          if (const std::optional<u64> gpu = a.heap_buffers(st, list)) {
            st.sent.set(list, compute, param, Arg::Srv, *gpu);
          } else {
            a.once_strides();
          }
          continue;
        }
        if (srv && slot == kSlotShifts) {
          // Ours: the bytes each raw buffer view of the bound view heap
          // begins before the title's view.
          if (const std::optional<u64> gpu = a.view_shifts(st, list)) {
            st.sent.set(list, compute, param, Arg::Srv, *gpu);
          } else {
            a.once_shifts();
          }
          continue;
        }
        const auto& roots = st.roots_ref(compute);
        const RootView* view = slot < roots.size() ? std::get_if<RootView>(&roots[slot]) : nullptr;
        if (view == nullptr) {
          a.once_unset_read(slot);
          // A root view left unset is undefined: zeros.
          if (srv && !a.root_srv_at(st, list, std::nullopt, param, compute)) return false;
          continue;
        }
        const u64 address = view->address;
        const u64 size = view->size;
        if (srv) {
          if (diag) d.nullviews_clear();
          // The shader adds the bytes a raw view begins early by.
          const std::optional<u64> gpu = a.root_srv(st, list, address, size, plan.is_biased(slot));
          if (!a.root_srv_at(st, list, gpu, param, compute)) return false;
          if (diag) d.nullviews_root_made(stage);
          continue;
        }
        // A constant buffer view inside a block the list handed out: the
        // block's bytes (on 256 bytes of it only).
        std::optional<u64> gpu;
        if (const auto block = st.upload_view(list, address)) {
          const u64 at = std::get<2>(*block);
          if (at % 256 == 0) gpu = at;
        }
        if (!gpu) gpu = a.root_view(st, list, address, size);
        if (!gpu) continue;
        st.sent.set(list, compute, param, Arg::Cbv, *gpu);
      }
    }
    for (const auto& [slot, param] : stage.root_uavs) {
      if (is_positions_slot(slot)) {
        // Ours: the positions' pool, or the instance array of the top level
        // bound to structure view k.
        std::optional<u64> gpu;
        if (const std::optional<usize> k = instances_view(slot)) {
          gpu = arrays[*k];
        } else {
          gpu = a.rt_pool();
        }
        if (!gpu) {
          a.once_positions(slot);
          return false;
        }
        st.sent.set(list, compute, param, Arg::Uav, *gpu);
        continue;
      }
      if (slot == kSlotRtCounts) {
        // Ours: comparison mode's counters.
        const std::optional<u64> gpu = a.rt_counters();
        if (!gpu) return false;
        st.sent.set(list, compute, param, Arg::Uav, *gpu);
        continue;
      }
      if (slot == kSlotFaults) {
        // Ours: where shaders note the pages they found empty.
        if (memory) st.sent.set(list, compute, param, Arg::Uav, memory->faults);
        continue;
      }
      std::optional<u64> address;
      const auto& roots = st.roots_ref(compute);
      if (slot < roots.size()) {
        if (const auto* view = std::get_if<RootView>(&roots[slot])) address = view->address;
      }
      if (!address) a.once_unset_write(slot);
      if (diag) d.nullviews_clear();
      if (!a.root_uav(st, list, address, param, compute, writes)) return false;
      if (diag) d.nullviews_root_made(stage);
    }
  }
  if (diag && d.cast_use_both()) d.both_ways(p.name);
  return true;
}

// With the layer's modules (draw_bind.cpp): what DrawHooks::bind is filled
// with.
[[nodiscard]] bool bind(State& state, const HostList* list, const pipeline::HostPipeline& p, bool compute);

}  // namespace larp::gpu::draw
