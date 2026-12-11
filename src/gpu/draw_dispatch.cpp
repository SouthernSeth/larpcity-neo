// draw.rs's State::dispatch and State::dispatch_mesh (gpu-draw-8c) with the
// layer's modules, and their diagnostics (DrawDiagCalls). See
// draw_dispatch.h.
#include "larp/gpu/draw_dispatch.h"

#include <atomic>
#include <format>
#include <mutex>
#include <optional>
#include <string>
#include <type_traits>

#include "larp/core/log.h"
#include "larp/gpu/draw_bind.h"
#include "larp/gpu/pipeline.h"

namespace larp::gpu::draw {

namespace {

constexpr const char* kModule = "larp_gpu::draw";

// The Rust's `once!`: said the first time only, per call site.
void warn_once(std::once_flag& flag, const std::string& text) {
  std::call_once(flag, [&] { log_text(Level::Warn, kModule, text); });
}

object::This as_this(usize p) noexcept { return reinterpret_cast<object::This>(p); }

// The asks of dispatch and dispatch_mesh: the layer's modules, and the hooks
// of the commands and of those not ported yet (host.rs's HostList, query.rs's
// recording half); with diagnostics, DrawDiagCalls.
struct DispatchReal : DrawDiagCalls {
  using Mesh = ID3D12GraphicsCommandList6*;
  const DrawHooks& h = draw_hooks();

  static bool is_skipped(usize p) { return pipeline::is_skipped(as_this(p)); }
  static bool is_builder(usize p) { return pipeline::is_builder(as_this(p)); }
  static const pipeline::HostPipeline* host_pipeline(usize p) { return pipeline::host_pipeline(as_this(p)); }
  static void dropped() noexcept { counters::dropped.fetch_add(1, std::memory_order_relaxed); }
  static void dispatched() noexcept { counters::dispatched.fetch_add(1, std::memory_order_relaxed); }
  static void drawn() noexcept { counters::drawn.fetch_add(1, std::memory_order_relaxed); }
  static bool bind(State& st, const HostList* list, const pipeline::HostPipeline& p, bool compute) {
    return draw::bind(st, list, p, compute);
  }
  static std::array<u32, 3> groups_of(const pipeline::HostPipeline& p, std::array<u32, 3> threads) {
    return draw::groups_of(p, threads);
  }
  static std::optional<std::pair<u32, u32>> group_base(const pipeline::HostPipeline& p) {
    return draw::group_base(p);
  }
  template <class F>
  void note_program(const HostList* list, F&& what) const {
    if (h.host_list_note_program == nullptr) return;
    using Fn = std::remove_reference_t<F>;
    h.host_list_note_program(list, [](const void* c) -> std::string { return (*static_cast<const Fn*>(c))(); },
                             &what);
  }
  void compute_root_constant(const HostList* list, u32 param, u32 value, u32 dword) const {
    if (h.compute_root_constant != nullptr) h.compute_root_constant(list, param, value, dword);
  }
  void dispatch(const HostList* list, u32 x, u32 y, u32 z) const {
    if (h.dispatch != nullptr) h.dispatch(list, x, y, z);
  }
  std::optional<Mesh> mesh_commands(const HostList* list) const {
    Mesh l6 = h.mesh_commands != nullptr ? h.mesh_commands(list) : nullptr;
    if (l6 == nullptr) return std::nullopt;
    return l6;
  }
  void dispatch_mesh(Mesh l6, u32 x, u32 y, u32 z) const {
    if (h.dispatch_mesh != nullptr) h.dispatch_mesh(l6, x, y, z);
  }
  bool queries_open(const HostList* list) const {
    return h.host_list_queries_open != nullptr && h.host_list_queries_open(list);
  }
  void query_drawn(const HostList* list, bool ran) const {
    if (h.query_drawn != nullptr) h.query_drawn(list, ran);
  }
  static void once_builder() {
    static std::once_flag flag;
    warn_once(flag,
              "ray-tracing structure builder: a stage of the console's is dispatched (its calls are not hooked), not "
              "run");
  }
  static void once_no_pipeline(usize p) {
    static std::once_flag flag;
    warn_once(flag, std::format("dispatch: dropped, no host pipeline pipeline={:#x}", p));
  }
  static void once_graphics() {
    static std::once_flag flag;
    warn_once(flag, "dispatch: dropped, with a graphics pipeline");
  }
  static void once_mesh_cut(u32 groups) {
    static std::once_flag flag;
    warn_once(flag, std::format("a mesh dispatch over 65,535 groups is cut to 65,535 groups={}", groups));
  }
};

}  // namespace

void dispatch(State& state, const HostList* list, u32 x, u32 y, u32 z, bool threads) {
  DispatchReal a;
  dispatch_by(a, state, list, x, y, z, threads);
}

void dispatch_mesh(State& state, const HostList* list, u32 x) {
  DispatchReal a;
  dispatch_mesh_by(a, state, list, x);
}

std::string program_text(const State& state, std::string_view kind) {
  DispatchReal a;
  return program_text_by(a, state, kind);
}

void queried(const State& state, const HostList* list, bool ran) {
  DispatchReal a;
  queried_by(a, state, list, ran);
}

}  // namespace larp::gpu::draw
