// draw.rs's shared diagnostics (gpu/draw_diag.h) with the layer's modules:
// the pipeline's host pipeline, descriptor's views and buffer ranges,
// resource's buffers and host textures, and DrawHooks for capture, passrec,
// barriers' counts and State::bytes_of.
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "larp/gpu/descriptor_host.h"
#include "larp/gpu/draw_diag.h"
#include "larp/gpu/pipeline.h"
#include "larp/gpu/resource.h"

namespace larp::gpu::draw {

namespace {

object::This as_this(usize p) noexcept { return reinterpret_cast<object::This>(p); }

// The asks of draw_diag.h's helpers.
struct DiagReal {
  using Token = PassToken;
  const DrawHooks& h = draw_hooks();

  static const pipeline::HostPipeline* host_pipeline(usize p) { return pipeline::host_pipeline(as_this(p)); }
  // resource.rs's host_made: a title texture's host texture, not made by
  // the asking.
  static std::optional<ID3D12Resource*> host_made(usize resource) {
    if (resource == 0) return std::nullopt;
    const auto copy = resource::host_copy_made(as_this(resource));
    if (!copy) return std::nullopt;
    return copy->texture;
  }
  std::optional<u64> probe_cells(const HostList* list, ID3D12Resource* texture) const {
    if (h.capture_probe_cells == nullptr) return std::nullopt;
    return h.capture_probe_cells(list, texture);
  }
  u64 last_op() const { return h.capture_last_op != nullptr ? h.capture_last_op() : 0; }
  void cells_of_draw(u64 op, usize target, u64 before, u64 after) const {
    if (h.capture_cells_of_draw != nullptr) h.capture_cells_of_draw(op, target, before, after);
  }
  bool passrec_on() const { return h.passrec_on != nullptr && h.passrec_on(); }
  PassToken passrec_before(const HostList* list, const pipeline::HostPipeline& p,
                           const std::function<std::string()>& what,
                           const std::function<std::vector<PassNamed>()>& views, std::span<const usize> targets,
                           std::optional<std::pair<usize, bool>> depth) const {
    if (h.passrec_before == nullptr) return nullptr;
    return h.passrec_before(list, p, what, views, targets, depth);
  }
  static std::optional<descriptor::View> view(u64 handle) { return descriptor::view(handle); }
  static std::optional<std::pair<u64, u64>> buffer_range(const descriptor::View& view) {
    return descriptor::host::buffer_range(view);
  }
  static std::optional<std::pair<u64, u64>> buffer_bytes(usize resource) {
    const auto bytes = resource::buffer_bytes(as_this(resource));
    if (!bytes) return std::nullopt;
    return std::pair<u64, u64>{reinterpret_cast<u64>(bytes->first), bytes->second};
  }
  std::pair<u64, u64> epochs(const HostList* list) const {
    return h.barriers_epochs != nullptr ? h.barriers_epochs(list) : std::pair<u64, u64>{0, 0};
  }
  u64 list_id(const HostList* list) const { return h.host_list_id != nullptr ? h.host_list_id(list) : 0; }
  void execution(Execution e, bool first) const {
    if (h.barriers_execution != nullptr) h.barriers_execution(e, first);
  }
  void unordered(bool indirect) const {
    if (h.barriers_unordered != nullptr) h.barriers_unordered(indirect);
  }
  const std::vector<BytesWanted>* bytes_wanted() const {
    return h.capture_bytes_wanted != nullptr ? h.capture_bytes_wanted() : nullptr;
  }
  std::pair<std::vector<std::string>, std::vector<ByteView>> bytes_of(
      const State& state, const pipeline::Stage& stage, std::span<const capture::Follow* const> follows) const {
    if (h.bytes_of == nullptr) return {};
    return h.bytes_of(state, stage, follows);
  }
  void capture_draw_bytes(const HostList* list, u64 op, std::string hash, std::vector<std::string> notes,
                          std::vector<ByteView> views) const {
    if (h.capture_draw_bytes != nullptr)
      h.capture_draw_bytes(list, op, std::move(hash), std::move(notes), std::move(views));
  }
};

}  // namespace

std::optional<Cells> cells_before(const State& state, const HostList* list) {
  if (!diagnostics()) return std::nullopt;
  DiagReal a;
  return cells_before_by(a, state, list);
}

void cells_after(const State& state, const HostList* list, std::optional<Cells> before) {
  if (!diagnostics()) return;
  DiagReal a;
  cells_after_by(a, state, list, before);
}

PassToken record_before(const State& state, const HostList* list, bool compute,
                        const std::function<std::string()>& what) {
  if (!diagnostics()) return nullptr;
  DiagReal a;
  return record_before_by(a, state, list, compute, what);
}

void passrec_after(const HostList* list, PassToken token) {
  if (!diagnostics()) return;
  if (const auto f = draw_hooks().passrec_after) f(list, std::move(token));
}

void note_views(State& state, const HostList* list, bool compute,
                std::optional<std::optional<std::pair<u64, u64>>> indirect) {
  if (!diagnostics()) return;
  DiagReal a;
  note_views_by(a, state, list, compute, indirect);
}

void draw_bytes(const State& state, const HostList* list, std::optional<ByteView> arguments) {
  if (!diagnostics()) return;
  DiagReal a;
  draw_bytes_by(a, state, list, std::move(arguments));
}

}  // namespace larp::gpu::draw
