#include "larp/gpu/barriers.h"

#include <windows.h>
#include <d3d12.h>

#include <algorithm>
#include <cstdlib>
#include <format>
#include <string>

#include "larp/core/log.h"

namespace larp::gpu::barriers {
namespace {

static_assert(sizeof(Global) == sizeof(D3D12_GLOBAL_BARRIER));
static_assert(sizeof(Texture) == sizeof(D3D12_TEXTURE_BARRIER));
static_assert(sizeof(Texture) == sizeof(detail::TextureRecord));
static_assert(offsetof(Texture, resource) == offsetof(D3D12_TEXTURE_BARRIER, pResource));
static_assert(offsetof(Texture, sub) == offsetof(D3D12_TEXTURE_BARRIER, Subresources));
static_assert(offsetof(Texture, flags) == offsetof(D3D12_TEXTURE_BARRIER, Flags));

BarriersHooks g_hooks;

[[noreturn]] void fail(const std::string& what) {
  if (g_hooks.host_fail != nullptr) g_hooks.host_fail(what);
  log_text(Level::Error, "larp_gpu::barriers", what);
  std::abort();
}

ID3D12GraphicsCommandList7* list7_of(const list::HostList* host_list) {
  return g_hooks.host_list7 != nullptr ? g_hooks.host_list7(host_list) : nullptr;
}

void noted_barrier(const list::HostList* host_list) {
  if (g_hooks.host_list_noted_barrier != nullptr) g_hooks.host_list_noted_barrier(host_list);
}

// One Barrier call of the global barriers `globals` and the texture barriers
// `textures` (not both empty), a group of each kind there is.
void record(ID3D12GraphicsCommandList7* list7, std::span<const Global> globals, std::span<const Texture> textures) {
  D3D12_BARRIER_GROUP groups[2] = {};
  u32 count = 0;
  if (!globals.empty()) {
    groups[count].Type = D3D12_BARRIER_TYPE_GLOBAL;
    groups[count].NumBarriers = static_cast<u32>(globals.size());
    groups[count].pGlobalBarriers = reinterpret_cast<const D3D12_GLOBAL_BARRIER*>(globals.data());
    ++count;
  }
  if (!textures.empty()) {
    groups[count].Type = D3D12_BARRIER_TYPE_TEXTURE;
    groups[count].NumBarriers = static_cast<u32>(textures.size());
    groups[count].pTextureBarriers = reinterpret_cast<const D3D12_TEXTURE_BARRIER*>(textures.data());
    ++count;
  }
  // An open list; Global has D3D12_GLOBAL_BARRIER's layout and Texture
  // D3D12_TEXTURE_BARRIER's, the barriers outlive the call, and the textures
  // they borrow are held by the caller.
  if (list7 != nullptr) list7->Barrier(count, groups);
}

}  // namespace

void set_barriers_hooks(const BarriersHooks& hooks) noexcept { g_hooks = hooks; }
BarriersHooks barriers_hooks() noexcept { return g_hooks; }

std::pair<std::vector<Texture>, std::vector<Texture>> bracket(const resource::HostTexture& texture, u32 access) {
  std::vector<Texture> there;
  std::vector<Texture> back;
  for (const auto& [sub, layout] : texture.layouts()) {
    if (detail::holds(layout, access)) continue;
    const auto [to, from] = around(texture.texture, sub, layout, access);
    there.push_back(to);
    back.push_back(from);
  }
  if (diagnostics()) stats::add(stats::BRACKETS, there.size());
  return {std::move(there), std::move(back)};
}

std::array<Texture, 2> around(ID3D12Resource* texture, const std::array<u32, 6>& sub, u32 layout,
                              u32 access) noexcept {
  u32 to = kLayoutCopySource, used = kSyncCopy;
  if (access == kAccessCopyDest) {
    to = kLayoutCopyDest;
    used = kSyncCopy;
  } else if (access == kAccessShaderResource) {
    to = kLayoutShaderResource;
    used = kSyncAllShading;
  }
  // (UNDEFINED holds no access, and is left and entered with no sync.)
  const u32 sync = layout == kLayoutUndefined ? kSyncNone : kSyncAll;
  const u32 held = layout == kLayoutUndefined ? kAccessNoAccess : kAccessCommon;
  return {Texture{{sync, used}, {held, access}, {layout, to}, texture, sub, 0},
          Texture{{used, sync}, {access, held}, {to, layout}, texture, sub, 0}};
}

void record_textures(ID3D12GraphicsCommandList* list, std::span<const Texture> barriers) {
  if (barriers.empty()) return;
  ID3D12GraphicsCommandList7* list7 = nullptr;
  const HRESULT cast = list->QueryInterface(__uuidof(ID3D12GraphicsCommandList7), reinterpret_cast<void**>(&list7));
  if (FAILED(cast) || list7 == nullptr)
    fail(std::format("a host list is no ID3D12GraphicsCommandList7 ({:#010x})", static_cast<u32>(cast)));
  record(list7, {}, barriers);
  list7->Release();
}

std::array<Texture, 2> depth_written(const resource::HostTexture& texture) noexcept {
  void* const resource = texture.texture;
  const u32 common = kLayoutCommon, write = kLayoutDepthStencilWrite;
  return {Texture{{kSyncAll, kSyncDepthStencil}, {kAccessCommon, kAccessDepthStencilWrite}, {common, write}, resource,
                  kWhole, 0},
          Texture{{kSyncDepthStencil, kSyncAll}, {kAccessDepthStencilWrite, kAccessCommon}, {write, common}, resource,
                  kWhole, 0}};
}

namespace detail {

void read(u32 count, const u8* groups, Read& read) {
  read.kept.clear();
  read.dropped = {0, 0};
  read.orders_indirect = false;
  read.widened = 0;
  read.any_access = 0;
  read.textures.clear();
  read.copies.clear();
  read.says.clear();
  read.twins.clear();
  read.refused = 0;
  read.told.clear();
  read.ranged_named.clear();
  const bool diag = diagnostics();
  if (groups == nullptr || count > kMostGroups) {
    if (diag) stats::add(stats::UNKNOWN_GROUPS, 1);
    read.keep(kFull);
    if (diag) note_read(read);
    return;
  }
  // The title passes `count` groups.
  const Group* const all = reinterpret_cast<const Group*>(groups);
  for (u32 g = 0; g < count; ++g) {
    const Group& group = all[g];
    if (group.records == nullptr || group.count == 0 || group.count > kMostRecords) {
      if (diag) stats::add(stats::UNKNOWN_GROUPS, 1);
      read.keep(kFull);
      continue;
    }
    switch (group.kind) {
      case kGroupBuffer: {
        // The group holds `count` buffer barriers.
        const BufferRecord* const records = reinterpret_cast<const BufferRecord*>(group.records);
        if (diag) stats::add(stats::BUFFER_ENTRIES, group.count);
        for (u32 i = 0; i < group.count; ++i) {
          const Global entry{records[i].sync, records[i].access};
          if (diag) {
            note_entry(entry);
            note_object(records[i].resource);
          }
          read.take(entry);
        }
        break;
      }
      case kGroupTexture: {
        // The group holds `count` texture barriers.
        const TextureRecord* const records = reinterpret_cast<const TextureRecord*>(group.records);
        if (diag) stats::add(stats::TEXTURE_ENTRIES, group.count);
        for (u32 i = 0; i < group.count; ++i) {
          const TextureRecord& r = records[i];
          if (diag) {
            note_entry(Global{r.sync, r.access});
            if (r.sub[1] != 0 || r.sub[0] != 0xffff'ffffu) {
              read.ranged_named.push_back(r.resource);
            } else {
              auto t = std::find_if(read.told.begin(), read.told.end(),
                                    [&](const auto& told) { return told.first == r.resource; });
              if (t != read.told.end())
                t->second = r.layout[1];
              else
                read.told.emplace_back(r.resource, r.layout[1]);
            }
          }
          read.texture(r);
        }
        break;
      }
      default:
        if (diag) stats::add(stats::UNKNOWN_GROUPS, 1);
        read.keep(kFull);
        break;
    }
  }
  if (diag) note_read(read);
}

void Read::widen() noexcept {
  for (Global& g : kept) {
    const Global before = g;
    if ((g.sync[1] & kSyncExecuteIndirect) != 0) g.sync[1] |= kSyncComputeShading;
    if ((g.access[1] & kAccessIndirectArgument) != 0) g.access[1] |= kAccessShaderResource;
    widened += g != before ? 1u : 0u;
  }
}

void Read::host_access() noexcept {
  for (Global& g : kept)
    if (!g.global_takes()) {
      g.access = {kAccessCommon, kAccessCommon};
      any_access += 1;
    }
  if (diagnostics()) stats::add(stats::ANY_ACCESS, any_access);
}

void Read::texture(const TextureRecord& r) {
  const object::This resource = reinterpret_cast<object::This>(r.resource);
  resource::Made made;
  if (resource != nullptr) made = resource::host_side(resource);
  if (!made) {
    refused += 1;
    return;
  }
  const std::shared_ptr<resource::HostTexture>& copy = made.host;
  // A texture of the layer's own (an object at a loaded handle,
  // HostTexture::rest): its uses move it.
  if (copy->rest().has_value()) return;
  const bool depth_unordered = resource::depth_and_unordered(resource);
  const Side before = side(r.layout[0], r.access[0], r.sync[0], depth_unordered);
  const Side after = side(r.layout[1], r.access[1], r.sync[1], depth_unordered);
  usize at = 0;
  while (at < copies.size() && copies[at] != copy) ++at;
  if (at == copies.size()) copies.push_back(copy);
  if (made.twin != nullptr) {
    // The shaders' unordered access is the twin's, a texture the entry does
    // not name: its sync and access also as a global barrier, which orders
    // the twin's writes and reads as the entry orders the depth texture's.
    take(Global{r.sync, r.access});
    const u32 from = r.layout[0], to = r.layout[1];
    const auto unordered_or_none = [](u32 l) { return l == kLayoutUnorderedAccess || l == kLayoutUndefined; };
    if (to == kLayoutUnorderedAccess && !unordered_or_none(from))
      twins.push_back(TwinEntry{true, at, made.twin, r.sub});
    else if (from == kLayoutUnorderedAccess && !unordered_or_none(to))
      twins.push_back(TwinEntry{false, at, made.twin, r.sub});
  }
  textures.push_back(Texture{{before.sync, after.sync},
                             {before.access, after.access},
                             {before.layout, after.layout},
                             copy->texture,
                             r.sub,
                             r.flags});
  says.emplace_back(at, written_layout(r.layout[1]));
}

void Read::keep(Global g) {
  orders_indirect = orders_indirect || g.orders_indirect();
  kept.push_back(g);
}

void Read::take(Global g) {
  if (!g.known()) {
    if (diagnostics()) stats::add(stats::UNKNOWN_VALUES, 1);
    keep(kFull);
  } else if (g.sync[0] == kSyncNone)
    dropped[0] += 1;
  else if (g.sync[1] == kSyncNone)
    dropped[1] += 1;
  else
    keep(g);
}

}  // namespace detail

void wait(const list::HostList* host_list, list::Wait wait) {
  noted_barrier(host_list);
  const Global global = detail::wait_global(wait);
  const usize site = wait == list::Wait::ClampAfter    ? stats::SITE_CLAMP_AFTER
                     : wait == list::Wait::CopyBefore  ? stats::SITE_COPY_BEFORE
                     : wait == list::Wait::CopyBetween ? stats::SITE_COPY_BETWEEN
                                                       : stats::SITE_COPY_AFTER;
  if (diagnostics()) {
    if (g_hooks.host_list_note_op != nullptr)
      g_hooks.host_list_note_op(host_list, [&] {
        const std::string_view name = wait == list::Wait::ClampAfter    ? "after a clamp"
                                      : wait == list::Wait::CopyBefore  ? "before a copy on the card"
                                      : wait == list::Wait::CopyBetween ? "between the copies through a list buffer"
                                                                        : "after a copy on the card";
        return std::format("wait (ours, {}): global {}", name, text(global));
      });
    recorded(host_list, site);
    if (g_hooks.passes_by != nullptr) g_hooks.passes_by(site);
  }
  record(list7_of(host_list), {&global, 1}, {});
}

bool title_groups(const list::HostList* host_list, u32 count, const u8* groups) {
  thread_local detail::Read read;
  detail::read(count, groups, read);
  read.widen();
  read.host_access();
  const bool diag = diagnostics();
  if (diag) {
    if (g_hooks.host_list_note_op != nullptr)
      g_hooks.host_list_note_op(host_list, [&] {
        usize twins_in = 0;
        for (const auto& t : read.twins) twins_in += t.in ? 1 : 0;
        const std::string recorded_words =
            read.kept.empty() && read.textures.empty()
                ? std::string("nothing recorded")
                : std::format(
                      "one Barrier call of {} global and {} texture barriers ({} twins given their depth "
                      "textures, {} depth textures their twins)",
                      read.kept.size(), read.textures.size(), twins_in, read.twins.size() - twins_in);
        return describe(count, groups, read, recorded_words);
      });
    detail::stated(host_list, read);
  }
  for (usize i = 0; i < read.textures.size() && i < read.says.size(); ++i) {
    const auto& [at, says] = read.says[i];
    if (g_hooks.host_list_stated != nullptr)
      g_hooks.host_list_stated(host_list, read.copies[at], read.textures[i].sub, read.textures[i].layout[1], says);
  }
  for (const auto& t : read.twins)
    if (!t.in && g_hooks.host_list_twin_out != nullptr)
      g_hooks.host_list_twin_out(host_list, read.copies[t.at], t.twin, t.sub);
  if (!(read.kept.empty() && read.textures.empty())) {
    if (!read.kept.empty()) noted_barrier(host_list);
    if (diag && g_hooks.passes_by != nullptr) g_hooks.passes_by(stats::SITE_TITLE);
    record(list7_of(host_list), read.kept, read.textures);
    if (diag) recorded(host_list, stats::SITE_TITLE);
  }
  for (const auto& t : read.twins)
    if (t.in && g_hooks.host_list_twin_in != nullptr) g_hooks.host_list_twin_in(host_list, read.copies[t.at], t.twin, t.sub);
  // (The list holds the textures from here: HostList::stated.)
  read.textures.clear();
  read.copies.clear();
  read.twins.clear();
  return read.orders_indirect;
}

void title_transition(const list::HostList* host_list, usize resource, u32 subresource, u32 before, u32 after) {
  const detail::TextureRecord record{{kSyncAll, kSyncAll},
                                     {kAccessCommon, kAccessCommon},
                                     {state_layout(before), state_layout(after)},
                                     resource,
                                     {subresource, 0, 0, 0, 0, 0},
                                     0,
                                     0};
  const detail::Group group{detail::kGroupTexture, 1, reinterpret_cast<const u8*>(&record)};
  title_groups(host_list, 1, reinterpret_cast<const u8*>(&group));
}

void sync_wait(const list::HostList* host_list) {
  noted_barrier(host_list);
  const bool diag = diagnostics();
  if (diag && g_hooks.passes_by != nullptr) g_hooks.passes_by(stats::SITE_SYNC);
  record(list7_of(host_list), {&kFull, 1}, {});
  if (diag) recorded(host_list, stats::SITE_SYNC);
}

i32 sync_on(ID3D12GraphicsCommandList* list) {
  ID3D12GraphicsCommandList7* list7 = nullptr;
  const HRESULT cast = list->QueryInterface(__uuidof(ID3D12GraphicsCommandList7), reinterpret_cast<void**>(&list7));
  if (FAILED(cast) || list7 == nullptr) return FAILED(cast) ? static_cast<i32>(cast) : static_cast<i32>(E_NOINTERFACE);
  record(list7, {&kFull, 1}, {});
  list7->Release();
  return 0;
}

void install() noexcept {
  list::ListHooks h = list::list_hooks();
  h.barriers_title_transition = &title_transition;
  h.barriers_wait = &wait;
  h.barriers_sync_wait = &sync_wait;
  h.barriers_title_groups = &title_groups;
  list::set_list_hooks(h);
}

}  // namespace larp::gpu::barriers
