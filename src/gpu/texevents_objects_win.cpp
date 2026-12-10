// texevents.rs's texture objects: a texture object the title fills goes to
// its host copy at the title's statements about its memory, and the hooks of
// the modules that call into texevents. The release's build (no
// `diagnostics` feature): the counts, the check and what was seen of each
// object are not kept.
#include <windows.h>
#include <d3d12.h>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <functional>
#include <optional>
#include <map>
#include <mutex>
#include <string>
#include <unordered_map>

#include "larp/core/log.h"
#include "larp/gpu/descriptor_host.h"
#include "larp/gpu/frame.h"
#include "larp/gpu/texevents.h"

namespace larp::gpu::texevents {
namespace {

constexpr std::string_view kModule = "larp_gpu::texevents";
constexpr auto kRelaxed = std::memory_order_relaxed;

// What filled an object's host copy last.
enum class Fill : u8 { Made, Unmap, Video };

// What is known of the memory at an address the title stated or an event
// filled from.
struct Filled {
  Fill fill = Fill::Made;
  // The title stated the memory (an unmap that wrote, a video plane): host
  // copies made there later are filled at their making.
  bool told = false;
  // The first level the last event read.
  u32 from = 0;
  u64 events = 0;
  usize size = 0;
  u64 frame = 0;
};

// An object an event filled: its host copy, its layout, and the footprints
// by first level.
struct Fed {
  std::weak_ptr<resource::HostTexture> host;
  tex::Layout layout;
  std::vector<std::pair<u32, std::shared_ptr<const detail::Footprints>>> footprints;
};

// The frames an object stays open for after a map with no unmap.
constexpr u64 kKeptOpen = 2;

// An object the title has mapped: the frame of each map not yet unmapped,
// and what the unmaps since the first said.
struct Open {
  std::vector<u64> maps;
  bool written = false;
  bool stated = false;
  [[nodiscard]] bool recent(u64 frame) const noexcept { return !maps.empty() && maps.back() + kKeptOpen >= frame; }
};

struct Objects {
  std::map<u64, Filled> filled;
  std::unordered_map<usize, Fed> fed;
  std::unordered_map<usize, Open> open;
  // The set each video player wrote back last.
  std::unordered_map<usize, u32> last_set;
};

std::mutex g_objects_mu;
Objects g_objects;
std::atomic<bool> g_any_fed{false};

constexpr u8 kReadLock = 1;
thread_local u8 t_unlocking = 0;

usize key_of(object::This resource) noexcept { return reinterpret_cast<usize>(resource); }

std::string hex(u64 v) {
  char text[24];
  std::snprintf(text, sizeof text, "0x%llx", static_cast<unsigned long long>(v));
  return text;
}

// The title stated the memory at `address` and nothing was uploaded for it
// (no host copy yet): a host copy made there later is filled at its making.
void stated(u64 address, Fill fill, u32 from) {
  if (fill == Fill::Made) return;
  const u64 frame = frame::current();
  const std::lock_guard lock(g_objects_mu);
  Filled& p = g_objects.filled[address];
  p.fill = fill;
  p.told = true;
  p.from = from;
  p.events += 1;
  p.size = 0;
  p.frame = frame;
}

struct Job {
  object::This resource = nullptr;
  std::shared_ptr<resource::HostTexture> host;
  tex::Layout layout;
  std::shared_ptr<const detail::Footprints> footprints;
  std::vector<std::pair<u64, u64>> runs;
};

// Uploads the memory at `address` into the host copies of the textures
// `found` there, from level `from` on; how many were uploaded. `host_wrote`:
// textures the host wrote are uploaded too (a lock's). `unmade`: those with
// no host copy yet.
usize feed_made(u64 address, std::vector<resource::AtAddress> found, Fill fill, bool host_wrote, u32 from,
                std::vector<object::This>& unmade) {
  std::vector<Job> jobs;
  jobs.reserve(found.size());
  for (resource::AtAddress& t : found) {
    if (!t.host) {
      unmade.push_back(t.resource);
      continue;
    }
    const std::shared_ptr<resource::HostTexture> host = std::move(t.host);
    if ((!host_wrote && resource::host_wrote(t.resource)) || (t.placed && !resource::evented(t.resource))) continue;
    const usize key = key_of(t.resource);
    std::optional<tex::Layout> layout;
    {
      const std::lock_guard lock(g_objects_mu);
      if (const auto f = g_objects.fed.find(key); f != g_objects.fed.end()) {
        // (The same host copy: by its address, alive or not.)
        const std::weak_ptr<resource::HostTexture> now = host;
        if (!f->second.host.owner_before(now) && !now.owner_before(f->second.host)) layout = f->second.layout;
      }
    }
    if (!layout) {
      const auto texture = resource::texture_layout(t.desc);
      if (texture && !texture->planes.empty() && !texture->planes.front().layout.desc.swizzle.xor_()) {
        layout = texture->planes.front().layout;
        const std::lock_guard lock(g_objects_mu);
        g_objects.fed.insert_or_assign(key, Fed{host, *layout, {}});
      }
    }
    if (!layout) continue;
    if (from >= layout->desc.mips) continue;
    u32 first = from;
    std::vector<std::pair<u64, u64>> runs;
    if (auto r = detail::runs(*layout, from)) {
      runs = std::move(*r);
    } else {
      first = 0;
      runs = {{0, layout->size}};
    }
    std::shared_ptr<const detail::Footprints> footprints;
    {
      const std::lock_guard lock(g_objects_mu);
      if (const auto f = g_objects.fed.find(key); f != g_objects.fed.end())
        for (const auto& [at, kept] : f->second.footprints)
          if (at == first) {
            footprints = kept;
            break;
          }
    }
    if (!footprints) {
      const D3D12_RESOURCE_DESC made = host->texture->GetDesc();
      auto worked = detail::footprints(*reinterpret_cast<const resource::ResourceDesc*>(&made), first, 0);
      if (!worked) continue;
      footprints = std::make_shared<const detail::Footprints>(std::move(*worked));
      const std::lock_guard lock(g_objects_mu);
      if (const auto f = g_objects.fed.find(key); f != g_objects.fed.end())
        f->second.footprints.emplace_back(first, footprints);
    }
    jobs.push_back(Job{t.resource, host, std::move(*layout), std::move(footprints), std::move(runs)});
  }
  if (jobs.empty()) {
    stated(address, fill, from);
    return 0;
  }
  usize size = 0;
  std::vector<std::pair<u64, u64>> all;
  for (const Job& j : jobs) {
    size = std::max(size, static_cast<usize>(j.layout.size));
    all.insert(all.end(), j.runs.begin(), j.runs.end());
  }
  const std::vector<std::pair<u64, u64>> runs = detail::union_runs(std::move(all));
  std::vector<std::shared_ptr<resource::HostTexture>> fed;
  fed.reserve(jobs.size());
  const std::span<const u8> tiled = detail::title_runs(address, size, runs);
  for (Job& j : jobs) {
    std::optional<Cut> cut = upload_memory(j.footprints->total);
    if (!cut) continue;
    if (!detail::detile_into(j.layout, tiled.first(static_cast<usize>(j.layout.size)), cut->data, j.footprints->parts))
      continue;
    ObjectUpload upload;
    upload.host = j.host;
    upload.copies.reserve(j.footprints->parts.size());
    for (usize i = 0; i < j.footprints->parts.size() && i < j.footprints->subresources.size(); ++i) {
      PlacedFootprint footprint = j.footprints->parts[i].footprint;
      footprint.offset += cut->offset;
      upload.copies.emplace_back(j.footprints->subresources[i], footprint);
    }
    upload.buffer = std::move(cut->buffer);
    detail::push_object(std::move(upload));
    fed.push_back(std::move(j.host));
  }
  const usize uploaded = fed.size();
  if (uploaded == 0) {
    stated(address, fill, from);
    return 0;
  }
  for (const auto& host : fed)
    if (!host->feed()) g_any_fed.store(true, kRelaxed);
  const u64 frame = frame::current();
  const std::lock_guard lock(g_objects_mu);
  Filled& p = g_objects.filled[address];
  p.fill = fill;
  p.told = p.told || fill != Fill::Made;
  p.from = from;
  p.events += 1;
  p.size = size;
  p.frame = frame;
  return uploaded;
}

usize feed(u64 address, std::vector<resource::AtAddress> found, Fill fill, bool host_wrote, u32 from) {
  std::vector<object::This> unmade;
  const usize uploaded = feed_made(address, std::move(found), fill, host_wrote, from, unmade);
  // (A statement of the title's about a texture with no host copy yet: the
  // copy is made at the statement's drain, not at a use.)
  for (const object::This resource : unmade) (void)resource::host_copy_stated(resource);
  return uploaded;
}

std::string layouts_text(const resource::HostTexture& host) {
  std::string out = "[";
  bool first = true;
  for (const auto& [sub, layout] : host.layouts()) {
    if (!first) out += ", ";
    first = false;
    out += "([";
    for (usize i = 0; i < sub.size(); ++i) out += (i == 0 ? "" : ", ") + std::to_string(sub[i]);
    out += "], " + std::to_string(layout) + ")";
  }
  return out + "]";
}

// A lock that may write wrote a texture the host writes or wrote: its memory
// goes into its host copy.
void lock_written(object::This resource, u8 mode, bool flagged, bool wrote) {
  const auto memory = resource::texture_memory(resource);
  if (!memory) return;
  if (const auto why = resource::lock_excluded(resource)) {
    static std::atomic<u64> said{0};
    if (said.fetch_add(1, kRelaxed) < 16) {
      log_text(Level::Debug, kModule,
               "texture events: a lock wrote a " + std::string(*why) +
                   " texture the host writes; not uploaded (left out by design) resource=" + hex(key_of(resource)) +
                   " shape=" + resource::shape(resource) + " mode=" + std::to_string(mode));
    }
    return;
  }
  const bool first = resource::follow_locks(resource);
  const u64 address = reinterpret_cast<u64>(memory->first);
  {
    const std::lock_guard lock(g_objects_mu);
    Filled& p = g_objects.filled[address];
    p.fill = Fill::Unmap;
    p.told = true;
  }
  std::shared_ptr<resource::HostTexture> host = resource::host_copy_made(resource);
  if (first) {
    static std::atomic<u64> named{0};
    if (named.fetch_add(1, kRelaxed) < 64) {
      const char* const condition =
          flagged && wrote ? "its flags (target or unordered access) and a host copy or resolve into it"
          : flagged        ? "its flags (target or unordered access)"
                           : "a host copy or resolve into it (host_wrote)";
      log_text(Level::Debug, kModule,
               "texture events: the first lock that writes a texture the host writes or wrote: its lock writes go into "
               "its host copy from now on resource=" +
                   hex(key_of(resource)) + " at=" + hex(address) + " shape=" + resource::shape(resource) +
                   " condition=" + condition + " mode=" + std::to_string(mode) + " host_copy=" +
                   (host ? "made, in host layouts " + layouts_text(*host) : std::string("none yet (its making fills it)")) +
                   " seen=(its creation chain: diagnostics builds)");
    }
  }
  if (!host) return;
  std::vector<resource::AtAddress> found;
  found.push_back(resource::AtAddress{resource, false, memory->second, std::move(host)});
  (void)feed(address, std::move(found), Fill::Unmap, true, 0);
}

void video_plane(u64 address, usize at, u32 plane, u32 set) {
  std::vector<resource::AtAddress> found = resource::textures_at(address);
  if (found.empty()) {
    static std::atomic<u64> said{0};
    if (said.fetch_add(1, kRelaxed) < 16) {
      log_text(Level::Warn, kModule,
               "texture events: a video plane written back with no texture the title fills at its address window_b=" +
                   hex(address) + " window_a=" + hex(at) + " plane=" + std::to_string(plane) + " set=" +
                   std::to_string(set) + " object_at_window_a=" + (resource::textures_at(at).empty() ? "false" : "true"));
    }
    return;
  }
  (void)feed(address, std::move(found), Fill::Video, false, 0);
}

descriptor::host::EventFound to_event(const Found& found) {
  descriptor::host::EventFound e;
  e.miss = static_cast<u8>(found.miss);
  if (!found.ok()) return e;
  e.found = true;
  e.hosted = found.hosted;
  e.texture = found.hosted->texture(Maker::Slot);
  e.words = found.words;
  e.ready = found.hosted->ready();
  return e;
}

}  // namespace

void unlocking(std::optional<u8> mode) { t_unlocking = mode.value_or(0); }

void video_skipped(VideoSkip) {}

void object_created(object::This resource, resource::Creation kind) {
  // A texture created over memory: what was known of the memory is another
  // texture's. (A placed view's object is made for memory the title stated.)
  if (kind == resource::Creation::PlacedView) return;
  const auto memory = resource::texture_memory(resource);
  if (!memory) return;
  const std::lock_guard lock(g_objects_mu);
  g_objects.filled.erase(reinterpret_cast<u64>(memory->first));
}

void object_released(object::This resource) {
  // (What is dropped is let go outside the lock.)
  std::optional<Fed> fed;
  const std::lock_guard lock(g_objects_mu);
  if (auto node = g_objects.fed.extract(key_of(resource)); !node.empty()) fed = std::move(node.mapped());
  g_objects.open.erase(key_of(resource));
}

void object_mapped(object::This resource) {
  const u64 frame = frame::current();
  const std::lock_guard lock(g_objects_mu);
  g_objects.open[key_of(resource)].maps.push_back(frame);
}

void object_unmapped(object::This resource) {
  const u8 mode = t_unlocking;
  const bool flagged = !resource::title_fills(resource);
  const bool wrote = resource::host_wrote(resource);
  const bool host_side = flagged || wrote;
  // A read lock writes nothing; an unmap with no lock mode is not a
  // statement that the title wrote.
  bool written = mode != kReadLock;
  bool stated_now = mode != 0 && mode != kReadLock;
  const u64 frame = frame::current();
  {
    const std::lock_guard lock(g_objects_mu);
    const usize key = key_of(resource);
    if (const auto e = g_objects.open.find(key); e != g_objects.open.end()) {
      Open& open = e->second;
      if (!open.maps.empty()) open.maps.pop_back();
      open.written = open.written || written;
      open.stated = open.stated || stated_now;
      written = open.written;
      stated_now = open.stated;
      if (open.maps.empty()) {
        g_objects.open.erase(e);
      } else if (written && !open.recent(frame)) {
        // (Kept open by a map with no unmap: what was written goes up now.)
        open.written = false;
        open.stated = false;
      } else {
        // Not the last unmap.
        return;
      }
    }
  }
  if (!written) return;
  if (host_side) {
    if (stated_now) lock_written(resource, mode, flagged, wrote);
    return;
  }
  if (!resource::evented(resource)) return;
  const auto memory = resource::texture_memory(resource);
  if (!memory) return;
  const u64 address = reinterpret_cast<u64>(memory->first);
  std::vector<resource::AtAddress> found;
  if (resource::addressed(resource))
    found = resource::textures_at(address);
  else
    found.push_back(resource::AtAddress{resource, false, memory->second, resource::host_copy_made(resource)});
  (void)feed(address, std::move(found), Fill::Unmap, false, 0);
}

void object_made(object::This resource, const std::shared_ptr<resource::HostTexture>& host) {
  if (resource::host_wrote(resource)) return;
  const auto memory = resource::texture_memory(resource);
  if (!memory) return;
  const u64 address = reinterpret_cast<u64>(memory->first);
  u32 from = 0;
  {
    const std::lock_guard lock(g_objects_mu);
    const auto p = g_objects.filled.find(address);
    if (p == g_objects.filled.end() || !p->second.told) return;
    from = p->second.from;
  }
  const resource::Creation kind = resource::creation(resource);
  std::vector<resource::AtAddress> found;
  found.push_back(resource::AtAddress{resource, kind == resource::Creation::PlacedView, memory->second, host});
  (void)feed(address, std::move(found), Fill::Made, false, from);
}

bool object_told(object::This resource) {
  const auto memory = resource::texture_memory(resource);
  if (!memory) return false;
  const std::lock_guard lock(g_objects_mu);
  const auto p = g_objects.filled.find(reinterpret_cast<u64>(memory->first));
  return p != g_objects.filled.end() && p->second.told;
}

void video_written(const std::function<usize(usize)>& bound, usize player, u32 set,
                   std::span<const std::pair<u32, usize>> planes) {
  {
    const std::lock_guard lock(g_objects_mu);
    g_objects.last_set.insert_or_assign(player, set);
  }
  for (const auto& [plane, at] : planes) video_plane(bound ? bound(at) : at, at, plane, set);
}

void install() {
  resource::ResourceHooks r = resource::resource_hooks();
  r.texevents_object_created = [](object::This resource, resource::Creation kind) { object_created(resource, kind); };
  r.texevents_object_made = [](object::This resource, const std::shared_ptr<resource::HostTexture>& host) {
    object_made(resource, host);
  };
  r.texevents_object_released = [](object::This resource) { object_released(resource); };
  r.texevents_object_mapped = [](object::This resource) { object_mapped(resource); };
  r.texevents_object_unmapped = [](object::This resource) { object_unmapped(resource); };
  resource::set_resource_hooks(r);

  descriptor::DescriptorHooks d = descriptor::descriptor_hooks();
  d.texevents_slot_freed = [](u64 handle) { slot_freed(handle); };
  d.texevents_takes = [](const descriptor::View& view) { return takes(view); };
  d.texevents_placed = [](const descriptor::View& view) { placed(view); };
  d.texevents_left = [](const descriptor::View& view) { left(view); };
  d.texevents_slot_writing = [](u64 handle, u64 key) { slot_writing(handle, key); };
  d.texevents_slot_written = [](u64 handle) { slot_written(handle); };
  descriptor::set_descriptor_hooks(d);

  namespace dh = descriptor::host;
  dh::HostHooks h = dh::host_hooks();
  h.texevents_linger_over = [](u64 handle) { return linger_over(handle); };
  h.texevents_freed_held = [](u64 handle, const descriptor::View* view, bool for_draw) {
    return freed_held(handle, view, for_draw);
  };
  h.texevents_not_shown = [](u64 handle) { not_shown(handle); };
  h.texevents_not_held = [](u64 handle) { not_held(handle); };
  h.texevents_record_as_made = [](u64 handle) { record_as_made(handle); };
  h.texevents_unshown = [](u64 handle) { unshown(handle); };
  h.texevents_hold = [](u64 handle, u64 key, const descriptor::View& view, bool for_draw) {
    Hold decided = hold(handle, key, view, for_draw);
    dh::Hold out;
    out.keep = decided.keep;
    if (decided.keep) return out;
    if (decided.making) out.making = std::make_shared<Making>(*decided.making);
    out.found = std::make_shared<Found>(std::move(decided.found));
    return out;
  };
  h.texevents_found_take = [](const std::shared_ptr<void>& found) {
    return found ? to_event(*std::static_pointer_cast<Found>(found)) : dh::EventFound{};
  };
  h.texevents_slot_made = [](const std::shared_ptr<void>& making) {
    if (making) slot_made(*std::static_pointer_cast<Making>(making));
  };
  h.texevents_lookup = [](const descriptor::View& view) { return to_event(lookup(view)); };
  h.texevents_object_told = [](object::This resource) { return object_told(resource); };
  h.texevents_peek_ready = [](const descriptor::View& view) { return peek_ready(view); };
  dh::set_host_hooks(h);
}

namespace detail {

ObjectSizes object_sizes() {
  const std::lock_guard lock(g_objects_mu);
  return ObjectSizes{g_objects.filled.size(), g_objects.fed.size(), g_objects.open.size()};
}

void reset_objects() {
  Objects dropped;
  const std::lock_guard lock(g_objects_mu);
  std::swap(dropped, g_objects);
  g_any_fed.store(false, kRelaxed);
  t_unlocking = 0;
}

}  // namespace detail

}  // namespace larp::gpu::texevents
