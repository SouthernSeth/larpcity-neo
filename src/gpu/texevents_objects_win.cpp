// texevents.rs's texture objects: a texture object the title fills goes to
// its host copy at the title's statements about its memory, and the hooks of
// the modules that call into texevents; with the diagnostics, their counts,
// the check of fed textures at their uses and what was seen of each object.
#include <windows.h>
#include <d3d12.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <format>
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

using detail::add;
using Clock = std::chrono::steady_clock;

std::optional<Clock::time_point> began() {
  if (!diagnostics()) return std::nullopt;
  return Clock::now();
}
u64 us_since(const std::optional<Clock::time_point>& at) {
  if (!at) return 0;
  return static_cast<u64>(std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - *at).count());
}
u64 minus(u64 a, u64 b) noexcept { return a > b ? a - b : 0; }

// What filled an object's host copy last.
enum class FillKind : u8 { Made, Unmap, Video };
struct Fill {
  FillKind kind = FillKind::Made;
  // The video write-back's plane (Y, cR, cB, A, H) and set.
  u32 plane = 0;
  u32 set = 0;
  friend bool operator==(const Fill&, const Fill&) = default;
};
constexpr Fill kMade{FillKind::Made}, kUnmap{FillKind::Unmap};

// As the Rust's `Debug` says it (the check's lines).
std::string fill_text(const Fill& f) {
  switch (f.kind) {
    case FillKind::Made:
      return "Made";
    case FillKind::Unmap:
      return "Unmap";
    case FillKind::Video:
      break;
  }
  return std::format("Video {{ plane: {}, set: {} }}", f.plane, f.set);
}

// Where one class of event counts its uploads (stats): textures uploaded,
// their bytes, and textures not uploaded, each two (by kind: a texture placed
// views show, the title's own object); whether a texture the host wrote is
// uploaded too (a lock's write).
struct Counts {
  usize textures;
  usize bytes;
  usize left;
  bool host_wrote;
};
constexpr Counts kVideoCounts{stats::VIDEO_TEXTURES, stats::VIDEO_BYTES, stats::VIDEO_LEFT, false};
constexpr Counts kUnmapCounts{stats::UNMAP_TEXTURES, stats::UNMAP_BYTES, stats::UNMAP_LEFT, false};
constexpr Counts kMadeCounts{stats::MADE_TEXTURES, stats::MADE_BYTES, stats::MADE_LEFT, false};
constexpr Counts kLockCounts{stats::LOCK_TEXTURES, stats::LOCK_BYTES, stats::LOCK_LEFT, true};

// What is known of the memory at an address the title stated or an event
// filled from.
struct Filled {
  Fill fill;
  // The title stated the memory (an unmap that wrote, a video plane): host
  // copies made there later are filled at their making.
  bool told = false;
  // The first level the last event read, and the pieces of the memory that
  // hold its levels (none: all `size`).
  u32 from = 0;
  std::vector<std::pair<u64, u64>> runs;
  u64 events = 0;
  // The bytes the last event's textures take, the hash of the runs read
  // (with the check), its frame, and the frame of the last check at a use.
  usize size = 0;
  std::optional<std::array<u8, 32>> hash;
  u64 frame = 0;
  u64 checked = 0;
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

// What is known of a title texture (diagnostics): its creation and the
// title's return chain then, its maps, its unmaps of a read lock, of a lock
// that may write, with no mode; uploads at its events and the frame of the
// last; the bytes of its last fill's read that were not there.
struct Seen {
  std::optional<resource::Creation> creation;
  std::array<u64, 6> chain{};
  u64 maps = 0;
  std::array<u64, 3> unmaps{};
  u64 fills = 0;
  u64 filled = 0;
  u64 missing = 0;
};

struct Objects {
  std::map<u64, Filled> filled;
  std::unordered_map<usize, Fed> fed;
  std::unordered_map<usize, Open> open;
  // The set each video player wrote back last.
  std::unordered_map<usize, u32> last_set;
  // Diagnostics: what is known of each title texture, by resource.
  std::unordered_map<usize, Seen> seen;
};

std::mutex g_objects_mu;
Objects g_objects;
std::atomic<bool> g_any_fed{false};
// Fed textures found changed after their event at a use, since the start:
// video planes, other texture objects.
std::array<std::atomic<u64>, 2> g_changed_all{};

std::string_view creation_name(resource::Creation c) {
  switch (c) {
    case resource::Creation::Address:
      return "the title's object at an address";
    case resource::Creation::Committed:
      return "committed";
    case resource::Creation::Heap:
      return "placed in a heap";
    case resource::Creation::PlacedView:
      break;
  }
  return "made for placed views at an object's memory";
}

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
  if (fill == kMade) return;
  const u64 frame = detail::frame_now();
  const std::lock_guard lock(g_objects_mu);
  Filled& p = g_objects.filled[address];
  p.fill = fill;
  p.told = true;
  p.from = from;
  p.runs.clear();
  p.events += 1;
  p.size = 0;
  p.hash.reset();
  p.frame = frame;
  p.checked = 0;
}

struct Job {
  object::This resource = nullptr;
  usize kind = 0;
  std::shared_ptr<resource::HostTexture> host;
  tex::Layout layout;
  std::shared_ptr<const detail::Footprints> footprints;
  std::vector<std::pair<u64, u64>> runs;
};

// Uploads the memory at `address` into the host copies of the
// textures `found` there, from level `from` on; how many were uploaded,
// counted in `counts`. `unmade`: those with no host copy yet.
usize feed_made(u64 address, std::vector<resource::AtAddress> found, Fill fill, const Counts& counts, u32 from,
                std::vector<object::This>& unmade) {
  std::vector<Job> jobs;
  jobs.reserve(found.size());
  for (resource::AtAddress& t : found) {
    const usize kind = t.placed ? 0 : 1;
    if (!t.host) {
      add(counts.left + kind, 1);
      unmade.push_back(t.resource);
      continue;
    }
    const std::shared_ptr<resource::HostTexture> host = std::move(t.host);
    if ((!counts.host_wrote && resource::host_wrote(t.resource)) || (t.placed && !resource::evented(t.resource))) {
      add(counts.left + kind, 1);
      continue;
    }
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
    if (!layout || from >= layout->desc.mips) {
      add(counts.left + kind, 1);
      continue;
    }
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
      if (!worked) {
        add(counts.left + kind, 1);
        continue;
      }
      footprints = std::make_shared<const detail::Footprints>(std::move(*worked));
      const std::lock_guard lock(g_objects_mu);
      if (const auto f = g_objects.fed.find(key); f != g_objects.fed.end())
        f->second.footprints.emplace_back(first, footprints);
    }
    jobs.push_back(Job{t.resource, kind, host, std::move(*layout), std::move(footprints), std::move(runs)});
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
  std::vector<std::pair<u64, u64>> runs = detail::union_runs(std::move(all));
  std::vector<std::pair<object::This, std::shared_ptr<resource::HostTexture>>> fed;
  fed.reserve(jobs.size());
  u64 missing = 0;
  const std::span<const u8> tiled = detail::title_runs(address, size, runs, detail::Reader::Object, missing);
  std::optional<std::array<u8, 32>> hash;
  if (diagnostics()) hash = detail::hash_runs(tiled, runs);
  for (Job& j : jobs) {
    // A host copy fed already that misses an event keeps the last one's
    // contents: counted apart.
    std::optional<Cut> cut = upload_memory(j.footprints->total);
    if (!cut) {
      add(j.host->fed() ? stats::EVENT_LOST : counts.left + j.kind, 1);
      continue;
    }
    if (!detail::detile_into(j.layout, tiled.first(static_cast<usize>(j.layout.size)), cut->data,
                             j.footprints->parts)) {
      add(stats::NOT_DETILED, 1);
      if (j.host->fed()) add(stats::EVENT_LOST, 1);
      continue;
    }
    ObjectUpload upload;
    upload.host = j.host;
    upload.copies.reserve(j.footprints->parts.size());
    for (usize i = 0; i < j.footprints->parts.size() && i < j.footprints->subresources.size(); ++i) {
      PlacedFootprint footprint = j.footprints->parts[i].footprint;
      footprint.offset += cut->offset;
      upload.copies.emplace_back(j.footprints->subresources[i], footprint);
    }
    upload.buffer = std::move(cut->buffer);
    add(counts.textures + j.kind, 1);
    add(counts.bytes + j.kind, j.footprints->total);
    // Queued before the host copy is said fed: a list that finds it fed is
    // submitted after this upload's drain.
    detail::push_object(std::move(upload));
    fed.emplace_back(j.resource, std::move(j.host));
  }
  const usize uploaded = fed.size();
  if (uploaded == 0) {
    stated(address, fill, from);
    return 0;
  }
  for (const auto& [resource, host] : fed) {
    if (!host->feed()) g_any_fed.store(true, kRelaxed);
    if (diagnostics()) {
      const u64 frame = detail::frame_now();
      const std::lock_guard lock(g_objects_mu);
      if (const auto s = g_objects.seen.find(key_of(resource)); s != g_objects.seen.end()) {
        s->second.fills += 1;
        s->second.filled = frame;
        s->second.missing = missing;
      }
    }
  }
  const u64 frame = detail::frame_now();
  const std::lock_guard lock(g_objects_mu);
  Filled& p = g_objects.filled[address];
  p.fill = fill;
  p.told = p.told || fill != kMade;
  p.from = from;
  p.runs = std::move(runs);
  p.events += 1;
  p.size = size;
  p.hash = hash;
  p.frame = frame;
  p.checked = 0;
  return uploaded;
}

usize feed(u64 address, std::vector<resource::AtAddress> found, Fill fill, const Counts& counts, u32 from) {
  std::vector<object::This> unmade;
  const usize uploaded = feed_made(address, std::move(found), fill, counts, from, unmade);
  // (A statement of the title's about a texture with no host copy yet: the
  // copy is made at the statement's drain, not at a use.)
  for (const object::This resource : unmade)
    if (resource::host_copy_stated(resource) && diagnostics())
      if (const auto making = texevents_hooks().descriptor_copy_at_statement; making != nullptr) making();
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
    add(stats::LOCK_EXCLUDED, 1);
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
    p.fill = kUnmap;
    p.told = true;
  }
  std::shared_ptr<resource::HostTexture> host = resource::host_copy_made(resource);
  if (wrote) add(stats::LOCK_OF_HOST_WROTE, 1);
  const auto list_write = texevents_hooks().resource_take_list_write;
  const bool list_wrote = diagnostics() && host && list_write != nullptr && list_write(*host);
  if (first) {
    static std::atomic<u64> named{0};
    if (named.fetch_add(1, kRelaxed) < 64) {
      const char* const condition =
          flagged && wrote ? "its flags (target or unordered access) and a host copy or resolve into it"
          : flagged        ? "its flags (target or unordered access)"
                           : "a host copy or resolve into it (host_wrote)";
      log_text(
          Level::Debug, kModule,
          "texture events: the first lock that writes a texture the host writes or wrote: its lock writes go into "
          "its host copy from now on resource=" +
              hex(key_of(resource)) + " at=" + hex(address) + " shape=" + resource::shape(resource) +
              " condition=" + condition + " mode=" + std::to_string(mode) + " host_copy=" +
              (host ? "made, in host layouts " + layouts_text(*host) : std::string("none yet (its making fills it)")) +
              " seen=" + (diagnostics() ? seen(resource) : std::string("(its creation chain: diagnostics builds)")));
    }
  }
  if (list_wrote) {
    add(stats::LOCK_GPU_WROTE, 1);
    static std::atomic<u64> said{0};
    if (said.fetch_add(1, kRelaxed) < 16)
      log_text(Level::Warn, kModule,
               "texture events: a lock wrote a texture a list recorded in a write state since its last upload at a "
               "lock (or since its host copy was made): what a GPU writer left where the lock did not write is "
               "replaced by title memory's bytes resource=" +
                   hex(key_of(resource)) + " shape=" + resource::shape(resource) +
                   " host_wrote=" + (wrote ? "true" : "false") + " mode=" + std::to_string(mode));
  }
  if (!host) {
    add(stats::LOCK_NO_HOST, 1);
    return;
  }
  std::vector<resource::AtAddress> found;
  found.push_back(resource::AtAddress{resource, false, memory->second, std::move(host)});
  (void)feed(address, std::move(found), kUnmap, kLockCounts, 0);
}

void video_plane(u64 address, usize at, u32 plane, u32 set) {
  std::vector<resource::AtAddress> found = resource::textures_at(address);
  if (found.empty()) {
    add(stats::VIDEO_NO_TEXTURE, 1);
    static std::atomic<u64> said{0};
    if (said.fetch_add(1, kRelaxed) < 16) {
      log_text(Level::Warn, kModule,
               "texture events: a video plane written back with no texture the title fills at its address window_b=" +
                   hex(address) + " window_a=" + hex(at) + " plane=" + std::to_string(plane) + " set=" +
                   std::to_string(set) + " object_at_window_a=" + (resource::textures_at(at).empty() ? "false" : "true"));
    }
    return;
  }
  if (feed(address, std::move(found), Fill{FillKind::Video, plane, set}, kVideoCounts, 0) > 0)
    add(stats::VIDEO_PLANES, 1);
}

descriptor::host::EventFound to_event(const Found& found) {
  descriptor::host::EventFound e;
  if (!found.ok()) return e;
  e.found = true;
  e.hosted = found.hosted;
  e.texture = found.hosted->texture(Maker::Slot);
  e.words = found.words;
  return e;
}

}  // namespace

void unlocking(std::optional<u8> mode) { t_unlocking = mode.value_or(0); }

void video_skipped(VideoSkip why) {
  add(why == VideoSkip::NoTextures   ? stats::VIDEO_SKIP_NO_TEXTURES
      : why == VideoSkip::NotPlaying ? stats::VIDEO_SKIP_NOT_PLAYING
                                     : stats::VIDEO_SKIP_SET,
      1);
}

void object_created(object::This resource, resource::Creation kind) {
  if (resource::title_fills(resource)) add(stats::OBJECT_CREATED + static_cast<usize>(kind), 1);
  // A texture created over memory: what was known of the memory is another
  // texture's. (A placed view's object is made for memory the title stated.)
  if (kind != resource::Creation::PlacedView) {
    if (const auto memory = resource::texture_memory(resource)) {
      const std::lock_guard lock(g_objects_mu);
      g_objects.filled.erase(reinterpret_cast<u64>(memory->first));
    }
  }
  if (diagnostics()) {
    const std::array<u64, 6> chain = detail::title_chain();
    const std::lock_guard lock(g_objects_mu);
    g_objects.seen.insert_or_assign(key_of(resource), Seen{kind, chain});
  }
}

void object_released(object::This resource) {
  // (What is dropped is let go outside the lock.)
  std::optional<Fed> fed;
  const std::lock_guard lock(g_objects_mu);
  if (auto node = g_objects.fed.extract(key_of(resource)); !node.empty()) fed = std::move(node.mapped());
  g_objects.open.erase(key_of(resource));
  g_objects.seen.erase(key_of(resource));
}

void object_mapped(object::This resource) {
  const u64 frame = detail::frame_now();
  const std::lock_guard lock(g_objects_mu);
  g_objects.open[key_of(resource)].maps.push_back(frame);
  if (const auto s = g_objects.seen.find(key_of(resource)); s != g_objects.seen.end()) s->second.maps += 1;
}

void object_unmapped(object::This resource) {
  const u8 mode = t_unlocking;
  const bool flagged = !resource::title_fills(resource);
  const bool wrote = resource::host_wrote(resource);
  const bool host_side = flagged || wrote;
  add(stats::UNMAPS_SEEN, 1);
  if (mode == 0)
    add(stats::UNMAP_NO_MODE + (host_side ? 1 : 0), 1);
  else if (mode == kReadLock)
    add(stats::UNMAP_READ, 1);
  // A read lock writes nothing; an unmap with no lock mode is not a
  // statement that the title wrote.
  bool written = mode != kReadLock;
  bool stated_now = mode != 0 && mode != kReadLock;
  const u64 frame = detail::frame_now();
  {
    const std::lock_guard lock(g_objects_mu);
    const usize key = key_of(resource);
    if (const auto s = g_objects.seen.find(key); s != g_objects.seen.end())
      s->second.unmaps[mode == kReadLock ? 0 : mode == 0 ? 2 : 1] += 1;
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
        add(stats::UNMAP_KEPT_OPEN, 1);
        open.written = false;
        open.stated = false;
      } else {
        // Not the last unmap.
        add(stats::UNMAP_NOT_LAST, 1);
        return;
      }
    }
  }
  if (!written) return;
  if (host_side) {
    add(stats::UNMAP_HOST, 1);
    if (stated_now) lock_written(resource, mode, flagged, wrote);
    return;
  }
  if (!resource::evented(resource)) {
    add(stats::UNMAP_NOT_EVENTED, 1);
    return;
  }
  const auto memory = resource::texture_memory(resource);
  if (!memory) return;
  add(stats::UNMAPS_WRITTEN, 1);
  const u64 address = reinterpret_cast<u64>(memory->first);
  std::vector<resource::AtAddress> found;
  if (resource::addressed(resource))
    found = resource::textures_at(address);
  else
    found.push_back(resource::AtAddress{resource, false, memory->second, resource::host_copy_made(resource)});
  if (feed(address, std::move(found), kUnmap, kUnmapCounts, 0) == 0) add(stats::UNMAP_NO_HOST, 1);
}

void object_made(object::This resource, const std::shared_ptr<resource::HostTexture>& host) {
  if (resource::host_wrote(resource)) {
    add(stats::MADE_HOST_WROTE, 1);
    return;
  }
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
  add(stats::OBJECT_MADE + static_cast<usize>(kind), 1);
  std::vector<resource::AtAddress> found;
  found.push_back(resource::AtAddress{resource, kind == resource::Creation::PlacedView, memory->second, host});
  (void)feed(address, std::move(found), kMade, kMadeCounts, from);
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
  const auto at_start = began();
  add(stats::VIDEO_WRITEBACKS, 1);
  bool same = false;
  {
    const std::lock_guard lock(g_objects_mu);
    const auto [it, fresh] = g_objects.last_set.try_emplace(player, set);
    same = !fresh && it->second == set;
    it->second = set;
  }
  if (same) add(stats::VIDEO_SAME_SET, 1);
  for (const auto& [plane, at] : planes) video_plane(bound ? bound(at) : at, at, plane, set);
  add(stats::VIDEO_US, us_since(at_start));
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
    if (!found) return dh::EventFound{};
    Found& taken = *std::static_pointer_cast<Found>(found);
    taken.take();
    return to_event(taken);
  };
  h.texevents_slot_made = [](const std::shared_ptr<void>& making) {
    if (making) slot_made(*std::static_pointer_cast<Making>(making));
  };
  h.texevents_lookup = [](const descriptor::View& view) { return to_event(lookup(view)); };
  h.texevents_object_told = [](object::This resource) { return object_told(resource); };
  dh::set_host_hooks(h);
}

// ---- Diagnostics ----

namespace {

// The check at a use of a fed texture: its memory now against its hash at
// the address's last event, at most once a frame per address; of textures
// other than video planes at most 64 MiB hashed a frame.
void fed_check(object::This resource) {
  constexpr u64 kObjectBytes = u64{64} << 20;
  static std::atomic<u64> checked_frame{~u64{0}};
  static std::atomic<u64> spent{0};
  const auto memory = resource::texture_memory(resource);
  if (!memory) return;
  const u64 address = reinterpret_cast<u64>(memory->first);
  const u64 frame = detail::frame_now();
  if (checked_frame.exchange(frame, kRelaxed) != frame) spent.store(0, kRelaxed);
  usize size = 0;
  std::vector<std::pair<u64, u64>> runs;
  std::array<u8, 32> hash{};
  u64 events = 0;
  Fill fill;
  {
    const std::lock_guard lock(g_objects_mu);
    if (const auto o = g_objects.open.find(key_of(resource)); o != g_objects.open.end() && o->second.recent(frame)) {
      add(stats::CHECK_MAPPED, 1);
      return;
    }
    const auto at = g_objects.filled.find(address);
    if (at == g_objects.filled.end()) return;
    Filled& p = at->second;
    if (p.checked == frame) return;
    const bool video = p.fill.kind == FillKind::Video;
    if (!video && spent.load(kRelaxed) + p.size > kObjectBytes) {
      add(stats::CHECK_OVER, 1);
      return;
    }
    p.checked = frame;
    runs = p.runs.empty() ? std::vector<std::pair<u64, u64>>{{0, p.size}} : p.runs;
    if (!p.hash) return;
    size = p.size;
    hash = *p.hash;
    events = p.events;
    fill = p.fill;
  }
  const bool video = fill.kind == FillKind::Video;
  if (!video) spent.fetch_add(size, kRelaxed);
  const auto at_start = Clock::now();
  u64 missing = 0;
  const std::array<u8, 32> now =
      detail::hash_runs(detail::title_runs(address, size, runs, detail::Reader::Check, missing), runs);
  u64 read = 0;
  for (const auto& run : runs) read += run.second;
  add(stats::CHECK_BYTES, read);
  add(video ? stats::VIDEO_CHECKED : stats::OBJECT_CHECKED, 1);
  if (now != hash) {
    // Counted once per change: the hash now stands for the event's.
    std::optional<u64> since;
    {
      const std::lock_guard lock(g_objects_mu);
      if (const auto at = g_objects.filled.find(address); at != g_objects.filled.end() && at->second.events == events) {
        at->second.hash = now;
        since = minus(frame, at->second.frame);
      }
    }
    if (since) {
      add(video ? stats::VIDEO_CHANGED : stats::OBJECT_CHANGED, 1);
      g_changed_all[video ? 0 : 1].fetch_add(1, kRelaxed);
      static std::array<std::atomic<u64>, 2> said{};
      if (said[video ? 0 : 1].fetch_add(1, kRelaxed) < 16) {
        if (video) {
          detail::emit(std::format("texture events: a video plane changed after its event (its bytes at a use differ "
                                   "from those its last write-back uploaded, and no write-back came since) "
                                   "address={:#x} size={} plane={} set={} frames_since_event={}",
                                   address, size, fill.plane, fill.set, *since),
                       true);
        } else {
          const auto describe = texevents_hooks().resource_describe_at;
          detail::emit(std::format("texture events: a texture object changed after its event (its bytes at a use "
                                   "differ from those its last event uploaded, and no event came since: a writer with "
                                   "no event) address={:#x} size={} event={} frames_since_event={} texture={}",
                                   address, size, fill_text(fill), *since,
                                   describe != nullptr ? describe(address, resource) : std::string()),
                       true);
        }
      }
    }
  }
  add(stats::CHECK_US,
      static_cast<u64>(std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - at_start).count()));
}

}  // namespace

bool serves(object::This resource) {
  if (!g_any_fed.load(kRelaxed)) return false;
  const std::shared_ptr<resource::HostTexture> host = resource::host_copy_made(resource);
  if (!host || !host->fed()) return false;
  add(stats::SERVED, 1);
  if (diagnostics()) fed_check(resource);
  return true;
}

void drawn_object(object::This resource) {
  const auto bound = texevents_hooks().texlevels_bound;
  if (!diagnostics() || bound == nullptr || resource == nullptr || !resource::evented(resource)) return;
  const auto memory = resource::texture_memory(resource);
  if (!memory) return;
  u64 missing = 0;
  {
    const std::lock_guard lock(g_objects_mu);
    if (const auto s = g_objects.seen.find(key_of(resource)); s != g_objects.seen.end()) missing = s->second.missing;
  }
  const std::shared_ptr<resource::HostTexture> host = resource::host_copy_made(resource);
  if (!host || !host->fed()) return;
  const usize kind = missing > 0 ? kLevelsObjMissing : kLevelsObjFed;
  const resource::ResourceDesc& d = memory->second;
  LevelsTex tex;
  tex.address = reinterpret_cast<u64>(memory->first);
  if (const auto t = resource::texture_layout(d); t && !t->planes.empty()) tex.bytes = t->planes.front().layout.size;
  tex.width = d.width;
  tex.height = d.height;
  tex.slices = d.depth_or_array_size;
  tex.mips = d.mip_levels;
  tex.format = d.format;
  bound(kind, false, tex, 0, tex.mips, 0, 0);
}

std::string seen(object::This resource) {
  const u64 frame = detail::frame_now();
  const std::lock_guard lock(g_objects_mu);
  const auto s = g_objects.seen.find(key_of(resource));
  if (s == g_objects.seen.end()) return "nothing seen of it";
  const Seen& n = s->second;
  const auto open = g_objects.open.find(key_of(resource));
  return std::format(
      "created {} (the title's return chain {}), maps {} ({} open), unmaps of a read lock {}, of a lock that may "
      "write {}, with no lock mode {}, uploads at its events {} (the last {} frames ago)",
      n.creation ? creation_name(*n.creation) : std::string_view("before the texture events"),
      detail::chain_text(n.chain), n.maps, open != g_objects.open.end() ? open->second.maps.size() : 0, n.unmaps[0],
      n.unmaps[1], n.unmaps[2], n.fills, n.fills > 0 ? minus(frame, n.filled) : 0);
}

namespace detail {

void objects_lines(const std::array<u64, stats::COUNTS>& c, f64 frames) {
  using namespace stats;
  const auto per = [&](usize i) { return static_cast<f64>(c[i]) / frames; };
  const auto mb = [&](usize i) { return static_cast<f64>(c[i]) / 1e6 / frames; };
  emit(std::format(
      "  texture events per frame, video planes (tex_bink_writeback_frame_planes): write-backs {:.2f}, of them of the "
      "same set as the player's last {:.2f}; planes uploaded {:.2f}, into the textures placed views show {:.2f} "
      "({:.2f} MB) and into the title's own objects {:.2f} ({:.2f} MB), {:.2f} ms in the write-backs; planes with no "
      "texture at their address {:.2f} (expected 0); textures at a plane not uploaded (no host copy yet, no console "
      "layout, or written by the host): placed views' {:.2f}, the title's objects' {:.2f}; write-backs that did "
      "nothing: no plane textures of its own (player+408) {:.2f}, not playing (player+452) {:.2f}, set index past the "
      "sets {:.2f}",
      per(VIDEO_WRITEBACKS), per(VIDEO_SAME_SET), per(VIDEO_PLANES), per(VIDEO_TEXTURES), mb(VIDEO_BYTES),
      per(VIDEO_TEXTURES + 1), mb(VIDEO_BYTES + 1), static_cast<f64>(c[VIDEO_US]) / 1e3 / frames, per(VIDEO_NO_TEXTURE),
      per(VIDEO_LEFT), per(VIDEO_LEFT + 1), per(VIDEO_SKIP_NO_TEXTURES), per(VIDEO_SKIP_NOT_PLAYING),
      per(VIDEO_SKIP_SET)));
  const auto four = [&](usize i) {
    return std::format("{:.2f}/{:.2f}/{:.2f}/{:.2f}", per(i), per(i + 1), per(i + 2), per(i + 3));
  };
  emit(std::format(
      "  texture events per frame, texture objects the title fills (created at an address/committed/in a heap/for "
      "placed views at an object's memory): created {}; host copies made, filled from memory {} ({:.2f} into the "
      "title's objects, {:.2f} MB; {:.2f} for placed views, {:.2f} MB; not filled: the title's {:.2f}, placed views' "
      "{:.2f}; written by the host {:.2f}); unmaps of textures {:.2f}: of read locks {:.2f}, with no lock mode (not "
      "through tex_unlock) of title-filled textures {:.2f} (taken as writes) and of textures the host writes or wrote "
      "{:.2f} (expected 0), not the last open map {:.2f}; the last after a lock that may write {:.2f} (of them with "
      "older maps kept open {:.2f}): of a texture the host writes or wrote {:.2f} (uploaded into its own host copy at "
      "the lock {:.2f}, {:.2f} MB; no host copy yet, its making fills it {:.2f}; not uploaded: no console layout or "
      "upload memory {:.2f}, depth or multisampled {:.2f}, no lock mode stated: the count above; of them of a texture "
      "the host wrote by a copy {:.2f}, of a texture a list recorded in a write state since its last such upload "
      "{:.2f}: a GPU writer's bytes the lock did not write again are replaced), of one not following events {:.2f}, "
      "uploaded {:.2f} into the title's objects ({:.2f} MB) and {:.2f} into the textures placed views show ({:.2f} "
      "MB), with no host copy (its making fills it) {:.2f}; textures at its memory not uploaded (no host copy yet: its "
      "making fills it; no console layout, written by the host, or a texture for placed views that does not follow "
      "the object's events): the title's {:.2f}, placed views' {:.2f}; uses of a texture served by its events, video "
      "planes included {:.1f}; events a fed texture missed (no upload memory, not detiled) {:.2f} (expected 0)",
      four(OBJECT_CREATED), four(OBJECT_MADE), per(MADE_TEXTURES + 1), mb(MADE_BYTES + 1), per(MADE_TEXTURES),
      mb(MADE_BYTES), per(MADE_LEFT + 1), per(MADE_LEFT), per(MADE_HOST_WROTE), per(UNMAPS_SEEN), per(UNMAP_READ),
      per(UNMAP_NO_MODE), per(UNMAP_NO_MODE + 1), per(UNMAP_NOT_LAST),
      per(UNMAPS_WRITTEN) + per(UNMAP_HOST) + per(UNMAP_NOT_EVENTED), per(UNMAP_KEPT_OPEN), per(UNMAP_HOST),
      per(LOCK_TEXTURES + 1), mb(LOCK_BYTES + 1), per(LOCK_NO_HOST), per(LOCK_LEFT + 1), per(LOCK_EXCLUDED),
      per(LOCK_OF_HOST_WROTE), per(LOCK_GPU_WROTE), per(UNMAP_NOT_EVENTED), per(UNMAP_TEXTURES + 1),
      mb(UNMAP_BYTES + 1), per(UNMAP_TEXTURES), mb(UNMAP_BYTES), per(UNMAP_NO_HOST), per(UNMAP_LEFT + 1),
      per(UNMAP_LEFT), per(SERVED), per(EVENT_LOST)));
  if (!diagnostics()) return;
  emit(std::format(
      "  texture events checked per frame: {:.1f} MB hashed again in {:.2f} ms on the submitting thread and at uses of "
      "fed textures (the check's own cost); video planes checked at a use {:.2f}, changed after their event {:.2f} "
      "(expected 0; {} since the start, the first 16 named); other texture objects checked at a use {:.2f}, changed "
      "after their event {:.2f} (expected 0: a writer with no event; {} since the start, the first 16 named), not "
      "looked at with a map open {:.2f}, over the bytes a frame {:.2f}",
      mb(CHECK_BYTES), static_cast<f64>(c[CHECK_US]) / 1e3 / frames, per(VIDEO_CHECKED), per(VIDEO_CHANGED),
      g_changed_all[0].load(kRelaxed), per(OBJECT_CHECKED), per(OBJECT_CHANGED), g_changed_all[1].load(kRelaxed),
      per(CHECK_MAPPED), per(CHECK_OVER)));
}

void reset_objects_seen() {
  for (auto& n : g_changed_all) n.store(0, kRelaxed);
  const std::lock_guard lock(g_objects_mu);
  g_objects.seen.clear();
}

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
