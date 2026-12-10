// copyback.rs (larp-gpu 06c7b857): the read Maps of textures the card writes (mapped), the list behind a submission
// that copies them and the readback objects back (behind), the copies' runs (ran), and install(); its diagnostics
// (the switch for the whole module, the check, the report). See copyback.h. Every call outside the module is a
// CopiesCalls entry (real ones in copyback_win.cpp).
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstring>
#include <format>
#include <mutex>
#include <string>

#include "larp/gpu/copyback.h"
#include "larp/gpu/shadow_copy.h"
#include "larp/gpu/shadow_lookup.h"

namespace larp::gpu::copyback {

CopiesCalls real_copies_calls() noexcept;  // copyback_win.cpp

#if !defined(_WIN32)
CopiesCalls real_copies_calls() noexcept { return {}; }  // nothing to call: the module runs on Windows only
#endif

namespace {

constexpr auto kRelaxed = std::memory_order_relaxed;

std::atomic<const CopiesCalls*> g_calls{nullptr};

const CopiesCalls& calls() noexcept { return copies_calls(); }

// Said once (once!): each site its own.
bool first_time(std::atomic<bool>& said) noexcept { return !said.exchange(true, kRelaxed); }
std::atomic<bool> g_once_offset, g_once_refused;

// ----- Counts -----

// Texture Maps seen (mapped): of a read lock of a texture the host writes or wrote; of a read lock of one the title
// fills that the host never wrote (left alone); of a lock that may write; whose out pointer is not a lock of
// tex_lock's for this resource. Read Maps of a texture the host writes or wrote: answered with its readback buffer;
// with title memory, as the buffer was refused, or as the lock's offset of the subresource is not 0.
constexpr usize kMapRead = 0;
constexpr usize kMapReadTitle = 1;
constexpr usize kMapWrite = 2;
constexpr usize kMapNoLock = 3;
constexpr usize kMapBuffer = 4;
constexpr usize kMapRefused = 5;
constexpr usize kMapOffset = 6;
// The water samplers' calls the check saw (diagnostics), by set; of set B's, those of a slot whose written flag is
// not set (the title reads zeros by its own rule).
constexpr usize kWaterReads = 7;  // + set
constexpr usize kWaterUnwritten = 9;
constexpr usize N = kMapCounts;
static_assert(kWaterUnwritten + 1 == N);

std::array<std::atomic<u64>, N> g_ever{};

void add(usize i, u64 n) { g_ever[i].fetch_add(n, kRelaxed); }

usize le_usize(const u8* bytes) {
  usize v = 0;
  std::memcpy(&v, bytes, sizeof v);  // little-endian target
  return v;
}

// Whether the Arc in `items[index]` (its host copy) is the first occurrence of that allocation.
bool first_pointer(std::span<const Work> items, usize index) {
  const resource::HostTexture* const current = items[index].second.get();
  return std::none_of(items.begin(), items.begin() + static_cast<std::ptrdiff_t>(index),
                      [&](const Work& item) { return item.second.get() == current; });
}

// The mode of the title's lock this Map of texture `resource` serves, if `out` is that lock. tex_lock 0x145121690
// maps a texture with Map (sub 0, the subresource's range, out = the lock itself), so `out` is a rage_tex_lock whose
// +0x30 is the title's texture, whose +0x20 is this resource, and whose +0x3C is the mode the caller set (1 read, 2
// write, 3 read-write, 4 discard, 5 no-overwrite). Anything else has no mode here.
std::optional<u8> lock_mode(resource::This resource, u8** out) {
  const CopiesCalls& c = calls();
  std::array<u8, 64> lock{};
  if (out == nullptr || !c.read_title(reinterpret_cast<usize>(out), lock)) return std::nullopt;
  const usize object = le_usize(&lock[0x30]);
  if (object == 0) return std::nullopt;
  std::array<u8, 8> d3d{};
  if (!c.read_title(object + 0x20, d3d) || le_usize(d3d.data()) != reinterpret_cast<usize>(resource)) {
    return std::nullopt;
  }
  return lock[0x3C];
}

// -1: LARP_DIAGNOSTICS decides; 0, 1: set by the tests.
std::atomic<int> g_forced{-1};

// `v` with `precision` decimals, as the Rust's `{:.N}` says it.
std::string num(f64 v, int precision) {
  if (std::isnan(v)) return "NaN";
  return std::format("{:.{}f}", v, precision);
}

}  // namespace

bool diagnostics() noexcept {
  const int forced = g_forced.load(kRelaxed);
#if defined(LARP_DIAGNOSTICS)
  return forced != 0;
#else
  return forced > 0;
#endif
}

void detail::set_diagnostics(std::optional<bool> on) noexcept { g_forced.store(on ? (*on ? 1 : 0) : -1, kRelaxed); }

const CopiesCalls& copies_calls() noexcept {
  if (const CopiesCalls* c = g_calls.load(std::memory_order_acquire)) return *c;
  static const CopiesCalls* const real = new CopiesCalls(real_copies_calls());
  return *real;
}

void set_copies_calls(const CopiesCalls& c) noexcept {
  const CopiesCalls r = real_copies_calls();
  auto* t = new CopiesCalls(c);  // kept for the program's life: a reader may hold the old one
#define LARP_COPIES_FILL(e) \
  if (t->e == nullptr) t->e = r.e;
  LARP_COPIES_FILL(read_title)
  LARP_COPIES_FILL(title_fills)
  LARP_COPIES_FILL(host_wrote)
  LARP_COPIES_FILL(texture_buffer)
  LARP_COPIES_FILL(written)
  LARP_COPIES_FILL(record)
  LARP_COPIES_FILL(not_recorded)
  LARP_COPIES_FILL(sent)
  LARP_COPIES_FILL(ran)
  LARP_COPIES_FILL(copies)
  LARP_COPIES_FILL(readbacks_record)
  LARP_COPIES_FILL(readbacks_not_recorded)
  LARP_COPIES_FILL(readbacks_recorded)
  LARP_COPIES_FILL(frame_current)
  LARP_COPIES_FILL(bracket)
  LARP_COPIES_FILL(record_textures)
  LARP_COPIES_FILL(record_behind)
  LARP_COPIES_FILL(warn)
  LARP_COPIES_FILL(judge_read)
  LARP_COPIES_FILL(report_buffers)
  LARP_COPIES_FILL(report_readbacks)
  LARP_COPIES_FILL(debug)
#undef LARP_COPIES_FILL
  g_calls.store(t, std::memory_order_release);
}

u64 map_ever(usize i) noexcept { return i < N ? g_ever[i].load(kRelaxed) : 0; }

// ----- Read Maps -----

std::optional<u8*> mapped(resource::This resource, const void* read, u8** out) {
  const CopiesCalls& c = calls();
  constexpr u8 kRead = 1;
  const std::optional<u8> mode = lock_mode(resource, out);
  if (!mode) {
    add(kMapNoLock, 1);
    return std::nullopt;
  }
  if (*mode != kRead) {
    add(kMapWrite, 1);
    return std::nullopt;
  }
  if (c.title_fills(resource) && !c.host_wrote(resource)) {
    add(kMapReadTitle, 1);
    return std::nullopt;
  }
  add(kMapRead, 1);
  // The read range's start (D3D12_RANGE::Begin): the offset the title adds to the answer.
  std::array<u8, 8> begin{};
  const usize offset =
      read == nullptr || !c.read_title(reinterpret_cast<usize>(read), begin) ? 0 : le_usize(begin.data());
  if (offset != 0) {
    add(kMapOffset, 1);
    if (first_time(g_once_offset)) {
      c.warn("a read Map of a texture the card writes adds an offset to its answer: answered with title memory, "
             "which holds no copy of the card's");
    }
    return std::nullopt;
  }
  const std::expected<usize, std::string_view> buffer =
      c.texture_buffer(reinterpret_cast<usize>(resource), Case::ReadMap);
  if (buffer) {
    add(kMapBuffer, 1);
    if (diagnostics()) c.judge_read(*buffer);
    return reinterpret_cast<u8*>(*buffer);
  }
  add(kMapRefused, 1);
  if (first_time(g_once_refused)) {
    c.warn("a read Map of a texture the card writes has no readback buffer: answered with title memory, which "
           "holds no copy of the card's");
  }
  return std::nullopt;
}

// ----- The copies -----

ID3D12GraphicsCommandList* behind(std::span<const list::HostList* const> runs, u64 number,
                                  std::vector<usize>& moved) {
  const CopiesCalls& c = calls();
  if (runs.empty()) return nullptr;
  const list::HostList* const last = runs.back();
  // The textures read through a buffer that the runs' lists wrote.
  std::vector<Work> kept = c.written(runs);
  // The readback objects the runs' lists wrote.
  std::vector<readbacks::Copy> buffer_copies = c.copies(runs, number);
  if (kept.empty() && buffer_copies.empty()) return nullptr;
  const u64 frame = c.frame_current();
  // Every host texture copied, once. Behind the runs' lists each is in the layouts they leave it in: taken to where
  // a copy reads it, where those do not hold that, and back.
  std::vector<barriers::Texture> to;
  std::vector<barriers::Texture> from;
  for (usize i = 0; i < kept.size(); ++i) {
    if (!first_pointer(kept, i)) continue;
    const std::shared_ptr<resource::HostTexture>& copy = kept[i].second;
    auto [there, back] = c.bracket(*copy, barriers::kAccessCopySource);
    if (!there.empty()) moved.push_back(reinterpret_cast<usize>(copy.get()));
    to.insert(to.end(), there.begin(), there.end());
    from.insert(from.end(), back.begin(), back.end());
  }
  ID3D12GraphicsCommandList* const list = c.record_behind(*last, [&](ID3D12GraphicsCommandList* l) {
    // The textures are live (the runs and the work hold them).
    c.record_textures(l, to);
    c.record(l, kept);
    c.record_textures(l, from);
    c.readbacks_record(l, buffer_copies);
  });
  if (list == nullptr) {
    c.not_recorded(kept);
    c.readbacks_not_recorded(buffer_copies);
    return nullptr;
  }
  c.readbacks_recorded(last, std::move(buffer_copies), frame);
  c.sent(kept, frame);
  if (!kept.empty()) {
    std::vector<Back> backs;
    backs.reserve(kept.size());
    for (Work& w : kept) {
      backs.push_back(Back{std::move(w.first), frame});
      w.second.reset();  // as the Rust's into_iter drops it
    }
    if (c.defer_texture_backs != nullptr) c.defer_texture_backs(*last, std::move(backs));
  }
  return list;
}

void ran(std::vector<Back> backs) {
  const CopiesCalls& c = calls();
  for (Back& b : backs) {
    const std::shared_ptr<Kept> k = std::move(b.kept);  // let go at each turn, as the Rust's
    c.ran(*k, b.frame);
  }
}

// ----- The check (diagnostics) -----

void check::read_buffer(usize address) {
  if (!diagnostics()) return;
  calls().judge_read(address);
}

void check::read_views(usize query) {
  if (!diagnostics() || query == 0) return;
  // The title's query object, which the sampler reads (in place, as the Rust's).
  const u8* const at = reinterpret_cast<const u8*>(query);
  u32 count = 0;
  std::memcpy(&count, at + 12, sizeof count);
  const usize n = std::min<u32>(count, 3);
  for (usize k = 0; k < n; ++k) {
    for (const usize off : {24 + 32 * k, 120 + 32 * k}) calls().judge_read(le_usize(at + off));
  }
}

void check::read_water(WaterSet set, std::span<const usize> cpus, std::optional<bool> written) {
  if (!diagnostics()) return;
  add(kWaterReads + static_cast<usize>(set), 1);
  if (written == false) {
    add(kWaterUnwritten, 1);
    return;
  }
  for (const usize cpu : cpus) calls().judge_read(cpu);
}

// ----- The report (diagnostics) -----

void report(f64 frames) {
  if (!diagnostics()) return;
  const CopiesCalls& c = calls();
  static std::mutex last_lock;
  static std::array<u64, N> last{};
  std::array<u64, N> ever{};
  for (usize i = 0; i < N; ++i) ever[i] = g_ever[i].load(kRelaxed);
  std::array<u64, N> d{};
  {
    const std::lock_guard g(last_lock);
    for (usize i = 0; i < N; ++i) d[i] = ever[i] - last[i];
    last = ever;
  }
  const auto per = [&](usize i) { return static_cast<f64>(d[i]) / frames; };
  c.debug(std::format(
      "  texture Maps per frame: of a read lock of a texture the host writes or wrote {}: answered with its readback "
      "buffer {}, with title memory as the buffer was refused {}, as the lock's offset is not 0 {}; of a read lock "
      "of one the title fills and the host never wrote, left alone {}; of a lock that may write {}; not through a "
      "lock of tex_lock's, mode not known {}; since the start answered with the buffer {}, refused {}, an offset {}; "
      "the Map waits for no copy (0 ms)",
      num(per(kMapRead), 2), num(per(kMapBuffer), 2), num(per(kMapRefused), 2), num(per(kMapOffset), 2),
      num(per(kMapReadTitle), 2), num(per(kMapWrite), 2), num(per(kMapNoLock), 2), ever[kMapBuffer], ever[kMapRefused],
      ever[kMapOffset]));
  c.report_buffers(frames);
  c.report_readbacks(frames);
  c.debug(std::format(
      "  copies back checked, the CPU water query's samplers per frame: set B (the height fields' ring) {}, of them "
      "of a slot whose written flag is not set {} (zeros by the title's rule); set A (the composite) {}; since the "
      "start {} / {}",
      num(per(kWaterReads + 1), 1), num(per(kWaterUnwritten), 2), num(per(kWaterReads), 1), ever[kWaterReads + 1],
      ever[kWaterReads]));
}

// ----- In the tables that ask it -----

void install() noexcept {
  {
    resource::ResourceHooks h = resource::resource_hooks();
    h.copyback_buffers_forget = [](usize r) { forget(r); };
    h.copyback_mapped = [](resource::This r, const void* read, u8** out) -> u8* {
      return mapped(r, read, out).value_or(nullptr);
    };
    resource::set_resource_hooks(h);
  }
  {
    shadow::LookupHooks h = shadow::lookup_hooks();
    h.readback_of = [](usize start, usize len) -> std::shared_ptr<void> { return readbacks::of(start, len); };
    h.readback_copy_made = [](const std::shared_ptr<void>& rb, const shadow::ShadowRef& copy) {
      if (rb) readbacks::copy_made(*static_cast<readbacks::Readback*>(rb.get()), copy);
    };
    h.readback_sent_up = [](const std::shared_ptr<void>& rb, std::span<const u8> bytes) {
      if (rb) readbacks::sent_up(*static_cast<readbacks::Readback*>(rb.get()), bytes);
    };
    shadow::set_lookup_hooks(h);
  }
}

}  // namespace larp::gpu::copyback
