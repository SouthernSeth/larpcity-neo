#include "larp/gpu/streamed.h"

#include <windows.h>

#include <array>
#include <atomic>
#include <format>
#include <string>
#include <vector>

#include "larp/core/log.h"
#include "larp/gpu/finals.h"
#include "larp/gpu/mips.h"
#include "larp/gpu/texevents.h"

namespace larp::gpu::streamed {
namespace {

constexpr std::string_view kModule = "larp_gpu::streamed";

StreamedHooks g_hooks;

// The windows last told (placed, released): our own writes into window A are
// found in the registry through them. [0] A's base, [1] the size, [2] B's.
std::atomic<usize> g_windows[3];

// Diagnostics: placements and releases told.
std::atomic<u64> g_told[2]{};

std::optional<Windows> windows() noexcept {
  const Windows w{g_windows[0].load(std::memory_order_relaxed), g_windows[1].load(std::memory_order_relaxed),
                  g_windows[2].load(std::memory_order_relaxed)};
  return w.size != 0 ? std::optional(w) : std::nullopt;
}

void note_windows(Windows w) {
  if (g_windows[1].load(std::memory_order_relaxed) == w.size && g_windows[0].load(std::memory_order_relaxed) == w.cpu &&
      g_windows[2].load(std::memory_order_relaxed) == w.gpu)
    return;
  g_windows[0].store(w.cpu, std::memory_order_relaxed);
  g_windows[2].store(w.gpu, std::memory_order_relaxed);
  g_windows[1].store(w.size, std::memory_order_relaxed);
  if (log_cap() >= Level::Debug)
    log_text(Level::Debug, kModule,
             std::format("streamed chunks: the pager's windows (a chunk's range is kept at its window-B address, which "
                         "the GPU is given) cpu={:#x} gpu={:#x} size={:#x}",
                         w.cpu, w.gpu, w.size));
}

// The content of `pages` (title memory, committed; sorted, apart) goes back
// to the system, the range left committed: DiscardVirtualMemory, which takes
// the pages out of the process's working set at once; where it refuses,
// VirtualAlloc with MEM_RESET. What each did is counted (mips::given_up).
void give_up(const std::vector<std::pair<usize, usize>>& pages) {
  if (pages.empty()) return;
  u64 discarded = 0, reset = 0, refused = 0;
  for (const auto& [a, b] : pages) {
    const usize len = b - a;
    if (DiscardVirtualMemory(reinterpret_cast<void*>(a), len) == ERROR_SUCCESS) {
      discarded += len;
      continue;
    }
    // The protection is ignored for a reset.
    if (VirtualAlloc(reinterpret_cast<void*>(a), len, MEM_RESET, PAGE_NOACCESS) != nullptr)
      reset += len;
    else
      refused += len;
  }
  mips::given_up(discarded, reset, refused);
}

}  // namespace

void set_streamed_hooks(const StreamedHooks& hooks) noexcept { g_hooks = hooks; }
const StreamedHooks& streamed_hooks() noexcept { return g_hooks; }

std::optional<usize> alias(usize at) noexcept {
  const auto w = windows();
  if (!w) return std::nullopt;
  const usize bound = w->bound(at);
  return bound != at ? std::optional(bound) : std::nullopt;
}

void placed(Windows windows, std::span<const std::pair<usize, usize>> all) {
  note_windows(windows);
  if (finals::diagnostics()) g_told[0].fetch_add(1, std::memory_order_relaxed);
  std::vector<std::pair<usize, usize>> chunks;
  chunks.reserve(all.size());
  for (const auto& c : all)
    if (c.first != 0 && c.second != 0) chunks.push_back(c);
  // In window A, where the title's memory is.
  const std::vector<std::pair<usize, usize>> given = mips::placed_pages(chunks);
  mips::placed_arena_textures(chunks);
  for (const auto& [title, size] : chunks) {
    const usize start = windows.bound(title);
    const usize end = start + size;
    if (end < start) continue;
    (void)finals::make(finals::Class::Streamed, start, end, title, "a placement");
  }
  give_up(given);
}

void filled(Windows windows, usize memory, usize len) {
  if (memory == 0 || len == 0) return;
  note_windows(windows);
  if (g_hooks.pieces_filled != nullptr) g_hooks.pieces_filled(memory, len);
}

void released(Windows windows, usize title, usize size, Release how) {
  const usize len = size > 1 ? size : 1;
  // Textures the title placed there leave the registry.
  texevents::released(windows.bound(title), len);
  note_windows(windows);
  if (finals::diagnostics()) g_told[1].fetch_add(1, std::memory_order_relaxed);
  const usize start = windows.bound(title);
  const usize end = start + len < start ? ~usize{0} : start + len;
  finals::end(start, end, how == Release::Chunk ? finals::Ended::Released : finals::Ended::ReleasedInMap);
}

void report(f64 frames) {
  namespace c = finals::counts;
  using finals::Class;
  using finals::Ended;
  const std::array<u64, c::N> n = c::take(Class::Streamed);
  const std::array<u64, 2> told = {g_told[0].exchange(0, std::memory_order_relaxed),
                                   g_told[1].exchange(0, std::memory_order_relaxed)};
  const auto per = [&](usize i) { return static_cast<f64>(n[i]) / frames; };
  const auto mb = [&](usize i) { return static_cast<f64>(n[i]) / 1e6 / frames; };
  const auto ended = [&](Ended why) { return per(c::ENDED + static_cast<usize>(why)); };
  const auto [now, now_bytes] = c::now(Class::Streamed);
  finals::detail::emit_line(std::format(
      "  streamed chunks: now {} final ranges, {:.1f} MB; per frame {:.1f} placements of {:.1f} chunks ({:.2f} MB), "
      "{:.1f} releases; ranges ended by: a placement over them {:.1f}, a release {:.1f}, a release in a map (tiny "
      "chunks, maps going back whole) {:.1f}, a copy-back of shader writes {:.2f}, another write of ours {:.2f}; "
      "{:.2f} remaps of the runtime's over final ranges (nothing ended); since the start {} ranges ended by copy-backs "
      "(final ranges the GPU wrote)",
      now, static_cast<f64>(now_bytes) / 1e6, static_cast<f64>(told[0]) / frames, per(c::MADE), mb(c::MADE_BYTES),
      static_cast<f64>(told[1]) / frames, ended(Ended::Replaced), ended(Ended::Released), ended(Ended::ReleasedInMap),
      ended(Ended::CopiedBack), ended(Ended::Written), per(c::REMAPS), c::ever(Class::Streamed, c::EVER_COPIED_BACK)));
  finals::detail::emit_line(std::format(
      "  streamed chunks per frame, not asked and not copied because final: buffer refreshes {:.0f} pieces {:.2f} MB "
      "({:.0f} refreshes with nothing else to do), root views by size {:.0f} pieces {:.2f} MB ({:.0f} whole); copied "
      "once: buffer refreshes {:.0f} ({:.2f} MB), root views by size {:.0f} ({:.2f} MB); root views bound with a "
      "size: {:.0f} inside one final range, {:.1f} partly in final ranges, {:.0f} in none",
      per(c::SKIPS), mb(c::SKIP_BYTES), per(c::SKIPPED_WHOLE), per(c::SKIPS + 1), mb(c::SKIP_BYTES + 1),
      per(c::SKIPPED_WHOLE + 1), per(c::UPLOADS), mb(c::UPLOAD_BYTES), per(c::UPLOADS + 1), mb(c::UPLOAD_BYTES + 1),
      per(c::VIEWS_INSIDE), per(c::VIEWS_PARTLY), per(c::VIEWS_OUTSIDE)));
  constexpr std::array<std::string_view, 3> kReaders = {"other readers", "buffer refreshes", "root views by size"};
  std::string readers;
  for (usize i = 0; i < kReaders.size(); ++i) {
    if (i > 0) readers += ", ";
    readers += std::format("{} {:.2f} MB", kReaders[i], mb(c::READ_INSIDE + i));
  }
  finals::detail::emit_line(std::format(
      "  streamed chunks per frame, read from title memory inside final ranges: {}; once per generation {:.2f} MB; by "
      "the check {:.2f} MB",
      readers, mb(c::READ_INSIDE + static_cast<usize>(finals::Reader::Once)),
      mb(c::READ_INSIDE + static_cast<usize>(finals::Reader::Check))));
  if (finals::check::on(Class::Streamed)) {
    finals::detail::emit_line(std::format(
        "  streamed chunks checked (LARP_STREAMED_FINAL_CHECK) per frame: {:.0f} ranges checksummed again ({:.1f} MB "
        "read for checksums in all); since the start {} ranges whose title bytes changed while final (expected 0), {} "
        "whose bytes could not be read at their first copy (not checked)",
        per(c::CHECKS), mb(c::CHECK_BYTES), c::ever(Class::Streamed, c::EVER_CHANGED),
        c::ever(Class::Streamed, c::EVER_UNREADABLE)));
  }
}

void install() {
  texevents::TexeventsHooks t = texevents::texevents_hooks();
  t.streamed_alias = [](usize at) { return alias(at).value_or(0); };
  texevents::set_texevents_hooks(t);

  mips::MipsHooks m = mips::mips_hooks();
  m.finals_in_streamed = [](usize address) { return finals::in_class(finals::Class::Streamed, address); };
  mips::set_mips_hooks(m);
}

namespace detail {
void reset() noexcept {
  for (auto& w : g_windows) w.store(0, std::memory_order_relaxed);
  for (auto& t : g_told) t.store(0, std::memory_order_relaxed);
}
}  // namespace detail

}  // namespace larp::gpu::streamed
