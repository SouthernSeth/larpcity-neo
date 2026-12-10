// mips.rs's diagnostics (include/larp/gpu/mips.h): whether they are kept,
// where the module's lines go, the per-frame counts and their three lines,
// and the hash of a piece detiled that LARP_KEPT_CHECK compares.
#include <windows.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <format>
#include <limits>
#include <string>

#include "larp/core/hash.h"
#include "larp/core/log.h"
#include "larp/gpu/mips.h"

namespace larp::gpu::mips {

namespace {

using namespace detail;

constexpr std::string_view kModule = "larp_gpu::mips";
constexpr auto kRelaxed = std::memory_order_relaxed;

// -1: the build (and for the check, the launch) decides; 0, 1: set by the
// tests.
std::atomic<int> g_forced{-1};
std::atomic<int> g_check_forced{-1};
std::atomic<void (*)(std::string_view)> g_sink{nullptr};

std::array<std::atomic<u64>, kCounts> g_frame{};

// LARP_KEPT_CHECK=1, read once.
bool check_asked() {
  static const bool on = [] {
    char value[8];
    const DWORD n = GetEnvironmentVariableA("LARP_KEPT_CHECK", value, sizeof value);
    return n == 1 && value[0] == '1';
  }();
  return on;
}

// `v` with `precision` decimals, as the Rust's `{:.N}` says it (NaN so).
std::string fixed(f64 v, int precision) {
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

bool kept_check() noexcept {
  if (!diagnostics()) return false;
  const int forced = g_check_forced.load(kRelaxed);
  return forced < 0 ? check_asked() : forced > 0;
}

namespace detail {

void add(usize i, u64 n) noexcept {
  if (i < kCounts && diagnostics()) g_frame[i].fetch_add(n, kRelaxed);
}

u64 frame_count(usize i) noexcept { return i < kCounts ? g_frame[i].load(kRelaxed) : 0; }

void reset_counts() noexcept {
  for (auto& n : g_frame) n.store(0, kRelaxed);
}

u64 piece_hash(const u8* data, const texevents::PlacedFootprint& f, u32 rows, u64 row_bytes) noexcept {
  Blake3 h;
  const usize all = usize{f.depth} * rows;
  for (usize row = 0; row < all; ++row) h.update(data + f.offset + row * f.row_pitch, static_cast<usize>(row_bytes));
  const std::array<u8, 32> bytes = h.finish256();
  u64 v = 0;
  for (usize i = 8; i-- > 0;) v = v << 8 | bytes[i];
  return v;
}

void frame_lines(f64 frames, const Sizes& now) {
  std::array<f64, kCounts> c{};
  for (usize i = 0; i < kCounts; ++i) c[i] = static_cast<f64>(g_frame[i].exchange(0, kRelaxed)) / frames;
  const auto f1 = [&](usize i) { return fixed(c[i], 1); };
  const auto f2 = [&](usize i) { return fixed(c[i], 2); };
  const auto mb = [&](usize i) { return c[i] / 1e6; };
  if (std::any_of(c.begin(), c.end(), [](f64 n) { return n > 0.0; })) {
    say(false, std::format(
                   "mip handles per frame: handed out {} whole, {} in place; level sets grown {}, shrunk {}; released "
                   "{}; reads into transient buffers {}, {} MB; detiled {} MB (reads with no upload memory {}, slices "
                   "not detiled {}); card copies {} subresources, {} MB; views of handles {}, through device 0x230 {}; "
                   "textures exchanged {}, slots made again {}; resource objects asked for at a handle {}; now {} "
                   "handles, {} buffers waiting for bytes",
                   f2(kHandedWhole), f2(kHandedInPlace), f2(kGrown), f2(kShrunk), f2(kReleased), f2(kReads),
                   fixed(mb(kReadBytes), 2), fixed(mb(kDetiledBytes), 2), f2(kNoUpload), f2(kNotDetiled),
                   f1(kCardCopies), fixed(mb(kCardBytes), 2), f1(kViews), f2(kViewsDevice), f2(kExchanged),
                   f1(kSlotsRemade), f2(kObjectsAsked), now.handles, now.buffers));
    // (Rust's f64::max: the number where the count is NaN.)
    const f64 images = std::fmax(c[kImagesCard], std::numeric_limits<f64>::min());
    say(false,
        std::format("loaded handles per frame: handed out {}, released {} ({} named by nothing when made); detiled at "
                    "the place {} MB; resource objects made at a handle {}; level images from upload memory {}, read "
                    "back from the card {} (waited {} ms each); pages given up {} MB (discarded {}, reset {}); texture "
                    "bytes on shared pages {} MB; textures outside the arena {} ({} MB); noted textures not taken "
                    "(released, or outside the place's chunks) {}",
                    f2(kLoadedHanded), f2(kLoadedReleased), f2(kUnnamed), fixed(mb(kLoadedBytes), 2), f2(kObjectsMade),
                    f2(kImagesUpload), f2(kImagesCard), fixed(c[kWaitUs] / 1e3 / images, 3),
                    fixed(mb(kDiscardedBytes) + mb(kResetBytes), 3), fixed(mb(kDiscardedBytes), 3),
                    fixed(mb(kResetBytes), 3), fixed(mb(kSharedBytes), 3), f2(kOutsideArena),
                    fixed(mb(kOutsideBytes), 3), f2(kNotesUnused)));
  }
  constexpr std::array<usize, 7> kFound = {kFromShown, kFromKept,      kNotFound,       kKeptEntered,
                                           kDropped,   kCheckCompared, kCheckUncompared};
  if (now.kept == 0 && !std::any_of(kFound.begin(), kFound.end(), [&](usize i) { return c[i] > 0.0; })) return;
  const MipsHooks& hooks = mips_hooks();
  std::string card = "not reported";
  CardFigures f;
  if (hooks.cardmem_figures != nullptr && hooks.cardmem_figures(&f)) {
    std::string heaps;
    u64 all = 0, taken = 0;
    if (hooks.texheap_bytes != nullptr && hooks.texheap_bytes(&all, &taken)) {
      const u64 sum = f.used + f.reserve;
      heaps =
          std::format("; the host textures' heaps: {} MB, {} MB of them free ({} MB asked free by the budget now)",
                      all >> 20, (all > taken ? all - taken : 0) >> 20, (sum > f.target ? sum - f.target : 0) >> 20);
    }
    card = std::format("{} MB in use against a target of {} MB (a budget of {} MB, the reserve {} MB){}", f.used >> 20,
                       f.target >> 20, f.budget >> 20, f.reserve >> 20, heaps);
  }
  say(false, std::format(
                 "kept mip textures per frame: changes answered from a shown texture {}, from a kept one {}, not found "
                 "{}; reads not made {}, {} MB; textures kept {}, dropped for the limit {} ({} MB), kept ones replaced "
                 "by a new texture of their name {}, new textures of a name shown elsewhere (not indexed) {}; the "
                 "check: pieces compared {}, different {} (expected 0), with nothing to compare {}; now {} kept "
                 "textures, {} MB, {} shown; the card: {}",
                 f2(kFromShown), f2(kFromKept), f2(kNotFound), f2(kReadsSaved), fixed(mb(kReadBytesSaved), 2),
                 f2(kKeptEntered), f2(kDropped), fixed(mb(kDroppedBytes), 2), f2(kSuperseded), f2(kNotIndexed),
                 f1(kCheckCompared), f2(kCheckDifferent), f1(kCheckUncompared), now.kept,
                 fixed(static_cast<f64>(now.kept_bytes) / 1e6, 1), now.stored - now.kept, card));
}

void say(bool warn, std::string_view line) {
  if (const auto sink = g_sink.load(kRelaxed))
    sink(line);
  else
    log_text(warn ? Level::Warn : Level::Debug, kModule, line);
}

void set_diagnostics(std::optional<bool> on) noexcept { g_forced.store(on ? (*on ? 1 : 0) : -1, kRelaxed); }

void set_kept_check(std::optional<bool> on) noexcept { g_check_forced.store(on ? (*on ? 1 : 0) : -1, kRelaxed); }

void set_line_sink(void (*sink)(std::string_view line)) noexcept { g_sink.store(sink, kRelaxed); }

}  // namespace detail

}  // namespace larp::gpu::mips
