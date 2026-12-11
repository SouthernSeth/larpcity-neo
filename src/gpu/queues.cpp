// queues.rs's LARP_ONE_QUEUE (gpu-mods-c-1), and its diagnostics: the counts of the host queues' submissions, waits,
// repeats, unordered pairs and the title's bottom-of-pipe writes, and the report's lines of them (kept when
// diagnostics()).
#include "larp/gpu/queues.h"

#include <atomic>
#include <cstdlib>
#include <format>
#include <mutex>
#include <string>

#include "larp/core/log.h"

namespace larp::gpu::queues {
namespace {

// Rust's char::is_whitespace (Unicode White_Space) at the UTF-8 sequence starting at `s[i]`: its length, 0 if none.
usize white_at(std::string_view s, usize i) noexcept {
  const auto b = [&](usize k) { return k < s.size() ? static_cast<u8>(s[k]) : u8{0}; };
  const u8 c = b(i);
  if ((c >= 0x09 && c <= 0x0D) || c == 0x20) return 1;
  if (c == 0xC2 && (b(i + 1) == 0x85 || b(i + 1) == 0xA0)) return 2;
  if (c == 0xE1 && b(i + 1) == 0x9A && b(i + 2) == 0x80) return 3;  // U+1680
  if (c == 0xE2 && b(i + 1) == 0x80) {
    const u8 d = b(i + 2);  // U+2000-200A, 2028, 2029, 202F
    if ((d >= 0x80 && d <= 0x8A) || d == 0xA8 || d == 0xA9 || d == 0xAF) return 3;
  }
  if (c == 0xE2 && b(i + 1) == 0x81 && b(i + 2) == 0x9F) return 3;  // U+205F
  if (c == 0xE3 && b(i + 1) == 0x80 && b(i + 2) == 0x80) return 3;  // U+3000
  return 0;
}

// The start of the UTF-8 sequence that ends at `s[end - 1]`.
usize char_start(std::string_view s, usize end) noexcept {
  usize i = end - 1;
  while (i > 0 && (static_cast<u8>(s[i]) & 0xC0) == 0x80) --i;
  return i;
}

// str::trim.
std::string_view trim(std::string_view s) noexcept {
  usize a = 0;
  while (a < s.size()) {
    const usize n = white_at(s, a);
    if (n == 0) break;
    a += n;
  }
  usize e = s.size();
  while (e > a) {
    const usize i = char_start(s, e);
    if (white_at(s, i) != e - i) break;
    e = i;
  }
  return s.substr(a, e - a);
}

}  // namespace

bool parse_one_queue(std::optional<std::string_view> value) noexcept { return value.has_value() && trim(*value) == "1"; }

bool one() noexcept {
  static bool on = false;
  static std::once_flag once;
  std::call_once(once, [] {
    const char* raw = std::getenv("LARP_ONE_QUEUE");
    on = parse_one_queue(raw != nullptr ? std::optional<std::string_view>(raw) : std::nullopt);
    if (on)
      log_text(Level::Info, "larp_gpu::queues",
               "host queues: one (LARP_ONE_QUEUE=1); the title's compute queues' submissions run on the graphics host "
               "queue");
  });
  return on;
}

// ---- Diagnostics ----

namespace {

constexpr auto kRelaxed = std::memory_order_relaxed;
constexpr std::string_view kModule = "larp_gpu::queues";
// The reasons counted (WHYS).
constexpr usize kWhys = 6;

// -1: LARP_DIAGNOSTICS decides; 0, 1: set by the tests.
std::atomic<int> g_forced{-1};
std::atomic<void (*)(std::string_view)> g_sink{nullptr};

// Per host queue: the title's submissions prepared for it, the ExecuteCommandLists of their lists, of them those
// sent with work of the other queue the card may still run that the queue was not told to wait for, the waits for
// the other queue it was told by reason (COUNTS).
std::array<std::array<std::atomic<u64>, 3 + kWhys>, 2> g_counts{};
// Per host queue: of the submissions told to wait for kWhyUntold by them, the textures untold found in the
// submissions and those bracketed found in the other queue's flights (UNTOLD).
std::array<std::array<std::atomic<u64>, 2>, 2> g_untold{};
// The graphics queue's waits for kWhyUntold asked by a send of the layer's, by the send's kind (UNTOLD_SENDS).
std::array<std::atomic<u64>, 6> g_untold_sends{};
// Per host queue: the pairs the title's waits leave unordered by textures, by ranges of host copies, both naming a
// copy of memory the GPU owns or a buffer object (UNORDERED).
std::array<std::array<std::atomic<u64>, 3>, 2> g_unordered{};
// Settles that waited for compute flights (SETTLED).
std::atomic<u64> g_settled{0};
// Per host queue: title lists submitted again with no reset since; of them, those with a wait for earlier work; and
// those whose first submission did work besides (REPEATS).
std::array<std::array<std::atomic<u64>, 3>, 2> g_repeats{};
// The title's bottom-of-pipe writes by kind and what became of them (kWrite places), per host queue the groups its
// submissions were sent in beyond one each (8 + queue), waits for memory values met by a flight's write at a mark
// before the flight's end (10) and at its end (11) (WRITES).
std::array<std::atomic<u64>, 12> g_writes{};

void emit(std::string_view line) {
  if (const auto sink = g_sink.load(kRelaxed))
    sink(line);
  else
    log_text(Level::Debug, kModule, line);
}

void add(std::atomic<u64>& c, u64 n) noexcept { c.fetch_add(n, kRelaxed); }

// A count since the last line, per frame, from 0 again.
f64 per(std::atomic<u64>& c, f64 frames) noexcept { return static_cast<f64>(c.exchange(0, kRelaxed)) / frames; }

template <usize N>
std::array<f64, N> per(std::array<std::atomic<u64>, N>& c, f64 frames) noexcept {
  std::array<f64, N> v{};
  for (usize i = 0; i < N; ++i) v[i] = per(c[i], frames);
  return v;
}

template <usize N>
std::array<std::array<f64, N>, 2> per(std::array<std::array<std::atomic<u64>, N>, 2>& c, f64 frames) noexcept {
  return {per(c[0], frames), per(c[1], frames)};
}

// The report's line of the bottom-of-pipe writes, per frame (writes_line).
void writes_line(f64 frames) {
  const std::array<f64, 12> w = per(g_writes, frames);
  emit(std::format(
      "  bottom-of-pipe writes of the title per frame: values of 32 bits {:.1f}, of 64 bits {:.1f}, the GPU clock "
      "{:.1f}, the system clock {:.1f}; of the values, {:.1f} at memory a value wait has named: their host list "
      "ended there {:.1f}, joined to the host list before with nothing between {:.1f}, left to their flight's end "
      "for want of a host list {:.1f}; groups the submissions were sent in beyond one each (an "
      "ExecuteCommandLists and a fence signal each): graphics {:.1f}, compute {:.1f}; waits for memory values met "
      "by a flight's write: from a mark before the flight's end {:.1f}, from its end {:.1f}",
      w[kWriteValue32], w[kWriteValue64], w[kWriteGpuClock], w[kWriteSystemClock], w[kWriteWaited], w[kWriteEnded],
      w[kWriteJoined], w[kWriteNoList], w[8 + kGraphics], w[8 + kCompute], w[10], w[11]));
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

void repeated(usize queue, bool syncs, bool worked) noexcept {
  LARP_ASSERT(queue < 2);
  if (!diagnostics() || queue >= 2) return;
  const std::array<bool, 3> on{true, syncs, worked};
  for (usize i = 0; i < 3; ++i)
    if (on[i]) add(g_repeats[queue][i], 1);
}

void submitted(usize queue) noexcept {
  LARP_ASSERT(queue < 2);
  if (!diagnostics() || queue >= 2) return;
  add(g_counts[queue][0], 1);
}

void sent(usize queue, bool beside) noexcept {
  LARP_ASSERT(queue < 2);
  if (!diagnostics() || queue >= 2) return;
  add(g_counts[queue][1], 1);
  if (beside) add(g_counts[queue][2], 1);
}

void waited(usize queue, usize why) noexcept {
  LARP_ASSERT(queue < 2 && why < kWhys);
  if (!diagnostics() || queue >= 2 || why >= kWhys) return;
  add(g_counts[queue][3 + why], 1);
}

void untold_textures(usize queue, std::array<u32, 2> found, bool waited) noexcept {
  LARP_ASSERT(queue < 2);
  if (!diagnostics() || queue >= 2 || !waited) return;
  for (usize i = 0; i < 2; ++i) add(g_untold[queue][i], u64{found[i]});
}

void untold_send(usize kind) noexcept {
  LARP_ASSERT(kind < g_untold_sends.size());
  if (!diagnostics() || kind >= g_untold_sends.size()) return;
  add(g_untold_sends[kind], 1);
}

void settled() noexcept {
  if (!diagnostics()) return;
  add(g_settled, 1);
}

void unordered(usize queue, std::array<u64, 3> pairs) noexcept {
  LARP_ASSERT(queue < 2);
  if (!diagnostics() || queue >= 2) return;
  for (usize i = 0; i < 3; ++i) add(g_unordered[queue][i], pairs[i]);
}

void write(usize what) noexcept {
  LARP_ASSERT(what < g_writes.size());
  if (!diagnostics() || what >= g_writes.size()) return;
  add(g_writes[what], 1);
}

void marked(usize queue) noexcept {
  LARP_ASSERT(queue < 2);
  if (!diagnostics() || queue >= 2) return;
  add(g_writes[8 + queue], 1);
}

void met_at(bool early) noexcept {
  if (!diagnostics()) return;
  add(g_writes[early ? 10 : 11], 1);
}

void line(f64 frames) {
  if (!diagnostics()) return;
  writes_line(frames);
  const auto c = per(g_counts, frames);
  const auto u = per(g_unordered, frames);
  const f64 settles = per(g_settled, frames);
  const auto rep = per(g_repeats, frames);
  const std::array<f64, 3 + kWhys>& g = c[kGraphics];
  const std::array<f64, 3 + kWhys>& k = c[kCompute];
  const auto why = [](const std::array<f64, 3 + kWhys>& q, usize w) { return q[3 + w]; };
  // g[3..].iter().sum(): in order, from -0.0.
  const auto waits = [](const std::array<f64, 3 + kWhys>& q) {
    f64 sum = -0.0;
    for (usize i = 3; i < q.size(); ++i) sum += q[i];
    return sum;
  };
  const auto t = per(g_untold, frames);
  const std::array<f64, 6> sends = per(g_untold_sends, frames);
  const auto untold = [&t](usize q) {
    return std::format(
        "{:.1f} textures of the submissions told to wait by theirs, taken to a copy layout for a copy back and not "
        "written, {:.1f} of the flights they were told to wait for, taken to a copy layout for a copy back behind "
        "the flight and not named by the submission",
        t[q][0], t[q][1]);
  };
  const std::string untold_g = untold(kGraphics);
  const std::string untold_k = untold(kCompute);
  emit(std::format(
      "  host queues per frame: graphics {:.1f} submissions prepared, {:.1f} sent with their lists, {:.1f} of them "
      "with compute work on the card they were not told to wait for; {:.1f} waits for compute flights (the title's "
      "value waits {:.1f}, a texture or range both touch {:.1f}, a send touching what a flight names {:.1f}, could "
      "not tell {:.1f} ({}; of the waits, asked by the layer's sends: {:.1f} readback objects' bytes, {:.1f} "
      "the texture events' uploads, {:.1f} the mip handles' copies, {:.1f} uploads into texture objects, {:.1f} sends "
      "to copies in the card's memory and card copies, {:.1f} tile mappings taken out), a title list's wait for "
      "earlier work {:.1f}); {:.1f} settles with compute flights in the air; compute {:.1f} prepared, {:.1f} "
      "sent, {:.1f} of them with graphics work on the card they were not told to wait for; {:.1f} waits for the "
      "graphics queue, each by what asked the furthest (the title's value waits {:.1f}, the sends ahead of them "
      "{:.1f}, a texture or range both touch {:.1f}, could not tell {:.1f} ({}), a title list's wait for earlier "
      "work {:.1f}, the relay's fetch of card copies' pieces {:.1f}); title lists submitted again with no reset "
      "since: graphics {:.1f} ({:.1f} with a wait for earlier work, {:.1f} whose first submission did other work, "
      "not run again), compute {:.1f} ({:.1f}, {:.1f}); pairs the title's waits leave unordered, one writing what "
      "the other touches (0 if the title's fences order all it shares between its queues; the layer orders those it "
      "sees): a graphics submission against compute flights {:.1f} by textures, {:.1f} by ranges of host copies, a "
      "compute submission against graphics flights {:.1f}, {:.1f}; such pairs that both name a copy of memory the "
      "GPU owns or a buffer object (reads and writes not told apart; the layer does nothing to those in a list and "
      "leaves them to the title's fences): {:.1f}, {:.1f}",
      g[0], g[1], g[2], waits(g), why(g, kWhyTitle), why(g, kWhyShared), why(g, kWhySend), why(g, kWhyUntold), untold_g,
      sends[kSendReadback], sends[kSendEventTextures], sends[kSendMipHandles], sends[kSendObjectTextures],
      sends[kSendCopies], sends[kSendTiles], why(g, kWhySetup), settles, k[0], k[1], k[2], waits(k), why(k, kWhyTitle),
      why(k, kWhySend), why(k, kWhyShared), why(k, kWhyUntold), untold_k, why(k, kWhySetup), why(k, kWhyFetch),
      rep[kGraphics][0], rep[kGraphics][1], rep[kGraphics][2], rep[kCompute][0], rep[kCompute][1], rep[kCompute][2],
      u[kGraphics][0], u[kGraphics][1], u[kCompute][0], u[kCompute][1], u[kGraphics][2], u[kCompute][2]));
}

namespace detail {

void set_diagnostics(std::optional<bool> on) noexcept { g_forced.store(on ? (*on ? 1 : 0) : -1, kRelaxed); }

void set_line_sink(void (*sink)(std::string_view line)) noexcept { g_sink.store(sink, kRelaxed); }

void reset_diagnostics() noexcept {
  const auto zero = [](std::atomic<u64>& c) { c.store(0, kRelaxed); };
  for (auto& q : g_counts)
    for (auto& c : q) zero(c);
  for (auto& q : g_untold)
    for (auto& c : q) zero(c);
  for (auto& c : g_untold_sends) zero(c);
  for (auto& q : g_unordered)
    for (auto& c : q) zero(c);
  zero(g_settled);
  for (auto& q : g_repeats)
    for (auto& c : q) zero(c);
  for (auto& c : g_writes) zero(c);
}

}  // namespace detail

}  // namespace larp::gpu::queues
