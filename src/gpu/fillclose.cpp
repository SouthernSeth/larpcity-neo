// fillclose.rs's AtClose (hold, run, is_empty, reuse) and install(), and its diagnostics (the counts, the check of
// the fills done at a close, the report's line; kept when diagnostics()). See gpu/fillclose.h.
#include "larp/gpu/fillclose.h"

#include <chrono>
#include <cstring>
#include <format>
#include <utility>

#include "larp/gpu/host_batch.h"
#include "larp/gpu/host_list.h"
#include "larp/gpu/host_memory.h"
#include "larp/gpu/regions.h"
#include "larp/gpu/safecopy.h"

namespace larp::gpu::fillclose {

namespace {

FillcloseCalls g_calls = real_fillclose_calls();

struct OneFill {
  const FillcloseCalls* c;
  const Fill* fill;
};

constexpr auto kRelaxed = std::memory_order_relaxed;
constexpr std::string_view kModule = "larp_gpu::fillclose";

// -1: LARP_DIAGNOSTICS decides; 0, 1: set by the tests.
std::atomic<int> g_forced{-1};
std::atomic<void (*)(Level, std::string_view)> g_sink{nullptr};
// Since the last line (COUNTS).
std::array<std::atomic<u64>, at::kCounts> g_counts{};
// The check's warnings said (check's SAID): the first 16 are.
std::atomic<u64> g_said{0};

void emit(Level level, std::string_view line) {
  if (const auto sink = g_sink.load(kRelaxed))
    sink(level, line);
  else
    log_text(level, kModule, line);
}

void add(usize i, u64 n) noexcept { g_counts[i].fetch_add(n, kRelaxed); }

// A fill done at a close or by the submission, with the diagnostics: its bytes kept (the check's), then put in
// place, and the step counted as FillTable's.
struct KeptFill {
  const FillcloseCalls* c;
  const Fill* fill;
  u8* kept;
};

// A fill's source read as the fill at submission reads it (the check's).
struct Reread {
  const FillcloseCalls* c;
  usize src;
  usize len;
  u8* now;
};

}  // namespace

const FillcloseCalls& fillclose_calls() noexcept { return g_calls; }

void set_fillclose_calls(const FillcloseCalls& calls) noexcept {
  const FillcloseCalls real = real_fillclose_calls();
  g_calls = calls;
  if (g_calls.in_execute_read == nullptr) g_calls.in_execute_read = real.in_execute_read;
  if (g_calls.stepped == nullptr) g_calls.stepped = real.stepped;
  if (g_calls.copy_mapped == nullptr) g_calls.copy_mapped = real.copy_mapped;
}

FillcloseCalls real_fillclose_calls() noexcept {
  FillcloseCalls r;
  r.in_execute_read = [](usize at, usize len) { return regions::in_execute_read(at, len); };
  r.stepped = [](void (*body)(void*), void* context) {
    const safecopy::Step read = safecopy::step();
    body(context);
  };
  r.copy_mapped = [](u8* dst, const u8* src, usize len, bool title_dst) {
    host::copy_mapped(dst, src, len, title_dst);
  };
  return r;
}

bool AtClose::hold(usize dst, usize src, usize len, list::StepFrom from) {
  if (from != list::StepFrom::FillTable) return false;
  if (!g_calls.in_execute_read(src, len)) {
    if (diagnostics()) {
      add(at::kLeftElsewhere, 1);
      add(at::kLeft, 1);
      add(at::kLeftBytes, len);
    }
    return false;
  }
  fills_.push_back(Fill{dst, src, len});
  return true;
}

void AtClose::run(bool closed) {
  if (fills_.empty()) return;
  if (diagnostics()) {
    const auto started = std::chrono::steady_clock::now();
    for (const Fill& f : fills_) {
      const usize offset = kept_.size();
      kept_.resize(offset + f.len, 0);
      KeptFill one{&g_calls, &f, kept_.data() + offset};
      g_calls.stepped(
          [](void* context) {
            const auto* o = static_cast<const KeptFill*>(context);
            // With the check, the bytes are kept for check().
            o->c->copy_mapped(o->kept, reinterpret_cast<const u8*>(o->fill->src), o->fill->len, false);
            if (o->fill->len != 0) std::memcpy(reinterpret_cast<u8*>(o->fill->dst), o->kept, o->fill->len);
            if (o->c->count_step != nullptr) {
              const u8 how = o->c->step_how != nullptr ? o->c->step_how() : u8{0};
              o->c->count_step(list::StepFrom::FillTable, how, o->fill->len);
            }
          },
          &one);
      copied_.push_back(Copied{f.src, f.len, offset});
      add(closed ? at::kDoneBytes : at::kLeftBytes, f.len);
    }
    const u64 n = fills_.size();
    if (closed) {
      add(at::kDone, n);
      add(at::kCloses, 1);
      const auto us =
          std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - started).count();
      add(at::kDoneUs, static_cast<u64>(us));
    } else {
      add(at::kUnclosed, n);
      add(at::kLeft, n);
    }
    fills_.clear();
    return;
  }
  for (const Fill& f : fills_) {
    // Its source in place where views the runtime mapped show it (safecopy::read), as the step at submission
    // reads it.
    OneFill one{&g_calls, &f};
    g_calls.stepped(
        [](void* context) {
          const auto* o = static_cast<const OneFill*>(context);
          o->c->copy_mapped(reinterpret_cast<u8*>(o->fill->dst), reinterpret_cast<const u8*>(o->fill->src),
                            o->fill->len, false);
        },
        &one);
  }
  fills_.clear();
}

namespace {
// host.rs's Reuse for Vec: emptied, the capacity kept up to kKeepBytes.
template <class T>
void reuse_vec(std::vector<T>& v) {
  if (v.capacity() > kKeepBytes / sizeof(T)) {
    std::vector<T>().swap(v);
  } else {
    v.clear();
  }
}
}  // namespace

void AtClose::reuse() {
  reuse_vec(fills_);
  reuse_vec(kept_);
  reuse_vec(copied_);
}

void AtClose::check() {
  if (copied_.empty()) return;
  std::vector<u8> now;
  for (const Copied& c : copied_) {
    now.assign(c.len, 0);
    // Read as the fill at submission reads it.
    Reread one{&g_calls, c.src, c.len, now.data()};
    g_calls.stepped(
        [](void* context) {
          const auto* o = static_cast<const Reread*>(context);
          o->c->copy_mapped(o->now, reinterpret_cast<const u8*>(o->src), o->len, false);
        },
        &one);
    add(at::kCompared, 1);
    const u8* then = kept_.data() + c.offset;
    if (c.len != 0 && std::memcmp(then, now.data(), c.len) != 0) {
      usize differ = 0;
      usize first = 0;
      bool found = false;
      for (usize i = 0; i < c.len; ++i) {
        if (then[i] == now[i]) continue;
        ++differ;
        if (!found) first = i;
        found = true;
      }
      add(at::kDifferent, 1);
      add(at::kDifferentBytes, differ);
      if (g_said.fetch_add(1, kRelaxed) < 16) {
        const usize base = g_calls.base_of != nullptr ? g_calls.base_of(c.src) : 0;
        const std::string where =
            g_calls.describe != nullptr ? g_calls.describe(base) : std::string("memory in no reservation");
        emit(Level::Warn, std::format("fills of table constant views: one filled at its list's close differs from its "
                                      "source at submission: {:#x}+{:#x}, {} bytes, the first at +{:#x} ({}) (the "
                                      "first 16)",
                                      c.src, c.len, differ, first, where));
      }
    }
  }
  kept_.clear();
  copied_.clear();
}

void install() noexcept {
  host::BatchCalls b = host::batch_calls();
  b.at_close_empty = [](const list::HostList& list) { return list.deferred.at_close.is_empty(); };
  // At the submission (at_close false), with the diagnostics, those done at the close are checked (host.rs's
  // run_deferred).
  b.at_close_run = [](const list::HostList& list, bool at_close) {
    list.deferred.at_close.run(at_close);
    if (!at_close && diagnostics()) list.deferred.at_close.check();
  };
  host::set_batch_calls(b);
  host::HostListCalls h = host::host_list_calls();
  h.deferred_at_close = [](const list::HostList& list) { list.deferred.at_close.run(true); };
  host::set_host_list_calls(h);
}

bool diagnostics() noexcept {
  const int forced = g_forced.load(kRelaxed);
#if defined(LARP_DIAGNOSTICS)
  return forced != 0;
#else
  return forced > 0;
#endif
}

void line(f64 frames) {
  if (!diagnostics()) return;
  std::array<f64, at::kCounts> c{};
  for (usize i = 0; i < at::kCounts; ++i) c[i] = static_cast<f64>(g_counts[i].exchange(0, kRelaxed));
  const auto f = [&c, frames](usize i) { return c[i] / frames; };
  if (f(at::kDone) + f(at::kLeft) == 0.0) return;
  const std::string check =
      std::format("; check: {:.0f} compared with their source at submission, {:.1f} different ({:.0f} bytes)",
                  f(at::kCompared), f(at::kDifferent), f(at::kDifferentBytes));
  emit(Level::Debug,
       std::format("  fills of table constant views per frame: {:.0f} done at their list's close ({:.2f} MB, {:.2f} ms "
                   "summed over the recording threads, at {:.0f} closes); {:.0f} left to the submission ({:.2f} MB): "
                   "{:.0f} with the source outside the transient pool, {:.0f} held for a close that did not come{}",
                   f(at::kDone), f(at::kDoneBytes) / 1e6, f(at::kDoneUs) / 1e3, f(at::kCloses), f(at::kLeft),
                   f(at::kLeftBytes) / 1e6, f(at::kLeftElsewhere), f(at::kUnclosed), check));
}

namespace detail {

void set_diagnostics(std::optional<bool> on) noexcept { g_forced.store(on ? (*on ? 1 : 0) : -1, kRelaxed); }

void set_line_sink(void (*sink)(Level level, std::string_view line)) noexcept { g_sink.store(sink, kRelaxed); }

std::array<std::atomic<u64>, at::kCounts>& counts() noexcept { return g_counts; }

void reset_diagnostics() noexcept {
  for (auto& c : g_counts) c.store(0, kRelaxed);
  g_said.store(0, kRelaxed);
}

}  // namespace detail

}  // namespace larp::gpu::fillclose
