// refdiff gpu-queues-fillclose-diag <n>: queues.rs's and fillclose.rs's diagnostics (gpu/queues.h, gpu/fillclose.h)
// against the Rust's (refdiff-rs-queues-fillclose: the release's queues.rs and fillclose.rs as they are, built with
// their diagnostics feature, what they ask of host, regions and safecopy stand-ins), with both modules' diagnostics
// on. What fillclose asks says itself and draws its answer from the case's stream at the ask:
// regions::in_execute_read " ie<at>.<len>" (true three times in four), safecopy::step's scope " st" ... " sd",
// Step::how (0-9, not said), safecopy::count_step " cs<from>.<how>.<len>", host::copy_mapped " cm<src>.<len>.<title
// dst>" (and copies), regions::base_of " bo" (the address's 4 KiB page), regions::describe "region at <base>".
// queues.rs: every count (repeats " |Qr", submissions prepared " |Qp" and sent " |Qs", waits by reason " |Qw",
// untold textures " |Qt", untold sends " |Qu", settles " |Qe", unordered pairs " |Qo", bottom-of-pipe writes one at
// a time " |Qx" and in bulk " |Qb", groups " |Qm", met waits " |Qa") and its two lines for one of ten frame counts
// " |QL". fillclose.rs: three lists' AtClose over the whole run holding fills " |H" from a 64 KiB title window to a
// 64 KiB scratch window (each at a fixed address, the same on both sides; sources in the title window's first 8 KiB),
// run at a close or by the submission " |R", checked " |C", reused " |U", asked whether empty " |E"; title bytes
// changed " |M" between a close and a check; the line " |FL", with the measured microseconds replaced by a drawn number
// on both sides (the one thing normalised). Each case prints its number, what it said and a hash of the scratch window
// " S"; the lines print as they come, after their level in brackets. Never two draws in one expression.
#include <windows.h>

#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <string>
#include <string_view>
#include <utility>

#include "larp/gpu/fillclose.h"
#include "larp/gpu/queues.h"

using namespace larp;
namespace fc = larp::gpu::fillclose;
namespace qs = larp::gpu::queues;
using larp::gpu::list::StepFrom;

namespace {

struct Mix {
  u64 s;
  u64 next() {
    u64 z = (s += 0x9e37'79b9'7f4a'7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58'476d'1ce4'e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d0'49bb'1331'11ebull;
    return z ^ (z >> 31);
  }
  u32 below(u32 n) { return static_cast<u32>(next() % n); }
};

Mix g_mix{0};
u32 r(u32 n) { return g_mix.below(n); }

std::string g_said;
template <class... T>
void say(std::format_string<T...> f, T&&... args) {
  g_said += std::format(f, std::forward<T>(args)...);
}

constexpr usize kTitle = 0x6'0000'0000;
constexpr usize kScratch = 0x6'1000'0000;
constexpr usize kWindow = 0x1'0000;
// The fills' sources and the bytes changed lie in the title window's first 8 KiB.
constexpr usize kSpan = 0x2000;
constexpr std::array<f64, 10> kFrames = {1.0, 2.0, 4.0, 0.5, 3.0, 60.0, 0.25, 7.0, 0.1, 144.0};
constexpr std::array<StepFrom, 6> kFroms{StepFrom::CopyRegion, StepFrom::CopyResource, StepFrom::FillTable,
                                         StepFrom::FillRoot,   StepFrom::FillUpload,   StepFrom::FillFootprint};

// StepFrom as the Rust's {:?} writes it.
std::string_view from_name(StepFrom from) {
  constexpr std::array<std::string_view, 6> kNames{"CopyRegion", "CopyResource", "FillTable",
                                                   "FillRoot",   "FillUpload",   "FillFootprint"};
  return kNames[static_cast<usize>(from)];
}

void queues_sink(std::string_view line) { std::printf("[debug] %.*s\n", static_cast<int>(line.size()), line.data()); }

void fillclose_sink(Level level, std::string_view line) {
  std::printf("[%s] %.*s\n", level == Level::Warn ? "warn" : "debug", static_cast<int>(line.size()), line.data());
}

fc::FillcloseCalls stand_ins() {
  fc::FillcloseCalls c;
  c.in_execute_read = [](usize at, usize len) {
    say(" ie{:x}.{}", at, len);
    return r(4) != 0;
  };
  c.stepped = [](void (*body)(void*), void* context) {
    say(" st");
    body(context);
    say(" sd");
  };
  c.copy_mapped = [](u8* dst, const u8* src, usize len, bool title_dst) {
    say(" cm{:x}.{}.{}", reinterpret_cast<usize>(src), len, title_dst ? 1 : 0);
    if (len != 0) std::memcpy(dst, src, len);
  };
  c.step_how = [] { return static_cast<u8>(r(10)); };
  c.count_step = [](StepFrom from, u8 how, usize len) { say(" cs{}.{}.{}", from_name(from), how, len); };
  c.base_of = [](usize address) {
    say(" bo");
    return address & ~usize{0xfff};
  };
  c.describe = [](usize base) { return std::format("region at {:#x}", base); };
  return c;
}

void window(usize at) {
  void* p = VirtualAlloc(reinterpret_cast<void*>(at), kWindow, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
  if (reinterpret_cast<usize>(p) != at) {
    std::fprintf(stderr, "the window at %#llx\n", static_cast<unsigned long long>(at));
    std::exit(1);
  }
}

void queue_op() {
  const u32 op = r(12);
  switch (op) {
    case 0: {
      const usize q = r(2);
      const bool syncs = r(2) != 0;
      const bool worked = r(2) != 0;
      say(" |Qr{}.{}.{}", q, syncs ? 1 : 0, worked ? 1 : 0);
      qs::repeated(q, syncs, worked);
      break;
    }
    case 1: {
      const usize q = r(2);
      say(" |Qp{}", q);
      qs::submitted(q);
      break;
    }
    case 2: {
      const usize q = r(2);
      const bool beside = r(2) != 0;
      say(" |Qs{}.{}", q, beside ? 1 : 0);
      qs::sent(q, beside);
      break;
    }
    case 3: {
      const usize q = r(2);
      const usize why = r(6);
      say(" |Qw{}.{}", q, why);
      qs::waited(q, why);
      break;
    }
    case 4: {
      const usize q = r(2);
      const u32 a = r(64);
      const u32 b = r(64);
      const bool waited = r(2) != 0;
      say(" |Qt{}.{}.{}.{}", q, a, b, waited ? 1 : 0);
      qs::untold_textures(q, {a, b}, waited);
      break;
    }
    case 5: {
      const usize kind = r(6);
      say(" |Qu{}", kind);
      qs::untold_send(kind);
      break;
    }
    case 6:
      say(" |Qe");
      qs::settled();
      break;
    case 7: {
      const usize q = r(2);
      const u64 a = r(1000);
      const u64 b = r(1000);
      const u64 c = r(1000);
      say(" |Qo{}.{}.{}.{}", q, a, b, c);
      qs::unordered(q, {a, b, c});
      break;
    }
    case 8: {
      const usize what = r(12);
      say(" |Qx{}", what);
      qs::write(what);
      break;
    }
    case 9: {
      const usize q = r(2);
      say(" |Qm{}", q);
      qs::marked(q);
      break;
    }
    case 10: {
      const bool early = r(2) != 0;
      say(" |Qa{}", early ? 1 : 0);
      qs::met_at(early);
      break;
    }
    default: {
      const usize what = r(12);
      const u32 times = 1 + r(300);
      say(" |Qb{}.{}", what, times);
      for (u32 i = 0; i < times; ++i) qs::write(what);
      break;
    }
  }
}

void hold(std::array<fc::AtClose, 3>& lists) {
  const usize k = r(3);
  const u32 lk = r(8);
  usize len = 0;
  if (lk == 0) {
    len = 0;
  } else if (lk < 6) {
    const u32 n = r(256);
    len = 1 + usize{n};
  } else {
    const u32 n = r(4096);
    len = 1 + usize{n};
  }
  const usize off_src = r(static_cast<u32>(kSpan - len + 1));
  const usize off_dst = r(static_cast<u32>(kWindow - len + 1));
  StepFrom from = StepFrom::FillTable;
  if (r(2) != 0) {
    const u32 i = r(6);
    from = kFroms[i];
  }
  say(" |H{}.{:x}.{:x}.{}.{}", k, off_dst, off_src, len, from_name(from));
  const bool held = lists[k].hold(kScratch + off_dst, kTitle + off_src, len, from);
  say(" ={}", held ? 1 : 0);
}

void one_case(std::array<fc::AtClose, 3>& lists) {
  const u32 ops = 1 + r(8);
  for (u32 o = 0; o < ops; ++o) {
    const u32 op = r(64);
    if (op < 2) {
      const usize i = r(10);
      say(" |QL{}", i);
      qs::line(kFrames[i]);
    } else if (op < 4) {
      const usize i = r(10);
      const u32 us = r(100'000);
      say(" |FL{}.{}", i, us);
      fc::detail::counts()[fc::at::kDoneUs].store(us, std::memory_order_relaxed);
      fc::line(kFrames[i]);
    } else if (op < 28) {
      queue_op();
    } else if (op < 44) {
      hold(lists);
    } else if (op < 50) {
      const usize k = r(3);
      const bool closed = r(2) == 0;
      say(" |R{}.{}", k, closed ? 1 : 0);
      lists[k].run(closed);
    } else if (op < 55) {
      const usize k = r(3);
      say(" |C{}", k);
      lists[k].check();
    } else if (op < 57) {
      const usize k = r(3);
      say(" |U{}", k);
      lists[k].reuse();
    } else if (op < 59) {
      const usize k = r(3);
      say(" |E{}={}", k, lists[k].is_empty() ? 1 : 0);
    } else {
      const usize off = r(static_cast<u32>(kSpan));
      const u32 m = r(64);
      const usize n = 1 + usize{m};
      say(" |M{:x}.{}", off, n);
      for (usize i = 0; i < n; ++i) {
        const u8 b = static_cast<u8>(r(256));
        const usize at = (off + i) % kSpan;
        *reinterpret_cast<u8*>(kTitle + at) = b;
      }
    }
  }
}

u64 scratch_hash() {
  u64 h = 0xcbf2'9ce4'8422'2325ull;
  for (usize i = 0; i < kWindow; ++i) h = (h ^ *reinterpret_cast<const u8*>(kScratch + i)) * 0x0100'0000'01b3ull;
  return h;
}

}  // namespace

int gpu_queues_fillclose_diag_run(int argc, char** argv) {
  if (argc < 2 || std::string_view(argv[1]) != "gpu-queues-fillclose-diag") return -1;
  const u64 n = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 2000;
  window(kTitle);
  window(kScratch);
  for (usize i = 0; i < kWindow; ++i) *reinterpret_cast<u8*>(kTitle + i) = static_cast<u8>(i * 7 + 3);
  const fc::FillcloseCalls saved = fc::fillclose_calls();
  fc::set_fillclose_calls(stand_ins());
  qs::detail::set_diagnostics(true);
  qs::detail::set_line_sink(queues_sink);
  qs::detail::reset_diagnostics();
  fc::detail::set_diagnostics(true);
  fc::detail::set_line_sink(fillclose_sink);
  fc::detail::reset_diagnostics();
  g_mix = Mix{0};
  {
    std::array<fc::AtClose, 3> lists;
    for (u64 c = 0; c < n; ++c) {
      g_said.clear();
      one_case(lists);
      std::printf("%llu%s S%016llx\n", static_cast<unsigned long long>(c), g_said.c_str(),
                  static_cast<unsigned long long>(scratch_hash()));
    }
  }
  fc::set_fillclose_calls(saved);
  qs::detail::set_diagnostics(std::nullopt);
  qs::detail::set_line_sink(nullptr);
  fc::detail::set_diagnostics(std::nullopt);
  fc::detail::set_line_sink(nullptr);
  return 0;
}
