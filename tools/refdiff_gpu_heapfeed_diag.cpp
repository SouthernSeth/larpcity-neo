// `refdiff gpu-heapfeed-diag <n>` (refdiff-rs gpu_heapfeed_diag: heapfeed.rs
// as it is, built with its diagnostics feature; its src/driver.rs draws the
// same): the fed heap made with the check on over title memory of the
// driver's (a buffer read at a title address of its own through the
// safecopy and host read hooks), then steps drawn at random: CPU writes into
// title memory, announced or not; announcements of every event, some cut by
// the heap's ends; the card's own ranges, the named parts and the transient
// pool set; a hole in title memory where the reads fault (read by the kernel
// or not at all); the binds of three lists noted under programs' bindings
// (nested, some hashes not hexadecimal), checked at submissions to either
// queue, released parts or not, and reused; the frame heaps' flips; the
// flights landing; and the report. Before a list is checked, the report is
// made first where the readers tallied might pass 20 (the release's
// sort_unstable orders up to 20 rows as a stable sort, as here). Upload
// memory is plain memory.
#include <windows.h>

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "larp/gpu/heapfeed.h"
#include "larp/gpu/host_retire.h"
#include "larp/gpu/staging.h"

using namespace larp;

namespace {

namespace hf = gpu::heapfeed;
namespace hd = gpu::heapfeed::detail;
namespace st = gpu::staging;
using Range = std::pair<usize, usize>;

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

constexpr usize kBase = 0x7'0000'0000;
constexpr usize kHeap = 0x30'2340;
constexpr usize kLead = 0x2000;
constexpr Range kTransient{kBase + 0xf'f800, kBase + 0x14'0000};
constexpr std::array<Range, 2> kOwn = {Range{kBase + 0x20'0000, kBase + 0x21'0000},
                                       Range{kBase + 0x28'0000, kBase + 0x28'8000}};
constexpr std::array<const char*, 5> kNames = {"frame heap 0", "frame heap 4", "the record pool", "the material pool",
                                               "a pool of ours"};
constexpr std::array<Range, 5> kParts = {Range{kBase, kBase + 0x8'0000}, Range{kBase + 0x20'0000, kBase + 0x21'0000},
                                         Range{kBase + 0x18'0000, kBase + 0x1c'0000},
                                         Range{kBase + 0x2c'0000, kBase + 0x30'0000},
                                         Range{kBase + 0x8'0000, kBase + 0xf'0000}};
constexpr std::array<usize, 10> kSpots = {
    kBase + 0x100,         kBase + 0x7'fff0,      kTransient.first + 0x40, kBase + 0xf'fff8,  kOwn[0].first - 0x20,
    kOwn[0].second - 0x10, kOwn[1].first + 0x100, kBase + 0x18'0040,       kBase + 0x2c'1000, kBase + kHeap - 0x30};
constexpr std::array<hf::Event, 9> kEvents = {hf::Event::WriteBack,
                                              hf::Event::Flip,
                                              hf::Event::TransientRelease,
                                              hf::Event::TransientKick,
                                              hf::Event::TransientRetired,
                                              hf::Event::Material,
                                              hf::Event::RecordPool,
                                              hf::Event::InstanceLists,
                                              hf::Event::Layer};
constexpr std::array<std::string_view, 4> kStages = {"vertex", "pixel", "compute", "hull"};
constexpr std::array<std::string_view, 8> kHashes = {
    "0123456789abcdef0011", "fedcba9876543210", "+123456789abcdef9",        "00ff00ff00ff",
    "0123456789abcdeg",     "DEADBEEFcafef00d", "0123456789abcde\xc3\xa9x", "-123456789abcdef"};
// askwhy.rs's Who drawn (its number there) with its words, and whether it is
// of what the card writes or of a whole copy.
struct Who {
  usize number;
  std::string_view words;
  bool card;
};
constexpr std::array<Who, 12> kWhos = {{
    {0, "root SRV with an engine size", false},
    {2, "root CBV", false},
    {4, "vertex buffer", false},
    {6, "table SRV", false},
    {8, "table CBV", false},
    {11, "indirect arguments", false},
    {3, "root UAV", true},
    {7, "table UAV", true},
    {13, "title copy destination", true},
    {10, "view heap picked by index (declared: the span of the copy's views)", true},
    {16, "ray-tracing whole copy", true},
    {5, "index buffer", false},
}};
constexpr std::array<f64, 6> kFrames = {1.0, 2.0, 4.0, 0.5, 0.0, 3.0};

// Title memory [kBase - kLead, kBase + kHeap + kLead), and the hole where
// its reads fault (kind 1: the kernel's read still reads it; 2: nothing).
std::vector<u8> g_mem;
usize g_hole_from = 0, g_hole_to = 0;
u32 g_hole_kind = 0;
u64 g_frame = 0;

bool title_read(usize src, u8* dst, usize len, bool kernel) {
  if (g_hole_kind != 0 && src < g_hole_to && src + len > g_hole_from && (g_hole_kind == 2 || !kernel)) return false;
  if (src < kBase - kLead || src + len > kBase + kHeap + kLead) return false;
  std::memcpy(dst, g_mem.data() + (src - (kBase - kLead)), len);
  return true;
}

u8& at(usize address) { return g_mem[address - (kBase - kLead)]; }

std::string hex(usize v) { return std::format("{:#x}", v); }

usize pick(Mix& m) {
  const u32 r = m.below(4);
  if (r < 3) {
    const usize spot = m.below(10);
    const usize jitter = m.below(0x40);
    return kSpots[spot] + jitter;
  }
  return kBase + m.below(static_cast<u32>(kHeap));
}

// CPU writes into title memory at a spot.
std::string write(Mix& m) {
  const usize spot = pick(m);
  const u32 kind = m.below(4);
  if (kind == 0) {
    const u32 count = 1 + m.below(6);
    for (u32 i = 0; i < count; ++i) {
      const usize off = m.below(0x60);
      const u8 value = static_cast<u8>(1 + m.below(255));
      at(spot + off) ^= value;
    }
  } else if (kind == 1) {
    const usize len = 1 + m.below(0x400);
    const usize seed = m.below(256);
    for (usize j = 0; j < len; ++j) at(spot + j) = static_cast<u8>(seed + j * 37);
  } else if (kind == 2) {
    at(spot) ^= 0x80;
  } else {
    // Bytes 32 apart: more runs than are kept.
    const usize count = 9 + usize{m.below(8)};
    for (usize i = 0; i < count; ++i) at(spot + i * 0x20) ^= 0x5a;
  }
  return std::format("w {:#x} {}", spot, kind);
}

// An announcement near a spot, some cut by the heap's ends or outside it.
std::string announce(Mix& m) {
  const u32 r = m.below(16);
  usize address = 0;
  if (r == 0) {
    address = kBase - 0x10;
  } else if (r == 1) {
    address = kBase + kHeap + 0x100;
  } else {
    const usize spot = pick(m);
    const usize back = m.below(0x20);
    address = spot - back;
  }
  const u32 wide = m.below(3);
  const usize len = wide == 0 ? 1 + usize{m.below(0x2000)} : 1 + usize{m.below(0x100)};
  const usize event = m.below(9);
  hf::written(address, len, kEvents[event]);
  return std::format("a {:#x}+{:#x} {}", address, len, event);
}

std::string note(Mix& m, hf::Reads& reads, std::vector<Range>& pending) {
  const u64 address = pick(m);
  const u32 r = m.below(16);
  u64 len = 0;
  if (r == 0)
    len = 0;
  else if (r == 1)
    len = (u64{1} << 20) + 1 + m.below(100);
  else if (r <= 5)
    len = 1 + u64{m.below(0x3000)};
  else
    len = 1 + u64{m.below(0x80)};
  const usize who = m.below(12);
  const u32 d = m.below(5);
  std::optional<u64> declared;
  if (d == 1)
    declared = m.below(static_cast<u32>(len) + 1);
  else if (d > 1)
    declared = len + m.below(0x10);
  reads.note(address, len, hf::Asked{kWhos[who].words, kWhos[who].card, declared});
  len = std::min(len, declared.value_or(0));
  pending.emplace_back(static_cast<usize>(address), static_cast<usize>(address + len));
  return std::format("{:#x}+{:#x} {}", address, len, kWhos[who].number);
}

void sink(std::string_view line) { std::printf("%.*s\n", static_cast<int>(line.size()), line.data()); }

int cases(u64 n) {
  g_mem.resize(kHeap + 2 * kLead);
  for (usize o = 0; o < g_mem.size(); ++o) g_mem[o] = static_cast<u8>((o * 0x9e) ^ (o >> 9));
  st::StagingHooks staging;
  staging.host_finished = [] { return u64{0}; };
  staging.host_upload_buffer = [](u64 bytes, ID3D12Resource** buffer, u8** data) {
    *buffer = nullptr;
    *data = static_cast<u8*>(std::malloc(bytes));
    return *data != nullptr;
  };
  st::set_staging_hooks(staging);
  hf::HeapfeedHooks hooks;
  hooks.titleviews_shown = [](usize, usize) { return true; };
  hooks.safecopy_copy_known = [](const u8* src, u8* dst, usize len) {
    return title_read(reinterpret_cast<usize>(src), dst, len, false);
  };
  hooks.host_read_title = [](const u8* src, u8* into, usize len) {
    return title_read(reinterpret_cast<usize>(src), into, len, true);
  };
  hooks.frame_current = [] { return g_frame; };
  hooks.passrec_flip = [] { std::printf("  passrec flip\n"); };
  hf::set_heapfeed_hooks(hooks);
  hd::set_diagnostics(true);
  hd::set_heap_check(true);
  hd::set_line_sink(sink);
  auto& retirement = gpu::host::retirement();

  Mix m{0x4845'4150};
  // Before the heap is made: dropped, and the parts kept.
  hf::hooked();
  hf::written(kBase + 0x100, 0x40, hf::Event::WriteBack);
  const std::array<hf::Region, 1> first{hf::Region{kNames[0], kParts[0].first, kParts[0].second}};
  hf::regions(first);
  const bool filled = hf::fill(std::make_shared<const int>(1), kBase, kHeap, nullptr);
  std::printf("fill %s\n", filled ? "true" : "false");
  std::array<hf::Reads, 3> reads;
  std::array<std::vector<Range>, 3> pending;
  std::vector<Range> own;
  for (u64 step = 0; step < n; ++step) {
    const u32 op = m.below(100);
    std::string line;
    if (op < 22) {
      line = write(m);
    } else if (op < 28) {
      const std::string w = write(m);
      const std::string a = announce(m);
      line = w + " " + a;
    } else if (op < 32) {
      line = announce(m);
    } else if (op < 34) {
      const u32 count = m.below(3);
      std::vector<Range> ranges;
      for (u32 i = 0; i < count; ++i) {
        const usize k = m.below(2);
        const usize shift = m.below(0x100);
        const u32 flip = m.below(6);
        const usize a = kOwn[k].first + shift, b = kOwn[k].second + shift;
        ranges.push_back(flip == 0 ? Range{b, a} : Range{a, b});
      }
      hf::cards_own(ranges);
      own = hd::joined(ranges);
      line = std::format("own {}", own.size());
    } else if (op < 36) {
      const u32 count = m.below(6);
      std::vector<hf::Region> named;
      for (u32 i = 0; i < count; ++i) {
        const usize k = m.below(5);
        const usize shift = m.below(0x100);
        const u32 other = m.below(6);
        const char* const name = other == 0 ? kNames[m.below(5)] : kNames[k];
        named.push_back(hf::Region{name, kParts[k].first + shift, kParts[k].second});
      }
      hf::regions(named);
      line = std::format("regions {}", named.size());
    } else if (op < 38) {
      const u32 r = m.below(8);
      Range range = kTransient;
      if (r == 0)
        range = {0, 0};
      else if (r == 1)
        range = {kTransient.first + m.below(0x100), kTransient.second};
      hf::transient_pool(range.first, range.second);
      line = std::format("transient {:#x}", range.first);
    } else if (op < 52) {
      const usize list = m.below(3);
      const u32 bind = m.below(3);
      if (bind == 0) {
        const std::string text = note(m, reads[list], pending[list]);
        line = std::format("n{} {}", list, text);
      } else {
        const usize stage = m.below(4);
        const usize hash = m.below(8);
        const hf::Binding b = hf::Binding::stage(kStages[stage], kHashes[hash]);
        const std::string text = note(m, reads[list], pending[list]);
        line = std::format("n{} {}/{} {}", list, stage, hash, text);
      }
    } else if (op < 70) {
      const usize list = m.below(3);
      const u32 queue = m.below(4);
      const bool held = m.below(3) == 0;
      usize pieces = 0;
      for (const auto& [a, b] : pending[list]) {
        const usize from = std::max(a, kBase), to = std::min(b, kBase + kHeap);
        pieces += hd::outside(from, to, own).size();
      }
      if (hd::readers() + pieces > 20) {
        std::printf("%llu report before\n", static_cast<unsigned long long>(step));
        hf::report(1.0);
      }
      pending[list].clear();
      retirement.started.fetch_add(1);
      const auto check = [&](hf::Reads& r) {
        if (held) {
          const hf::Released part = hf::Released::part();
          r.check();
        } else {
          r.check();
        }
      };
      if (queue == 0) {
        check(reads[list]);
      } else if (queue == 1) {
        const hf::Submitting s = hf::Submitting::to(0);
        check(reads[list]);
      } else if (queue == 2) {
        const hf::Submitting s = hf::Submitting::to(1);
        check(reads[list]);
      } else {
        const hf::Submitting s = hf::Submitting::to(0);
        const hf::Submitting t = hf::Submitting::to(1);
        check(reads[list]);
      }
      line = std::format("c{} q{} h{} #{}", list, queue, held, gpu::host::started());
    } else if (op < 72) {
      const usize list = m.below(3);
      reads[list].reuse();
      pending[list].clear();
      line = std::format("reuse {}", list);
    } else if (op < 80) {
      g_frame += m.below(2);
      std::printf("%llu flip\n", static_cast<unsigned long long>(step));
      hf::flipped();
      continue;
    } else if (op < 86) {
      const u32 r = m.below(3);
      const u64 k = m.below(4);
      const u64 started = gpu::host::started();
      const u64 to = r == 0 ? std::min(gpu::host::finished() + k, started) : (started > k / 2 ? started - k / 2 : 0);
      retirement.finished.store(to);
      line = std::format("finished {}", to);
    } else if (op < 87) {
      const f64 frames = kFrames[m.below(6)];
      std::printf("%s\n", std::format("{} report {}", step, frames).c_str());
      hf::report(frames);
      continue;
    } else if (op < 89) {
      const u32 kind = m.below(3);
      const usize from = pick(m);
      const u32 whole = m.below(4);
      const usize len = whole == 0 ? usize{1} << 20 : 1 + usize{m.below(0x200)};
      g_hole_from = from;
      g_hole_to = from + len;
      g_hole_kind = kind;
      line = std::format("hole {:#x}+{:#x} {}", from, len, kind);
    } else {
      // Bindings nested: the inner one's note, then the outer's again.
      const usize list = m.below(3);
      const usize outer = m.below(4);
      const usize outer_hash = m.below(8);
      const usize inner = m.below(4);
      const usize inner_hash = m.below(8);
      const hf::Binding o = hf::Binding::stage(kStages[outer], kHashes[outer_hash]);
      const std::string first_note = note(m, reads[list], pending[list]);
      std::string second_note;
      {
        const hf::Binding i = hf::Binding::stage(kStages[inner], kHashes[inner_hash]);
        second_note = note(m, reads[list], pending[list]);
      }
      const std::string third_note = note(m, reads[list], pending[list]);
      line = std::format("nested{} {}/{} {}/{} {} {} {}", list, outer, outer_hash, inner, inner_hash, first_note,
                         second_note, third_note);
    }
    std::printf("%llu %s\n", static_cast<unsigned long long>(step), line.c_str());
  }
  // The rest settled, and the last report.
  for (int i = 0; i < 4; ++i) {
    std::printf("end flip\n");
    hf::flipped();
  }
  std::printf("end report\n");
  hf::report(1.0);
  return 0;
}

}  // namespace

// The mode of this file; -1 where `argv[1]` is not it.
int gpu_heapfeed_diag_run(int argc, char** argv) {
  if (argc >= 3 && std::strcmp(argv[1], "gpu-heapfeed-diag") == 0) return cases(std::strtoull(argv[2], nullptr, 10));
  return -1;
}
