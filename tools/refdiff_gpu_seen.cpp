// `refdiff gpu-seen <n>` and `gpu-seen-report` (refdiff-rs gpu_seen: bufobj/
// seen.rs and rings.rs as they are, its src/driver.rs draws the same): buffer
// creations in the two heaps of every verdict, borrowed or not, with chains
// (the title's, the layer's, none) and creation flags, releases, the
// creations holding an address, meeting a range, and a range's pieces,
// misses inside and outside creations; then two watched rings' write locks
// opened and members used, counted, the first said, with the counters at a
// fixed address both programs take; and their report. `gpu-seen-report`:
// the creations' and misses' report over counts that do not tie (the Rust's
// rows come out of hash maps).
#include <windows.h>

#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <string>
#include <vector>

#include "larp/gpu/bufobj_seen.h"

using namespace larp;

namespace {

namespace sn = gpu::bufobj::seen;
namespace rg = gpu::bufobj::rings;
using gpu::bufobj::Heap;
using gpu::bufobj::Out;

constexpr usize kBase = 0x2'0000'0000;
constexpr usize kLive = kBase + 0x100;
constexpr usize kSnapPtr = kBase + 0x200;
constexpr usize kSnapshot = kBase + 0x300;
constexpr usize kRingA = kBase + 0x1000;
constexpr usize kRingB = kBase + 0x2000;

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

constexpr std::array<sn::Chain, 5> kChains = {{
    {0, 0, 0, 0, 0, 0},
    {0x1'4000'1000, 0x1'4000'2000, 0, 0, 0, 0},
    {0x7ff0'0000'1000, 0x1'4000'3000, 0, 0, 0, 0},
    {0x1'5000'0010, 0x1'4000'4000, 0, 0, 0, 0},
    {0x1'4000'5000, 0x1'4000'6000, 0x1'4000'7000, 0x1'4000'8000, 0x1'4000'9000, 0x1'4000'a000},
}};
constexpr std::array<const char*, 3> kWho = {"root SRV", "vertex buffer", "table CBV"};

sn::Chain g_chain{};
sn::Chain g_chain48{};
std::optional<sn::Flags> g_flags;

sn::Verdict verdict(u32 i) {
  switch (i) {
    case 0:
      return sn::Verdict::registered(Heap::WcHeap);
    case 1:
      return sn::Verdict::registered(Heap::Coherent);
    case 2:
      return sn::Verdict::left_out(Out::GpuWrite);
    case 3:
      return sn::Verdict::left_out(Out::Readback);
    case 4:
      return sn::Verdict::left_out(Out::Elsewhere);
    case 5:
      return sn::Verdict::left_out(Out::Over);
    case 6:
      return sn::Verdict::left_out(Out::Api);
    case 7:
      return sn::Verdict::left_out(Out::ReadbackObject);
    case 8:
      return sn::Verdict::texture();
    default:
      return sn::Verdict::undecided();
  }
}

template <class T>
void put(usize at, T v) {
  std::memcpy(reinterpret_cast<void*>(at), &v, sizeof v);
}

void line(std::string_view text) { std::printf("%.*s\n", static_cast<int>(text.size()), text.data()); }

int setup() {
  sn::detail::set_line_sink(&line);
  sn::set_seen_hooks({.title_chain = [] { return g_chain; },
                      .title_chain_within_48 = [] { return g_chain48; },
                      .module_of = [](usize address) -> usize {
                        if ((address >= 0x1'4000'0000 && address < 0x1'5000'0000) ||
                            (address >= kBase && address < kBase + 0x10000))
                          return 1;
                        if (address >= 0x7ff0'0000'0000 && address < 0x7ff1'0000'0000) return 2;
                        return 0;
                      },
                      .creation_under_way = [] { return g_flags; }});
  void* const at = VirtualAlloc(reinterpret_cast<void*>(kBase), 0x10000, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
  if (reinterpret_cast<usize>(at) != kBase) return 1;
  put<usize>(kSnapPtr, kSnapshot);
  rg::watch({.tls_index = std::nullopt,
             .flags_at = 0x12d8,
             .flags_mask = 6,
             .live_counter = kLive,
             .snapshot_counter = kSnapPtr});
  return 0;
}

std::string desc_words(const std::optional<sn::Desc>& d) { return d ? d->words() : std::string("none"); }

int cases(u64 n) {
  if (setup() != 0) return 1;
  Mix m{7741};
  for (u64 c = 0; c < n; ++c) {
    std::string out;
    const u32 ops = 3 + m.below(12);
    for (u32 op = 0; op < ops; ++op) {
      switch (m.below(7)) {
        case 0:
        case 1: {
          const usize start = 0x10000 + usize{m.below(48)} * 0x80;
          const usize base_len = std::array<usize, 6>{0, 0x40, 0x80, 0x100, 0x200, 0x1000}[m.below(6)];
          const usize len = base_len + usize{m.below(2)} * 8;
          const bool borrowed = m.below(2) == 0;
          const sn::Verdict v = verdict(m.below(10));
          std::optional<sn::Chain> object;
          if (m.below(3) == 0) object = kChains[m.below(5)];
          g_chain = kChains[m.below(5)];
          if (m.below(3) == 0) {
            g_flags.reset();
          } else {
            const u16 bind = static_cast<u16>(m.below(0x200));
            const u16 mem = static_cast<u16>(m.below(32));
            const bool ring = m.below(2) == 0;
            g_flags = sn::Flags{bind, mem, ring};
          }
          sn::seen(start, len, borrowed, v, object);
          break;
        }
        case 2: {
          const usize a = 0x10000 + m.below(0x2000);
          out += " h " + desc_words(sn::holding(a));
          break;
        }
        case 3: {
          const usize from = 0x10000 + m.below(0x1800);
          const usize to = from + m.below(0x800);
          const usize most = m.below(5);
          const auto [v, count] = sn::meeting(from, to, most);
          std::string words;
          for (usize i = 0; i < v.size(); ++i) words += (i > 0 ? "|" : "") + v[i].words();
          out += std::format(" m{}[{}]", count, words);
          break;
        }
        case 4: {
          const usize from = 0x10000 + m.below(0x1800);
          const usize to = from + m.below(0x800);
          std::string words;
          bool first = true;
          for (const auto& [a, b, d] : sn::pieces(from, to)) {
            words += std::format("{}{:x}-{:x} {}", first ? "" : ";", a, b, desc_words(d));
            first = false;
          }
          out += std::format(" p[{}]", words);
          break;
        }
        case 5: {
          const usize start = 0x10000 + usize{m.below(48)} * 0x80;
          const bool borrowed = m.below(2) == 0;
          sn::gone(start, borrowed);
          break;
        }
        default: {
          const usize address = 0x8000 + m.below(0x4000);
          const usize end = address + 1 + m.below(0x400);
          g_chain48 = kChains[m.below(5)];
          sn::missed(address, end);
          break;
        }
      }
    }
    std::printf("case %llu:%s\n", static_cast<unsigned long long>(c), out.c_str());
  }
  const std::array<usize, 3> members_a = {0x20000, 0x21000, 0x22000};
  const std::array<usize, 3> members_b = {0x30000, 0x31000, 0};
  for (u64 c = 0; c < n / 2; ++c) {
    put<u32>(kLive, m.below(3));
    put<u32>(kSnapshot, m.below(3));
    g_chain = kChains[m.below(5)];
    g_chain48 = kChains[m.below(5)];
    switch (m.below(3)) {
      case 0: {
        usize name = 0, ring = 0;
        std::array<usize, 3> members{};
        u8 count = 0;
        if (m.below(2) == 0) {
          members = m.below(4) == 0 ? std::array<usize, 3>{0x20000, 0x21000, 0x23000} : members_a;
          name = 0x7BE'0328;
          ring = kRingA;
          count = 3;
        } else {
          name = 0xAB5'6208;
          ring = kRingB;
          members = members_b;
          count = 2;
        }
        std::optional<u8> member;
        if (m.below(4) != 0) member = static_cast<u8>(m.below(count));
        const u64 counter = m.next();
        rg::opened(name, ring, member, members, count, counter);
        break;
      }
      case 1: {
        const usize start =
            std::array<usize, 7>{0x20000, 0x21000, 0x22000, 0x23000, 0x30000, 0x31000, 0x40000}[m.below(7)];
        put<u64>(kRingA + 0x20, m.next());
        put<u64>(kRingB + 0x20, m.next());
        const u64 address = start + u64{m.below(0x2000)};
        const u64 asked = 1 + u64{m.below(0x1000)};
        const u64 kept = m.below(0x800);
        const char* who = kWho[m.below(3)];
        const gpu::bufobj::Object object(start, 0x1000, 0, 0, Heap::WcHeap, false, false);
        rg::used(object, address, asked, kept, who);
        break;
      }
      default:
        break;
    }
  }
  rg::report();
  return 0;
}

int report_case() {
  if (setup() != 0) return 1;
  g_flags.reset();
  g_chain = kChains[1];
  for (usize i = 0; i < 4; ++i)
    sn::seen(0x10'0000 + i * 0x1000, 0x800, false, sn::Verdict::registered(Heap::WcHeap), std::nullopt);
  g_chain = kChains[2];
  g_flags = sn::Flags{0x80, 0x1A, true};
  for (usize i = 0; i < 3; ++i)
    sn::seen(0x20'0000 + i * 0x1000, 0x400, true, sn::Verdict::left_out(Out::GpuWrite), std::nullopt);
  g_chain = kChains[4];
  g_flags = sn::Flags{0x2, 0x8, false};
  for (usize i = 0; i < 2; ++i) sn::seen(0x30'0000 + i * 0x1000, 0x200, false, sn::Verdict::texture(), std::nullopt);
  g_flags.reset();
  sn::seen(0x40'0000, 0x100, true, sn::Verdict::undecided(), kChains[3]);
  sn::missed(0x10'0010, 0x10'0020);
  sn::missed(0x10'0100, 0x10'0900);
  sn::missed(0x10'1010, 0x10'1020);
  sn::missed(0x20'0010, 0x20'0020);
  sn::missed(0x20'1010, 0x20'1500);
  sn::missed(0x30'0010, 0x30'0020);
  g_chain48 = kChains[1];
  sn::missed(0x50'0010, 0x50'0020);
  sn::missed(0x50'0100, 0x50'0120);
  sn::missed(0x50'0200, 0x50'0208);
  g_chain48 = kChains[2];
  sn::missed(0x51'0010, 0x51'0020);
  sn::missed(0x51'0040, 0x51'0060);
  g_chain48 = kChains[3];
  sn::missed(0x52'0010, 0x52'0400);
  sn::report();
  rg::report();
  return 0;
}

}  // namespace

// The modes of this file; -1 where `argv[1]` is none of them.
int gpu_seen_run(int argc, char** argv) {
  if (argc >= 2 && std::strcmp(argv[1], "gpu-seen-report") == 0) return report_case();
  if (argc >= 3 && std::strcmp(argv[1], "gpu-seen") == 0) return cases(std::strtoull(argv[2], nullptr, 10));
  return -1;
}
