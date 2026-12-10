// `refdiff gpu-regions-diag <n>` (refdiff-rs gpu_regions_diag: regions.rs as it
// is, built with its diagnostics feature; its src/driver.rs draws the same):
// two parts of `n` cases, the alias pool not dumped and dumped
// (LARP_ALIAS_POOL_DUMP=1 there, each part a process of its own). In 4 MiB of
// addresses, the alias pool reserved, reserved again elsewhere, and cut by
// reservations of ours over it (into several ranges, or none); the host
// copies of buffers and windows shadow.rs keeps there, the textures' title
// memory and host copies, the physical pages the title mapped under each 64
// KiB page (from none to all, named in address order or drawn, shared by
// several), a mapping call that holds their table now and then, no way to ask
// for the first tenth of the cases; and `log_pool` once a case.
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include "larp/gpu/regions.h"

using namespace larp;

namespace {

namespace rg = gpu::regions;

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

constexpr usize kBase = 0x1'0000'0000;
constexpr usize kPage = 0x1'0000;
constexpr u32 kPages = 64;
struct Label {
  u32 kind;
  u64 flags;
  u32 protect;
};
constexpr Label kPool{0x2040'2000, 0x23, 0x2404};
constexpr Label kOurs{0x1000, 0x23, 0x2004};
// resource.rs's KINDS.
constexpr std::array<std::string_view, 4> kKinds = {"depth", "render target", "unordered access only", "none of these"};

// The case's copies, mapped pages (address order) and the ask that fails (by
// its number in the case).
struct World {
  std::vector<rg::OwnedCopy> copies;
  std::vector<rg::MappedPage> mapped;
  u32 fail_at = 0;
  u32 asks = 0;
};
World g_world;

std::vector<rg::OwnedCopy> owned_in(u64 from, u64 to) {
  std::vector<rg::OwnedCopy> out;
  for (const rg::OwnedCopy& c : g_world.copies)
    if (from <= c.start && c.start < to) out.push_back(c);
  return out;
}

bool mapped(usize from, usize to, std::vector<rg::MappedPage>& out) {
  const u32 nth = g_world.asks++;
  if (nth == g_world.fail_at) return false;
  for (const rg::MappedPage& p : g_world.mapped)
    if (from <= p.at && p.at < to) out.push_back(p);
  return true;
}

std::string_view texture_kind(usize kind) { return kKinds[kind]; }

void print(std::string_view line) { std::printf("%.*s\n", static_cast<int>(line.size()), line.data()); }

void part(u64 n, u64 which) {
  rg::detail::reset();
  rg::detail::set_pool_dump(which == 1);
  Mix m{0x7265'6769'6f6eull + which};
  std::printf("part %llu\n", static_cast<unsigned long long>(which));
  for (u64 c = 0; c < n; ++c) {
    std::printf("case %llu\n", static_cast<unsigned long long>(c));
    if (c == n / 10) rg::mapped_pages_from(mapped);
    // The reservations of the case.
    const u32 ops = m.below(4);
    for (u32 op = 0; op < ops; ++op) {
      const u32 k = m.below(6);
      if (k <= 2) {
        const usize page = m.below(48);
        const usize pages = 1 + usize{m.below(16)};
        const bool placed = m.below(4) == 0;
        rg::reserved(kBase + page * kPage, pages * kPage, kPool.kind, kPool.flags, kPool.protect, placed);
      } else if (k <= 4) {
        const usize page = m.below(kPages);
        const usize odd = m.below(4) == 0 ? usize{m.below(0x1000)} * 0x10 : 0;
        const usize pages = 1 + usize{m.below(8)};
        rg::reserved(kBase + page * kPage + odd, pages * kPage, kOurs.kind, kOurs.flags, kOurs.protect, false);
      } else if (m.below(2) == 0) {
        rg::reserved(kBase, usize{kPages} * kPage, kOurs.kind, kOurs.flags, kOurs.protect, false);
      }
    }
    // shadow.rs's copies.
    std::vector<rg::OwnedCopy> copies;
    u32 count = m.below(10);
    for (u32 i = 0; i < count; ++i) {
      const u64 start = kBase + usize{m.below(0x48'0000)};
      const u64 len = m.below(4) == 0 ? (1 + u64{m.below(4)}) * kPage : 1 + u64{m.below(0x3'0000)};
      const bool window = m.below(3) == 0;
      copies.push_back({start, len, window});
    }
    // The physical pages under each page.
    std::vector<rg::MappedPage> pages;
    const u32 density = m.below(5);
    const u32 names = 1 + m.below(24);
    // Names drawn (0), in address order (1), two pages a name (2).
    const u32 style = m.below(3);
    for (usize p = 0; p < kPages; ++p) {
      if (m.below(4) < density) {
        const usize high = style == 0 ? usize{m.below(2)} : 0;
        const usize low = style == 0 ? usize{m.below(names)} : p / style;
        pages.push_back({kBase + p * kPage, {high, low}});
      }
    }
    const u32 fail_at = m.below(6);
    // The textures with a host copy in the pool, and every one there.
    std::vector<std::tuple<usize, usize, u64>> textures;
    count = m.below(8);
    for (u32 i = 0; i < count; ++i) {
      const usize s = kBase + usize{m.below(0x40'0000)};
      const usize size = m.below(0x4'0000);
      const u64 host = m.below(3) == 0 ? 0 : u64{m.below(0x8'0000)};
      textures.emplace_back(s, s + size, host);
    }
    std::vector<std::tuple<usize, usize, u64, usize>> all;
    count = m.below(8);
    for (u32 i = 0; i < count; ++i) {
      const usize s = kBase + usize{m.below(0x40'0000)};
      const usize size = m.below(0x4'0000);
      const u64 host = m.below(3) == 0 ? 0 : u64{m.below(0x8'0000)};
      const usize kind = m.below(4);
      all.emplace_back(s, s + size, host, kind);
    }
    g_world = World{std::move(copies), std::move(pages), fail_at, 0};
    rg::log_pool(textures, all);
  }
}

int cases(u64 n) {
  rg::detail::set_diagnostics(true);
  rg::detail::set_line_sink(print);
  rg::set_regions_hooks({.owned_copies = nullptr, .owned_in = owned_in, .texture_kind = texture_kind});
  part(n, 0);
  part(n, 1);
  rg::detail::reset();
  rg::detail::set_pool_dump(std::nullopt);
  rg::detail::set_line_sink(nullptr);
  rg::detail::set_diagnostics(std::nullopt);
  rg::set_regions_hooks({});
  return 0;
}

}  // namespace

// The mode of this file; -1 where `argv[1]` is not it.
int gpu_regions_diag_run(int argc, char** argv) {
  if (argc >= 3 && std::strcmp(argv[1], "gpu-regions-diag") == 0) return cases(std::strtoull(argv[2], nullptr, 10));
  return -1;
}
