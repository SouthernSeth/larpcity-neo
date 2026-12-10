// `refdiff gpu-mips-diag <n>` (refdiff-rs gpu_mips_diag: mips.rs's
// diagnostics' items as they are, built with its diagnostics feature, in
// stand-ins of what they read; its src/driver.rs draws the same): the
// per-frame counts raised (add, not_read, remade), the check's comparisons
// (compare, of found textures with hashes or none, pieces hashed or not,
// equal or not), pieces hashed (piece_hash), and the periodic line (line_at)
// over handles, buffers, kept textures, the card's figures and the heaps'
// bytes as each case sets them. Every line the module says is printed.
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "larp/gpu/mips.h"

using namespace larp;

namespace {

namespace mp = gpu::mips;
namespace md = gpu::mips::detail;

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

constexpr std::array<f64, 8> kFrames = {1.0, 2.0, 4.0, 8.0, 0.5, 3.0, 60.0, 0.0};

// What the last case of the line set: what there is now (the line at the end
// reads it too), the card's figures and the heaps' bytes.
md::Sizes g_now;
std::optional<mp::CardFigures> g_card;
std::optional<std::array<u64, 2>> g_heaps;

void print(std::string_view line) { std::printf("%.*s\n", static_cast<int>(line.size()), line.data()); }

// A count's rise: none to a few, hundreds, up to 2^30, up to 2^40.
u64 value(Mix& m) {
  const u32 kind = m.below(4);
  switch (kind) {
    case 0:
      return m.below(3);
    case 1:
      return m.below(1000);
    case 2:
      return m.next() >> 34;
    default:
      return m.next() >> 24;
  }
}

mp::Kind kind_of(Mix& m) {
  const u32 k = m.below(2);
  return k == 0 ? mp::Kind::Whole : mp::Kind::InPlace;
}

void a_compare(Mix& m) {
  md::Check check;
  check.name.path = m.below(3);
  check.name.index = m.below(3);
  check.name.first = m.below(4);
  check.kind = kind_of(m);
  check.shifted = m.below(2) == 0;
  const bool none = m.below(4) == 0;
  if (!none) {
    auto e = std::make_shared<md::Hashes>();
    const u32 k = m.below(5);
    for (u32 i = 0; i < k; ++i) {
      const u32 level = m.below(4);
      const u32 slice = m.below(2);
      const u64 hash = m.below(3);
      const mp::Kind by = kind_of(m);
      const bool by_shifted = m.below(2) == 0;
      (*e)[{level, slice}] = md::PieceHash{hash, by, by_shifted};
    }
    check.expected = std::move(e);
  }
  const u32 count = m.below(5);
  std::vector<std::pair<std::pair<u32, u32>, u64>> hashes;
  for (u32 i = 0; i < count; ++i) {
    const u32 level = m.below(4);
    const u32 slice = m.below(2);
    const u64 hash = m.below(3);
    hashes.push_back({{level, slice}, hash});
  }
  const u64 generation = m.below(16);
  const u64 index = m.below(64);
  const u64 handle = mp::kHandle | generation << 24 | index;
  md::compare(check, handle, hashes);
}

void a_piece(Mix& m) {
  const u32 rows = 1 + m.below(4);
  const u64 row_bytes = 1 + m.below(700);
  const u32 pitch = static_cast<u32>(row_bytes) + m.below(64);
  const u32 depth = 1 + m.below(2);
  const u64 offset = m.below(256);
  const usize len = static_cast<usize>(offset) + usize{depth * rows} * pitch;
  u64 x = m.next();
  std::vector<u8> data(len);
  for (u8& b : data) {
    x = x * 6364136223846793005ull + 1442695040888963407ull;
    b = static_cast<u8>(x >> 56);
  }
  gpu::texevents::PlacedFootprint f;
  f.offset = offset;
  f.depth = depth;
  f.row_pitch = pitch;
  const u64 hash = md::piece_hash(data.data(), f, rows, row_bytes);
  print(std::format("piece {} rows of {} bytes, pitch {}, depth {}, at {}: {:#x}", rows, row_bytes, pitch, depth,
                    offset, hash));
}

void a_line(Mix& m) {
  md::Sizes now;
  now.handles = m.below(5);
  now.buffers = m.below(3);
  const u32 stored = m.below(6);
  now.stored = stored;
  now.kept = m.below(stored + 1);
  now.kept_bytes = value(m);
  const bool card = m.below(4) != 0;
  mp::CardFigures f;
  f.used = m.next() >> 28;
  f.budget = m.next() >> 28;
  f.target = m.next() >> 28;
  f.reserve = m.next() >> 30;
  const bool heaps = m.below(3) != 0;
  const u64 all = m.next() >> 30;
  const u64 taken = m.next() >> 30;
  const f64 frames = kFrames[m.below(8)];
  g_card = card ? std::optional(f) : std::nullopt;
  g_heaps = heaps ? std::optional(std::array<u64, 2>{all, taken}) : std::nullopt;
  // (Rust's Display of an f64: no decimals for a whole number.)
  g_now = now;
  print(std::format("line, {} frames", frames));
  md::line_at(frames, g_now);
}

int cases(u64 n) {
  md::reset();
  g_now = {};
  md::set_diagnostics(true);
  md::set_line_sink(&print);
  mp::MipsHooks hooks;
  hooks.cardmem_figures = [](mp::CardFigures* out) {
    if (!g_card) return false;
    *out = *g_card;
    return true;
  };
  hooks.texheap_bytes = [](u64* heaps, u64* taken) {
    if (!g_heaps) return false;
    *heaps = (*g_heaps)[0];
    *taken = (*g_heaps)[1];
    return true;
  };
  mp::set_mips_hooks(hooks);
  Mix m{0x6d69'7073};
  for (u64 c = 0; c < n; ++c) {
    print(std::format("case {}", c));
    const u32 steps = 1 + m.below(6);
    for (u32 s = 0; s < steps; ++s) {
      const u32 what = m.below(10);
      if (what <= 3) {
        const usize i = m.below(static_cast<u32>(md::kCounts));
        const u64 v = value(m);
        md::add(i, v);
      } else if (what == 4) {
        const u64 len = value(m);
        mp::not_read(len);
      } else if (what == 5) {
        const u64 v = m.below(5);
        mp::remade(v);
      } else if (what <= 7) {
        a_compare(m);
      } else if (what == 8) {
        a_piece(m);
      } else {
        a_line(m);
      }
    }
  }
  print("the last line");
  md::line_at(1.0, g_now);
  mp::set_mips_hooks({});
  md::set_line_sink(nullptr);
  md::set_diagnostics(std::nullopt);
  md::reset();
  return 0;
}

}  // namespace

// The mode of this file; -1 where `argv[1]` is not it.
int gpu_mips_diag_run(int argc, char** argv) {
  if (argc >= 3 && std::strcmp(argv[1], "gpu-mips-diag") == 0) return cases(std::strtoull(argv[2], nullptr, 10));
  return -1;
}
