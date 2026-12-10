// `refdiff gpu-nullviews <n>` (refdiff-rs gpu_nullviews: nullviews.rs, its
// src/driver.rs draws the same cases): the paths views are made by, views
// made null, the outcome of the last view, stage binds begun, entries noted
// (placed views, unordered or of buffers at times, constant buffers now and
// then, every why including the buffers' and the structured views read raw),
// stage binds ended and root views made null by program, the buffer views
// made by how, the words for each why; each case ends with the lines, and the
// first views logged in full come where their stage bind ends.
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <string>

#include "larp/gpu/nullviews.h"

using namespace larp;

namespace {

namespace nv = gpu::nullviews;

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

constexpr std::array<const char*, 3> kStages = {"vs", "ps", "cs"};
constexpr std::array<const char*, 6> kHashes = {"0a1", "0b2", "0c3", "0d4", "0e5", "0f6"};
constexpr std::array<f64, 4> kFrames = {1.0, 2.0, 3.0, 0.5};

// A view: now and then a constant buffer, else a placed view (unordered at
// times, of a buffer at times) with drawn words.
gpu::descriptor::View view(Mix& m) {
  if (m.below(5) == 0) {
    gpu::descriptor::Constant c;
    c.address = m.below(1000);
    c.size = m.below(64);
    return c;
  }
  gpu::descriptor::Placed p;
  p.unordered = m.below(4) == 0;
  p.resource[0] = std::array<u32, 4>{1, 2, 3, 4}[m.below(4)];
  for (usize i = 1; i < 14; ++i) p.resource[i] = m.below(256);
  for (usize i = 0; i < 16; ++i) p.desc[i] = static_cast<u32>(m.next());
  return p;
}

void sink(bool warn, std::string_view line) {
  std::printf("%s%.*s\n", warn ? "warn: " : "", static_cast<int>(line.size()), line.data());
}

int gpu_nullviews_cases(u64 n) {
  nv::detail::set_line_sink(&sink);
  Mix m{4411};
  for (u64 c = 0; c < n; ++c) {
    std::string out;
    const u32 ops = 5 + m.below(60);
    for (u32 op = 0; op < ops; ++op) {
      switch (m.below(10)) {
        case 0:
          nv::path(static_cast<u8>(m.below(5)));
          break;
        case 1:
          nv::made_null(static_cast<u8>(m.below(22)));
          break;
        case 2:
          nv::clear();
          if (m.below(2) == 0) nv::made(static_cast<u8>(m.below(10)));
          out += std::format(" l{}", nv::last());
          break;
        case 3:
          nv::begin();
          break;
        case 4: {
          const u8 why = static_cast<u8>(m.below(22));
          const u8 slot = static_cast<u8>(m.below(8));
          const u32 offset = m.below(64);
          const gpu::descriptor::View v = view(m);
          nv::note(why, slot, offset, v);
          break;
        }
        case 5: {
          const char* stage = kStages[m.below(3)];
          const char* hash = kHashes[m.below(6)];
          nv::end(stage, hash);
          break;
        }
        case 6: {
          const char* stage = kStages[m.below(3)];
          const char* hash = kHashes[m.below(6)];
          nv::root_made(stage, hash);
          break;
        }
        case 7:
          nv::count_made(m.below(3));
          break;
        case 8: {
          const bool unordered = m.below(2) != 0;
          const usize how = m.below(11);
          nv::count_how(unordered, how);
          break;
        }
        default: {
          const u8 w = static_cast<u8>(m.below(23));
          out += std::format(" b{}:{}", nv::buffer_why(w), nv::name(w));
          break;
        }
      }
    }
    const f64 frames = kFrames[m.below(4)];
    std::printf("case %llu:%s\n", static_cast<unsigned long long>(c), out.c_str());
    std::printf("frames %s\n", std::format("{}", frames).c_str());
    nv::line(frames);
  }
  nv::detail::set_line_sink(nullptr);
  return 0;
}

}  // namespace

// The modes of this file; -1 where `argv[1]` is none of them.
int gpu_nullviews_run(int argc, char** argv) {
  if (argc < 3) return -1;
  if (std::strcmp(argv[1], "gpu-nullviews") == 0) return gpu_nullviews_cases(std::strtoull(argv[2], nullptr, 10));
  return -1;
}
