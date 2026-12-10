// `refdiff gpu-finals-diag <n>` (refdiff-rs gpu_finals: finals.rs and
// streamed.rs as they are; its src/driver.rs draws the same): 4 MiB of real
// memory at a fixed address, window A in its first MiB, the write-combined
// heap's final ranges in its second, window B in its third (its last 256 KiB
// unreadable). Streamed chunks placed and released, the heap's ranges made and
// ended by every reason and by origin, writes of ours (window A found at window
// B), remaps, refreshes of two host copies on both paths, root views bound,
// reads by every reader, title bytes written under the check (both classes'
// switches on), frames, and the reports: streamed's lines, and the heap's
// counts as wcheap's report would take them, printed raw.
#include <windows.h>

#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <string>
#include <vector>

#include "larp/gpu/finals.h"
#include "larp/gpu/streamed.h"

using namespace larp;

namespace {

namespace fi = gpu::finals;
namespace st = gpu::streamed;

constexpr usize kBase = 0x2'0000'0000;
constexpr usize kSize = 0x40'0000;
constexpr usize kWc = kBase + 0x10'0000;
constexpr usize kB = kBase + 0x20'0000;
constexpr usize kBad = kBase + 0x2C'0000;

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

constexpr std::array<fi::Chain, 3> kChains = {{
    {0, 0, 0, 0, 0, 0},
    {0x1'4000'1000, 0x1'4000'2000, 0, 0, 0, 0},
    {0x1'4000'5000, 0, 0, 0, 0, 0},
}};
constexpr std::array<const char*, 3> kHows = {"an unlock", "a creation with initial data", "an upload"};
constexpr std::array<fi::Ended, 8> kEnds = {
    fi::Ended::Replaced, fi::Ended::Released,   fi::Ended::ReleasedInMap,  fi::Ended::CopiedBack,
    fi::Ended::Written,  fi::Ended::LockOpened, fi::Ended::BufferReleased, fi::Ended::Allocated,
};
constexpr std::array<fi::Reader, 5> kReaders = {fi::Reader::Other, fi::Reader::Refresh, fi::Reader::BySize,
                                                fi::Reader::Once, fi::Reader::Check};
constexpr std::array<f64, 4> kFrames = {1.0, 2.0, 4.0, 0.5};
constexpr st::Windows kWindows{kBase, 0x10'0000, kB};

fi::Chain g_chain{};
u64 g_frame = 0;

void line(std::string_view text) { std::printf("%.*s\n", static_cast<int>(text.size()), text.data()); }

// An address in window A, the heap or window B.
usize place(Mix& m) {
  const usize area = std::array<usize, 3>{kBase, kWc, kB}[m.below(3)];
  return area + usize{m.below(0x10'0000)};
}

// The ranges made last (at most 16), for the ops that aim at them.
void note(std::vector<std::pair<usize, usize>>& recent, usize start, usize end) {
  if (recent.size() == 16) recent.erase(recent.begin());
  recent.emplace_back(start, end);
}

// A span at one of the four ranges made last (three times in four, when there
// are any), else anywhere: [from, to).
std::pair<usize, usize> aim(Mix& m, const std::vector<std::pair<usize, usize>>& recent, u32 most) {
  if (!recent.empty() && m.below(4) != 0) {
    const usize back = m.below(static_cast<u32>(std::min<usize>(recent.size(), 4)));
    const auto [s, e] = recent[recent.size() - 1 - back];
    const usize from = s - usize{m.below(0x80)};
    const usize to = e + usize{m.below(0x80)};
    return {from, to};
  }
  const usize from = place(m);
  const usize to = from + 1 + usize{m.below(most)};
  return {from, to};
}

void wcheap_report(f64 frames) {
  const auto c = fi::counts::take(fi::Class::WcHeap);
  const auto [now, bytes] = fi::counts::now(fi::Class::WcHeap);
  std::string counts;
  for (usize i = 0; i < c.size(); ++i) counts += (i > 0 ? " " : "") + std::to_string(c[i]);
  line(std::format("  wc ({}): now {} {}; {}; ever {} {} {}", frames, now, bytes, counts,
                   fi::counts::ever(fi::Class::WcHeap, fi::counts::EVER_COPIED_BACK),
                   fi::counts::ever(fi::Class::WcHeap, fi::counts::EVER_CHANGED),
                   fi::counts::ever(fi::Class::WcHeap, fi::counts::EVER_UNREADABLE)));
}

int cases(u64 n) {
  fi::set_finals_diag_hooks(
      {.title_chain = [] { return g_chain; },
       .read_into =
           [](usize from, std::span<u8> into) {
             fi::read(from, into.size());
             if (from + into.size() > kBad) return false;
             std::memcpy(into.data(), reinterpret_cast<const void*>(from), into.size());
             return true;
           },
       .frame = [] { return g_frame; },
       .wcheap_ended_by_us =
           [](const fi::Final& f) {
             line(std::format("  wc ended by us {:#x}+{:#x} generation {}", f.start, f.end - f.start, f.generation));
           },
       .wcheap_report = &wcheap_report});
  fi::detail::set_diagnostics(true);
  fi::detail::set_check(fi::Class::Streamed, true);
  fi::detail::set_check(fi::Class::WcHeap, true);
  fi::detail::set_line_sink(&line);
  void* const at = VirtualAlloc(reinterpret_cast<void*>(kBase), kSize, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
  if (reinterpret_cast<usize>(at) != kBase) return 1;
  Mix m{6007};
  std::array<fi::Held, 2> helds;
  std::vector<std::pair<usize, usize>> recent;
  for (u64 c = 0; c < n; ++c) {
    std::printf("case %llu\n", static_cast<unsigned long long>(c));
    const u32 ops = 4 + m.below(14);
    for (u32 op = 0; op < ops; ++op) {
      switch (m.below(16)) {
        case 0:
        case 1: {
          const u32 k = 1 + m.below(3);
          std::vector<std::pair<usize, usize>> chunks;
          for (u32 i = 0; i < k; ++i) {
            const usize title = kBase + usize{m.below(0x100)} * 0x1000;
            const usize size = 0x100 + usize{m.below(0x4000)};
            chunks.emplace_back(title, size);
          }
          st::placed(kWindows, chunks);
          for (const auto& [title, size] : chunks) note(recent, kB + (title - kBase), kB + (title - kBase) + size);
          break;
        }
        case 2: {
          const usize title = kBase + usize{m.below(0x100)} * 0x1000;
          const usize size = m.below(0x4000);
          const st::Release how = m.below(2) == 0 ? st::Release::Chunk : st::Release::InMap;
          st::released(kWindows, title, size, how);
          break;
        }
        case 3: {
          const usize start = kWc + usize{m.below(0x100)} * 0x1000;
          const usize len = 0x100 + usize{m.below(0x2000)};
          const usize origin = start - usize{m.below(2)} * 0x100;
          const char* how = kHows[m.below(3)];
          g_chain = kChains[m.below(3)];
          (void)fi::make(fi::Class::WcHeap, start, start + len, origin, how);
          note(recent, start, start + len);
          break;
        }
        case 4: {
          const auto [from, to] = aim(m, recent, 0x3000);
          const fi::Ended why = kEnds[m.below(8)];
          fi::end(from, to, why);
          break;
        }
        case 5: {
          const usize slot = m.below(0x100);
          const usize origin = kWc + slot * 0x1000 - usize{m.below(2)} * 0x100;
          const fi::Ended why = m.below(2) == 0 ? fi::Ended::BufferReleased : fi::Ended::Allocated;
          fi::end_origin(fi::Class::WcHeap, origin, why);
          break;
        }
        case 6: {
          const usize where = place(m);
          const usize len = m.below(0x2000);
          const bool copy_back = m.below(2) == 0;
          fi::written(where, len, copy_back);
          break;
        }
        case 7: {
          const usize where = place(m);
          const usize len = m.below(0x2000);
          fi::remapped(where, len);
          break;
        }
        case 8:
        case 9: {
          const usize h = m.below(2);
          const auto [from, to] = aim(m, recent, 0x8000);
          const fi::Path path = m.below(2) == 0 ? fi::Path::Refresh : fi::Path::BySize;
          const auto got = fi::refresh(helds[h], from, to, path, [](usize a, usize b) {
            fi::reading(fi::Reader::Once);
            fi::read(a, b - a);
            return b - a;
          });
          if (!got) {
            line(std::format("  refresh {} {:#x}..{:#x}: none", h, from, to));
          } else {
            std::string plain;
            for (const auto& [a, b] : got->first)
              plain += std::format("{}{:#x}..{:#x}", plain.empty() ? "" : " ", a, b);
            line(std::format("  refresh {} {:#x}..{:#x}: {} copied, plain {}", h, from, to, got->second, plain));
          }
          break;
        }
        case 10: {
          const usize where = kB + usize{m.below(0x10'0000)};
          const usize len = m.below(0x3000);
          fi::view_bound(where, len);
          break;
        }
        case 11: {
          const fi::Reader reader = kReaders[m.below(5)];
          const usize where = place(m);
          const usize len = m.below(0x3000);
          fi::reading(reader);
          fi::read(where, len);
          break;
        }
        case 12:
        case 13: {
          const auto [from, to] = aim(m, recent, 1);
          const usize where = from + usize{m.below(static_cast<u32>(to - from))};
          const u8 v = static_cast<u8>(m.below(256));
          *reinterpret_cast<u8*>(where) = v;
          break;
        }
        case 14:
          g_frame += 1;
          break;
        default:
          fi::report(kFrames[m.below(4)]);
          break;
      }
    }
    fi::report(1.0);
  }
  return 0;
}

}  // namespace

// The mode of this file; -1 where `argv[1]` is not it.
int gpu_finals_diag_run(int argc, char** argv) {
  if (argc >= 3 && std::strcmp(argv[1], "gpu-finals-diag") == 0) return cases(std::strtoull(argv[2], nullptr, 10));
  return -1;
}
