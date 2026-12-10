// `refdiff gpu-barriers-diag <n>` (refdiff-rs gpu_barriers_diag: barriers.rs
// as it is but for its hash maps, insertion-ordered there as the report's ties
// are here, built with its diagnostics feature; its src/driver.rs draws the
// same): three host lists (renumbered now and then, as a list taken again),
// the title's barrier calls of buffer, texture, unknown and unread groups
// (their textures have no host texture here), the layer's waits and the
// title's pipeline waits, uses of title textures from three places in the code,
// submissions, draws by target set, indirect executions, unordered views,
// pipeline syncs, the host's counts, and the report. The ops lines and the
// host barrier calls by site are printed; the askers' places are named by
// first appearance. The buffer objects named lie in zeroed memory at a fixed
// address (no title buffer there).
#include <windows.h>

#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <map>
#include <string>
#include <vector>

#include "larp/gpu/barriers.h"

using namespace larp;

namespace {

namespace ba = gpu::barriers;
namespace bd = gpu::barriers::detail;
namespace bs = gpu::barriers::stats;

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

constexpr std::array<u32, 8> kSyncs = {0, 0x1, 0x80, 0x200, 0x800, 0x80 | 0x800, 0x1000, 0x2'0000};
constexpr std::array<u32, 9> kAccesses = {0, 0x10, 0x80, 0x200, 0x400, 0x800, 0x8000'0000, 0x10 | 0x80, 0x4000};
constexpr std::array<u32, 8> kLayouts = {0, 1, 2, 3, 4, 6, 8, 0xffff'ffff};
constexpr std::array<u32, 7> kWanted = {0, 0x4, 0x8, 0x20, 0x80, 0x400, 0x800};
constexpr usize kArena = 0x7'0000'0000;
constexpr std::array<usize, 4> kObjects = {kArena + 0x1000, kArena + 0x2000, kArena + 0x3000, kArena + 0x4000};
constexpr std::array<f64, 4> kFrames = {1.0, 2.0, 4.0, 0.5};

// A host list: its number.
struct FakeList {
  u64 number;
};
const gpu::list::HostList* as_list(const FakeList& f) { return reinterpret_cast<const gpu::list::HostList*>(&f); }

void ask_a(const gpu::list::HostList* l, usize resource, u32 wanted) { ba::used(l, resource, wanted); }
void ask_b(const gpu::list::HostList* l, usize resource, u32 wanted) { ba::used(l, resource, wanted); }
void ask_c(const gpu::list::HostList* l, usize resource, u32 wanted) { ba::used(l, resource, wanted); }

// The askers' places (a file's name and a line), named by first appearance.
std::map<std::string, usize> g_names;

void line(std::string_view text) {
  constexpr std::string_view file = "refdiff_gpu_barriers_diag.cpp:";
  std::string out;
  std::string_view rest = text;
  for (usize i = rest.find(file); i != std::string_view::npos; i = rest.find(file)) {
    out.append(rest.substr(0, i));
    const std::string_view after = rest.substr(i + file.size());
    usize end = 0;
    while (end < after.size() && after[end] >= '0' && after[end] <= '9') ++end;
    const usize n = g_names.size();
    const usize id = g_names.try_emplace(std::string(after.substr(0, end)), n).first->second;
    out += "asker" + std::to_string(id);
    rest = after.substr(end);
  }
  out.append(rest);
  std::printf("%s\n", out.c_str());
}

int cases(u64 n) {
  void* const arena = VirtualAlloc(reinterpret_cast<void*>(kArena), 0x10000, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
  if (reinterpret_cast<usize>(arena) != kArena) return 1;
  ba::BarriersHooks h = ba::barriers_hooks();
  h.host_list_id = [](const gpu::list::HostList* l) { return reinterpret_cast<const FakeList*>(l)->number; };
  h.host_list_note_op = [](const gpu::list::HostList*, const std::function<std::string()>& op) {
    line("  op: " + op());
  };
  h.passes_by = [](usize site) { line(std::format("  passes by {}", site)); };
  ba::set_barriers_hooks(h);
  bd::set_diagnostics(true);
  bd::set_line_sink(&line);
  std::array<FakeList, 3> lists = {{{1}, {2}, {3}}};
  u64 next_number = 4;
  Mix m{8111};
  for (u64 c = 0; c < n; ++c) {
    std::printf("case %llu\n", static_cast<unsigned long long>(c));
    const u32 ops = 4 + m.below(14);
    for (u32 op = 0; op < ops; ++op) {
      FakeList& fl = lists[m.below(3)];
      const gpu::list::HostList* const l = as_list(fl);
      const u32 what = m.below(18);
      if (what <= 3) {
        // The groups: 0 to 3, each of a kind; or a call not read.
        const u32 shape = m.below(10);
        const u32 count = shape == 0 ? 300 : m.below(4);
        const bool null = shape == 1;
        std::vector<std::vector<bd::BufferRecord>> buffers;
        std::vector<std::vector<bd::TextureRecord>> textures;
        std::vector<bd::Group> groups;
        for (u32 g = 0; g < std::min(count, 4u); ++g) {
          const u32 kind = m.below(8);
          const u32 records = 1 + m.below(4);
          if (kind <= 3) {
            std::vector<bd::BufferRecord> v;
            for (u32 i = 0; i < records; ++i) {
              bd::BufferRecord r{};
              r.sync[0] = kSyncs[m.below(8)];
              r.sync[1] = kSyncs[m.below(8)];
              r.access[0] = kAccesses[m.below(9)];
              r.access[1] = kAccesses[m.below(9)];
              r.resource = kObjects[m.below(4)];
              const bool whole = m.below(3) != 0;
              if (whole) {
                r.offset = 0;
                r.size = ~u64{0};
              } else {
                r.offset = u64{m.below(0x1000)} * 0x10;
                r.size = 0x10 + u64{m.below(0x1000)};
              }
              v.push_back(r);
            }
            buffers.push_back(std::move(v));
            groups.push_back({2, records, nullptr});
          } else if (kind <= 5) {
            std::vector<bd::TextureRecord> v;
            for (u32 i = 0; i < records; ++i) {
              bd::TextureRecord r{};
              r.sync[0] = kSyncs[m.below(8)];
              r.sync[1] = kSyncs[m.below(8)];
              r.access[0] = kAccesses[m.below(9)];
              r.access[1] = kAccesses[m.below(9)];
              r.layout[0] = kLayouts[m.below(8)];
              r.layout[1] = kLayouts[m.below(8)];
              const bool ranged = m.below(3) == 0;
              if (ranged) {
                const u32 first = m.below(4);
                const u32 mips = 1 + m.below(3);
                r.sub = {first, mips, 0, 1, 0, 1};
              } else {
                r.sub = {0xffff'ffff, 0, 0, 0, 0, 0};
              }
              r.flags = m.below(2);
              r.resource = 0;
              v.push_back(r);
            }
            textures.push_back(std::move(v));
            groups.push_back({1, records, nullptr});
          } else if (kind == 6) {
            groups.push_back({7, records, nullptr});
          } else {
            groups.push_back({2, 0, nullptr});
          }
        }
        usize b = 0;
        usize t = 0;
        for (bd::Group& g : groups) {
          if (g.kind == 2 && g.count > 0)
            g.records = reinterpret_cast<const u8*>(buffers[b++].data());
          else if (g.kind == 1)
            g.records = reinterpret_cast<const u8*>(textures[t++].data());
          else if (g.kind == 7)
            g.records = reinterpret_cast<const u8*>(kObjects.data());
        }
        // (A call of more groups than the title's batch is not read: a fixed
        // address, said in its line. A call of none passes an address too, as
        // the Rust's empty vector does.)
        const u8* const at = null             ? nullptr
                             : count > 256    ? reinterpret_cast<const u8*>(kArena + 0x9000)
                             : groups.empty() ? reinterpret_cast<const u8*>(kArena + 0x8000)
                                              : reinterpret_cast<const u8*>(groups.data());
        const bool ordered = ba::title_groups(l, count, at);
        line(std::format("  title groups: orders indirect {}", ordered));
      } else if (what == 4) {
        constexpr std::array<gpu::list::Wait, 4> kWaits = {gpu::list::Wait::ClampAfter, gpu::list::Wait::CopyBefore,
                                                           gpu::list::Wait::CopyBetween, gpu::list::Wait::CopyAfter};
        ba::wait(l, kWaits[m.below(4)]);
      } else if (what == 5) {
        ba::sync_wait(l);
      } else if (what <= 8) {
        const usize resource = std::array<usize, 3>{0, kArena + 0x1000, kArena + 0x2000}[m.below(3)];
        const u32 wanted = kWanted[m.below(7)];
        const u32 who = m.below(3);
        if (who == 0)
          ask_a(l, resource, wanted);
        else if (who == 1)
          ask_b(l, resource, wanted);
        else
          ask_c(l, resource, wanted);
      } else if (what == 9) {
        ba::submitted(l);
      } else if (what == 10) {
        const u32 k = m.below(3);
        if (k == 0) {
          ba::other_barrier(l);
        } else if (k == 1) {
          ba::title_ordered_indirect(l);
        } else {
          const auto [calls, ordering] = ba::epochs(l);
          line(std::format("  epochs {} {}", calls, ordering));
        }
      } else if (what == 11) {
        ba::drawn(l, 1 + u64{m.below(3)});
      } else if (what == 12) {
        ba::Execution e;
        switch (m.below(4)) {
          case 0:
            e = {ba::Execution::Kind::Bound, true};
            break;
          case 1:
            e = {ba::Execution::Kind::Bound, false};
            break;
          case 2:
            e = {ba::Execution::Kind::Elsewhere, false};
            break;
          default:
            e = {ba::Execution::Kind::Clamped, false};
            break;
        }
        const bool first = m.below(2) == 0;
        ba::execution(e, first);
      } else if (what == 13) {
        ba::unordered(m.below(2) == 0);
      } else if (what == 14) {
        const bool cache = m.below(2) == 0;
        const u32 flags = m.below(16);
        const u32 control = m.below(16);
        ba::sync_seen(l, cache, flags, control, "nothing recorded");
      } else if (what == 15) {
        const usize which = std::array<usize, 4>{bs::BRACKETS, bs::TWINS_IN, bs::TWINS_OUT, bs::TWINS_NOT}[m.below(4)];
        const u64 k = 1 + u64{m.below(3)};
        bs::add(which, k);
      } else if (what == 16) {
        // The list taken again: a new number.
        fl.number = next_number++;
      } else {
        bs::report(kFrames[m.below(4)]);
      }
    }
    bs::report(1.0);
  }
  return 0;
}

}  // namespace

// The mode of this file; -1 where `argv[1]` is not it.
int gpu_barriers_diag_run(int argc, char** argv) {
  if (argc >= 3 && std::strcmp(argv[1], "gpu-barriers-diag") == 0) return cases(std::strtoull(argv[2], nullptr, 10));
  return -1;
}
