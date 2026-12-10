// `refdiff gpu-bufobj-diag <n>` (refdiff-rs gpu_bufobj: bufobj.rs as it is,
// with its seen.rs and rings.rs; its src/driver.rs draws the same): buffer
// objects created, on borrowed memory or not, in the two heaps of 4 MiB of
// real memory at a fixed address, released, locked and closed, used and sent
// up, leaving the class for every reason, their title bytes written with and
// without an event, checked by the sweep (the last 512 KiB unreadable), misses
// from three askers, uses under open locks and submissions, and bufobj's
// report with seen's and rings' lines in it. The askers' places are named by
// first appearance; seen's line of misses by page is left out (its rows that
// tie come out of a hash map in the Rust; refdiff_gpu_seen_report has it).
#include <windows.h>

#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <source_location>
#include <string>
#include <vector>

#include "larp/gpu/bufobj.h"
#include "larp/gpu/bufobj_seen.h"
#include "larp/gpu/regions.h"

using namespace larp;

namespace {

namespace bo = gpu::bufobj;

constexpr usize kBase = 0x2'0000'0000;
constexpr usize kSize = 0x40'0000;
constexpr usize kBad = kBase + 0x38'0000;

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

constexpr std::array<bo::Chain, 5> kChains = {{
    {0, 0, 0, 0, 0, 0},
    {0x1'4000'1000, 0x1'4000'2000, 0, 0, 0, 0},
    {0x7ff0'0000'1000, 0x1'4000'3000, 0, 0, 0, 0},
    {0x1'5000'0010, 0x1'4000'4000, 0, 0, 0, 0},
    {0x1'4000'5000, 0x1'4000'6000, 0x1'4000'7000, 0x1'4000'8000, 0x1'4000'9000, 0x1'4000'a000},
}};
constexpr std::array<u16, 4> kBinds = {0, 0x10, 0x8, 0x18};
constexpr std::array<u16, 4> kMemFlags = {0, 0x2, 0x40, 0x42};
constexpr std::array<f64, 4> kFrames = {1.0, 2.0, 4.0, 0.5};

bo::Chain g_chain{};
u64 g_frame = 0;

void ask_a(usize address, usize len, bo::Miss what) { bo::missed(address, len, what); }
void ask_b(usize address, usize len, bo::Miss what) { bo::missed(address, len, what); }
void ask_c(usize address, usize len, bo::Miss what) { bo::missed(address, len, what); }

// The askers' places, named by first appearance.
std::map<std::string, usize> g_names;

void line(std::string_view text) {
  if (text.starts_with("  buffer objects, the misses inside no creation since the start by 64 KiB page")) return;
  const std::string_view file = std::source_location::current().file_name();
  std::string out;
  std::string_view rest = text;
  for (usize i = rest.find(file); i != std::string_view::npos; i = rest.find(file)) {
    out.append(rest.substr(0, i));
    const std::string_view after = rest.substr(i + file.size());
    // ":line:column"
    usize end = 0;
    int colons = 0;
    for (usize k = 0; k < after.size(); ++k) {
      const char ch = after[k];
      if (ch == ':' && colons < 2) {
        colons += 1;
        end = k + 1;
      } else if (ch >= '0' && ch <= '9' && colons > 0) {
        end = k + 1;
      } else {
        break;
      }
    }
    const std::string place(after.substr(0, end));
    const usize n = g_names.size();
    const usize id = g_names.try_emplace(place, n).first->second;
    out += "asker" + std::to_string(id);
    rest = after.substr(end);
  }
  out.append(rest);
  std::printf("%s\n", out.c_str());
}

std::vector<u8> title(const bo::Object& o) {
  std::vector<u8> v(o.len, 0);
  if (o.start + o.len <= kBad) std::memcpy(v.data(), reinterpret_cast<const void*>(o.start), o.len);
  return v;
}

struct Live {
  bo::ObjectRef o;
  bool borrowed = false;
};

int cases(u64 n) {
  gpu::regions::reserved(kBase, 0x20'0000, 0x2000'3000, 0x283, 0x2404, false);
  gpu::regions::reserved(kBase + 0x20'0000, 0x20'0000, 0x2000'3000, 0x183, 0x22004, false);
  bo::DiagHooks hooks{.title_chain = [] { return g_chain; },
                      .read_title =
                          [](usize from, std::span<u8> into) {
                            if (from >= kBad) return false;
                            std::memcpy(into.data(), reinterpret_cast<const void*>(from), into.size());
                            return true;
                          },
                      .frame = [] { return g_frame; }};
  bo::seen::fill(hooks);
  bo::set_diag_hooks(hooks);
  bo::seen::set_seen_hooks({.title_chain = [] { return g_chain; }, .title_chain_within_48 = [] { return g_chain; }});
  bo::seen::detail::set_line_sink(&line);
  bo::detail::set_line_sink(&line);
  bo::detail::set_diagnostics(true);
  void* const at = VirtualAlloc(reinterpret_cast<void*>(kBase), kSize, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
  if (reinterpret_cast<usize>(at) != kBase) return 1;
  Mix m{5113};
  // Per 64 KiB slot: the object there and whether it is on borrowed memory.
  std::vector<Live> live(64);
  for (u64 c = 0; c < n; ++c) {
    std::printf("case %llu\n", static_cast<unsigned long long>(c));
    const u32 ops = 3 + m.below(12);
    for (u32 op_i = 0; op_i < ops; ++op_i) {
      const u32 op = m.below(15);
      const usize slot = m.below(64);
      switch (op) {
        case 0:
        case 1: {
          const usize start = kBase + slot * 0x10000 + usize{m.below(0x100)} * 0x10;
          const usize len = 0x40 + usize{m.below(0x4000)};
          const u16 bind = kBinds[m.below(4)];
          const u16 mem_flags = kMemFlags[m.below(4)];
          const bo::Heap heap = slot < 32 ? bo::Heap::WcHeap : bo::Heap::Coherent;
          const bool by_api = m.below(2) == 1;
          const bool borrowed = m.below(5) == 0;
          g_chain = kChains[m.below(5)];
          const bo::ObjectRef o = bo::Object::make(start, len, bind, mem_flags, heap, by_api, borrowed);
          if (borrowed) {
            if (bo::created_borrowed(o)) live[slot] = {o, true};
          } else {
            for (const bo::ObjectRef& gone : bo::created(o)) {
              const usize s = (gone->start - kBase) / 0x10000;
              if (live[s].o == gone) live[s] = {};
            }
            live[slot] = {o, false};
          }
          break;
        }
        case 2:
          if (live[slot].o) {
            const Live l = live[slot];
            live[slot] = {};
            if (l.borrowed)
              (void)bo::released_borrowed(l.o->start);
            else
              (void)bo::released(l.o->start);
          }
          break;
        case 3:
          if (live[slot].o) bo::lock_opened(*live[slot].o);
          break;
        case 4: {
          const bool before = m.below(2) == 0;
          if (const bo::ObjectRef& o = live[slot].o) {
            (void)bo::lock_closing(*o);
            if (before) {
              bo::closed(*o, bo::Closed::BeforeUse);
            } else {
              bo::sent(*o, bo::Sent::Close, title(*o));
              bo::closed(*o, bo::Closed::Sent);
            }
          }
          break;
        }
        case 5:
          if (const bo::ObjectRef& o = live[slot].o) {
            o->first_use();
            bo::sent(*o, bo::Sent::First, title(*o));
          }
          break;
        case 6: {
          const u32 why = m.below(4);
          if (const bo::ObjectRef& o = live[slot].o) {
            const usize s = o->start;
            const usize l = o->len;
            switch (why) {
              case 0:
                bo::leave_over(s, l, bo::Leave::ReadLock);
                break;
              case 1:
                bo::leave_over(s, l, bo::Leave::ShaderWrites);
                break;
              case 2:
                bo::destination(s, l);
                break;
              default:
                bo::layer_writes(s, l);
                break;
            }
          }
          break;
        }
        case 7:
        case 8: {
          const usize off = m.below(0x4000);
          const u8 v = static_cast<u8>(m.below(256));
          if (const bo::ObjectRef& o = live[slot].o) {
            if (o->start + off % o->len < kBase + kSize) *reinterpret_cast<u8*>(o->start + off % o->len) = v;
            if (op == 8) bo::lock_event(*o);
          }
          break;
        }
        case 9:
        case 10:
          g_frame += 1;
          bo::check::sweep();
          break;
        case 11: {
          const usize address = kBase - 0x1000 + usize{m.below(static_cast<u32>(kSize + 0x2000))};
          const usize len = m.below(0x100);
          const bo::Miss what = m.below(2) == 0 ? bo::Miss::Crossing : bo::Miss::Unknown;
          const u32 who = m.below(3);
          if (bo::counts_miss(address)) {
            if (who == 0)
              ask_a(address, len, what);
            else if (who == 1)
              ask_b(address, len, what);
            else
              ask_c(address, len, what);
          }
          break;
        }
        case 12:
          if (live[slot].o) bo::used_open(*live[slot].o);
          break;
        case 13: {
          const u32 k = 1 + m.below(3);
          std::vector<bo::ObjectRef> objects;
          for (u32 i = 0; i < k; ++i) {
            const usize s = m.below(64);
            if (live[s].o) objects.push_back(live[s].o);
          }
          bo::submitting(objects);
          break;
        }
        default:
          bo::report(kFrames[m.below(4)]);
          break;
      }
    }
    bo::report(1.0);
  }
  return 0;
}

}  // namespace

// The mode of this file; -1 where `argv[1]` is not it.
int gpu_bufobj_diag_run(int argc, char** argv) {
  if (argc >= 3 && std::strcmp(argv[1], "gpu-bufobj-diag") == 0) return cases(std::strtoull(argv[2], nullptr, 10));
  return -1;
}
