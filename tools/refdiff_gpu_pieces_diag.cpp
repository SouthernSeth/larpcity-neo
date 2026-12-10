// refdiff gpu-pieces-diag <n>: pieces.rs's diagnostics (gpu/pieces.h, kept here with detail::set_diagnostics) against
// refdiff-rs-pieces, which runs pieces.rs as it is with its diagnostics feature, in stand-ins of the modules it asks.
// The stand-ins are refdiff_gpu_pieces.cpp's, each saying what it is asked and drawing its answer from the case's
// stream at the ask, and: read_title of a buffer object's header word " rh" (the driver's headers: +0x18 the memory
// and +0x38 the piece's address a making gave, until a case changes one; one read in eight fails), the title's chain
// " tc" (writers.rs) and sparse.rs's counts " ct". The module's lines are said " D[…]" / " W[…]"; in them a place an
// asker was noted at (a source location, file:line:column) is said as the driver's name for that call (@A, @B the
// lookups, @C, @F the arena's askers, @D, @E the shader writes) and the time spent making pieces (the report's
// "ms on the making threads") as #.
// A case: the range opened with 1-5 slots (or not, or not reserved), the classes set three times in four, then 5-44
// calls: makes of twelve objects (one in four over the bytes of an earlier making), unmade, ended, filled, released,
// take with sent and copies_waited, answer from two places, the readers, gpu_written from two places, refused with
// rects_gone, header, alias_source, arena_asked from two places with ours, an object's header changed, and
// submissions started and finished; one case in three ends with the report. One case in a hundred, which ends with the
// report, makes buffers over 128 MiB often, where a making waits up to a second for room. Never two draws in one
// expression.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <map>
#include <memory>
#include <source_location>
#include <string>
#include <unordered_map>
#include <vector>

#include "larp/core/base.h"
#include "larp/gpu/pieces.h"

namespace {

using namespace larp;
using namespace larp::gpu::pieces;

struct Mix {
  u64 s = 0;
  u64 next() {
    s += 0x9e37'79b9'7f4a'7c15ull;
    u64 z = s;
    z = (z ^ (z >> 30)) * 0xbf58'476d'1ce4'e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d0'49bb'1331'11ebull;
    return z ^ (z >> 31);
  }
  u32 below(u32 n) { return static_cast<u32>(next() % n); }
};

Mix g_mix;
std::string g_said;
u32 g_ids = 0;
std::pair<u64, u64> g_sub{0, 0};
std::vector<u8> g_buf;
// The buffer objects' header words the driver wrote, by address.
std::unordered_map<usize, u64> g_headers;
// The driver's names of the places askers are noted at: "file:line:".
std::map<std::string, std::string> g_sites;

constexpr u64 kBase = 0x40'0000'0000ull;
constexpr usize kArena = 0x10'0000'0000ull;
constexpr usize kArenaLen = usize{1} << 30;
constexpr usize kObjects = 0x5000;
constexpr f64 kFrames[5] = {1.0, 2.0, 4.0, 0.5, 3.0};

u32 r(u32 n) { return g_mix.below(n); }
u32 next_id() { return ++g_ids; }
template <class... A>
void say(std::format_string<A...> f, A&&... a) {
  g_said += std::format(f, std::forward<A>(a)...);
}
usize object(u32 o) { return kObjects + usize{o} * 0x100; }

void site(const char* label, const std::source_location& at) {
  g_sites[std::format("{}:{}:", at.file_name(), at.line())] = label;
}

// A place an asker was noted at as the driver's name; the time spent making pieces as #.
std::string normal(std::string line) {
  for (const auto& [prefix, label] : g_sites) {
    usize at = 0;
    while ((at = line.find(prefix, at)) != std::string::npos) {
      usize end = at + prefix.size();
      while (end < line.size() && line[end] >= '0' && line[end] <= '9') ++end;
      line.replace(at, end - at, "@" + label);
      at += label.size() + 1;
    }
  }
  constexpr std::string_view kMs = " ms on the making threads";
  if (const usize ms = line.find(kMs); ms != std::string::npos) {
    const usize start = line.rfind(' ', ms - 1) + 1;
    line.replace(start, ms - start, "#");
  }
  return line;
}

HostRef ref(u32 id) { return std::make_shared<u32>(id); }
u32 id_of(const HostRef& h) { return *static_cast<const u32*>(h.get()); }
struct SparseStandIn {
  u32 resource;
};

std::pair<u64, u64> sub() {
  say(" su");
  return g_sub;
}
bool host_present() {
  say(" h");
  if (r(12) == 0) {
    say("=-");
    return false;
  }
  return true;
}
HostRef sparse_new(u64 size) {
  say(" sn{:x}.{:x}", size, kChunk);
  if (r(3) == 0) {
    say("=-");
    return nullptr;
  }
  const u32 id = next_id();
  say("=R{}", id);
  return std::make_shared<SparseStandIn>(SparseStandIn{id});
}
void sparse_whole() { say(" sw"); }
HostRef sparse_span(const HostRef& sparse, u64 offset, u64 len) {
  say(" sp{}.{:x}.{:x}", static_cast<const SparseStandIn*>(sparse.get())->resource, offset, len);
  if (r(10) == 0) {
    say("=-");
    return nullptr;
  }
  const u32 id = next_id();
  say("=P{}", id);
  return ref(id);
}
HostRef sparse_resource(const HostRef& sparse) {
  return ref(static_cast<const SparseStandIn*>(sparse.get())->resource);
}
void note_buffer(const char* what, const HostRef& resource, u64 size) {
  say(" nb[{}]{}.{:x}", what, id_of(resource), size);
}
HostRef uav_buffer(u64 size) {
  say(" ub{:x}", size);
  if (r(10) == 0) {
    say("=-");
    return nullptr;
  }
  const u32 id = next_id();
  say("=R{}", id);
  return ref(id);
}
std::optional<std::pair<HostRef, u8*>> upload_buffer(u64 size) {
  say(" up{:x}", size);
  if (r(20) == 0) {
    say("=-");
    return std::nullopt;
  }
  const u32 id = next_id();
  say("=R{}", id);
  return std::pair{ref(id), g_buf.data()};
}
void name(const HostRef& resource, const std::string& text) { say(" nm{}[{}]", id_of(resource), text); }
ShadowRef make_shadow(const HostRef& resource, u64 start, u64 size) {
  const u32 id = next_id();
  say(" sh{}.{:x}.{:x}=H{}", id_of(resource), start - kBase, size, id);
  const auto holder = std::make_shared<u32>(id);
  return ShadowRef(holder, reinterpret_cast<larp::gpu::shadow::Shadow*>(holder.get()));
}
void stage_changed(u64 start, u64 end) { say(" sc{:x}.{:x}", start - kBase, end - kBase); }
void stage_left(u64 start, u64 end) { say(" sl{:x}.{:x}", start - kBase, end - kBase); }
void reap_now(std::vector<SettledDrop>&& dropped) {
  std::string text;
  for (const SettledDrop& d : dropped) {
    text += d.is_buffer ? std::format("B{},", id_of(d.buffer.resource)) : std::format("P{},", id_of(d.span));
  }
  say(" rn0[{}]", text);
}
bool in_arena(usize at, usize len) {
  const bool yes = at >= kArena && at + len <= kArena + kArenaLen;
  say(" ia{}", yes ? 1 : 0);
  return yes;
}
bool read_title(const u8* src, std::span<u8> dst) {
  const usize at = reinterpret_cast<usize>(src);
  if (at >= kObjects && at < kObjects + 0x1000) {
    say(" rh{:x}.{:x}", at, dst.size());
    if (r(8) == 0) {
      say("=-");
      return false;
    }
    const auto h = g_headers.find(at);
    const u64 v = h == g_headers.end() ? 0 : h->second;
    std::memcpy(dst.data(), &v, std::min<usize>(dst.size(), 8));
    return true;
  }
  say(" rt{:x}.{:x}", at - kArena, dst.size());
  return r(6) != 0;
}
void log_line(bool warn, const std::string& text) { say(" {}[{}]", warn ? 'W' : 'D', normal(text)); }
std::string title_chain_text() {
  say(" tc");
  const u32 k = r(3);
  if (k == 1) return "0x140001000 < 0x140002000";
  if (k == 2) return "0x140005000";
  return "";
}
SparseCounts sparse_counts() {
  say(" ct");
  SparseCounts n;
  n.tier = static_cast<i32>(r(4));
  n.buffers = r(5);
  n.reserved = u64{r(5)} * kLarge;
  n.held = u64{r(1u << 20)} * 0x1000;
  n.mapped = r(300);
  n.whole = r(3);
  n.refused = r(3);
  n.maps = r(40);
  n.unmaps = r(40);
  return n;
}

std::string ad(u64 a) { return std::format("{:x}", a - kBase); }

u64 pick_address(const std::vector<u64>& made, u64 slots) {
  if (made.empty() || r(4) == 0) {
    const u32 s = r((static_cast<u32>(slots) + 1) * 64);
    const u32 o = r(1u << 20);
    return kBase + u64{s} * (kLarge / 64) + u64{o} * 4;
  }
  const u32 i = r(static_cast<u32>(made.size()));
  const u64 a = made[i];
  if (r(2) == 0) return a;
  const u32 o = r(4096);
  return a + o;
}

usize pick_system() {
  if (r(12) == 0) {
    const u32 o = r(0x1000);
    return 0x2000'0000 + usize{o} * 16;
  }
  const u32 p = r(48);
  const u32 o = r(0x4000);
  return kArena + usize{p} * 0x2000 + o;
}

usize pick_len(bool heavy) {
  if (heavy && r(3) == 0) {
    const u32 e = r(64u << 20);
    return static_cast<usize>(kOwn) + 1 + e;
  }
  const u32 k = r(40);
  if (k == 0) {
    if (r(40) == 0) {
      const u32 e = r(64u << 20);
      return static_cast<usize>(kOwn) + 1 + e;
    }
    return 0;
  }
  if (k == 1) {
    const u32 e = r(8u << 20);
    return static_cast<usize>(kOwnUpload) + 1 + e;
  }
  if (k == 2 || k == 3) return 1 + usize{r(16)};
  if (k <= 12) return r(0x10000);
  if (k == 13) return r(0x40'0000);
  return r(0x3000);
}

// The places askers are noted at, each named.
ShadowRef answer_a(u64 a) {
  static const std::source_location here = std::source_location::current();
  site("A", here);
  return answer(a, here);
}
ShadowRef answer_b(u64 a) {
  static const std::source_location here = std::source_location::current();
  site("B", here);
  return answer(a, here);
}
void written_d(u64 a, u64 len) {
  static const std::source_location here = std::source_location::current();
  site("D", here);
  gpu_written(a, len, here);
}
void written_e(u64 a, u64 len) {
  static const std::source_location here = std::source_location::current();
  site("E", here);
  gpu_written(a, len, here);
}
void arena_c(u64 a) {
  static const std::source_location here = std::source_location::current();
  site("C", here);
  arena_asked(a, here);
}
void arena_f(u64 a) {
  static const std::source_location here = std::source_location::current();
  site("F", here);
  arena_asked(a, here);
}

void one_case() {
  detail::reset_for_tests();
  g_sub = {0, 0};
  g_ids = 0;
  g_headers.clear();
  const u32 k = r(10);
  u64 slots = 0;
  if (k == 0) {
    say(" no");
  } else if (k == 1) {
    const u32 l = r(1u << 20);
    not_reserved(l);
  } else {
    slots = 1 + u64{r(5)};
    u64 extra = 0;
    if (r(3) == 0) extra = u64{r(1u << 20)} * 16;
    say(" op{}.{:x}", slots, extra);
    open(static_cast<usize>(kBase), static_cast<usize>(slots * kLarge + extra));
  }
  if (r(4) != 0) {
    say(" cl");
    classes(0x7000, 0x7001);
  }
  const bool heavy = r(100) == 0;
  std::vector<u64> made;
  std::vector<std::pair<usize, usize>> bytes;
  const u32 ops = 5 + r(40);
  for (u32 op = 0; op < ops; ++op) {
    const u32 w = r(24);
    if (w <= 6) {
      const u32 o = r(12);
      usize system = 0;
      usize len = 0;
      if (!bytes.empty() && r(4) == 0) {
        const u32 i = r(static_cast<u32>(bytes.size()));
        system = bytes[i].first;
        len = bytes[i].second;
      } else {
        system = pick_system();
        len = pick_len(heavy);
      }
      const u32 vt = r(4);
      const usize vtable = vt == 3 ? 0 : 0x7000 + usize{vt};
      u16 bind = static_cast<u16>(r(16));
      if (r(4) == 0) {
        const u32 bit = r(16);
        bind |= static_cast<u16>(1u << bit);
      }
      say(" |M{}.{:x}.{:x}.{:x}.{:x}", o, system - kArena, len, vtable, bind);
      const auto got = make(object(o), vtable, system, len, bind);
      if (got) {
        made.push_back(*got);
        bytes.emplace_back(system, len);
        g_headers[object(o) + 0x18] = system;
        g_headers[object(o) + 0x38] = *got;
        say(" ={}", ad(*got));
      } else {
        say(" =-");
      }
    } else if (w == 7) {
      const u64 a = pick_address(made, slots);
      say(" |U{}", ad(a));
      unmade(a);
    } else if (w == 8) {
      const u32 o = r(12);
      const usize system = pick_system();
      say(" |E{}.{:x}", o, system - kArena);
      ended(object(o), system);
    } else if (w == 9 || w == 10) {
      const usize system = pick_system();
      const usize len = pick_len(heavy);
      say(" |F{:x}.{:x}", system - kArena, len);
      filled(system, len);
    } else if (w == 11) {
      const usize system = pick_system();
      const usize len = pick_len(heavy);
      say(" |L{:x}.{:x}", system - kArena, len);
      released(system, len);
    } else if (w == 12 || w == 13) {
      say(" |T");
      const auto copies = take();
      for (const CopyUp& c : copies) {
        say(" c{}:{}.{}.{:x}.{:x}.{:x}", c.copy_class, id_of(c.to), id_of(c.from), c.offset, c.at, c.len);
      }
      sent(copies);
      if (r(2) == 0) copies_waited();
    } else if (w == 14 || w == 15) {
      const u64 a = pick_address(made, slots);
      say(" |A{}.{}", w - 14, ad(a));
      const ShadowRef s = w == 14 ? answer_a(a) : answer_b(a);
      if (s) {
        say(" =H{}", *reinterpret_cast<const u32*>(s.get()));
      } else {
        say(" =-");
      }
    } else if (w == 16) {
      const u64 a = pick_address(made, slots);
      const u64 len = r(300);
      const u32 rk = r(6);
      const Reader reader = static_cast<Reader>(rk);
      say(" |R{}.{}.{}", ad(a), len, rk);
      if (const auto s = system(a)) {
        say(" s{:x}", static_cast<usize>(*s) - kArena);
      } else {
        say(" s-");
      }
      const u64 x = readable(a, len, reader);
      say(" r{:x}", x);
      if (const auto u = readable_unwritten(a, len, reader)) {
        say(" u{:x}", *u);
      } else {
        say(" u-");
      }
    } else if (w == 17) {
      const u64 a = pick_address(made, slots);
      const u64 len = r(4096);
      const u32 at = r(2);
      say(" |W{}.{}.{}", at, ad(a), len);
      if (at == 0) {
        written_d(a, len);
      } else {
        written_e(a, len);
      }
    } else if (w == 18) {
      const u64 a = pick_address(made, slots);
      const u32 wk = r(3);
      const u64 len = r(64);
      say(" |X{}.{}.{}", wk, ad(a), len);
      refused(static_cast<Refused>(wk), a, len);
      rects_gone();
    } else if (w == 19) {
      const u64 vb = pick_address(made, slots);
      const u64 back = r(0x200);
      say(" |V{}.{}", ad(vb), back);
      header(vb - back, vb);
    } else if (w == 20) {
      const u32 o = r(12);
      u64 size = 0;
      if (r(4) == 0) {
        size = r(0x40000);
      } else {
        size = r(0x2000);
      }
      say(" |S{}.{:x}", o, size);
      if (const auto a = alias_source(object(o), size)) {
        say(" ={}", ad(*a));
      } else {
        say(" =-");
      }
    } else if (w == 21) {
      const usize system = pick_system();
      const u32 at = r(2);
      const usize len = pick_len(false);
      const u32 kind = r(2);
      say(" |Y{}.{:x}.{:x}.{}", at, system - kArena, len, kind);
      if (at == 0) {
        arena_c(system);
      } else {
        arena_f(system);
      }
      ours(system, len, static_cast<Ours>(kind));
    } else if (w == 22) {
      const u32 o = r(12);
      const u32 which = r(2);
      const u64 v = r(0x1000);
      say(" |H{}.{}.{:x}", o, which, v);
      g_headers[object(o) + (which == 0 ? 0x18 : 0x38)] = v;
    } else {
      const u64 add = r(3);
      g_sub.first += add;
      const u64 gap = g_sub.first - g_sub.second;
      const u64 f = r(static_cast<u32>(gap) + 1);
      g_sub.second += f;
      say(" |Q{}.{}", g_sub.first, g_sub.second);
    }
  }
  if (heavy || r(3) == 0) {
    const u32 fi = r(5);
    say(" |P{}", kFrames[fi]);
    report(kFrames[fi]);
  }
}

}  // namespace

int gpu_pieces_diag_run(int argc, char** argv) {
  if (argc < 2 || std::string(argv[1]) != "gpu-pieces-diag") return -1;
  const u64 n = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 300;
  g_mix = Mix{0x9e1c'5a78};
  g_buf.assign(usize{1} << 20, 0);
  PiecesCalls c;
  c.submissions = sub;
  c.host_present = host_present;
  c.sparse_new = sparse_new;
  c.sparse_whole = sparse_whole;
  c.sparse_span = sparse_span;
  c.sparse_resource = sparse_resource;
  c.note_buffer = note_buffer;
  c.uav_buffer = uav_buffer;
  c.upload_buffer = upload_buffer;
  c.name = name;
  c.make_shadow = make_shadow;
  c.stage_changed = stage_changed;
  c.stage_left = stage_left;
  c.reap_now = reap_now;
  c.in_arena = in_arena;
  c.read_title = read_title;
  c.log = log_line;
  c.title_chain_text = title_chain_text;
  c.sparse_counts = sparse_counts;
  const PiecesCalls before = pieces_calls();
  set_pieces_calls(c);
  detail::set_diagnostics(true);
  for (u64 i = 0; i < n; ++i) {
    g_said.clear();
    one_case();
    std::printf("%llu:%s\n", static_cast<unsigned long long>(i), g_said.c_str());
  }
  detail::reset_for_tests();
  detail::set_diagnostics(std::nullopt);
  set_pieces_calls(before);
  return 0;
}
