// `refdiff gpu-wcheap-diag <n>` (refdiff-rs gpu_wcheap_diag: wcheap.rs as it
// is, built with its diagnostics feature; its src/driver.rs draws the same):
// wcheap's diagnostics kept, over stand-ins that say each call and its answer
// in the case's line, as tools/refdiff_gpu_wcheap.cpp's do: the heaps at fixed
// addresses (write-combined 0x10000000, coherent 0x30000000, 1 MiB each), the
// taken ranges, buffer objects, readback objects and final ranges in maps
// (a range made replaces those it meets), the class's rule and the table's
// answers drawn from the case's stream, title memory a function of its
// address and a salt per page with a hole where nothing reads, the creation
// chain and finals' counts the driver's. Nothing of wcheap is reset between
// cases. A case runs 1 to 10 of: the ring depths, creating, registering,
// create_ended, created, created_borrowed, buffer_releasing, locked,
// unlocking, released, whole creations, ring members, seeds of the
// stand-ins' maps, locks on buffers of the registry and writes in them, notes
// of ended ranges, states, held parts of final ranges, refreshes, sweeps,
// dumps of the registry, stale entries, the ring watch, the uploads and the
// check switch, and a taken ring member's life (locks, writes, sweeps, a
// hole, a read lock); then the counts not taken, the open locks and the
// notes. Every 16 cases the report, then the stand-ins' objects, taken ranges
// and readback objects start afresh and every lock seen open is closed. Never
// two draws in one expression.
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <format>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "larp/gpu/copyback.h"
#include "larp/gpu/wcheap.h"

using namespace larp;
namespace wc = larp::gpu::wcheap;
namespace bo = larp::gpu::bufobj;
namespace fi = larp::gpu::finals;
namespace rbk = larp::gpu::copyback::readbacks;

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
u32 b(bool v) { return v ? 1 : 0; }

// ---- The stand-ins (main.rs's).
constexpr usize kWc = 0x1000'0000;
constexpr usize kCoh = 0x3000'0000;
constexpr usize kSpan = 0x10'0000;
constexpr usize kMax = ~usize{0};
usize sat(usize a, usize n) { return n > kMax - a ? kMax : a + n; }
bool in_range(usize lo, usize at, usize len) { return at >= lo && at < lo + kSpan && len <= lo + kSpan - at; }
bool overlap(usize s, usize e, usize at, usize len) { return s < sat(at, len) && e > at; }

std::map<usize, usize> g_taken;
std::map<usize, bo::ObjectRef> g_objects;
std::map<usize, std::shared_ptr<rbk::Readback>> g_readbacks;
std::map<usize, fi::FinalRef> g_finals;
u64 g_gen = 0;
u64 g_takes = 0;
bool g_check_on = false;
std::array<u64, 5> g_owned_uploads{};
wc::Chain g_chain{};

bool sb_in_wc(usize at, usize len) {
  const bool v = in_range(kWc, at, len);
  say(" iw{:x}/{:x}={}", at, len, b(v));
  return v;
}
bool sb_in_coherent(usize at, usize len) {
  const bool v = in_range(kCoh, at, len);
  say(" ic{:x}/{:x}={}", at, len, b(v));
  return v;
}
bool sb_meets_wc(usize at, usize len) {
  const bool v = len > 0 && at < kWc + kSpan && sat(at, len) > kWc;
  say(" mw{:x}/{:x}={}", at, len, b(v));
  return v;
}
bool sb_take(usize start, usize len) {
  bool v = len > 0;
  if (v) {
    for (const auto& [s, e] : g_taken)
      if (overlap(s, e, start, len)) v = false;
  }
  if (v) g_taken[start] = sat(start, len);
  say(" tk{:x}/{:x}={}", start, len, b(v));
  return v;
}
bool sb_untake(usize start) {
  const bool v = g_taken.erase(start) != 0;
  say(" ut{:x}={}", start, b(v));
  return v;
}
bool sb_touches_taken(usize at, usize len) {
  bool v = false;
  for (const auto& [s, e] : g_taken)
    if (overlap(s, e, at, len)) v = true;
  say(" tt{:x}/{:x}={}", at, len, b(v));
  return v;
}
bool sb_in_taken(usize at, usize len) {
  bool v = false;
  for (const auto& [s, e] : g_taken)
    if (s <= at && sat(at, len) <= e) v = true;
  say(" it{:x}/{:x}={}", at, len, b(v));
  return v;
}
std::vector<usize> sb_taken_meeting(usize at, usize len) {
  std::vector<usize> v;
  for (const auto& [s, e] : g_taken)
    if (overlap(s, e, at, len)) v.push_back(s);
  say(" tm{:x}/{:x}=", at, len);
  for (const usize s : v) say("{:x},", s);
  return v;
}
std::vector<std::pair<usize, usize>> sb_wc_heap_parts(usize from, usize to) {
  const usize a = std::max(from, kWc);
  const usize e = std::min(to, kWc + kSpan);
  std::vector<std::pair<usize, usize>> v;
  if (a < e) v.emplace_back(a, e);
  say(" wp{:x}/{:x}={}", from, to, v.size());
  return v;
}
std::array<u64, 2> sb_taken_now() {
  u64 bytes = 0;
  for (const auto& [s, e] : g_taken) bytes += e - s;
  return {g_taken.size(), bytes};
}

void remove_finals(usize from, usize to) {
  for (auto it = g_finals.begin(); it != g_finals.end();) {
    if (it->second->start < to && it->second->end > from)
      it = g_finals.erase(it);
    else
      ++it;
  }
}
void sb_end(usize from, usize to, fi::Ended why) {
  say(" fe{:x}/{:x}/{}", from, to, static_cast<int>(why));
  remove_finals(from, to);
}
void sb_end_origin(fi::Class cls, usize origin, fi::Ended why) {
  say(" fo{}/{:x}/{}", static_cast<int>(cls), origin, static_cast<int>(why));
  for (auto it = g_finals.begin(); it != g_finals.end();) {
    if (it->second->cls == cls && it->second->origin == origin && it->first >= origin)
      it = g_finals.erase(it);
    else
      ++it;
  }
}
u64 sb_make(fi::Class cls, usize start, usize end, usize origin, const char* how) {
  const u64 g = ++g_gen;
  say(" fm{}/{:x}/{:x}/{:x}/{}={}", static_cast<int>(cls), start, end, origin, how, g);
  remove_finals(start, end);
  fi::Final f;
  f.start = start;
  f.end = end;
  f.generation = g;
  f.cls = cls;
  f.origin = origin;
  g_finals[start] = std::make_shared<const fi::Final>(f);
  return g;
}
std::vector<fi::FinalRef> sb_meeting(usize from, usize to) {
  std::vector<fi::FinalRef> v;
  for (const auto& [s, f] : g_finals)
    if (f->start < to && f->end > from) v.push_back(f);
  return v;
}
wc::FinalsCounts sb_finals_take(fi::Class cls) {
  const u64 t = ++g_takes;
  wc::FinalsCounts c{};
  for (usize i = 0; i < c.size(); ++i) c[i] = (t * 31 + i * 7 + static_cast<u64>(cls)) % 23 * 250'000 + i;
  return c;
}
std::pair<u64, u64> sb_finals_now(fi::Class cls) {
  u64 n = 0;
  u64 bytes = 0;
  for (const auto& [s, f] : g_finals) {
    if (f->cls != cls) continue;
    ++n;
    bytes += f->end - f->start;
  }
  return {n, bytes};
}
u64 sb_finals_ever(fi::Class cls, usize what) { return g_takes * 3 + what + static_cast<u64>(cls); }
bool sb_finals_check_on(fi::Class) { return g_check_on; }

usize obj_end(const bo::Object& o) { return sat(o.start, o.len); }
std::vector<bo::ObjectRef> remove_meeting(usize start, usize len) {
  std::vector<usize> keys;
  for (const auto& [k, o] : g_objects)
    if (overlap(o->start, obj_end(*o), start, len)) keys.push_back(k);
  std::vector<bo::ObjectRef> out;
  for (const usize k : keys) {
    out.push_back(g_objects[k]);
    g_objects.erase(k);
  }
  return out;
}
void say_list(const std::vector<bo::ObjectRef>& v) {
  for (const auto& o : v) say("{:x},", o->start);
}
void say_one(const bo::ObjectRef& o) {
  if (o != nullptr) {
    say("{:x}", o->start);
  } else {
    say("-");
  }
}
std::expected<bo::Heap, bo::Out> sb_decide(u16 bind, u16 mem_flags, usize start, usize len) {
  const u32 d = r(6);
  std::expected<bo::Heap, bo::Out> v = std::unexpected(bo::Out::Readback);
  if (d <= 2) {
    v = in_range(kWc, start, len) ? bo::Heap::WcHeap : bo::Heap::Coherent;
  } else if (d == 3) {
    v = std::unexpected(bo::Out::GpuWrite);
  } else if (d == 4) {
    v = std::unexpected(bo::Out::Elsewhere);
  }
  say(" bd{:x}/{:x}/{:x}/{:x}=", bind, mem_flags, start, len);
  if (v) {
    say("H{}", static_cast<int>(*v));
  } else {
    say("E{}", static_cast<int>(v.error()));
  }
  return v;
}
bo::ObjectRef sb_make_object(usize start, usize len, u16 bind, u16 mem_flags, bo::Heap heap, bool by_api,
                             bool borrowed) {
  say(" bn{:x}/{:x}/{:x}/{:x}/{}/{}/{}", start, len, bind, mem_flags, static_cast<int>(heap), b(by_api), b(borrowed));
  return std::make_shared<bo::Object>(start, len, bind, mem_flags, heap, by_api, borrowed);
}
std::vector<bo::ObjectRef> sb_created(const bo::ObjectRef& object) {
  auto gone = remove_meeting(object->start, object->len);
  g_objects[object->start] = object;
  say(" bc{:x}=", object->start);
  say_list(gone);
  return gone;
}
std::vector<bo::ObjectRef> sb_allocated_over(usize start, usize len) {
  auto gone = remove_meeting(start, len);
  say(" bo{:x}/{:x}=", start, len);
  say_list(gone);
  return gone;
}
void sb_left_out(bo::Out why) { say(" bl{}", static_cast<int>(why)); }
bool sb_created_borrowed(const bo::ObjectRef& object) {
  bool v = true;
  for (const auto& [k, o] : g_objects)
    if (overlap(o->start, obj_end(*o), object->start, object->len)) v = false;
  if (v) g_objects[object->start] = object;
  say(" bb{:x}={}", object->start, b(v));
  return v;
}
bool sb_meets(usize start, usize len) {
  bool v = false;
  for (const auto& [k, o] : g_objects)
    if (overlap(o->start, obj_end(*o), start, len)) v = true;
  say(" bm{:x}/{:x}={}", start, len, b(v));
  return v;
}
void sb_borrowed_out(bo::Out why) { say(" bx{}", static_cast<int>(why)); }
bo::ObjectRef sb_released(usize start) {
  bo::ObjectRef v;
  if (const auto it = g_objects.find(start); it != g_objects.end()) {
    v = it->second;
    g_objects.erase(it);
  }
  say(" br{:x}=", start);
  say_one(v);
  return v;
}
bo::ObjectRef sb_released_borrowed(usize start) {
  bo::ObjectRef v;
  if (const auto it = g_objects.find(start); it != g_objects.end() && it->second->borrowed()) {
    v = it->second;
    g_objects.erase(it);
  }
  say(" bR{:x}=", start);
  say_one(v);
  return v;
}
bo::ObjectRef sb_at(usize start) {
  bo::ObjectRef v;
  if (const auto it = g_objects.find(start); it != g_objects.end()) v = it->second;
  say(" ba{:x}=", start);
  say_one(v);
  return v;
}
bo::ObjectRef sb_holding(usize address) {
  bo::ObjectRef v;
  for (const auto& [k, o] : g_objects) {
    if (o->start <= address && address < obj_end(*o)) {
      v = o;
      break;
    }
  }
  say(" bh{:x}=", address);
  say_one(v);
  return v;
}
void sb_leave(const bo::Object& object, bo::Leave why) {
  say(" bv{:x}/{}", object.start, static_cast<int>(why));
  object.leave(why);
}
void sb_lock_opened(const bo::Object& object) { say(" bp{:x}", object.start); }
bool sb_lock_closing(const bo::Object& object) {
  say(" bq{:x}", object.start);
  return false;
}
void sb_closed(const bo::Object& object, bo::Closed how) { say(" bz{:x}/{}", object.start, static_cast<int>(how)); }
void sb_bufobj_report(f64 frames) { say(" [bufobj report {}]", frames); }

void sb_seen(usize start, usize len, bool borrowed, const wc::SeenVerdict& v, const bo::Object* object) {
  say(" ss{:x}/{:x}/{}/", start, len, b(borrowed));
  switch (v.kind) {
    case wc::SeenVerdict::Kind::Registered:
      say("R{}", static_cast<int>(v.heap));
      break;
    case wc::SeenVerdict::Kind::Out:
      say("O{}", static_cast<int>(v.out));
      break;
    case wc::SeenVerdict::Kind::Texture:
      say("T");
      break;
    case wc::SeenVerdict::Kind::Undecided:
      say("U");
      break;
  }
  if (object != nullptr) {
    say("/{:x}", object->start);
  } else {
    say("/-");
  }
}
void sb_seen_gone(usize start, bool borrowed) { say(" sx{:x}/{}", start, b(borrowed)); }
void sb_rings_watch(const wc::RingWatch& w) {
  if (w.tls_index) {
    say(" rw{}", *w.tls_index);
  } else {
    say(" rw-");
  }
  say("/{:x}/{:x}/{:x}/{:x}", w.flags_at, static_cast<u32>(w.flags_mask), w.live_counter, w.snapshot_counter);
}
void sb_rings_opened(usize name, usize ring, std::optional<u8> member, std::array<usize, 3> members, u8 count,
                     u64 counter) {
  say(" ro{:x}/{:x}/", name, ring);
  if (member) {
    say("{}", static_cast<u32>(*member));
  } else {
    say("-");
  }
  say("/{:x},{:x},{:x}/{}/{}", members[0], members[1], members[2], static_cast<u32>(count), counter);
}

void sb_register_object(const bo::ObjectRef& object) { say(" sr{:x}", object->start); }
void sb_let_go_object(const bo::ObjectRef& object) { say(" sg{:x}", object->start); }
bool sb_let_go_taken(u64 start) {
  say(" st{:x}", start);
  return true;
}
bool sb_meets_registered(usize start, usize len) {
  const bool v = r(4) == 0;
  say(" sm{:x}/{:x}={}", start, len, b(v));
  return v;
}
std::optional<bool> sb_taken_written(u64 start) {
  const u32 d = r(3);
  say(" sw{:x}={}", start, d);
  if (d == 0) return std::nullopt;
  return d == 2;
}
bo::Closed sb_object_written(const bo::ObjectRef& object) {
  const u32 d = r(2);
  say(" so{:x}={}", object->start, d);
  return d == 0 ? bo::Closed::Sent : bo::Closed::BeforeUse;
}
std::array<u64, 5> sb_owned_uploads() { return g_owned_uploads; }
std::array<u64, 2> sb_taken_copies() {
  const u64 n = g_readbacks.size();
  return {n, n * 0x1800};
}

void sb_rb_created(usize start, usize len, bool coherent) {
  g_readbacks[start] = std::make_shared<rbk::Readback>(start, len);
  say(" rc{:x}/{:x}/{}", start, len, b(coherent));
}
bool sb_rb_released(usize start) {
  const bool v = g_readbacks.erase(start) != 0;
  say(" rr{:x}={}", start, b(v));
  return v;
}
wc::ReadbackRef sb_rb_at(usize start) {
  wc::ReadbackRef v;
  if (const auto it = g_readbacks.find(start); it != g_readbacks.end()) v = it->second;
  say(" ra{:x}={}", start, b(v != nullptr));
  return v;
}
void sb_rb_locked(rbk::Readback& rb, bool read) { say(" rl{:x}/{}", rb.start, b(read)); }
void sb_rb_closing(rbk::Readback& rb) { say(" rz{:x}", rb.start); }

wc::Chain sb_title_chain() {
  say(" wt");
  return g_chain;
}

// Title memory: each page's salt, and the hole where nothing reads.
std::map<usize, u8> g_salt;
std::pair<usize, usize> g_hole{0, 0};

bool title_read(usize at, std::span<u8> dst) {
  const auto [lo, hi] = g_hole;
  if (lo < hi && at < hi && sat(at, dst.size()) > lo) return false;
  for (usize i = 0; i < dst.size(); ++i) {
    const usize a = at + i;
    const auto it = g_salt.find(a >> 12);
    const u8 s = it != g_salt.end() ? it->second : u8{0};
    dst[i] = static_cast<u8>(static_cast<u8>((a * 0x9e) ^ (a >> 9)) ^ s);
  }
  return true;
}
bool sb_read_title(usize at, std::span<u8> into) {
  const bool ok = title_read(at, into);
  say(" hr{:x}/{:x}={}", at, into.size(), b(ok));
  return ok;
}

void sb_line(std::string_view line) { say(" [L:{}]", line); }

wc::WcheapCalls stand_ins() {
  wc::WcheapCalls c;
  c.in_wc_heap = &sb_in_wc;
  c.in_coherent = &sb_in_coherent;
  c.meets_wc_heap = &sb_meets_wc;
  c.take = &sb_take;
  c.untake = &sb_untake;
  c.touches_taken = &sb_touches_taken;
  c.in_taken = &sb_in_taken;
  c.taken_meeting = &sb_taken_meeting;
  c.decide = &sb_decide;
  c.make_object = &sb_make_object;
  c.created = &sb_created;
  c.allocated_over = &sb_allocated_over;
  c.left_out = &sb_left_out;
  c.created_borrowed = &sb_created_borrowed;
  c.meets = &sb_meets;
  c.borrowed_out = &sb_borrowed_out;
  c.released = &sb_released;
  c.released_borrowed = &sb_released_borrowed;
  c.at = &sb_at;
  c.holding = &sb_holding;
  c.leave = &sb_leave;
  c.lock_opened = &sb_lock_opened;
  c.lock_closing = &sb_lock_closing;
  c.closed = &sb_closed;
  c.register_object = &sb_register_object;
  c.let_go_object = &sb_let_go_object;
  c.let_go_taken = &sb_let_go_taken;
  c.meets_registered = &sb_meets_registered;
  c.taken_written = &sb_taken_written;
  c.object_written = &sb_object_written;
  c.rb_created = &sb_rb_created;
  c.rb_released = &sb_rb_released;
  c.rb_at = &sb_rb_at;
  c.rb_locked = &sb_rb_locked;
  c.rb_closing = &sb_rb_closing;
  c.end = &sb_end;
  c.end_origin = &sb_end_origin;
  c.make = &sb_make;
  c.warn = &sb_line;
  c.meeting = &sb_meeting;
  c.owned_uploads = &sb_owned_uploads;
  c.taken_copies = &sb_taken_copies;
  c.taken_now = &sb_taken_now;
  c.title_chain = &sb_title_chain;
  c.read_title = &sb_read_title;
  c.seen = &sb_seen;
  c.seen_gone = &sb_seen_gone;
  c.rings_watch = &sb_rings_watch;
  c.rings_opened = &sb_rings_opened;
  c.wc_heap_parts = &sb_wc_heap_parts;
  c.finals_take = &sb_finals_take;
  c.finals_now = &sb_finals_now;
  c.finals_ever = &sb_finals_ever;
  c.finals_check_on = &sb_finals_check_on;
  c.bufobj_report = &sb_bufobj_report;
  return c;
}

// ---- The driver (driver.rs's).
constexpr std::array<usize, 9> kBases{
    kWc, kWc + 0x1000, kWc + 0x2000, kWc + 0x2800, kCoh, kCoh + 0x1000, 0x5000'0000, kWc + kSpan - 0x800, 0};
constexpr std::array<usize, 3> kOffs{0, 0, 0x80};
constexpr std::array<usize, 7> kLens{0, 0x100, 0x800, 0x1000, 0x2000, 0x8000, kMax - 0x100};
constexpr std::array<usize, 5> kSizes{0, 0x100, 0x1000, 0x3000, kMax};
constexpr std::array<u16, 8> kBinds{0x80, 0x104, 0x108, 0x100, 0x1, 0x180, 0x88, 0x0};
constexpr std::array<u16, 4> kFmts{0, 0x980, 0x280, 0x1F80};
constexpr std::array<wc::Chain, 4> kChains{{
    {0x1'4000'1000, 0x1'4000'2000, 0, 0, 0, 0},
    {0x1'4abc'0010, 0, 0, 0, 0, 0},
    {0, 0, 0, 0, 0, 0},
    {0x11, 0x22, 0x33, 0x44, 0x55, 0x66},
}};
constexpr std::array<f64, 5> kFrames{1.0, 2.0, 3.0, 0.5, 7.0};

// The depths the driver set: ring fills, taken rings' makers, object rings'
// makers.
std::array<u32, 3> g_depths{};
void step(usize i, bool entering) {
  g_depths[i] = entering ? g_depths[i] + 1 : (g_depths[i] == 0 ? 0 : g_depths[i] - 1);
}

std::array<u64, 64> g_count{};
void count(usize i) { ++g_count[i]; }

usize addr() {
  const usize base = kBases[r(9)];
  const usize off = kOffs[r(3)];
  return base + off;
}
usize blen() { return kLens[r(7)]; }
u16 bind() { return kBinds[r(8)]; }
u16 mf() {
  const u32 k = r(4);
  const u32 a = r(2);
  const u32 bb = r(2);
  const u32 g = r(2);
  const u16 f = kFmts[r(4)];
  return static_cast<u16>(k | a << 2 | bb << 3 | g << 4 | f);
}
wc::Resource resource() {
  wc::Resource x;
  x.mem_flags = mf();
  x.bind = bind();
  x.memory = addr();
  x.len = blen();
  return x;
}
wc::Resource res(u16 mem_flags, u16 bind_flags, usize memory, usize len) {
  wc::Resource x;
  x.mem_flags = mem_flags;
  x.bind = bind_flags;
  x.memory = memory;
  x.len = len;
  return x;
}
wc::Lock lock() {
  wc::Lock l;
  const bool has = r(5) != 0;
  if (has) l.resource = resource();
  const u32 p = r(6);
  if (p == 0) {
    l.ptr = 0;
  } else if (p <= 3 && l.resource) {
    l.ptr = l.resource->memory;
  } else {
    l.ptr = addr();
  }
  l.size = kSizes[r(5)];
  l.mode = static_cast<u8>(r(6));
  return l;
}
void say_lock(const wc::Lock& l) {
  say("({:x}/{:x}/{}/", l.ptr, l.size, static_cast<u32>(l.mode));
  if (l.resource) {
    say("{:x}/{:x}/{:x}/{:x})", l.resource->mem_flags, l.resource->bind, l.resource->memory, l.resource->len);
  } else {
    say("-)");
  }
}
void say_res(const wc::Resource& x) { say("({:x}/{:x}/{:x}/{:x})", x.mem_flags, x.bind, x.memory, x.len); }

void reg(usize start, usize len) {
  say(" g{:x}/{:x}", start, len);
  const gpu::shadow::Registered got = wc::registering(start, len);
  switch (got.kind) {
    case gpu::shadow::Registered::Kind::Mirrored:
      say(">M");
      break;
    case gpu::shadow::Registered::Kind::Taken:
      say(">T{}", b(got.data));
      break;
    case gpu::shadow::Registered::Kind::Uploaded:
      say(">U{:x}", got.object->start);
      break;
  }
}

// A whole creation: `creating`, up to two registrations, the return.
void creation(u16 bi, u16 m, bool al, bool id) {
  say("({:x}/{:x}/{}/{})", bi, m, b(al), b(id));
  wc::creating(bi, m, al, id);
  const usize start = addr();
  const usize len = blen();
  const u32 nreg = r(3);
  for (u32 k = 0; k < nreg; ++k) {
    if (k == 0) {
      reg(start, len);
    } else {
      const usize s = addr();
      const usize l = blen();
      reg(s, l);
    }
  }
  const bool same = r(4) != 0;
  const usize memory = same ? start : addr();
  const wc::Resource x = res(al ? static_cast<u16>(m | 4) : static_cast<u16>(m & ~4), bi, memory, len);
  say_res(x);
  if (al) {
    wc::created(x, id);
  } else if (r(2) == 0) {
    wc::created_borrowed(x);
  }
  const bool ok = r(5) != 0;
  say("e{}", b(ok));
  wc::create_ended(ok);
}

// Pieces in order and apart from an address of the cases.
std::vector<std::pair<usize, usize>> pieces() {
  const u32 n = 1 + r(3);
  usize at = addr();
  std::vector<std::pair<usize, usize>> out;
  for (u32 i = 0; i < n; ++i) {
    const usize gap = std::array<usize, 3>{0, 0x80, 0x400}[r(3)];
    const usize len = std::array<usize, 4>{0x80, 0x800, 0x1000, 0x3000}[r(4)];
    const usize a = at + gap;
    out.emplace_back(a, a + len);
    at = a + len;
  }
  for (const auto& [a, e] : out) say("[{:x}-{:x}]", a, e);
  return out;
}

// The final range `k` now (modulo their count), if any.
fi::FinalRef final_at(u32 k) {
  if (g_finals.empty()) return nullptr;
  auto it = g_finals.begin();
  std::advance(it, static_cast<std::ptrdiff_t>(k % g_finals.size()));
  return it->second;
}
// The buffer `k` of the registry now (modulo their count), if any.
std::optional<std::pair<usize, usize>> buf_at(u32 k) {
  const wc::RegistryGuard map = wc::registry();
  if (map->empty()) return std::nullopt;
  auto it = map->begin();
  std::advance(it, static_cast<std::ptrdiff_t>(k % map->size()));
  return std::pair(it->first, it->second.len);
}
fi::FinalRef final_of(usize start, usize end, usize origin) {
  fi::Final f;
  f.start = start;
  f.end = end;
  f.generation = 0;
  f.cls = fi::Class::WcHeap;
  f.origin = origin;
  return std::make_shared<const fi::Final>(f);
}

void salt(usize at) { ++g_salt[at >> 12]; }

// A taken ring member made away from the other cases' addresses, then locks,
// writes, sweeps and a hole over it.
void scenario() {
  const usize start = std::array<usize, 3>{kWc + 0x4'0000, kWc + 0x4'8000, kWc + 0x5'0000}[r(3)];
  const usize len = std::array<usize, 3>{0x1000, 0x2000, 0x4000}[r(3)];
  const u16 bi = std::array<u16, 3>{0x80, 0x104, 0x108}[r(3)];
  const bool id = r(2) == 1;
  const bool free = r(2) == 0;
  const bool ok = r(6) != 0;
  // The readback mark now and then; a ring whose members are left to title
  // memory now and then.
  const u16 m = std::array<u16, 3>{0, 0, 0x10}[r(3)];
  const bool tk = r(4) != 0;
  say("({:x}/{:x}/{:x}/{:x}/{}/{}/{}/{})", start, len, bi, m, b(id), b(free), b(ok), b(tk));
  if (free) wc::released(start, 0);
  const u32 taken_depth = g_depths[1];
  const u32 object_depth = g_depths[2];
  for (u32 i = 0; i < object_depth; ++i) wc::object_rings_making(false);
  wc::ring_filling(true);
  if (tk) {
    wc::taken_rings_making(true);
  } else {
    for (u32 i = 0; i < taken_depth; ++i) wc::taken_rings_making(false);
  }
  wc::creating(bi, m, true, id);
  reg(start, len);
  wc::created(res(static_cast<u16>(m | 4), bi, start, len), id);
  wc::create_ended(ok);
  if (tk) {
    wc::taken_rings_making(false);
  } else {
    for (u32 i = 0; i < taken_depth; ++i) wc::taken_rings_making(true);
  }
  wc::ring_filling(false);
  for (u32 i = 0; i < object_depth; ++i) wc::object_rings_making(true);
  wc::Lock l;
  l.ptr = start;
  l.size = len;
  l.mode = 2;
  l.resource = res(4, bi, start, len);
  const u32 steps = 1 + r(4);
  for (u32 i = 0; i < steps; ++i) {
    const u32 st = r(6);
    say(" s{}", st);
    switch (st) {
      case 0:
        wc::locked(l);
        salt(start);
        wc::unlocking(l);
        break;
      case 1:
        salt(start + len - 1);
        break;
      case 2:
        wc::check::sweep();
        break;
      case 3: {
        const bool clear = r(2) == 0;
        g_hole = clear ? std::pair<usize, usize>{0, 0} : std::pair<usize, usize>{start, start + 0x1000};
        say("{}", b(clear));
        break;
      }
      case 4:
        wc::locked(l);
        salt(start);
        wc::check::sweep();
        wc::unlocking(l);
        break;
      default: {
        // A read lock.
        wc::Lock read = l;
        read.mode = 1;
        wc::locked(read);
        wc::unlocking(read);
        break;
      }
    }
  }
}

void one_case(fi::Held& held, std::optional<wc::Lock>& last) {
  const u32 n = 1 + r(10);
  for (u32 i = 0; i < n; ++i) {
    const u32 op = r(32);
    say(" o{}", op);
    switch (op) {
      case 0: {
        const bool e = r(2) == 1;
        say("{}", b(e));
        step(0, e);
        wc::ring_filling(e);
        break;
      }
      case 1: {
        const bool e = r(2) == 1;
        say("{}", b(e));
        step(1, e);
        wc::taken_rings_making(e);
        break;
      }
      case 2: {
        const bool e = r(2) == 1;
        say("{}", b(e));
        step(2, e);
        wc::object_rings_making(e);
        break;
      }
      case 3: {
        const u16 bi = bind();
        const u16 m = mf();
        const bool al = r(2) == 1;
        const bool id = r(2) == 1;
        say("({:x}/{:x}/{}/{})", bi, m, b(al), b(id));
        wc::creating(bi, m, al, id);
        break;
      }
      case 4: {
        const usize s = addr();
        const usize l = blen();
        reg(s, l);
        break;
      }
      case 5: {
        const bool ok = r(4) != 0;
        say("{}", b(ok));
        wc::create_ended(ok);
        break;
      }
      case 6: {
        const wc::Resource x = resource();
        const bool id = r(2) == 1;
        say_res(x);
        say("{}", b(id));
        wc::created(x, id);
        break;
      }
      case 7: {
        const wc::Resource x = resource();
        say_res(x);
        wc::created_borrowed(x);
        break;
      }
      case 8:
        wc::borrowed_releases_seen();
        break;
      case 9: {
        const wc::Resource x = resource();
        say_res(x);
        wc::buffer_releasing(x);
        break;
      }
      case 10: {
        const wc::Lock l = lock();
        say_lock(l);
        wc::locked(l);
        last = l;
        break;
      }
      case 11: {
        const wc::Lock l = lock();
        say_lock(l);
        wc::unlocking(l);
        break;
      }
      case 12: {
        const usize m = addr();
        const u8 k = static_cast<u8>(r(4));
        say("({:x}/{})", m, static_cast<u32>(k));
        wc::released(m, k);
        break;
      }
      case 13: {
        const u16 bi = bind();
        const u16 m = mf();
        const bool al = r(4) != 0;
        const bool id = r(2) == 1;
        creation(bi, m, al, id);
        break;
      }
      case 14: {
        const u32 k = r(3);
        const usize s = addr();
        const usize l = blen();
        say("{}", k);
        if (k == 0) {
          (void)sb_take(s, l);
        } else if (k == 1) {
          sb_rb_created(s, l, false);
        } else {
          const bool lent = r(2) == 1;
          const bo::ObjectRef o = sb_make_object(s, l, 1, 4, bo::Heap::WcHeap, true, lent);
          (void)sb_created(o);
        }
        break;
      }
      case 15: {
        const wc::Lock l = lock();
        say_lock(l);
        wc::locked(l);
        if (r(2) == 0) {
          say("+");
          wc::locked(l);
        }
        say("/");
        wc::unlocking(l);
        last = l;
        break;
      }
      case 16: {
        const wc::Lock l = last ? *last : lock();
        say_lock(l);
        wc::unlocking(l);
        break;
      }
      case 17: {
        // A member of a ring whose members are taken (else of another ring),
        // in the heap.
        const u16 bi = std::array<u16, 4>{0x80, 0x104, 0x108, 0x180}[r(4)];
        const u16 k = static_cast<u16>(r(2));
        const bool id = r(2) == 1;
        const u32 kind = r(4);
        say("{}", kind);
        // Kind 0: the ring's makers leave its members to title memory.
        const u32 taken_depth = g_depths[1];
        wc::ring_filling(true);
        if (kind != 0) {
          wc::taken_rings_making(true);
        } else {
          for (u32 j = 0; j < taken_depth; ++j) wc::taken_rings_making(false);
        }
        if (kind == 3) wc::object_rings_making(true);
        creation(bi, k, true, id);
        if (kind == 3) wc::object_rings_making(false);
        if (kind != 0) {
          wc::taken_rings_making(false);
        } else {
          for (u32 j = 0; j < taken_depth; ++j) wc::taken_rings_making(true);
        }
        wc::ring_filling(false);
        count(0);
        break;
      }
      case 18: {
        const u32 k = r(4);
        say("{}", k);
        g_chain = kChains[k];
        break;
      }
      case 19: {
        const u32 pick = r(3);
        const u32 k = r(8);
        const fi::FinalRef found = final_at(k);
        const auto buf = buf_at(k);
        fi::FinalRef f;
        if (found != nullptr && pick == 0) {
          say("f");
          f = found;
        } else if (buf && pick == 1) {
          say("b");
          f = final_of(buf->first, buf->first + buf->second, buf->first);
        } else {
          const usize start = addr();
          const usize l = kLens[r(6)];
          const bool own = r(2) == 0;
          const usize origin = own ? start : addr();
          f = final_of(start, start + l, origin);
        }
        say("({:x}-{:x}@{:x})", f->start, f->end, f->origin);
        wc::ended_by_us(*f);
        break;
      }
      case 20: {
        const auto p = pieces();
        for (const auto& s : wc::states(p)) say(" ={:x}/{:x}/{:x}", s[0], s[1], s[2]);
        break;
      }
      case 21: {
        const u32 k = r(8);
        const usize da = std::array<usize, 3>{0, 0x40, 0x100}[r(3)];
        const usize db = std::array<usize, 2>{0, 0x80}[r(2)];
        if (const fi::FinalRef f = final_at(k)) {
          const usize a = std::min(f->start + da, f->end);
          const usize e = std::max(f->end >= db ? f->end - db : 0, a);
          say("({:x}:{:x}-{:x})", f->start, a, e);
          if (a < e) held.mark(*f, a, e);
        }
        break;
      }
      case 22: {
        // A refresh over a final range of the heap, or over pieces.
        const u32 which = r(4);
        const u32 k = r(8);
        const bool whole = r(2) == 0;
        const fi::FinalRef f = final_at(k);
        const auto buf = buf_at(k);
        std::vector<std::pair<usize, usize>> p;
        if (f != nullptr && which == 0 && f->cls == fi::Class::WcHeap) {
          say("[{:x}-{:x}]{}", f->start, f->end, b(whole));
          if (whole) held.mark(*f, f->start, f->end);
          p.emplace_back(f->start, f->end);
        } else if (buf && which == 1) {
          say("[{:x}+{:x}]", buf->first, buf->second);
          p.emplace_back(buf->first, buf->first + buf->second);
        } else {
          p = pieces();
        }
        wc::refresh(held, p);
        break;
      }
      case 23: {
        const bool hole = r(4) == 0;
        const usize a = addr();
        if (hole) {
          const bool clear = r(2) == 0;
          say("h{:x}/{}", a, b(clear));
          g_hole = clear ? std::pair<usize, usize>{0, 0} : std::pair<usize, usize>{a, a + 0x1000};
        } else {
          say("w{:x}", a);
          salt(a);
        }
        break;
      }
      case 24:
        wc::check::sweep();
        break;
      case 25: {
        const usize from = addr();
        const usize l = kLens[r(6)];
        const usize to = from + l;
        say("({:x}-{:x})", from, to);
        {
          const wc::RegistryGuard map = wc::registry();
          for (const auto& [m, bf] : *map) {
            say(" {:x}:{:x}/{:x}/{}{}{}/{}/{}", m, bf.len, bf.bind, b(bf.initial_data), b(bf.taken), b(bf.ring),
                bf.write_locks, bf.lock_uploads);
            if (bf.check) {
              if (bf.check->second) {
                say("/c{}:{:x}", bf.check->first, *bf.check->second);
              } else {
                say("/c{}:-", bf.check->first);
              }
            }
            say("/{}", wc::detail::chain_text(bf.chain));
          }
          say(" m");
          for (const auto& [mm, unused] : wc::meeting(*map, from, to)) say("{:x},", mm);
        }
        say(" a{}", b(wc::any_buffer()));
        if (const auto u = wc::creation_under_way()) {
          say(" u{:x}/{:x}/{}", std::get<0>(*u), std::get<1>(*u), b(std::get<2>(*u)));
        } else {
          say(" u-");
        }
        break;
      }
      case 26: {
        const bool copy = r(2) == 1;
        say("{}", b(copy));
        wc::stale_entry(copy);
        break;
      }
      case 27: {
        if (r(2) == 0) {
          const bool has = r(2) == 1;
          const u32 tls = r(64);
          wc::RingWatch w;
          if (has) w.tls_index = tls;
          w.flags_at = 0x12d8;
          w.flags_mask = 6;
          w.live_counter = addr();
          w.snapshot_counter = addr();
          wc::watch_rings(w);
        } else {
          const usize name = 0x4ab1'a5a8 + static_cast<usize>(r(2)) * 0x10;
          const usize ring = addr();
          const u32 mi = r(4);
          const std::optional<u8> member = mi == 3 ? std::nullopt : std::optional<u8>(static_cast<u8>(mi));
          const usize m0 = addr();
          const usize m1 = addr();
          const usize m2 = addr();
          const u8 cnt = static_cast<u8>(r(4));
          const u64 counter = r(1000);
          wc::watched_ring_locked(name, ring, member, {m0, m1, m2}, cnt, counter);
        }
        break;
      }
      case 29: {
        // A lock on a buffer of the registry, a write in it, and its close.
        const u32 k = r(8);
        const bool write = r(4) != 0;
        const u8 other = std::array<u8, 4>{1, 3, 4, 5}[r(4)];
        const u16 kind = std::array<u16, 5>{4, 5, 0x984, 6, 0}[r(5)];
        const bool touch = r(2) == 0;
        const bool close = r(3) != 0;
        const bool prefer = r(2) == 0;
        std::optional<std::tuple<usize, usize, u16>> found;
        {
          const wc::RegistryGuard map = wc::registry();
          u32 at = 0;
          for (const auto& [m, bf] : *map) {
            if (prefer && !bf.taken) continue;
            if (at++ == k) {
              found = std::tuple(m, bf.len, bf.bind);
              break;
            }
          }
        }
        if (found) {
          const auto [m, len, bf_bind] = *found;
          wc::Lock l;
          l.ptr = m;
          l.size = len;
          l.mode = write ? u8{2} : other;
          l.resource = res(kind, bf_bind, m, len);
          say_lock(l);
          wc::locked(l);
          if (touch) {
            say("w");
            salt(m);
          }
          if (close) {
            say("/");
            wc::unlocking(l);
          }
          last = l;
        } else {
          say("-");
        }
        break;
      }
      case 30: {
        // A CPU write with no lock in a buffer of the registry.
        const u32 k = r(8);
        const bool prefer = r(2) == 0;
        std::optional<usize> found;
        {
          const wc::RegistryGuard map = wc::registry();
          u32 at = 0;
          for (const auto& [m, bf] : *map) {
            if (prefer && !(bf.taken && bf.ring)) continue;
            if (at++ == k) {
              found = m;
              break;
            }
          }
        }
        if (found) {
          say("w{:x}", *found);
          salt(*found);
        } else {
          say("-");
        }
        break;
      }
      case 31:
        scenario();
        break;
      default: {
        const usize slot = r(5);
        const u64 v = r(0x20000);
        const bool on = r(2) == 1;
        say("({}/{:x}/{})", slot, v, b(on));
        g_owned_uploads[slot] += v;
        g_check_on = on;
        break;
      }
    }
  }
  say(" |r{}/s{}/open", wc::read_locks_taken(), wc::stale_takes());
  for (const auto& [p, e, o] : wc::detail::open_locks()) say(" {:x}-{:x}x{}", p, e, o);
  say(" /c");
  const auto counts = wc::detail::counts();
  for (usize i = 0; i < counts.size(); ++i) {
    if (counts[i] != 0) {
      say(" {}:{}", i, counts[i]);
      count(1 + std::min<usize>(i, 22));
    }
  }
  say(" /e");
  for (const auto& [s, e, o] : wc::detail::ended_notes()) say(" {:x}-{:x}@{:x}", s, e, o);
}

}  // namespace

int gpu_wcheap_diag_run(int argc, char** argv) {
  if (argc < 2 || std::string_view(argv[1]) != "gpu-wcheap-diag") return -1;
  const u64 n = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 100;
  const wc::WcheapCalls saved = wc::wcheap_calls();
  wc::detail::reset_for_tests();
  wc::set_wcheap_calls(stand_ins());
  wc::detail::set_diagnostics(true);
  wc::detail::set_line_sink(&sb_line);
  g_mix = Mix{0x5ca1'ab1e'd1a6'0003};
  fi::Held held;
  std::optional<wc::Lock> last;
  for (u64 i = 0; i < n; ++i) {
    g_said.clear();
    one_case(held, last);
    if (i % 16 == 15) {
      const f64 frames = kFrames[r(5)];
      say(" R{}", frames);
      wc::report(frames);
      // The stand-ins' buffer objects, taken ranges and readback objects
      // start afresh (wcheap's own state runs on).
      say(" Z");
      g_objects.clear();
      g_taken.clear();
      g_readbacks.clear();
      // And every lock seen open is closed.
      for (const auto& [p, e, o] : wc::detail::open_locks()) {
        wc::Lock l;
        l.ptr = p;
        l.size = e - p;
        l.mode = 5;
        l.resource = res(0, 0, p, e - p);
        for (u32 j = 0; j < o; ++j) wc::unlocking(l);
      }
    }
    std::printf("%llu:%s\n", static_cast<unsigned long long>(i), g_said.c_str());
  }
  wc::detail::set_line_sink(nullptr);
  wc::detail::set_diagnostics(std::nullopt);
  wc::set_wcheap_calls(saved);
  wc::detail::reset_for_tests();
  std::fprintf(stderr, "case mix (ring members made, then the counts left nonzero at the cases' ends, by index):");
  for (usize i = 0; i < 24; ++i) std::fprintf(stderr, " %llu", static_cast<unsigned long long>(g_count[i]));
  std::fprintf(stderr, "\n");
  return 0;
}
