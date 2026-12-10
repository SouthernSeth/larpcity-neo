// wcheap.rs's diagnostics: what refdiff_gpu_wcheap_diag does not reach. Off
// (a release build's default) nothing is kept, counted, noted or said and the
// hooks of modules not here are not called; with none of those hooks (as on
// main) the report and the check run on; the first creation sets any_buffer;
// a range that starts before `from`; the chain's words; the reset. The rest
// against the Rust is the refdiff's.
#include <array>
#include <map>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "check.h"
#include "larp/gpu/wcheap.h"

using namespace larp;
namespace wc = larp::gpu::wcheap;
namespace bo = larp::gpu::bufobj;
namespace fi = larp::gpu::finals;

#define CK(...) CHECK((__VA_ARGS__))

namespace {

constexpr usize kWc = 0x1000'0000;
constexpr usize kSpan = 0x10'0000;

std::vector<std::string> g_lines;
std::vector<std::string> g_hooks;
std::map<usize, usize> g_taken;
u8 g_salt = 0;

void sink(std::string_view line) { g_lines.emplace_back(line); }

bool in_wc(usize at, usize len) { return at >= kWc && at < kWc + kSpan && len <= kWc + kSpan - at; }
bool meets_wc(usize at, usize len) { return at < kWc + kSpan && at + len > kWc; }
bool no(usize, usize) { return false; }
bool take(usize start, usize len) { return g_taken.try_emplace(start, start + len).second; }
bool untake(usize start) { return g_taken.erase(start) != 0; }
bool touches(usize at, usize len) {
  for (const auto& [s, e] : g_taken)
    if (s < at + len && e > at) return true;
  return false;
}
bool inside(usize at, usize len) {
  for (const auto& [s, e] : g_taken)
    if (s <= at && at + len <= e) return true;
  return false;
}
std::vector<usize> meeting(usize at, usize len) {
  std::vector<usize> out;
  for (const auto& [s, e] : g_taken)
    if (s < at + len && e > at) out.push_back(s);
  return out;
}
std::expected<bo::Heap, bo::Out> decide(u16, u16, usize, usize) { return std::unexpected(bo::Out::Elsewhere); }
bo::ObjectRef none_at(usize) { return nullptr; }
std::vector<bo::ObjectRef> nothing(usize, usize) { return {}; }
gpu::wcheap::ReadbackRef no_rb(usize) { return nullptr; }

// The calls outside the module with no real one here, as a run with their
// modules would fill them: each says it was called.
wc::WcheapCalls stand_ins(bool outside) {
  wc::WcheapCalls c;
  c.in_wc_heap = &in_wc;
  c.in_coherent = &no;
  c.meets_wc_heap = &meets_wc;
  c.take = &take;
  c.untake = &untake;
  c.touches_taken = &touches;
  c.in_taken = &inside;
  c.taken_meeting = &meeting;
  c.decide = &decide;
  c.allocated_over = &nothing;
  c.left_out = [](bo::Out) {};
  c.at = &none_at;
  c.holding = &none_at;
  c.released = &none_at;
  c.released_borrowed = &none_at;
  c.let_go_object = [](const bo::ObjectRef&) {};
  c.let_go_taken = [](u64) { return true; };
  c.taken_written = [](u64) { return std::optional<bool>(true); };
  c.rb_at = &no_rb;
  c.rb_released = [](usize) { return false; };
  c.end = [](usize, usize, fi::Ended) {};
  c.end_origin = [](fi::Class, usize, fi::Ended) {};
  c.make = [](fi::Class, usize, usize, usize, const char*) { return u64{1}; };
  c.warn = &sink;
  c.meeting = [](usize, usize) { return std::vector<fi::FinalRef>{}; };
  c.owned_uploads = [] { return std::array<u64, 5>{}; };
  c.taken_copies = [] { return std::array<u64, 2>{}; };
  c.taken_now = [] { return std::array<u64, 2>{}; };
  if (outside) {
    c.title_chain = [] {
      g_hooks.emplace_back("title_chain");
      return wc::Chain{0x1'4000'1000, 0x1'4000'2000};
    };
    c.read_title = [](usize from, std::span<u8> into) {
      g_hooks.emplace_back("read_title");
      for (usize i = 0; i < into.size(); ++i) into[i] = static_cast<u8>((from + i) ^ g_salt);
      return true;
    };
    c.seen = [](usize, usize, bool, const wc::SeenVerdict&, const bo::Object*) { g_hooks.emplace_back("seen"); };
    c.seen_gone = [](usize, bool) { g_hooks.emplace_back("seen_gone"); };
    c.rings_watch = [](const wc::RingWatch&) { g_hooks.emplace_back("rings_watch"); };
    c.rings_opened = [](usize, usize, std::optional<u8>, std::array<usize, 3>, u8, u64) {
      g_hooks.emplace_back("rings_opened");
    };
    c.wc_heap_parts = [](usize from, usize to) {
      g_hooks.emplace_back("wc_heap_parts");
      return std::vector<std::pair<usize, usize>>{{from, to}};
    };
    c.finals_take = [](fi::Class) {
      g_hooks.emplace_back("finals_take");
      return wc::FinalsCounts{};
    };
    c.bufobj_report = [](f64) { g_hooks.emplace_back("bufobj_report"); };
  }
  return c;
}

// A taken ring member of `len` bytes at `at`, created whole.
void ring_member(usize at, usize len) {
  wc::ring_filling(true);
  wc::taken_rings_making(true);
  wc::creating(0x80, 0, true, false);
  (void)wc::registering(at, len);
  wc::created(wc::Resource{4, 0x80, at, len}, false);
  wc::create_ended(true);
  wc::taken_rings_making(false);
  wc::ring_filling(false);
}

void start(bool diag, bool outside) {
  wc::set_wcheap_calls(stand_ins(outside));
  wc::detail::reset_for_tests();
  wc::detail::set_diagnostics(diag);
  wc::detail::set_line_sink(&sink);
  g_lines.clear();
  g_hooks.clear();
  g_taken.clear();
  g_salt = 0;
}

void done(const wc::WcheapCalls& saved) {
  wc::detail::set_line_sink(nullptr);
  wc::detail::set_diagnostics(std::nullopt);
  wc::detail::reset_for_tests();
  wc::set_wcheap_calls(saved);
}

bool all_zero(const std::array<u64, wc::detail::kCounts>& counts) {
  for (const u64 c : counts)
    if (c != 0) return false;
  return true;
}

}  // namespace

TEST(gpu_wcheap_diag_off_keeps_nothing) {
  const wc::WcheapCalls saved = wc::wcheap_calls();
  start(false, true);
  const usize at = kWc + 0x1000;
  ring_member(at, 0x1000);
  const wc::Lock write{at, 0x1000, 2, wc::Resource{4, 0x80, at, 0x1000}};
  wc::locked(write);
  g_salt = 7;
  wc::check::sweep();
  wc::unlocking(write);
  wc::stale_entry(true);
  wc::ended_by_us(fi::Final{kWc + 0x8000, kWc + 0x9000, 1, fi::Class::WcHeap, kWc + 0x8000});
  wc::watch_rings(wc::RingWatch{});
  wc::watched_ring_locked(1, 2, std::nullopt, {3, 4, 5}, 3, 9);
  const fi::Held held;
  const std::array<std::pair<usize, usize>, 1> gaps{{{kWc, kWc + 0x2000}}};
  wc::refresh(held, gaps);
  wc::report(1.0);
  wc::released(at, 0);
  // The creation's own work was done (taken and given back).
  CK(g_taken.empty());
  // Nothing kept, counted, noted or said; no hook of a module not here.
  CK(wc::registry()->empty() && !wc::any_buffer());
  CK(all_zero(wc::detail::counts()) && wc::detail::ended_notes().empty());
  CK(g_lines.empty() && g_hooks.empty());
  done(saved);
}

TEST(gpu_wcheap_diag_without_outside_modules) {
  const wc::WcheapCalls saved = wc::wcheap_calls();
  start(true, false);
  CK(!wc::any_buffer());
  const usize at = kWc + 0x1000;
  ring_member(at, 0x1000);
  CK(wc::any_buffer());
  {
    const wc::RegistryGuard map = wc::registry();
    REQUIRE(map->size() == 1 && map->contains(at));
    const wc::Buf& buf = map->at(at);
    CK(buf.taken && buf.ring && buf.len == 0x1000 && buf.bind == 0x80);
    // No chain without writers; no hash without host's read: not readable.
    CK(buf.chain == wc::Chain{} && buf.check && buf.check->first == 0 && !buf.check->second);
  }
  // Counted: a taken ring member, unordered-access bind without initial data.
  const auto counts = wc::detail::counts();
  CK(counts[21] == 1 && counts[25] == 0x1000);
  // The sweep judges nothing it could not hash.
  wc::check::sweep();
  // The report: six lines with no finals' counts (no check line), no top list.
  wc::report(2.0);
  CK(g_lines.size() == 6);
  CK(g_lines[0].starts_with("  write-combined heap: now 0 final ranges, 0.0 MB, 0 write locks open;"));
  CK(g_lines[4].find("taken since the start 1 (0.00 MB), now 1 live") != std::string::npos);
  CK(g_lines[5].find("0 whose title bytes changed with no event (expected 0), 1 hashes not taken") !=
     std::string::npos);
  CK(all_zero(wc::detail::counts()));
  // A refresh with no parts of the heap known counts nothing.
  const fi::Held held;
  const std::array<std::pair<usize, usize>, 1> gaps{{{kWc, kWc + 0x2000}}};
  wc::refresh(held, gaps);
  CK(all_zero(wc::detail::counts()));
  done(saved);
}

TEST(gpu_wcheap_diag_check_and_notes) {
  const wc::WcheapCalls saved = wc::wcheap_calls();
  start(true, true);
  const usize at = kWc + 0x1000;
  ring_member(at, 0x1000);
  {
    const wc::RegistryGuard map = wc::registry();
    const wc::Buf& buf = map->at(at);
    CK(wc::detail::chain_text(buf.chain) == "0x140001000 < 0x140002000");
    CK(buf.check && buf.check->second);
  }
  // A CPU write with no event: said once per creation chain, counted each time.
  g_salt = 1;
  wc::check::sweep();
  g_salt = 2;
  wc::check::sweep();
  usize said = 0;
  for (const std::string& line : g_lines)
    if (line.starts_with("write-combined heap: a ring member the GPU owns changed")) ++said;
  CK(said == 1);
  // While a write lock is open over it the sweep leaves it alone.
  const wc::Lock write{at, 0x1000, 2, wc::Resource{4, 0x80, at, 0x1000}};
  wc::locked(write);
  g_salt = 3;
  const usize lines = g_lines.size();
  wc::check::sweep();
  CK(g_lines.size() == lines);
  wc::unlocking(write);
  {
    const wc::RegistryGuard map = wc::registry();
    CK(map->at(at).write_locks == 1 && map->at(at).lock_uploads == 1);
  }

  // Notes of ended ranges: a lock over one forgets it; a release forgets its
  // buffer's.
  const usize other = kWc + 0x8000;
  wc::ended_by_us(fi::Final{other, other + 0x100, 1, fi::Class::WcHeap, other});
  wc::ended_by_us(fi::Final{other + 0x200, other + 0x300, 2, fi::Class::WcHeap, other});
  wc::ended_by_us(fi::Final{other + 0x400, other + 0x500, 3, fi::Class::WcHeap, kWc});
  CK(wc::detail::ended_notes().size() == 3);
  const std::array<std::pair<usize, usize>, 2> pieces{{{other, other + 0x180}, {other + 0x180, other + 0x500}}};
  const auto states = wc::states(pieces);
  CK(states.size() == 2 && states[0][2] == 0x100 && states[1][2] == 0x200);
  CK(wc::states({}).empty());
  wc::locked(wc::Lock{other + 0x480, 0x10, 2, std::nullopt});
  CK(wc::detail::ended_notes().size() == 2);
  wc::released(other, 0);
  CK(wc::detail::ended_notes().empty());

  // A buffer that starts before `from` meets it; one that ends at it does not.
  {
    const wc::RegistryGuard map = wc::registry();
    const auto met = wc::meeting(*map, at + 0x800, at + 0x800);
    CK(met.size() == 1 && met[0].first == at);
    CK(wc::meeting(*map, at + 0x1000, at + 0x2000).empty());
  }

  // The ring watch and the creation under way go where they are asked.
  wc::watch_rings(wc::RingWatch{});
  wc::watched_ring_locked(1, 2, u8{0}, {3, 4, 5}, 3, 9);
  CK(g_hooks.back() == "rings_opened" && g_hooks[g_hooks.size() - 2] == "rings_watch");
  CK(!wc::creation_under_way());
  wc::ring_filling(true);
  wc::creating(0x104, 0x11, true, true);
  const auto under = wc::creation_under_way();
  CK(under && *under == std::tuple<u16, u16, bool>{0x104, 0x11, true});
  wc::create_ended(false);
  wc::ring_filling(false);

  // The reset forgets all of it.
  wc::detail::reset_for_tests();
  CK(wc::registry()->empty() && !wc::any_buffer() && all_zero(wc::detail::counts()));
  CK(wc::detail::chain_text(wc::Chain{}).empty() && wc::detail::chain_text(wc::Chain{0x11, 0, 0x33}) == "0x11");
  done(saved);
}
