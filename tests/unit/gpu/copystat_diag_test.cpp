// copystat.rs: what refdiff_gpu_copystat_diag does not reach. Off (a release
// build's default) nothing is counted or kept and log() says nothing; the
// keys commands are summed under; the classes of the waits for the card at
// their bounds; a list call that began after the clock's now; a thread's list
// calls said once they pass 2 ms; a fence event asked for twice is one ask;
// the real platform calls. The rest against the Rust is the refdiff's.
#include <chrono>
#include <string>
#include <vector>

#include "check.h"
#include "larp/gpu/copystat.h"

using namespace larp;
namespace cs = larp::gpu::copystat;

namespace {

std::vector<std::string> g_lines;
void sink(std::string_view line) { g_lines.emplace_back(line); }
i64 g_now = 0;
u32 g_thread = 7;

// Diagnostics on, a clock and a thread of the test's, nothing else there.
struct Setup {
  cs::CopystatHooks saved = cs::copystat_hooks();
  explicit Setup(bool on) {
    cs::CopystatHooks h;
    h.now_ns = [] { return g_now; };
    h.thread_id = [] { return g_thread; };
    h.thread_times = [] { return std::array<u64, 2>{0, 0}; };
    h.process_times = [] { return std::array<u64, 2>{0, 0}; };
    h.page_faults = [] { return u64{0}; };
    h.memory_type = [](usize) { return u32{0}; };
    cs::set_copystat_hooks(h);
    cs::detail::reset_diagnostics();
    cs::detail::set_diagnostics(on);
    cs::detail::set_line_sink(&sink);
    g_lines.clear();
    g_now = 1'000'000'000;
    g_thread = 7;
  }
  ~Setup() {
    cs::detail::set_line_sink(nullptr);
    cs::detail::set_diagnostics(std::nullopt);
    cs::detail::reset_diagnostics();
    cs::set_copystat_hooks(saved);
  }
  Setup(const Setup&) = delete;
  Setup& operator=(const Setup&) = delete;
};

bool said(std::string_view part) {
  for (const auto& l : g_lines)
    if (l.find(part) != std::string::npos) return true;
  return false;
}

std::chrono::steady_clock::time_point at(i64 ns) {
  return std::chrono::steady_clock::time_point(std::chrono::nanoseconds(ns));
}

}  // namespace

TEST(copystat_diagnostics_off_keep_nothing) {
  const Setup s(false);
  CHECK(!cs::diagnostics());
  cs::add(cs::C::Copies, 5);
  cs::whole(0x1000, 0x1000, 10);
  cs::card_waited(5000, [] { return std::string("list"); });
  cs::command_took("dispatch 1x1x1 [compute 0x1] {mem pcw}", 2.0);
  cs::range(0x1000, 0x100, 3, 0);
  cs::compared(0x1000, 0x100, 1);
  cs::presented();
  cs::recorded(at(g_now - 3'000'000));
  cs::fence_asked(0x10);
  cs::fence_set(0x10);
  CHECK(cs::count(cs::C::Copies) == 0);
  CHECK(cs::count(cs::C::WholeUs) == 0);
  CHECK(cs::count(cs::C::Card2To8) == 0);
  CHECK(cs::count(cs::C::Frames) == 0);
  CHECK(cs::count(cs::C::RecordCalls) == 0);
  cs::log(1.0);
  CHECK(g_lines.empty());
  // Back on: what was asked while off is not there.
  cs::detail::set_diagnostics(true);
  cs::log(1.0);
  CHECK(said("copies per frame: 0.0 submissions; 0 title copies"));
  CHECK(said("  copied whole (memory not watched): 0.0 ms per frame in 0 ranges"));
  CHECK(said("  compared after submissions: 0 ranges"));
  CHECK(!said("the card's time by"));
}

TEST(copystat_command_keys) {
  CHECK(cs::detail::command_key("draw 3x1 [mesh 0xab, pixel 0xcd] {mem pcw} | binds [x]") ==
        "draw [mesh 0xab, pixel 0xcd]");
  CHECK(cs::detail::command_key("dispatch 8x8x1 [compute 0x12]") == "dispatch [compute 0x12]");
  CHECK(cs::detail::command_key("copy 4096 bytes") == "copy 4096");
  CHECK(cs::detail::command_key("resolve") == "resolve");
  CHECK(cs::detail::command_key("barrier  double") == "barrier ");
  CHECK(cs::detail::command_key("draw ] odd [") == "draw ]");
  CHECK(cs::detail::command_key(" lead") == " lead");
  CHECK(cs::detail::command_key("") == "");
  CHECK(cs::detail::command_key("clear | [compute 0x1]") == "clear");
}

TEST(copystat_card_waits_by_class) {
  const Setup s(true);
  for (const u64 us : {u64{0}, u64{1999}, u64{2000}, u64{7999}, u64{8000}, u64{31'999}, u64{32'000}})
    cs::card_waited(us, [] { return std::string("list"); });
  CHECK(cs::count(cs::C::CardUnder2) == 2);
  CHECK(cs::count(cs::C::CardUnder2Us) == 1999);
  CHECK(cs::count(cs::C::Card2To8) == 2);
  CHECK(cs::count(cs::C::Card2To8Us) == 9999);
  CHECK(cs::count(cs::C::Card8To32) == 2);
  CHECK(cs::count(cs::C::Card8To32Us) == 39'999);
  CHECK(cs::count(cs::C::CardOver32) == 1);
  CHECK(cs::count(cs::C::CardOver32Us) == 32'000);
  cs::log(1.0);
  CHECK(said("the longest since the last line: 32.0 ms, list"));
  CHECK(said("  the card's time by what ran: 84.0 ms a frame in 7.0 submissions a frame: list"));
  // Taken by the line.
  CHECK(cs::count(cs::C::CardOver32) == 0);
}

TEST(copystat_list_calls_ahead_of_the_clock_and_by_thread) {
  const Setup s(true);
  cs::presented();
  // Began after now: none of its time is counted (the Rust's elapsed saturates).
  cs::recorded(at(g_now + 5000));
  CHECK(cs::count(cs::C::RecordCalls) == 1);
  CHECK(cs::count(cs::C::RecordNs) == 0);
  // The thread's calls are said by thread once they reach 2 ms.
  cs::recorded(at(g_now - 1'500'000));
  cs::log(1.0);
  CHECK(said("  list calls by thread: 0 threads; "));
  g_lines.clear();
  cs::recorded(at(g_now - 600'000));
  cs::log(1.0);
  CHECK(said("  list calls by thread: 1 threads; thread 7 2 ms in 3 calls"));
}

TEST(copystat_a_fence_event_asked_twice_is_one_ask) {
  const Setup s(true);
  cs::fence_asked(0x10);
  g_now += 1'000'000;
  cs::fence_asked(0x10);
  g_now += 2'000'000;
  cs::fence_set(0x10);
  // Set again: no ask is left.
  cs::fence_set(0x10);
  cs::log(1.0);
  CHECK(said("fence events per frame: 1.0 asked for a value not reached yet, set 2.0 ms after the asking on average"));
  CHECK(said("by the thread that asked: thread 7 1.0 events 2.0 ms;"));
}

TEST(copystat_where_wanted_follows_the_last_report) {
  const Setup s(true);
  CHECK(!cs::where_wanted("dispatch 1x1x1 [compute 0x1]"));
  cs::command_took("dispatch 1x1x1 [compute 0x1] {mem pcw}", 2.0);
  cs::log(1.0);
  const auto key = cs::where_wanted("dispatch 9x9x1 [compute 0x1] | other");
  REQUIRE(key.has_value());
  CHECK(*key == "dispatch [compute 0x1]");
  CHECK(!cs::where_wanted("draw 1x1 [mesh 0x1, pixel 0x2]"));
  cs::where_note(*key, "binds pcw");
  cs::command_took("dispatch 1x1x1 [compute 0x1]", 1.0);
  g_lines.clear();
  cs::log(1.0);
  CHECK(
      said("  where the slowest programs' memory is (timing run) #1: dispatch [compute 0x1]: 1.00 ms a frame in 1.0 "
           "commands a frame (1 noted since the last report; the last one): binds pcw"));
}

TEST(copystat_platform_calls) {
  const i64 a = cs::detail::platform_now_ns();
  const i64 b = cs::detail::platform_now_ns();
  CHECK(b >= a);
  CHECK(cs::detail::platform_thread_id() != 0);
  CHECK(cs::detail::platform_page_faults() > 0);
  int local = 0;
  // MEM_PRIVATE: the stack.
  CHECK(cs::detail::platform_memory_type(reinterpret_cast<usize>(&local)) == 0x2'0000);
  CHECK(cs::detail::platform_memory_type(0) == 0);
  const auto t = cs::detail::platform_process_times();
  CHECK(t[0] + t[1] > 0);
}
