// indirect.rs's diagnostics: what refdiff_gpu_indirect_diag does not reach.
// Off (a release build's default) record_check asks and records nothing and
// record_passes counts nothing; record_check with no clamp (the budget still
// asked, as the Rust's tuple does), its exact commands and line with the
// record rebased past u32, a count with no hook, and EXEMPT_ASKED. The rest
// against the Rust is the refdiff's.
#include <functional>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "check.h"
#include "larp/gpu/indirect.h"

using namespace larp;
namespace in = larp::gpu::indirect;

#define CK(...) CHECK((__VA_ARGS__))

namespace {

struct Asks {
  std::vector<std::string> said;
  std::vector<u64> addresses;  // answered in turn
  usize next = 0;
  bool has_clamp = true;
  std::optional<u64> budget_is = 0x1000;
  int clamp_object = 1;
  u64 gpu(int id) {
    said.push_back("ga" + std::to_string(id));
    return addresses.at(next++);
  }
  int commands(int list) { return list; }
  void set_root_signature(int, int) { said.push_back("RS"); }
  void set_pipeline(int, int) { said.push_back("PS"); }
  void root_uav(int, u32 i, u64 at) { said.push_back("U" + std::to_string(i) + "." + std::to_string(at)); }
  void root_srv(int, u32 i, u64 at) { said.push_back("S" + std::to_string(i) + "." + std::to_string(at)); }
  void root_constants(int, const in::Constants& k) {
    std::string s = "K";
    for (u32 v : k) s += "." + std::to_string(v);
    said.push_back(s);
  }
  void dispatch(int, u32 x) { said.push_back("D" + std::to_string(x)); }
  const int* clamp() {
    said.push_back("cl");
    return has_clamp ? &clamp_object : nullptr;
  }
  std::optional<u64> budget(int) {
    said.push_back("bu");
    return budget_is;
  }
  std::optional<std::pair<int, u64>> indirect_slot(int, u64 bytes) {
    said.push_back("is" + std::to_string(bytes));
    return std::pair<int, u64>{5, 48};
  }
  void wait_clamp_after(int) { said.push_back("W"); }
  void note_op(int, const std::function<std::string()>& line) { said.push_back("op:" + line()); }
};

u64 g_counted = 0;

// The diagnostics and hooks as a test found them, put back at its end.
struct Restore {
  in::IndirectHooks hooks = in::indirect_hooks();
  ~Restore() {
    in::set_indirect_hooks(hooks);
    in::detail::set_diagnostics(std::nullopt);
  }
};

void count_hook() {
  in::IndirectHooks h = in::indirect_hooks();
  h.copystat_indirect_bounded = [](u64 n) { g_counted += n; };
  in::set_indirect_hooks(h);
}

}  // namespace

TEST(indirect_diagnostics_off_keep_nothing) {
  Restore restore;
  count_hook();
  g_counted = 0;
  in::detail::set_diagnostics(false);
  CK(!in::diagnostics());
  Asks a;
  a.addresses = {0x1'0000};
  CK(!in::record_check_by(a, 7, 2, 0x40, 0x1234));
  CK(a.said.empty());
  // The clamp itself is recorded as in every build; only the count goes.
  Asks b;
  b.addresses = {0x1'0000, 0x2'0000};
  CK(in::record_clamp_at_by(b, 1, 7, 9, 0, 0x400, 2, 0, std::optional<std::pair<int, u64>>{}, {2, 12, 1}, 0));
  CK(g_counted == 0);
  // The real record_check, off: nothing asked of the list or the buffer.
  CK(!in::record_check(nullptr, nullptr, 0x40, 0));
  // On: each record_passes counts once, a pass of no records too (the Rust
  // counts before its loop).
  in::detail::set_diagnostics(true);
  CK(in::diagnostics());
  Asks c;
  c.addresses = {0x1'0000, 0x2'0000};
  CK(in::record_clamp_at_by(c, 1, 7, 9, 0, 0x400, 2, 0, std::optional<std::pair<int, u64>>{}, {2, 12, 0}, 0));
  CK(g_counted == 1);
  // A layout the clamp does not take records nothing and counts nothing.
  Asks d;
  CK(!in::record_clamp_at_by(d, 1, 7, 9, 0, 0x400, 2, 2, std::optional<std::pair<int, u64>>{}, {2, 12, 1}, 0));
  CK(g_counted == 1);
  // No hook: not counted, nothing else changes.
  in::set_indirect_hooks(in::IndirectHooks{});
  Asks e;
  e.addresses = {0x1'0000, 0x2'0000};
  CK(in::record_clamp_at_by(e, 1, 7, 9, 0, 0x400, 2, 0, std::optional<std::pair<int, u64>>{}, {2, 12, 1}, 0));
  CK(g_counted == 1);
}

TEST(indirect_record_check) {
  Restore restore;
  in::detail::set_diagnostics(true);
  // No clamp: the budget is asked all the same, nothing recorded.
  Asks none;
  none.has_clamp = false;
  CK(!in::record_check_by(none, 7, 2, 0x40, 1));
  CK((none.said == std::vector<std::string>{"cl", "bu"}));
  Asks no_budget;
  no_budget.budget_is = std::nullopt;
  CK(!in::record_check_by(no_budget, 7, 2, 0x40, 1));
  CK((no_budget.said == std::vector<std::string>{"cl", "bu"}));
  // A misaligned offset: not even the clamp asked.
  Asks odd;
  CK(!in::record_check_by(odd, 7, 2, 0x42, 1) && odd.said.empty());
  // A misaligned budget or record address: asked, nothing recorded.
  Asks odd_budget;
  odd_budget.budget_is = 0x1002;
  odd_budget.addresses = {0x1'0000};
  CK(!in::record_check_by(odd_budget, 7, 2, 0x40, 1) && odd_budget.said.size() == 3);
  Asks odd_record;
  odd_record.addresses = {0x1'0001};
  CK(!in::record_check_by(odd_record, 7, 2, 0x40, 1) && odd_record.said.size() == 3);
  // Recorded: the check mode's constants and the tag, the record's buffer in
  // both views, the budget in both UAVs, one group, and no barrier after.
  Asks a;
  a.addresses = {0x1'0000};
  CK(in::record_check_by(a, 7, 2, 0x40, 0xFFFF'FFFFu));
  const std::vector<std::string> want{
      "cl",       "bu",
      "ga2",      "op:check (ours, the group counts of a record executed as made by its count's bound)",
      "RS",       "PS",
      "U4.4096",  "K.2.12.1.64.8.4294967295",
      "S1.65536", "S2.65536",
      "U3.4096",  "D1"};
  CK(a.said == want);
  // Past u32 with its twelve bytes: the record's own address, offset 0.
  Asks far;
  far.addresses = {0x1'0000};
  CK(in::record_check_by(far, 7, 2, 0xFFFF'FFF8ull, 5));
  CK(far.said[7] == "K.2.12.1.0.8.5" && far.said[8] == "S1." + std::to_string(0x1'0000ull + 0xFFFF'FFF8ull));
  // At u32's end exactly: kept as an offset.
  Asks edge;
  edge.addresses = {0x1'0000};
  CK(in::record_check_by(edge, 7, 2, 0xFFFF'FFF0ull, 5));
  CK(edge.said[7] == "K.2.12.1.4294967280.8.5" && edge.said[8] == "S1.65536");
  static_assert(in::kCheck == 8 && (in::kCheck & in::kInParts) == 0);
}

TEST(indirect_exempt_asked) {
  auto& asked = in::exempt_asked();
  CK(&asked == &in::exempt_asked());
  const std::array<u64, 3> before{asked[0].load(), asked[1].load(), asked[2].load()};
  asked[0].fetch_add(3);
  asked[1].store(70'000);
  CK(in::exempt_asked()[0].load() == before[0] + 3 && in::exempt_asked()[1].load() == 70'000);
  for (usize i = 0; i < 3; ++i) asked[i].store(before[i]);
}
