// query.rs's recording half: what refdiff_gpu_query cannot reach (its chunks
// are always made). Where no host slot can be had, a query is answered with
// the old answer when it ends, and counted; install() fills the entries of
// ListHooks and DrawHooks. The segments, writes and report against the Rust
// are the refdiff's (both builds).
#include <vector>

#include "check.h"
#include "larp/gpu/draw.h"
#include "larp/gpu/list.h"
#include "larp/gpu/query.h"

using namespace larp;
namespace q = larp::gpu::query;

namespace {

struct Fake {
  q::OnList queries;
};
struct Seen {
  uptr at;
  gpu::queue::Written what;
};
std::vector<Seen> g_writes;

const gpu::list::HostList* as_host(Fake& f) { return reinterpret_cast<const gpu::list::HostList*>(&f); }
Fake* as_fake(const gpu::list::HostList* l) { return reinterpret_cast<Fake*>(const_cast<gpu::list::HostList*>(l)); }

}  // namespace

TEST(query_record_no_host_slot_gives_the_old_answer) {
  q::detail::set_diagnostics(true);
  (void)q::detail::report_line(1.0);
  g_writes.clear();
  q::set_query_hooks(
      {.host_list_queries = [](const gpu::list::HostList* l) { return &as_fake(l)->queries; },
       .host_list_commands = [](const gpu::list::HostList*) -> ID3D12GraphicsCommandList* { return nullptr; },
       .host_list_defer_write = [](const gpu::list::HostList*, u8* at, gpu::queue::Written what,
                                   usize) { g_writes.push_back({reinterpret_cast<uptr>(at), what}); },
       .make_chunk = [](q::Chunk*) { return false; },
       .release_chunk = [](const q::Chunk&) {}});
  gpu::object::This heap = nullptr;
  const q::Desc desc{0, 4, 0};
  REQUIRE(q::create(nullptr, &desc, &q::kHeapIids[0], &heap) >= 0);
  const auto answers = q::occlusion(heap, 2);
  REQUIRE(answers != nullptr);
  {
    Fake f;
    q::begin(as_host(f), heap, q::kOcclusion, 2);
    CHECK(f.queries.open());
    q::drawn(as_host(f), true);
    q::end(as_host(f), heap, q::kOcclusion, 2);
    CHECK(!f.queries.open());
    CHECK(f.queries.has_work());
    // From zero, then the old answer (no slot), then the pending word cleared.
    REQUIRE(g_writes.size() == 3);
    CHECK(g_writes[0].at == answers->answer(2) && g_writes[0].what.kind == gpu::queue::Written::Kind::Own &&
          g_writes[0].what.value == 0);
    CHECK(g_writes[1].at == answers->answer(2) && g_writes[1].what.value == q::kOld);
    CHECK(g_writes[2].at == answers->answer(2) + 8 && g_writes[2].what.value == 0);
    q::reset(as_host(f));
    CHECK(!f.queries.has_work());
  }
  const std::string line = q::detail::report_line(1.0);
  CHECK(line.find("no host slot 1.0") != std::string::npos);
  CHECK(line.find("draws inside 1.0 (dropped 0.0), by host pipeline: 1.0 []") != std::string::npos);
  q::set_query_hooks({});
  q::detail::set_diagnostics(false);
}

TEST(query_record_install_fills_list_and_draw_hooks) {
  const auto list_before = gpu::list::list_hooks();
  const auto draw_before = gpu::draw::draw_hooks();
  q::install();
  const auto l = gpu::list::list_hooks();
  CHECK(l.query_begin != nullptr && l.query_end != nullptr);
  CHECK(l.query_hand_over != nullptr && l.query_take_over != nullptr && l.host_list_hold_answers != nullptr);
  CHECK(l.host_list_commands == list_before.host_list_commands);
  const auto& d = gpu::draw::draw_hooks();
  CHECK(d.host_list_queries_open != nullptr && d.query_drawn != nullptr);
  // With no host list's queries known (QueryHooks unset), nothing is open and nothing is handed over.
  CHECK(!d.host_list_queries_open(nullptr));
  CHECK(l.query_hand_over(nullptr) == nullptr);
  gpu::list::set_list_hooks(list_before);
  gpu::draw::set_draw_hooks(draw_before);
}
