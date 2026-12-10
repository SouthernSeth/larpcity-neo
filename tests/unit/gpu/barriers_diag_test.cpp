// barriers.rs's diagnostics: what refdiff_gpu_barriers_diag does not reach.
// Off (a release build's default) a title call says no ops line and counts
// nothing, and a list keeps no marks; the names of bits no name covers, in
// hex; a list taken again (a new number) starts its marks anew; a use of a
// texture a list's own barrier left in a layout that holds it. The rest
// against the Rust is the refdiff's.
#include <string>
#include <vector>

#include "check.h"
#include "larp/gpu/barriers.h"

using namespace larp;
namespace ba = larp::gpu::barriers;
namespace bd = larp::gpu::barriers::detail;
namespace bs = larp::gpu::barriers::stats;

namespace {

struct FakeList {
  u64 number;
};
const gpu::list::HostList* as_list(const FakeList& f) { return reinterpret_cast<const gpu::list::HostList*>(&f); }

int g_ops = 0;
std::vector<std::string> g_lines;
void sink(std::string_view line) { g_lines.emplace_back(line); }

}  // namespace

TEST(barriers_diagnostics_off_keep_nothing) {
  const ba::BarriersHooks saved = ba::barriers_hooks();
  ba::BarriersHooks h = saved;
  h.host_list7 = nullptr;
  h.host_list_id = [](const gpu::list::HostList* l) { return reinterpret_cast<const FakeList*>(l)->number; };
  h.host_list_note_op = [](const gpu::list::HostList*, const std::function<std::string()>&) { g_ops += 1; };
  ba::set_barriers_hooks(h);
  bd::reset_diagnostics();
  bd::set_diagnostics(false);
  bd::set_line_sink(&sink);
  g_ops = 0;
  FakeList list{1};
  const bd::BufferRecord record{{0x1, 0x1}, {0x10, 0x80}, 0x1000, 0, ~u64{0}};
  const bd::Group group{bd::kGroupBuffer, 1, reinterpret_cast<const u8*>(&record)};
  (void)ba::title_groups(as_list(list), 1, reinterpret_cast<const u8*>(&group));
  ba::wait(as_list(list), gpu::list::Wait::CopyBefore);
  ba::recorded(as_list(list), bs::SITE_TITLE);
  CHECK(g_ops == 0);
  CHECK((ba::epochs(as_list(list)) == std::pair<u64, u64>{0, 0}));
  g_lines.clear();
  bs::report(1.0);
  CHECK(!g_lines.empty() && g_lines[0].starts_with("  title barriers per frame: 0.0 calls"));

  // On: an ops line and the marks; renumbered, the marks start anew.
  bd::set_diagnostics(true);
  (void)ba::title_groups(as_list(list), 1, reinterpret_cast<const u8*>(&group));
  CHECK(g_ops == 1);
  CHECK((ba::epochs(as_list(list)) == std::pair<u64, u64>{1, 0}));
  list.number = 2;
  CHECK((ba::epochs(as_list(list)) == std::pair<u64, u64>{0, 0}));

  bd::set_line_sink(nullptr);
  bd::set_diagnostics(std::nullopt);
  bd::reset_diagnostics();
  ba::set_barriers_hooks(saved);
}

TEST(barriers_diagnostics_names_and_uses) {
  CHECK(ba::text(ba::Global{{0, 0x1 | 0x4'0000}, {0, 0x8000'0000}}) == "sync NONE>ALL|0x40000 access COMMON>NO_ACCESS");
  CHECK(bd::layout_name(0xffff'ffff) == "UNDEFINED" && bd::layout_name(3) == "3");
  CHECK(bd::layout_holds(3) == 0x8 && bd::layout_holds(99) == 0);

  // A texture the list's own barrier left whole in UNORDERED_ACCESS (3): a
  // use as unordered access is held; one as a render target is not.
  bd::reset_diagnostics();
  bd::set_diagnostics(true);
  bd::set_line_sink(&sink);
  FakeList list{7};
  bd::Read read;
  read.told.emplace_back(0x5000, 3);
  bd::stated(as_list(list), read);
  ba::used(as_list(list), 0x5000, 0x8);
  ba::used(as_list(list), 0x5000, 0x4);
  g_lines.clear();
  bs::report(1.0);
  bool seen = false;
  for (const std::string& l : g_lines)
    if (l.starts_with("  uses of title textures"))
      seen = l.find("1.0 / 1.0 / 0.0 / 0.0 / 0.0 / 0.0 / 0.0 in all") != std::string::npos &&
             l.find("layout 3 for state 0x4 1.0") != std::string::npos;
  CHECK(seen);
  bd::set_line_sink(nullptr);
  bd::set_diagnostics(std::nullopt);
  bd::reset_diagnostics();
}
