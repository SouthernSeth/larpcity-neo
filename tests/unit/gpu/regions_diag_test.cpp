// regions.rs's diagnostics: what refdiff_gpu_regions_diag does not reach.
// Off (a release build's default) `log_pool` says nothing and asks nothing;
// with no hooks it counts no copies and names a kind of texture by its
// number; a dump line takes the page its resource starts in, and runs that
// come back to a number; a reservation of no bytes has no pages; and
// `detail::reset` forgets the hle layer's way to ask. The rest against the
// Rust is the refdiff's.
#include <array>
#include <optional>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

#include "check.h"
#include "larp/gpu/regions.h"

using namespace larp;
namespace rg = larp::gpu::regions;
namespace rd = larp::gpu::regions::detail;

namespace {

constexpr usize kB = 0x1'0000'0000;
constexpr usize kPage = 0x1'0000;

std::vector<std::string> g_lines;
void sink(std::string_view line) { g_lines.emplace_back(line); }

int g_asks = 0;
bool g_hold = false;
// Four pages: names 5, 6, 7, 5 (the dump's 0, 1, 2, 0).
bool mapped(usize from, usize to, std::vector<rg::MappedPage>& out) {
  g_asks += 1;
  if (g_hold) return false;
  const std::array<usize, 4> names = {5, 6, 7, 5};
  for (usize i = 0; i < names.size(); ++i)
    if (from <= kB + i * kPage && kB + i * kPage < to) out.push_back({kB + i * kPage, {0, names[i]}});
  return true;
}

int g_owned_in = 0;
std::vector<rg::OwnedCopy> owned_in(u64, u64) {
  g_owned_in += 1;
  return {{kB + 0x100, 0x10, false}, {kB + 0x3'0000, 0x1'0000, true}};
}

void start(bool diagnostics) {
  rd::reset();
  rd::set_diagnostics(diagnostics);
  rd::set_pool_dump(false);
  rd::set_line_sink(&sink);
  rg::set_regions_hooks({});
  g_lines.clear();
  g_asks = 0;
  g_owned_in = 0;
  g_hold = false;
}

void finish() {
  rd::reset();
  rd::set_diagnostics(std::nullopt);
  rd::set_pool_dump(std::nullopt);
  rd::set_line_sink(nullptr);
  rg::set_regions_hooks({});
}

constexpr std::string_view kKnown =
    "address pages mapped 4 (0.2 MiB) of 4; distinct physical pages under them 3 (0.2 MiB); address pages whose "
    "physical page another address page of the pool shows too 2, the most address pages one physical page shows at 2; "
    "distinct physical pages any of whose address pages lies under a buffer's host copy 1 (0.1 MiB), a texture's 1 "
    "(0.1 MiB), either 2 (0.1 MiB), a window's 1 (0.1 MiB), none of these at any address 1 (0.1 MiB); address pages "
    "under a buffer's host copy 1, a texture's 1, a window's 1, none 1";

}  // namespace

TEST(gpu_regions_diag_off_keeps_nothing) {
  start(false);
  rg::reserved(kB, 4 * kPage, 0x2040'2000, 0x23, 0x2404, false);
  rg::mapped_pages_from(&mapped);
  rg::set_regions_hooks({.owned_copies = nullptr, .owned_in = owned_in, .texture_kind = nullptr});
  const std::vector<std::tuple<usize, usize, u64>> textures = {{kB, kB + 0x10, 1}};
  rg::log_pool(textures, {});
  CHECK(g_lines.empty());
  CHECK(g_asks == 0);
  CHECK(g_owned_in == 0);
  finish();
}

TEST(gpu_regions_diag_no_pool_no_way_to_ask) {
  start(true);
  rg::log_pool({}, {});
  CHECK(g_lines.size() == 1 && g_lines[0] == "memory of the alias pool: no reservation of it alive");
  g_lines.clear();
  // No hooks: no copies counted.
  rg::reserved(kB, 4 * kPage, 0x2040'2000, 0x23, 0x2404, true);
  rg::log_pool({}, {});
  CHECK(g_lines.size() == 1);
  CHECK(g_lines[0] ==
        "memory of the alias pool: reserved 0x100000000+0x40000 (0.2 MiB); host copies of buffers in it 0 0.0 MiB, of "
        "windows outside buffers 0 0.0 MiB, of textures 0 0.0 MiB (0.0 MiB of title memory); physical pages not "
        "known: larp_hle gave no way to ask");
  // `reset` forgets the way to ask.
  rg::mapped_pages_from(&mapped);
  CHECK(rd::mapped_pages() == &mapped);
  CHECK(rg::pool_pages(kB, kB + 4 * kPage).has_value());
  rd::reset();
  CHECK(rd::mapped_pages() == nullptr);
  CHECK(!rg::pool_pages(kB, kB + 4 * kPage).has_value());
  finish();
}

TEST(gpu_regions_diag_pool_line_and_dump) {
  start(true);
  rg::reserved(kB, 4 * kPage, 0x2040'2000, 0x23, 0x2404, false);
  rg::mapped_pages_from(&mapped);
  rg::set_regions_hooks({.owned_copies = nullptr, .owned_in = owned_in, .texture_kind = nullptr});
  const std::vector<std::tuple<usize, usize, u64>> textures = {{kB + kPage, kB + kPage + 0x10, 0x2'0000}};
  const std::vector<std::tuple<usize, usize, u64, usize>> all = {
      {kB + 0x8000, kB + 0x2'8000, 0, 1}, {kB, kB + 4 * kPage, 1, 0}, {kB + 0x3'0000, kB + 0x3'0000, 7, 9}};
  const std::string line =
      "memory of the alias pool: reserved 0x100000000+0x40000 (0.2 MiB); host copies of buffers in it 1 0.1 MiB, of "
      "windows outside buffers 1 0.1 MiB, of textures 1 0.1 MiB (0.0 MiB of title memory); " +
      std::string(kKnown);
  rg::log_pool(textures, all);
  CHECK(g_lines.size() == 1 && g_lines[0] == line);
  CHECK(g_asks == 1 && g_owned_in == 1);

  // Dumped: the page a resource starts in counts, runs come back to 0, a
  // resource of no bytes has no pages; kinds without the hook by number.
  g_lines.clear();
  rd::set_pool_dump(true);
  rg::log_pool(textures, all);
  const std::vector<std::string> dumped = {
      "alias pool dump: begins, 3 physical pages, 3 textures, 1 buffers",
      "alias pool dump: kind 1 at 0x100008000 title bytes 131072 host bytes 0 pages 0-2",
      "alias pool dump: kind 0 at 0x100000000 title bytes 262144 host bytes 1 pages 0-2,0",
      "alias pool dump: kind 9 at 0x100030000 title bytes 0 host bytes 7 pages ",
      "alias pool dump: buffer at 0x100000100 title bytes 16 host bytes 65536 pages 0",
      "alias pool dump: ends",
      line,
  };
  CHECK(g_lines == dumped);

  // A mapping call held the table: no dump, no counts.
  g_lines.clear();
  g_hold = true;
  rg::log_pool(textures, all);
  CHECK(g_lines.size() == 1);
  CHECK(
      g_lines[0].ends_with("(0.0 MiB of title memory); physical pages not known this time: a mapping call held "
                           "their table"));
  finish();
}
