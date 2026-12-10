// bufobj/seen.rs and rings.rs: what refdiff_gpu_seen does not reach. The
// title thread's flags read from a static TLS block (here this program's own:
// a thread_local byte, found as the ring functions find the title's), and the
// 4,096 page rows of misses inside no creation. The rest against the Rust is
// the refdiff's.
#include "larp/gpu/bufobj_seen.h"

#include <intrin.h>

#include <string>
#include <vector>

#include "check.h"

extern "C" unsigned long _tls_index;  // this program's slot of the TLS array (the CRT's)

using namespace larp;
namespace sn = larp::gpu::bufobj::seen;
namespace rg = larp::gpu::bufobj::rings;

namespace {

thread_local u8 t_flags = 0;
u32 g_live = 7;
u32 g_snapshot = 7;
const u32* g_snapshot_at = &g_snapshot;
u64 g_ring[8] = {};

std::vector<std::string> g_lines;
void sink(std::string_view line) { g_lines.emplace_back(line); }

}  // namespace

TEST(bufobj_rings_read_the_thread_flags_from_its_static_tls_block) {
  sn::detail::set_line_sink(&sink);
  rg::detail::reset_watch();
  const auto array = static_cast<usize>(__readgsqword(0x58));
  const usize block = reinterpret_cast<const usize*>(array)[_tls_index];
  rg::watch({.tls_index = static_cast<u32>(_tls_index),
             .flags_at = reinterpret_cast<usize>(&t_flags) - block,
             .flags_mask = 6,
             .live_counter = reinterpret_cast<usize>(&g_live),
             .snapshot_counter = reinterpret_cast<usize>(&g_snapshot_at)});
  t_flags = 0x5;  // & 6: 4
  g_lines.clear();
  rg::opened(0x123, reinterpret_cast<usize>(g_ring), 0, {0x5000, 0x6000, 0}, 2, (u64{3} << 32) | 9);
  REQUIRE(g_lines.size() == 1);
  CHECK(g_lines[0].find("thread=flags 0x4 live=7 snapshot=7 ring_counter=9 (advanced at frame 3)") !=
        std::string::npos);
  g_ring[4] = (u64{5} << 32) | 11;  // ring + 0x20
  const gpu::bufobj::Object member(0x5000, 0x100, 0, 0, gpu::bufobj::Heap::WcHeap, false, false);
  rg::used(member, 0x50f0, 0x20, 0x10, "vertex buffer");
  REQUIRE(g_lines.size() == 2);
  CHECK(g_lines[1].find("member=0 opened_thread=flags 0x4") != std::string::npos);
  CHECK(g_lines[1].find("ring_counter=11 (advanced at frame 5) address=0x50f0 asked=32 kept=16") != std::string::npos);
  CHECK(g_lines[1].find("offset=240 past_end=true") != std::string::npos);
  g_lines.clear();
  rg::report();
  REQUIRE(g_lines.size() == 1);
  CHECK(g_lines[0].find("title+0x123 flags 0x4 live == snapshot 1") != std::string::npos);
  rg::detail::reset_watch();
  sn::detail::set_line_sink(nullptr);
}

// Misses inside no creation are named by 4,096 page rows; the asks past them
// are counted only.
TEST(bufobj_seen_misses_past_the_page_rows_are_counted) {
  sn::detail::set_line_sink(&sink);
  for (usize page = 0; page < 4100; ++page)
    sn::missed(0x7000'0000'0000 + page * 0x10000, 0x7000'0000'0000 + page * 0x10000 + 8);
  g_lines.clear();
  sn::report();
  REQUIRE(g_lines.size() == 3);
  CHECK(g_lines[1].find("4096 inside none (4 more past 4096 page rows, not named)") != std::string::npos);
  sn::detail::set_line_sink(nullptr);
}
