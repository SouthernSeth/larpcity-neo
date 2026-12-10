// finals.rs's and streamed.rs's diagnostics: what refdiff_gpu_finals_diag does
// not reach. Off (a release build's default) nothing is counted, no check
// state is made and no title byte is read; the check off, no checksum is
// taken; the regions' reads say who reads (regions::why) and are counted inside
// final ranges by it (regions::read_any), the tag good for one read. The rest
// against the Rust is the refdiff's.
#include <algorithm>
#include <string>
#include <vector>

#include "check.h"
#include "larp/gpu/finals.h"
#include "larp/gpu/regions.h"

using namespace larp;
namespace fi = larp::gpu::finals;
namespace rg = larp::gpu::regions;
using fi::Class;

namespace {

int g_reads = 0;
bool read_none(usize, std::span<u8>) {
  g_reads += 1;
  return false;
}

}  // namespace

TEST(finals_diagnostics_off_count_nothing) {
  constexpr usize kAt = usize{0x7a20} << 32;
  fi::detail::reset_diagnostics();
  fi::set_finals_diag_hooks({.read_into = &read_none});
  fi::detail::set_diagnostics(false);
  fi::detail::set_check(Class::WcHeap, true);
  g_reads = 0;
  (void)fi::make(Class::WcHeap, kAt, kAt + 0x1000, kAt, "a test");
  fi::Held held;
  (void)fi::refresh(held, kAt, kAt + 0x1000, fi::Path::Refresh, [](usize a, usize b) { return b - a; });
  fi::view_bound(kAt, 0x10);
  fi::end(kAt, kAt + 0x1000, fi::Ended::LockOpened);
  CHECK(g_reads == 0);
  CHECK((fi::counts::now(Class::WcHeap) == std::pair<u64, u64>{0, 0}));
  const auto counts = fi::counts::take(Class::WcHeap);
  CHECK(std::all_of(counts.begin(), counts.end(), [](u64 v) { return v == 0; }));

  // On with the check off: counted, but no checksum taken.
  fi::detail::set_diagnostics(true);
  fi::detail::set_check(Class::WcHeap, false);
  (void)fi::make(Class::WcHeap, kAt, kAt + 0x1000, kAt, "a test");
  (void)fi::refresh(held, kAt, kAt + 0x1000, fi::Path::Refresh, [](usize a, usize b) { return b - a; });
  CHECK(g_reads == 0);
  CHECK((fi::counts::now(Class::WcHeap) == std::pair<u64, u64>{1, 0x1000}));
  const auto on = fi::counts::take(Class::WcHeap);
  CHECK(on[fi::counts::MADE] == 1 && on[fi::counts::UPLOADS] == 1 && on[fi::counts::UPLOAD_BYTES] == 0x1000);
  fi::end(kAt, kAt + 0x1000, fi::Ended::Written);
  CHECK(fi::counts::take(Class::WcHeap)[fi::counts::ENDED + static_cast<usize>(fi::Ended::Written)] == 1);

  fi::set_finals_diag_hooks({});
  fi::detail::set_check(Class::WcHeap, std::nullopt);
  fi::detail::set_diagnostics(std::nullopt);
  fi::detail::reset_diagnostics();
}

TEST(finals_diagnostics_regions_reads_say_who_reads) {
  constexpr usize kAt = usize{0x7a30} << 32;
  fi::detail::reset_diagnostics();
  fi::detail::set_diagnostics(true);
  (void)fi::make(Class::Streamed, kAt + 0x100, kAt + 0x300, kAt, "a test");
  // A root view by size, then a final range's one copy, then nothing said.
  rg::why(kAt, kAt + 0x400, rg::Why::BySize);
  rg::read_any(kAt, 0x400);
  rg::why(kAt + 0x100, kAt + 0x200, rg::Why::Final);
  rg::read_any(kAt + 0x100, 0x100);
  rg::read_any(kAt + 0x200, 0x80);
  const auto c = fi::counts::take(Class::Streamed);
  CHECK(c[fi::counts::READ_INSIDE + static_cast<usize>(fi::Reader::BySize)] == 0x200);
  CHECK(c[fi::counts::READ_INSIDE + static_cast<usize>(fi::Reader::Once)] == 0x100);
  CHECK(c[fi::counts::READ_INSIDE + static_cast<usize>(fi::Reader::Other)] == 0x80);
  // Root views bound with a size: inside one range, partly, in none.
  fi::view_bound(kAt + 0x100, 0x10);
  fi::view_bound(kAt + 0x2f0, 0x20);
  fi::view_bound(kAt + 0x1000, 0x10);
  const auto v = fi::counts::take(Class::Streamed);
  CHECK(v[fi::counts::VIEWS_INSIDE] == 1 && v[fi::counts::VIEWS_PARTLY] == 1 && v[fi::counts::VIEWS_OUTSIDE] == 1);
  fi::end(kAt, kAt + 0x1000, fi::Ended::Released);
  fi::detail::set_diagnostics(std::nullopt);
  fi::detail::reset_diagnostics();
}
