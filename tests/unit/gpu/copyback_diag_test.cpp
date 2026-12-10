// copyback's diagnostics (copyback.h: the check, judge_read, the readback objects' check and compares, the
// reports): what the refdiff (gpu-copyback-diag) does not reach. The diagnostics off keep nothing; the query's views
// are at most three; a water slot the title reads as zeros is judged not; a compare asked of an object with no card
// copy is skipped; a difference is said once per object; the frame lines with nothing live.
#include <array>
#include <cstring>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "check.h"
#include "larp/gpu/copyback.h"
#include "larp/gpu/shadow_copy.h"

using namespace larp;
namespace cb = larp::gpu::copyback;
namespace rbs = larp::gpu::copyback::readbacks;

#define CK(...) CHECK((__VA_ARGS__))

namespace {

u8 g_byte = 7;
u64 g_frame = 5;
std::vector<std::string> g_lines;

// buffers.rs's count of reads at an address of no buffer; copyback.rs's water counts.
constexpr usize kNoBuffer = 66;
constexpr usize kWaterA = 7;
constexpr usize kWaterB = 8;
constexpr usize kUnwritten = 9;
// readbacks.rs's check counts.
constexpr usize kCReads = 33;
constexpr usize kCEqual = 34;
constexpr usize kCDifferent = 35;
constexpr usize kVerifySkipped = 40;

// The three tables with stand-ins that keep the lines; put back by the destructor.
struct Tables {
  cb::CopybackCalls k = cb::copyback_calls();
  rbs::ReadbacksCalls rb = rbs::readbacks_calls();
  cb::CopiesCalls c = cb::copies_calls();

  Tables() {
    g_lines.clear();
    cb::CopybackCalls k2;
    k2.frame_current = [] { return g_frame; };
    k2.debug = [](std::string_view t) { g_lines.emplace_back(t); };
    k2.warn = [](std::string_view t) { g_lines.emplace_back(t); };
    cb::set_copyback_calls(k2);
    rbs::ReadbacksCalls rb2;
    rb2.read_title = [](usize, std::span<u8> into) {
      for (u8& b : into) b = g_byte;
      return true;
    };
    rb2.frame_current = [] { return g_frame; };
    rb2.read_back_buffer = [](u64) -> ID3D12Resource* { return nullptr; };
    rb2.readback_written = [](u64) { return false; };
    rb2.debug = [](std::string_view t) { g_lines.emplace_back(t); };
    rb2.warn = [](std::string_view t) { g_lines.emplace_back(t); };
    rbs::set_readbacks_calls(rb2);
    cb::CopiesCalls c2;
    c2.debug = [](std::string_view t) { g_lines.emplace_back(t); };
    c2.warn = [](std::string_view t) { g_lines.emplace_back(t); };
    cb::set_copies_calls(c2);
    cb::detail::reset_buffers();
    rbs::detail::reset_readbacks();
  }
  ~Tables() {
    rbs::detail::reset_readbacks();
    cb::detail::reset_buffers();
    cb::detail::set_diagnostics(std::nullopt);
    cb::set_copies_calls(c);
    rbs::set_readbacks_calls(rb);
    cb::set_copyback_calls(k);
  }
};

}  // namespace

TEST(gpu_copyback_diag_off_keeps_nothing) {
  Tables t;
  cb::detail::set_diagnostics(false);
  CK(!cb::diagnostics());
  const u64 nobuf = cb::ever(kNoBuffer), a = cb::map_ever(kWaterA), b = cb::map_ever(kWaterB);
  cb::judge_read(0x1234'5600);
  cb::check::read_buffer(0x1234'5600);
  const std::array<usize, 2> cpus{0x1234'5600, 0x1234'5700};
  cb::check::read_water(cb::check::WaterSet::A, cpus, std::nullopt);
  cb::check::read_water(cb::check::WaterSet::B, cpus, true);
  CK(cb::ever(kNoBuffer) == nobuf && cb::map_ever(kWaterA) == a && cb::map_ever(kWaterB) == b);
  // A read lock is counted by what it found, the check not.
  const u64 reads = rbs::ever(kCReads), never = rbs::ever(24);
  rbs::created(0x2000, 0x40, false);
  const auto rb = rbs::at(0x2000);
  CK(rb != nullptr);
  rbs::copy_made(*rb, std::make_shared<gpu::shadow::Shadow>());
  rbs::locked(*rb, true);
  CK(rbs::ever(24) == never + 1 && rbs::ever(kCReads) == reads);
  CK(rb->reads[3].load() == 0 && rb->checked.load() == 0 && !rb->verify && rb->copy.expired());
  g_lines.clear();
  cb::report(1.0);
  cb::report_buffers(1.0);
  rbs::report(1.0);
  CK(g_lines.empty());
  cb::detail::set_diagnostics(true);
  CK(cb::diagnostics());
}

TEST(gpu_copyback_diag_views_and_water) {
  Tables t;
  cb::detail::set_diagnostics(true);
  // The title's query object: the views' count at +12, their addresses at +24 and +120, 32 bytes apart.
  std::array<u8, 256> query{};
  const u32 count = 7;  // at most three judged
  std::memcpy(query.data() + 12, &count, 4);
  for (usize k = 0; k < 4; ++k) {
    const usize a1 = 0x1234'0000 + k, a2 = k == 1 ? 0 : 0x1235'0000 + k;  // 0: a view with no address, not judged
    std::memcpy(query.data() + 24 + 32 * k, &a1, 8);
    std::memcpy(query.data() + 120 + 32 * k, &a2, 8);
  }
  u64 nobuf = cb::ever(kNoBuffer);
  cb::check::read_views(reinterpret_cast<usize>(query.data()));
  CK(cb::ever(kNoBuffer) == nobuf + 5);
  nobuf = cb::ever(kNoBuffer);
  cb::check::read_views(0);
  cb::check::read_buffer(0);
  CK(cb::ever(kNoBuffer) == nobuf);
  const u64 a = cb::map_ever(kWaterA), b = cb::map_ever(kWaterB), unwritten = cb::map_ever(kUnwritten);
  const std::array<usize, 2> cpus{0x1234'5600, 0x1234'5700};
  cb::check::read_water(cb::check::WaterSet::B, cpus, false);  // zeros by the title's rule: not judged
  CK(cb::map_ever(kWaterB) == b + 1 && cb::map_ever(kUnwritten) == unwritten + 1 && cb::ever(kNoBuffer) == nobuf);
  cb::check::read_water(cb::check::WaterSet::A, cpus, std::nullopt);
  CK(cb::map_ever(kWaterA) == a + 1 && cb::ever(kNoBuffer) == nobuf + 2);
}

TEST(gpu_copyback_diag_readback_check) {
  Tables t;
  cb::detail::set_diagnostics(true);
  g_byte = 7;
  g_frame = 5;
  rbs::created(0x3000, 0x40, true);
  const auto rb = rbs::at(0x3000);
  CK(rb != nullptr && rb->coherent);
  const u64 reads = rbs::ever(kCReads), equal = rbs::ever(kCEqual), different = rbs::ever(kCDifferent);
  rbs::locked(*rb, true);  // as the creation left it; nothing in the air: a compare is asked
  rbs::locked(*rb, true);  // once a frame
  CK(rbs::ever(kCReads) == reads + 1 && rbs::ever(kCEqual) == equal + 1 && rb->reads[3].load() == 2);
  CK(rb->verify.has_value() && rb->verified.load() == g_frame + 1);
  // No card copy (copy_made never said): the compare is skipped at the next submission's copies.
  const u64 skipped = rbs::ever(kVerifySkipped);
  const std::vector<rbs::Copy> none = rbs::copies({}, 1);
  CK(none.empty() && rbs::ever(kVerifySkipped) == skipped + 1 && !rb->verify);
  // A difference is said once per object.
  g_byte = 9;
  g_lines.clear();
  g_frame = 6;
  rbs::locked(*rb, true);
  g_frame = 7;
  rbs::locked(*rb, true);
  CK(rbs::ever(kCDifferent) == different + 2 && g_lines.size() == 1);
  CK(g_lines.size() == 1 && g_lines[0] ==
                                "readback objects checked: title memory at a read lock differs from what the "
                                "layer last left there (said once per object) start=0x3000 len=64");
  // The next compare waits VERIFY_EVERY (8) frames from the last.
  CK(!rb->verify);
  g_frame = 5 + 8;
  rbs::locked(*rb, true);
  CK(rb->verify.has_value());
}

TEST(gpu_copyback_diag_report_lines) {
  Tables t;
  cb::detail::set_diagnostics(true);
  rbs::created(0x4000, 0x80, false);
  rbs::created(0x5000, 0x80, false);
  rbs::created(0x6000, 0x20, true);
  g_lines.clear();
  cb::report(2.0);
  // copyback.rs's first line, buffers' three, readbacks' two, a line per heap and size (two), readbacks' check
  // line, copyback.rs's water line.
  CK(g_lines.size() == 10);
  CK(g_lines.size() == 10 && g_lines[0].starts_with("  texture Maps per frame: ") &&
     g_lines[6] ==
         "  readback objects of 128 B in the write-combined heap: 2 now; since their making copies sent 0, "
         "landed 0; read locks 0 (every copy landed 0, a newer copy in the air 0, a copy in the air and none "
         "landed 0, never written 0); CPU writes found at a lock's close 0" &&
     g_lines[7].starts_with("  readback objects of 32 B in the coherent heap: 1 now") &&
     g_lines[9].starts_with("  copies back checked, the CPU water query's samplers per frame: "));
}
