// pieces.rs's diagnostics: what refdiff_gpu_pieces_diag does not reach. Off (a release build's default) nothing is
// counted, no line is said, no header is read and a bind marks no piece; on, the counts are taken by the report and
// its lines said, an asker's place is the caller's own (std::source_location as the Rust's Location), and a vertex
// copy bound then filled is counted once. The rest against the Rust is the refdiff's.
#include <algorithm>
#include <array>
#include <format>
#include <memory>
#include <optional>
#include <source_location>
#include <span>
#include <string>
#include <vector>

#include "check.h"
#include "larp/gpu/pieces.h"

using namespace larp;
namespace gp = larp::gpu::pieces;
namespace pc = larp::gpu::pieces::counts;

#define CK(...) CHECK((__VA_ARGS__))

namespace {

constexpr u64 kBase = 0x40'0000'0000ull;
constexpr usize kArena = 0x1000'0000;
std::vector<std::string> g_lines;
u32 g_header_reads = 0;
std::vector<u8> g_upload;

void install_stand_ins() {
  gp::PiecesCalls c;
  c.host_present = [] { return true; };
  c.uav_buffer = [](u64) -> gp::HostRef { return std::make_shared<int>(1); };
  c.upload_buffer = [](u64) -> std::optional<std::pair<gp::HostRef, u8*>> {
    return std::pair{gp::HostRef(std::make_shared<int>(2)), g_upload.data()};
  };
  c.in_arena = [](usize at, usize) { return at >= kArena && at < 2 * kArena; };
  c.read_title = [](const u8* src, std::span<u8>) {
    if (reinterpret_cast<usize>(src) < kArena) g_header_reads += 1;
    return true;
  };
  c.log = [](bool, const std::string& text) { g_lines.push_back(text); };
  gp::set_pieces_calls(c);
  gp::detail::reset_for_tests();
  gp::detail::reset_diagnostics();
  g_lines.clear();
  g_header_reads = 0;
  g_upload.assign(usize{1} << 20, 0);
  gp::open(static_cast<usize>(kBase), static_cast<usize>(2 * gp::kLarge));
  g_lines.clear();
}

bool all_zero(const std::array<u64, pc::kCounts>& c) {
  return std::all_of(c.begin(), c.end(), [](u64 n) { return n == 0; });
}

}  // namespace

TEST(pieces_diagnostics_off_keep_nothing) {
  const gp::PiecesCalls before = gp::pieces_calls();
  install_stand_ins();
  gp::detail::set_diagnostics(false);
  gp::classes(0x7000, 0x7001);
  const auto a = gp::make(0x5000, 0x7001, kArena, 0x400, 7);  // a vertex and constant bind: no line
  CK(a.has_value());
  (void)gp::make(0x5100, 0x7002, kArena, 0x400, 1);  // over the same bytes: no header read, no line
  (void)gp::readable(*a, 4, gp::Reader::Fill);
  gp::gpu_written(*a, 16);
  (void)gp::answer(*a);
  gp::arena_asked(kArena, std::source_location::current());
  gp::ours(kArena, 16, gp::Ours::TitleCopy);
  gp::header(*a - 32, *a);
  gp::copies_waited();
  gp::rects_gone();
  const std::vector<gp::CopyUp> copies = gp::take();
  gp::sent(copies);
  gp::report(1.0);
  CK(all_zero(gp::detail::frame_counts()));
  CK(g_lines.empty() && g_header_reads == 0);
  // The bind made with the diagnostics off marked nothing: its fill is not counted.
  gp::detail::set_diagnostics(true);
  gp::filled(kArena, 0x10);
  CK(gp::detail::frame_counts()[pc::kFilledBound] == 0 && gp::detail::frame_counts()[pc::kFills] == 2);
  gp::detail::set_diagnostics(std::nullopt);
  gp::detail::reset_for_tests();
  gp::detail::reset_diagnostics();
  gp::set_pieces_calls(before);
}

TEST(pieces_diagnostics_counted_and_reported) {
  const gp::PiecesCalls before = gp::pieces_calls();
  install_stand_ins();
  gp::detail::set_diagnostics(true);
  gp::classes(0x7000, 0x7001);
  const auto a = gp::make(0x5000, 0x7001, kArena, 0x400, 7);
  CK(a.has_value());
  CK(g_lines.size() == 1 && g_lines[0].ends_with("(said once; counted) bind=0x7 vtable=0x7001"));
  const auto b = gp::make(0x5100, 0x7009, kArena, 0x400, 1);  // the same bytes, another class
  CK(b.has_value());
  // The first object's +0x18 read (zeros here: its header changed), its +0x38 then not.
  CK(g_header_reads == 1);
  CK(g_lines.size() == 2 && g_lines[1].ends_with("(said once per class) vtable=0x7009 bind=0x1"));
  // A vertex copy bound then filled: counted once.
  (void)gp::answer(*a);
  gp::filled(kArena, 0x10);
  gp::filled(kArena, 0x10);
  const std::source_location here = std::source_location::current();
  gp::gpu_written(*a, 0x100, here);
  gp::gpu_written(*a, 0x100, here);
  gp::header(*a - 32, *a);  // the header before the piece: outside it
  gp::header(*a + 32, *a + 64);
  CK(!gp::alias_source(0x5200, 0x10).has_value());
  CK(gp::alias_source(0x5000, 0x800) == a);  // past the piece's 0x400
  gp::ours(kArena + 0x10, 4, gp::Ours::BottomOfPipe);
  gp::ours(kArena + 0x8000, 4, gp::Ours::BottomOfPipe);  // no piece there
  const auto c = gp::detail::frame_counts();
  CK(c[pc::kMade + 1] == 1 && c[pc::kMade + 2] == 1 && c[pc::kMadeBytes] == 0x800);
  CK(c[pc::kOverLive] == 1 && c[pc::kOverBytes] == 0x400 && c[pc::kVertexConstant] == 1);
  CK(c[pc::kFilledBound] == 1 && c[pc::kFills] == 4 && c[pc::kFillBytes] == 0x40);
  CK(c[pc::kWrites + 1] == 2 && c[pc::kWriteBytes] == 0x200 && c[pc::kHeaderOutside] == 1);
  CK(c[pc::kAliasNoPiece] == 1 && c[pc::kAliasPastEnd] == 1 && c[pc::kOurs] == 1);
  g_lines.clear();
  gp::report(2.0);
  CK(all_zero(gp::detail::frame_counts()));
  // Six lines, then the makings over a live piece's bytes since the start and the one named.
  CK(g_lines.size() == 8);
  const std::string asker = std::format("{}:{}:{} 1.0", here.file_name(), here.line(), here.column());
  CK(g_lines.size() > 3 && g_lines[3].find(asker) != std::string::npos);
  CK(g_lines.size() > 3 && g_lines[3].find("by bind 0x7 1.00") != std::string::npos);
  CK(g_lines.size() > 6 && g_lines[6].ends_with("as it was made 0, changed 1; over other bytes that meet them, as it "
                                                "was made 0, changed 0"));
  // Taken: the next report says the makings since the start again, and names none.
  g_lines.clear();
  gp::report(1.0);
  CK(g_lines.size() == 7);
  gp::detail::set_diagnostics(std::nullopt);
  gp::detail::reset_for_tests();
  gp::detail::reset_diagnostics();
  gp::set_pieces_calls(before);
}
