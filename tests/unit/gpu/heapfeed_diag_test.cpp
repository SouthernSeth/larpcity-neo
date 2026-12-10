// heapfeed.rs's diagnostics: what refdiff_gpu_heapfeed_diag does not reach.
// Off (a release build's default) the feed keeps no model, a flip checks
// nothing and the guards set nothing; Binding's hash read as the Rust reads
// it; the guards nested and dropped; more differing ranges than are followed
// at once; and the feed's reset. The rest against the Rust is the refdiff's.
#include <windows.h>
#include <d3d12.h>

#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "check.h"
#include "larp/gpu/heapfeed.h"
#include "larp/gpu/staging.h"

using namespace larp;
namespace hf = larp::gpu::heapfeed;
namespace hd = larp::gpu::heapfeed::detail;
namespace st = larp::gpu::staging;

namespace {

std::vector<std::string> g_lines;
void sink(std::string_view line) { g_lines.emplace_back(line); }
int g_passrec = 0;
std::vector<void*> g_blocks;

// Title memory is plain memory of the test's; upload memory too.
void plain() {
  st::StagingHooks staging;
  staging.host_finished = [] { return u64{0}; };
  staging.host_upload_buffer = [](u64 bytes, ID3D12Resource** buffer, u8** data) {
    *buffer = nullptr;
    *data = static_cast<u8*>(std::malloc(bytes));
    g_blocks.push_back(*data);
    return *data != nullptr;
  };
  st::set_staging_hooks(staging);
  hf::HeapfeedHooks hooks;
  hooks.titleviews_shown = [](usize, usize) { return true; };
  hooks.safecopy_copy_known = [](const u8* src, u8* dst, usize len) {
    std::memcpy(dst, src, len);
    return true;
  };
  hooks.passrec_flip = [] { ++g_passrec; };
  hooks.frame_current = [] { return u64{9}; };
  hf::set_heapfeed_hooks(hooks);
  hd::reset();
  hd::set_line_sink(&sink);
  g_lines.clear();
  g_passrec = 0;
}

void done() {
  hd::reset();
  for (void* block : g_blocks) std::free(block);
  g_blocks.clear();
  hd::set_diagnostics(std::nullopt);
  hd::set_heap_check(std::nullopt);
  hd::set_line_sink(nullptr);
  hf::set_heapfeed_hooks({});
  st::set_staging_hooks({});
}

bool any_line(std::string_view part) {
  for (const std::string& line : g_lines)
    if (line.find(part) != std::string::npos) return true;
  return false;
}

}  // namespace

TEST(gpu_heapfeed_diag_off_keeps_nothing) {
  plain();
  hd::set_diagnostics(false);
  hd::set_heap_check(true);
  CHECK(!hf::diagnostics() && !hf::check_on());
  std::vector<u8> title(0x4000, 0x11);
  const usize start = reinterpret_cast<usize>(title.data());
  hf::hooked();
  hf::transient_pool(start, start + 0x100);
  REQUIRE(hf::fill(std::make_shared<const int>(1), start, title.size(), nullptr));
  // No check's line at the fill, the release's own line alone.
  CHECK(g_lines.size() == 1 && !any_line("LARP_HEAP_CHECK"));
  title[0x2000] = 0x22;
  {
    const hf::Binding b = hf::Binding::stage("pixel", "0123456789abcdef");
    const hf::Submitting s = hf::Submitting::to(1);
    const hf::Released r = hf::Released::part();
    hf::Reads reads;
    reads.note(start + 0x2000, 16, hf::Asked{"root CBV", false, 16});
    reads.check();
  }
  hf::flipped();
  hf::report(1.0);
  // Nothing compared, no flip counted, nothing passed on, no line.
  CHECK(g_lines.size() == 1 && g_passrec == 0 && hd::flips() == 0);
  CHECK((hd::checked() == std::array<u64, 4>{}) && hd::followed() == 0 && hd::readers() == 0);
  done();
}

TEST(gpu_heapfeed_diag_hash_and_words) {
  CHECK(hd::hash_prefix("0123456789abcdef") == 0x0123'4567'89ab'cdefull);
  CHECK(hd::hash_prefix("0123456789ABCDEF99") == 0x0123'4567'89ab'cdefull);
  // Rust's from_str_radix takes a leading '+', not a '-'.
  CHECK(hd::hash_prefix("+123456789abcdefx") == 0x1234'5678'9abc'defull);
  CHECK(hd::hash_prefix("-123456789abcdef") == 0);
  CHECK(hd::hash_prefix("+") == 0 && hd::hash_prefix("0123") == 0 && hd::hash_prefix("") == 0);
  CHECK(hd::hash_prefix("0123456789abcdeg") == 0);
  // 16 inside a character: hash.get(..16) is none.
  CHECK(hd::hash_prefix("0123456789abcde\xc3\xa9") == 0);
  CHECK(hd::hash_prefix("0123456789abcdef\xc3\xa9") == 0x0123'4567'89ab'cdefull);
  CHECK(hd::program_words(std::nullopt) == "no program (a bind outside a stage's roots and tables)");
  CHECK(hd::program_words(hf::Program{"compute", 0xab}) == "compute 00000000000000ab");
  CHECK(hf::words(hf::Event::TransientRetired) == "a retired transient page at an enqueue");
  CHECK(hf::words(hf::Event::Layer) == "a write of ours");
}

TEST(gpu_heapfeed_diag_guards_nest_and_restore) {
  plain();
  hd::set_diagnostics(true);
  hd::set_heap_check(true);
  std::vector<u8> title(0x4000, 0x11);
  const usize start = reinterpret_cast<usize>(title.data());
  hf::hooked();
  REQUIRE(hf::fill(std::make_shared<const int>(1), start, title.size(), nullptr));
  CHECK(any_line("LARP_HEAP_CHECK=1"));
  hf::Reads reads;
  {
    const hf::Binding outer = hf::Binding::stage("vertex", "00000000000000aa");
    {
      const hf::Binding inner = hf::Binding::stage("pixel", "00000000000000bb");
      reads.note(start + 0x100, 16, hf::Asked{"root CBV", false, 32});
    }
    reads.note(start + 0x200, 16, hf::Asked{"table SRV", false, 16});
  }
  reads.note(start + 0x300, 16, hf::Asked{"index buffer", false, 16});
  // Left out: of what the card writes, with no size, too wide; the same range
  // twice is its first asker's; nothing at length 0.
  reads.note(start + 0x400, 16, hf::Asked{"root UAV", true, 16});
  reads.note(start + 0x400, 16, hf::Asked{"root SRV without a size", false, std::nullopt});
  reads.note(start, hd::kWidest + 1, hf::Asked{"table SRV", false, hd::kWidest + 1});
  reads.note(start + 0x100, 16, hf::Asked{"table CBV", false, 16});
  reads.note(start + 0x500, 16, hf::Asked{"table CBV", false, 0});
  CHECK(reads.noted() == 3);
  const auto r = hd::reads();
  CHECK(r[hd::kReadsKind] == 1 && r[hd::kReadsNoSize] == 1 && r[hd::kReadsWide] == 1);
  title[0x100] = 0x33;
  title[0x200] = 0x33;
  title[0x300] = 0x33;
  {
    const hf::Submitting s = hf::Submitting::to(0);
    {
      const hf::Submitting t = hf::Submitting::to(1);
      const hf::Released p = hf::Released::part();
      {
        const hf::Released q = hf::Released::part();
      }
      reads.check();
    }
  }
  CHECK(reads.noted() == 0 && hd::followed() == 3 && hd::readers() == 3);
  CHECK(
      any_line("to the compute queue, a part held behind a wait and released, 0 flips after its binds were recorded"));
  CHECK(any_line("(frame 9, submission "));
  CHECK(any_line("in elsewhere in the heap that a root CBV of pixel 00000000000000bb reads"));
  CHECK(any_line("that a table SRV of vertex 00000000000000aa reads"));
  CHECK(any_line("that a index buffer of no program (a bind outside a stage's roots and tables) reads"));
  // Dropped, the guards are as before: no queue, not held.
  reads.note(start + 0x100, 16, hf::Asked{"root CBV", false, 32});
  g_lines.clear();
  reads.check();
  // Said once: the same range again is counted, not said.
  CHECK(g_lines.empty() && hd::readers() == 4);
  // The flips: the ranges settled by the third, none stated.
  hf::flipped();
  hf::flipped();
  CHECK(hd::followed() == 4);
  hf::flipped();
  CHECK(hd::followed() == 0 && g_passrec == 3 && hd::flips() == 3);
  CHECK(any_line(
      "0 of its first 1 runs of differing bytes (of 1) stated by the flip 3 after the submission: +0x0 (1 bytes): "
      "not stated"));
  done();
}

TEST(gpu_heapfeed_diag_more_ranges_than_are_followed) {
  plain();
  hd::set_diagnostics(true);
  hd::set_heap_check(true);
  const usize n = hd::kFollowMost + 3;
  std::vector<u8> title(n * 16, 0x11);
  const usize start = reinterpret_cast<usize>(title.data());
  hf::hooked();
  REQUIRE(hf::fill(std::make_shared<const int>(1), start, title.size(), nullptr));
  hf::Reads reads;
  for (usize i = 0; i < n; ++i) {
    reads.note(start + i * 16, 8, hf::Asked{"root CBV", false, 8});
    title[i * 16] = 0x44;
  }
  reads.check();
  CHECK(hd::followed() == hd::kFollowMost && hd::readers() == 1);
  // An announcement states the first range's run, with the bytes it had.
  hf::written(start, 8, hf::Event::Material);
  g_lines.clear();
  hf::report(2.0);
  REQUIRE(g_lines.size() == 3);
  CHECK(
      g_lines[1].find("[a root CBV of no program (a bind outside a stage's roots and tables) in elsewhere in the heap, "
                      "unknown queue: 4099 (4099 bytes)]; said in full since the start 8") != std::string::npos);
  CHECK(g_lines[2].ends_with("[]; 3 differing ranges not followed"));
  g_lines.clear();
  hf::flipped();
  hf::flipped();
  hf::flipped();
  CHECK(hd::followed() == 0);
  hf::report(1.0);
  REQUIRE(!g_lines.empty());
  // (Whether the first range's flight had landed is the host's numbers'.)
  CHECK(g_lines.back().find("[elsewhere in the heap, lists submitted in the frame they were recorded in: before their "
                            "flights landed ") != std::string::npos);
  CHECK(g_lines.back().find(", by flip 3 0/0, not stated 4095]; 0 differing ranges not followed") != std::string::npos);
  CHECK(g_lines.back().find("landed 1/0, after") != std::string::npos ||
        g_lines.back().find("next flip 1/0, by") != std::string::npos);
  // The feed's reset lets the check's state go.
  hd::reset();
  CHECK(hd::flips() == 0 && hd::followed() == 0 && hd::readers() == 0 && (hd::reads() == std::array<u64, 10>{}));
  done();
}
