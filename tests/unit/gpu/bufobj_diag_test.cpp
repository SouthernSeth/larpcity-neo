// bufobj.rs's diagnostics: what refdiff_gpu_bufobj_diag does not reach. Off
// (a release build's default) they keep nothing: no chain, no hash, no line;
// the check's hash is BLAKE3's first 8 bytes; the chains in words; an asker is
// its place, so the same call site asking twice is one row. The rest against
// the Rust is the refdiff's.
#include <string>
#include <vector>

#include "check.h"
#include "larp/gpu/bufobj.h"

using namespace larp;
namespace bo = larp::gpu::bufobj;

namespace {

std::vector<std::string> g_lines;
void sink(std::string_view line) { g_lines.emplace_back(line); }

int g_reads = 0;
bool read_zeros(usize, std::span<u8> into) {
  g_reads += 1;
  std::fill(into.begin(), into.end(), u8{0});
  return true;
}

void ask(usize address) { bo::missed(address, 4, bo::Miss::Unknown); }

}  // namespace

TEST(bufobj_diagnostics_off_keep_nothing) {
  bo::detail::reset();
  const bo::DiagHooks saved = bo::diag_hooks();
  bo::set_diag_hooks(
      {.title_chain = [] { return bo::Chain{0x1'4000'1000, 0, 0, 0, 0, 0}; }, .read_title = &read_zeros});
  bo::detail::set_line_sink(&sink);
  bo::detail::set_diagnostics(false);
  g_lines.clear();
  g_reads = 0;
  const bo::ObjectRef o = bo::Object::make(0x5000'0000, 0x100, 0, 0, bo::Heap::Coherent, false, false);
  CHECK(o->chain() == bo::Chain{});
  (void)bo::created(o);
  o->leave(bo::Leave::ReadLock);
  bo::report(1.0);
  CHECK(g_reads == 0);
  CHECK(g_lines.empty());

  // On: the chain is taken at the creation, the creation hashed, the leave
  // said once per reason and chain.
  bo::detail::set_diagnostics(true);
  const bo::ObjectRef p = bo::Object::make(0x5000'1000, 0x100, 0, 0, bo::Heap::Coherent, false, false);
  CHECK(p->chain()[0] == 0x1'4000'1000);
  (void)bo::created(p);
  CHECK(g_reads == 1);
  p->leave(bo::Leave::CopyDest);
  CHECK(g_lines.size() == 1);
  CHECK(g_lines[0].starts_with("buffer objects: an object left the class (a copy's destination)"));
  CHECK(g_lines[0].ends_with(" heap=Coherent used=false created_by=0x140001000"));
  CHECK(p->left_words() == "a copy's destination");

  bo::detail::set_line_sink(nullptr);
  bo::detail::set_diagnostics(std::nullopt);
  bo::set_diag_hooks(saved);
  bo::detail::reset();
}

TEST(bufobj_diagnostics_hash_chain_words_and_askers) {
  // BLAKE3 of nothing starts af1349b9f5f9a1a6.
  CHECK(bo::check::hash({}) == 0xa6a1'f9f5'b949'13afull);
  CHECK(bo::detail::chain_text(bo::Chain{0x1'4000'5000, 0x1'4000'6000, 0, 0, 0, 0}) == "0x140005000 < 0x140006000");
  CHECK(bo::detail::chain_text(bo::Chain{}).empty());

  bo::detail::reset();
  bo::detail::set_diagnostics(true);
  bo::detail::set_line_sink(&sink);
  g_lines.clear();
  ask(0x10);
  ask(0x20);  // the same asker and kind: not said again
  bo::missed(0x30, 4, bo::Miss::Unknown);
  CHECK(g_lines.size() == 2);
  CHECK(bo::detail::counts()[bo::detail::kMiss + 1] == 3);
  g_lines.clear();
  bo::report(1.0);
  bool rows = false;
  for (const std::string& l : g_lines)
    if (l.starts_with("  buffer objects, the miss count")) rows = l.find(" 0/2, ") != std::string::npos;
  CHECK(rows);
  bo::detail::set_line_sink(nullptr);
  bo::detail::set_diagnostics(std::nullopt);
  bo::detail::reset();
}
