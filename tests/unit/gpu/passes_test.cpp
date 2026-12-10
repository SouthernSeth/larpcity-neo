// passes.rs: the path refdiff_gpu_passes does not take. A host list whose
// newest interface (ID3D12GraphicsCommandList7) is another object is not
// watched, its table is left as it is, and no later list is watched either.
// (A table is watched once per process: this is the only test of `watch` in
// larp_unit. The counting against the Rust is the refdiff's.)
#include "larp/gpu/passes.h"

#include <d3d12.h>
#include <windows.h>

#include <string>
#include <vector>

#include "check.h"

using namespace larp;
namespace ps = larp::gpu::passes;

namespace {

struct Fake {
  void* const* vtbl;
};

Fake g_newest{nullptr};

// QueryInterface gives another object: the list's newest interface is not it.
HRESULT STDMETHODCALLTYPE qi_other(void*, REFIID, void** out) {
  *out = &g_newest;
  return S_OK;
}
ULONG STDMETHODCALLTYPE one(void*) { return 1; }
long STDMETHODCALLTYPE nop() { return 0; }

std::vector<std::string> g_lines;
void sink(std::string_view line) { g_lines.emplace_back(line); }

}  // namespace

TEST(passes_a_list_whose_newest_interface_is_another_object_is_not_watched) {
  std::vector<void*> table(ps::slot::kWords, reinterpret_cast<void*>(&nop));
  table[0] = reinterpret_cast<void*>(&qi_other);
  table[1] = reinterpret_cast<void*>(&one);
  table[2] = reinterpret_cast<void*>(&one);
  g_newest.vtbl = table.data();
  const std::vector<void*> before = table;
  Fake list{table.data()};
  auto* const l = reinterpret_cast<ID3D12GraphicsCommandList*>(&list);

  ps::detail::set_line_sink(&sink);
  ps::report(1.0);
  g_lines.clear();
  ps::watch(l);
  REQUIRE(g_lines.size() == 1);
  CHECK(g_lines[0] == "render passes: the host list's newest interface is another object, they are not counted");
  CHECK(table == before);
  // Its calls go to the host's own methods, uncounted; no list is watched after.
  l->DrawInstanced(3, 1, 0, 0);
  ps::watch(l);
  CHECK(g_lines.size() == 1);
  CHECK(table == before);
  ps::report(1.0);
  REQUIRE(g_lines.size() == 4);
  CHECK(g_lines[1].find("from every call on a host list): 0 draws in 0 passes a frame") != std::string::npos);
  ps::detail::set_line_sink(nullptr);
}
