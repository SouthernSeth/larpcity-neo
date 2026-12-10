// rt.rs's diagnostics: the real DiagCalls (gpu/rt_diag.h): title memory read for the report (host::read_title),
// regions' taken buffers, bvh's hooked, sparse's counts and the site table. bvh's failed allocations
// (bvh::alloc_failures, bvh.rs's diagnostics) are not ported: null, not known.
#include <algorithm>
#include <array>
#include <atomic>
#include <mutex>

#include "larp/gpu/bvh.h"
#include "larp/gpu/host_memory.h"
#include "larp/gpu/regions.h"
#include "larp/gpu/rt_diag.h"

namespace larp::gpu::rt::diag {

DiagCalls real_diag_calls() noexcept {
  DiagCalls c;
  c.read_title = [](u64 at, std::span<u8> dst) {
    return host::read_title(reinterpret_cast<const u8*>(static_cast<usize>(at)), dst);
  };
  c.touches_taken = [](u64 at, u64 len) {
    return regions::touches_taken(static_cast<usize>(at), static_cast<usize>(len));
  };
  c.hooked = [] { return bvh::hooked(); };
  c.sparse_counts = [](sparse::Class cls) {
    // sparse.rs's counts take the chunks mapped and unmapped since the last ask; sparse's own counts here are
    // totals, so the last ask's are kept beside them.
    static std::mutex lock;
    static std::array<std::array<u64, 2>, sparse::kClasses> last{};
    const std::array<u64, 8> n = sparse::detail::counts(cls);
    SparseCounts s;
    s.tier = std::max<i32>(sparse::detail::tier_word(), 0);
    s.buffers = n[0];
    s.reserved = n[1];
    s.held = n[2];
    s.mapped = n[3];
    s.whole = n[4];
    s.refused = n[5];
    const std::scoped_lock held(lock);
    std::array<u64, 2>& was = last[static_cast<usize>(cls)];
    s.maps = n[6] - was[0];
    s.unmaps = n[7] - was[1];
    was = {n[6], n[7]};
    return s;
  };
  c.program_hash = [](usize k) { return shader::emit::sites::program_hash(k); };
  c.sites_listed = [] { return shader::emit::sites::sites_listed(); };
  c.counter_site = [](usize n) { return shader::emit::sites::counter_site(n); };
  c.has_body = [](usize n) { return shader::emit::sites::has_body(n); };
  c.view_slot = [](u32 n) { return shader::emit::sites::view_slot(n); };
  return c;
}

}  // namespace larp::gpu::rt::diag
