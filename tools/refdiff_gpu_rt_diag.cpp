// `refdiff gpu-rt-diag <n>` (refdiff-rs gpu_rt_diag: rt.rs's diagnostics, its named items copied verbatim, built
// with its diagnostics feature on stand-ins for the release code around them; its src/rt/driver.rs draws the same).
// Each case: a site table, the builder's hook state and Ready (or none), title memory with bottom levels' triangles
// (every vertex and index format the checks decode, and ones they do not, format 16 with and without its header,
// packed index buffers, transforms, regions missing) whose builds and copies are recorded, top levels' builds of
// instance descriptions, copies of them, structures ended, ended with their memory and put again, views bound;
// rehydrated leaves' opaque bits (headers through the call's CPU array or the source, taken and unreadable ones,
// leaves naming no geometry); the transforms' check; the instances' counts; programs counted inside and outside the
// table and walks of unbuilt structures (through rt_show's count and walks_unbuilt); the counters, the map, the
// pool, slabs, blocks, heap slots and the reserved buffers' counts; the counts buffer with the sites' cells and the
// committed hits' samples; and the report, once or twice. Title memory is a map of regions the cases write.
#include <algorithm>
#include <array>
#include <bit>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <map>
#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "larp/gpu/rt_diag.h"
#include "larp/gpu/rt_map.h"
#include "larp/gpu/rt_memory.h"
#include "larp/gpu/rt_ready.h"
#include "larp/gpu/rt_show.h"

using namespace larp;

namespace {

namespace rt = gpu::rt;
namespace rd = gpu::rt::diag;
namespace sites = shader::emit::sites;

struct Mix {
  u64 s;
  u64 next() {
    u64 z = (s += 0x9e37'79b9'7f4a'7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58'476d'1ce4'e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d0'49bb'1331'11ebull;
    return z ^ (z >> 31);
  }
  u32 below(u32 n) { return static_cast<u32>(next() % n); }
  // A small float: (below(17) - 8) / 4.
  f32 small() {
    const i32 k = static_cast<i32>(below(17));
    return static_cast<f32>(k - 8) / 4.0f;
  }
};

constexpr std::array<u32, 16> kVertexFormats = {6, 6, 6, 10, 34, 13, 37, 11, 35, 28, 49, 31, 51, 24, 16, 99};
constexpr std::array<u32, 6> kIndexFormats = {0, 0, 57, 42, 53, 99};
// Format 6's vertices lie about the corners of a large triangle, by their index.
constexpr std::array<std::array<f32, 3>, 3> kCorners = {
    {{-8.0f, -8.0f, 0.0f}, {8.0f, -8.0f, 0.0f}, {0.0f, 8.0f, 0.0f}}};
constexpr std::array<f64, 6> kFrames = {1.0, 2.0, 13.0, 65.0, 0.5, 3.0};
constexpr std::array<std::string_view, 5> kOtherHashes = {"00000000000000ab", "+1f", "xyz", "DEADBEEF", ""};
constexpr u32 kNoneOffset = 0xFFFF'FFFFu;

// ---- the stand-ins ----

// Title memory: regions by start; the buffers the card owns.
std::map<u64, std::vector<u8>> g_regions;
std::vector<std::pair<u64, u64>> g_taken;

bool read_mem(u64 at, std::span<u8> dst) {
  auto it = g_regions.upper_bound(at);
  if (it == g_regions.begin()) return false;
  --it;
  const u64 start = it->first;
  const u64 end = at + dst.size();
  if (end < at) return false;
  if (end > start + it->second.size()) return false;
  if (!dst.empty()) std::memcpy(dst.data(), it->second.data() + (at - start), dst.size());
  return true;
}
void put_mem(u64 at, std::vector<u8> bytes) { g_regions.insert_or_assign(at, std::move(bytes)); }
bool touches(u64 at, u64 len) {
  const u64 add = std::max<u64>(len, 1);
  const u64 end = at + add < at ? ~u64{0} : at + add;
  for (const auto& [s, e] : g_taken)
    if (s < end && at < e) return true;
  return false;
}

// The site table: (hash, sites: (entry, body, view)).
struct Site {
  usize entry = 0;
  bool body = false;
  usize view = 0;
};
std::vector<std::pair<u64, std::vector<Site>>> g_table;

const Site* site_at(usize n, u64* hash = nullptr, usize* place = nullptr, usize* of = nullptr) {
  usize i = 0;
  for (const auto& [h, ss] : g_table) {
    for (usize k = 0; k < ss.size(); ++k, ++i) {
      if (i == n) {
        if (hash != nullptr) *hash = h;
        if (place != nullptr) *place = k;
        if (of != nullptr) *of = ss.size();
        return &ss[k];
      }
    }
  }
  return nullptr;
}

bool g_hooked = false;
std::optional<u64> g_failures;
std::array<rd::SparseCounts, 2> g_sparse{};
bool g_running = false;
rt::Ready g_ready;

void line(std::string_view text) { std::printf("%.*s\n", static_cast<int>(text.size()), text.data()); }

void install() {
  rd::DiagCalls d;
  d.read_title = [](u64 at, std::span<u8> dst) { return read_mem(at, dst); };
  d.touches_taken = [](u64 at, u64 len) { return touches(at, len); };
  d.hooked = [] { return g_hooked; };
  d.alloc_failures = [] { return g_failures; };
  d.sparse_counts = [](gpu::sparse::Class c) {
    rd::SparseCounts& s = g_sparse[static_cast<usize>(c)];
    const rd::SparseCounts out = s;
    s.maps = 0;
    s.unmaps = 0;
    return out;
  };
  d.program_hash = [](usize k) -> std::optional<u64> {
    if (k >= g_table.size()) return std::nullopt;
    return g_table[k].first;
  };
  d.sites_listed = [] {
    usize n = 0;
    for (const auto& e : g_table) n += e.second.size();
    return n;
  };
  d.counter_site = [](usize n) -> std::optional<sites::CounterSite> {
    u64 hash = 0;
    usize place = 0;
    usize of = 0;
    const Site* s = site_at(n, &hash, &place, &of);
    if (s == nullptr) return std::nullopt;
    return sites::CounterSite{hash, place, of, s->entry};
  };
  d.has_body = [](usize n) {
    const Site* s = site_at(n);
    return s != nullptr && s->body;
  };
  d.view_slot = [](u32 n) -> std::optional<u32> {
    u32 first = 0;
    for (const auto& [h, ss] : g_table) {
      const u32 len = static_cast<u32>(ss.size());
      if (n < first + len) {
        std::vector<usize> views;
        for (const Site& s : ss)
          if (std::ranges::find(views, s.view) == views.end()) views.push_back(s.view);
        const usize want = ss[n - first].view;
        for (usize k = 0; k < views.size(); ++k)
          if (views[k] == want) return static_cast<u32>(k);
        return std::nullopt;
      }
      first += len;
    }
    return std::nullopt;
  };
  rd::set_diag_calls(d);
  rt::MapCalls m;
  m.made = []() -> const rt::Ready* { return g_running ? &g_ready : nullptr; };
  rt::set_map_calls(m);
  rt::ShowCalls s;
  s.program = [](u64 hash) -> std::optional<usize> {
    for (usize k = 0; k < g_table.size(); ++k)
      if (g_table[k].first == hash) return k;
    return std::nullopt;
  };
  s.said_unbuilt = [](std::string_view hash) {
    line(
        std::format("host ray tracing: a program runs with its walks of the console's structures, which nothing "
                    "builds hash={}",
                    hash));
  };
  rt::set_show_calls(s);
  rd::detail::set_diagnostics(true);
  rd::detail::set_line_sink(&line);
}

void reset() {
  rd::detail::reset_diagnostics();
  for (usize i = 0; i < rt::kCCount; ++i) rt::c(i).store(0);
  for (usize i = 0; i < rt::kPosCount; ++i) rt::pos(i).store(0);
  for (usize k = 0; k < rt::kProgramsMost; ++k)
    for (usize w = 0; w < 4; ++w) rt::p(k, w).store(0);
  for (usize i = 0; i < 5; ++i) rt::h(i).store(0);
  rt::tables().store(0);
  rt::scratch_most().store(0);
  rt::met_at_open().store(0);
  rt::tier().store(0);
  g_running = false;
  rt::with_map([](std::optional<rt::Map>& m) { m.reset(); });
  rt::set_pool(std::nullopt);
  {
    const std::scoped_lock held(rt::slabs_lock());
    rt::slabs_now() = rt::Slabs{};
  }
  {
    const std::scoped_lock held(rt::blocks_lock());
    rt::blocks_now() = rt::Blocks{};
  }
  {
    const std::scoped_lock held(rt::heap_slots_lock());
    rt::heap_slots_now().reset();
  }
  g_regions.clear();
  g_taken.clear();
}

// The cases' title memory: a bump allocator of regions with gaps.
struct Space {
  u64 next_at;
  u64 take(Mix& m, u64 len) {
    const u64 gap = m.below(4);
    const u64 at = next_at + 16 * (1 + gap);
    next_at = (at + len + 15) & ~u64{15};
    return at;
  }
};

void le32(std::vector<u8>& v, u32 w) {
  for (int k = 0; k < 4; ++k) v.push_back(static_cast<u8>(w >> (8 * k)));
}
u32 fbits(f32 f) { return std::bit_cast<u32>(f); }

// A geometry of a bottom level, its triangles in title memory: the job's description of it and its source.
struct G {
  rt::GeometryDesc desc;
  bool packed = false;
  bool quantised = false;
  rt::Source source;
};

G geometry(Mix& m, Space& sp) {
  const u32 vf = kVertexFormats[m.below(16)];
  const u64 bytes = rt::vertex_bytes(vf);
  const u64 extra = m.below(2);
  const u64 stride = bytes + 4 * extra;
  const u32 vertices = 3 + m.below(10);
  std::vector<u8> data;
  if (vf == 16) {
    // its header: the offset, the mode, the scale
    for (int k = 0; k < 3; ++k) {
      const f32 f = m.small();
      le32(data, fbits(f));
    }
    const u32 mode = m.below(3);
    le32(data, mode);
    for (int k = 0; k < 3; ++k) {
      const u32 s = m.below(4);
      le32(data, fbits(1.0f / static_cast<f32>(1u << (16 + s))));
    }
    le32(data, 0);
  }
  for (u32 i = 0; i < vertices; ++i) {
    std::vector<u8> v;
    if (vf == 6) {
      for (usize j = 0; j < 3; ++j) {
        const f32 f = m.small();
        le32(v, fbits(kCorners[i % 3][j] + f));
      }
    } else if (vf == 16) {
      const u32 d0 = static_cast<u32>(m.next());
      const u32 d1 = static_cast<u32>(m.next());
      le32(v, d0);
      le32(v, d1);
    }
    while (v.size() < stride) {
      const u8 b = static_cast<u8>(m.below(256));
      v.push_back(b);
    }
    data.insert(data.end(), v.begin(), v.end());
  }
  const u32 lose_vertices = m.below(8);
  const u64 at = sp.take(m, data.size());
  const u64 vertices_at = lose_vertices == 0 ? 0 : (vf == 16 ? at + 32 : at);
  if (lose_vertices > 1) {
    put_mem(at, data);
  } else if (lose_vertices == 1 && vf == 16) {
    // the vertices without their header
    put_mem(at + 32, std::vector<u8>(data.begin() + 32, data.end()));
  }
  // the indices
  const u32 index_format = kIndexFormats[m.below(6)];
  const u32 triangles = 1 + m.below(4);
  u32 indices = index_format == 0 ? 0 : 3 * triangles;
  std::vector<u8> idx;
  bool swap = false;
  if (index_format == 57) {
    for (u32 k = 0; k < indices; ++k) {
      const u16 i = static_cast<u16>(m.below(vertices + 2));
      idx.push_back(static_cast<u8>(i));
      idx.push_back(static_cast<u8>(i >> 8));
    }
  } else if (index_format == 42 || index_format == 99) {
    for (u32 k = 0; k < indices; ++k) {
      const u32 i = m.below(vertices + 2);
      le32(idx, i);
    }
  } else if (index_format == 53) {
    const u32 words = 1 + m.below(5);
    const u32 more = m.below(2);
    indices = 3 * (words + more);
    le32(idx, 1);
    le32(idx, words);
    le32(idx, 0);
    const u32 high = m.below(4);
    const u32 base = m.below(4);
    le32(idx, high == 0 ? 1u << 14 : 0);
    le32(idx, base);
    le32(idx, 0);
    le32(idx, 0);
    for (u32 w = 0; w < words; ++w) {
      const u32 c0 = m.below(8);
      const u32 c1 = m.below(8);
      const u32 c2 = m.below(8);
      le32(idx, c0 | c1 << 7 | c2 << 14);
    }
    for (int k = 0; k < 12; ++k) {
      const u16 i = static_cast<u16>(m.below(vertices + 2));
      idx.push_back(static_cast<u8>(i));
      idx.push_back(static_cast<u8>(i >> 8));
    }
    const u32 s = m.below(2);
    swap = s == 0;
  }
  const u32 lose_indices = m.below(8);
  u64 indices_at = 0;
  if (index_format != 0) {
    indices_at = sp.take(m, idx.size());
    if (lose_indices != 0) put_mem(indices_at, idx);
  }
  // the transform
  const u32 t = m.below(10);
  u64 transform_at = 0;
  if (t < 3) {
    std::vector<u8> tr;
    for (int k = 0; k < 12; ++k) {
      f32 f = 0.0f;
      if (k == 0 || k == 5 || k == 10)
        f = 1.0f;
      else if (k == 3 || k == 7 || k == 11)
        f = m.small();
      le32(tr, fbits(f));
    }
    transform_at = sp.take(m, 48);
    put_mem(transform_at, tr);
  } else if (t == 3) {
    transform_at = sp.take(m, 48);
  }
  const bool opaque = m.below(2) == 0;
  G g;
  g.desc.vertex_format = static_cast<i32>(vf == 16 ? 6 : vf);
  g.desc.vertex_stride = vf == 16 ? 12 : stride;
  g.desc.vertex_count = vertices;
  g.desc.index_format = static_cast<i32>(index_format == 53 ? 57 : index_format);
  g.desc.index_count = index_format == 53 ? indices / 3 * 3 : indices;
  g.desc.transform3x4 = transform_at != 0 ? 0xF000 : 0;
  g.desc.flags = opaque ? 1 : 0;
  g.packed = index_format == 53;
  g.quantised = vf == 16;
  g.source = rt::Source{vertices_at, indices_at, transform_at, stride, vf, index_format, swap, vertices, indices};
  return g;
}

// An instance description naming one of `bottoms` (or none, or an unknown one).
std::array<u32, 16> instance(Mix& m, const std::vector<u64>& bottoms) {
  std::array<u32, 16> d{};
  const bool mirror = m.below(4) == 0;
  d[0] = fbits(mirror ? -1.0f : 1.0f);
  d[5] = fbits(1.0f);
  d[10] = fbits(1.0f);
  d[3] = fbits(m.small());
  d[7] = fbits(m.small());
  d[11] = fbits(m.small());
  const u32 id = m.below(8);
  const u32 mask = m.below(256);
  d[12] = id | mask << 24;
  const u32 contribution = m.below(16);
  const u32 flags = m.below(16);
  d[13] = contribution | flags << 24;
  const usize pick = m.below(static_cast<u32>(bottoms.size()) + 2);
  const u64 bottom = pick < bottoms.size() ? bottoms[pick] : pick == bottoms.size() ? 0x5'0000'0000ull : 0;
  d[14] = static_cast<u32>(bottom);
  d[15] = static_cast<u32>(bottom >> 32);
  return d;
}

std::string hash_text(Mix& m) {
  const usize pick = m.below(static_cast<u32>(g_table.size()) + 5);
  if (pick < g_table.size()) return std::format("{:016x}", g_table[pick].first);
  return std::string(kOtherHashes[pick - g_table.size()]);
}

using Tops = std::vector<std::pair<u64, std::vector<std::vector<std::array<u32, 16>>>>>;

// The counts buffer: the sites' cells, the misses, the positions' counts and the samples.
void counts(Mix& m, std::vector<u32>& buf, const Tops& tops) {
  usize listed = 0;
  for (const auto& e : g_table) listed += e.second.size();
  for (usize s = 0; s < std::min<usize>(listed, 64); ++s) {
    const u32 none = m.below(3);
    const u32 lanes = none == 0 ? 0 : 1 + m.below(1000);
    const u32 candidates = m.below(5000);
    const u32 commits = m.below(5000);
    const u32 hits = m.below(lanes + 1);
    buf[4 * s] += lanes;
    buf[4 * s + 1] += candidates;
    buf[4 * s + 2] += commits;
    buf[4 * s + 3] += hits;
  }
  const u32 misses = m.below(100);
  buf[256] += misses;
  for (u32 i = 0; i < 16; ++i) {
    const u32 v = m.below(1000);
    buf[rt::kPositionCountsAt + i] += v;
  }
  for (usize n = 0; n < std::min<usize>(listed, 17); ++n) {
    const u32 none = m.below(4);
    const u32 seen = none == 0 ? 0 : m.below(8);
    if (n >= 16) continue;
    const usize area = 260 + n * 257;
    buf[area] = seen;
    for (usize r = 0; r < std::min<u32>(seen, 16); ++r) {
      u32* w = &buf[area + 1 + 16 * r];
      const i32 x = static_cast<i32>(m.below(9));
      const i32 y = static_cast<i32>(m.below(9));
      w[0] = fbits(static_cast<f32>(x - 4) / 8.0f);
      w[1] = fbits(static_cast<f32>(y - 4) / 8.0f);
      w[2] = fbits(-4.0f);
      w[3] = 0;
      w[4] = 0;
      w[5] = fbits(1.0f);
      w[6] = 0;
      const u32 far = m.below(2);
      w[7] = fbits(far == 0 ? 100.0f : 1.0f);
      const u32 t = m.below(100);
      w[8] = fbits(static_cast<f32>(t) / 10.0f);
      const u32 known = m.below(8);
      if (!tops.empty() && known != 0) {
        const usize k = m.below(static_cast<u32>(tops.size()));
        const auto& builds = tops[k].second;
        const usize b = m.below(static_cast<u32>(builds.size()));
        const auto& descs = builds[b];
        if (descs.empty()) {
          w[9] = m.below(4);
          w[10] = m.below(8);
        } else {
          const u32 i = m.below(static_cast<u32>(descs.size()));
          w[9] = i;
          w[10] = descs[i][12] & 0xFF'FFFF;
        }
      } else {
        w[9] = m.below(4);
        w[10] = m.below(8);
      }
      w[11] = m.below(2);
      w[12] = m.below(3);
      w[13] = m.below(2);
      w[14] = 0;
      w[15] = 0;
    }
  }
}

std::vector<u8> header_bytes(u32 leaves, u32 base) {
  std::vector<u8> h;
  for (u32 k = 0; k < 14; ++k) le32(h, k == 3 ? leaves : k == 13 ? base : k);
  return h;
}

void one(u64 c) {
  Mix m{(c * 0x0123'4567'89ab'cdefull) ^ 7};
  std::printf("case %llu\n", static_cast<unsigned long long>(c));
  reset();
  Space sp{0x1'0000'0000ull};
  // the site table
  const u32 programs = 1 + m.below(6);
  g_table.clear();
  for (u32 k = 0; k < programs; ++k) {
    const u64 hash = m.next();
    const u32 n = 1 + m.below(4);
    std::vector<Site> ss;
    for (u32 i = 0; i < n; ++i) {
      Site s;
      s.entry = 4 * usize{m.below(0x4000)};
      s.body = m.below(4) != 0;
      s.view = m.below(3);
      ss.push_back(s);
    }
    g_table.emplace_back(hash, std::move(ss));
  }
  g_hooked = m.below(2) == 0;
  const u64 tier = std::array<u64, 4>{0, 10, 11, 12}[m.below(4)];
  rt::tier().store(tier);
  const bool running = m.below(6) != 0;
  const u64 empty_gpu = 0xE000'0000ull + 0x100 * u64{m.below(16)};
  static std::vector<u32> buf;
  buf.assign(rt::kCountsDwords, 0);
  g_ready.counts_data = buf.data();
  g_ready.empty_gpu = empty_gpu;
  g_running = running;
  // bottom levels built, rehydrated, updated
  std::vector<u64> bottoms;
  const u32 nb = m.below(5);
  for (u32 b = 0; b < nb; ++b) {
    const u64 dest = 0x2'0000'0000ull + 0x1000 * u64{b} + 0x100 * u64{m.below(4)};
    const u32 ng = m.below(4);
    rt::Job job;
    job.dest = dest;
    for (u32 g = 0; g < ng; ++g) {
      const G geo = geometry(m, sp);
      if (geo.packed) job.decodes.push_back(rt::Decode{job.geometries.size(), {}, 0, false});
      if (geo.quantised) job.positions.push_back(rt::Positions{job.geometries.size(), {}, 0, 0});
      job.geometries.push_back(geo.desc);
      job.sources.push_back(geo.source);
    }
    const bool rehydrate = m.below(3) == 0;
    const bool updating = m.below(2) == 0;
    job.flags = m.below(2) == 0 ? 0x20 : 0;
    rd::built(job, rehydrate, updating);
    bottoms.push_back(dest);
  }
  // copies of bottom levels
  const u32 nc = m.below(3);
  for (u32 k = 0; k < nc; ++k) {
    const u64 dest = 0x2'8000'0000ull + 0x1000 * u64{k};
    const usize pick = m.below(static_cast<u32>(bottoms.size()) + 1);
    const u64 source = pick < bottoms.size() ? bottoms[pick] : 0x2'7000'0000ull;
    rd::copied(false, dest, source);
    bottoms.push_back(dest);
  }
  // top levels' builds
  Tops tops;
  const u32 nt = 1 + m.below(3);
  for (u32 t = 0; t < nt; ++t) {
    const u64 dest = 0x3'0000'0000ull + 0x1000 * u64{t};
    const u32 builds = 1 + m.below(4);
    std::vector<std::vector<std::array<u32, 16>>> kept;
    for (u32 b = 0; b < builds; ++b) {
      // a build of the same instances again, or of others
      const bool again = m.below(3) == 0;
      std::vector<std::array<u32, 16>> described;
      if (again && !kept.empty()) {
        described = kept.front();
      } else {
        const u32 count = m.below(6);
        for (u32 i = 0; i < count; ++i) described.push_back(instance(m, bottoms));
      }
      const bool lost = m.below(6) == 0;
      if (lost) described.clear();
      rt::Job job;
      job.dest = dest;
      job.top = true;
      job.described = described;
      rd::built(job, false, false);
      kept.insert(kept.begin(), described);
    }
    tops.emplace_back(dest, std::move(kept));
  }
  const bool copy_top = m.below(2) == 0;
  if (copy_top && !tops.empty()) {
    const usize k = m.below(static_cast<u32>(tops.size()));
    const u64 dest = 0x3'8000'0000ull;
    rd::copied(true, dest, tops[k].first);
    const bool missing = m.below(2) == 0;
    if (missing) rd::copied(true, dest + 0x1000, 0x3'7000'0000ull);
    auto kept = tops[k].second;
    tops.emplace_back(dest, std::move(kept));
  }
  // structures ended, ended with their memory, put again
  const u32 ne = m.below(4);
  for (u32 e = 0; e < ne; ++e) {
    const usize all = bottoms.size() + tops.size();
    const usize pick = m.below(static_cast<u32>(all) + 1);
    const u64 at = pick < bottoms.size() ? bottoms[pick]
                   : pick < all          ? tops[pick - bottoms.size()].first
                                         : 0x5'0000'0000ull;
    const u32 how = m.below(3);
    if (how == 0) {
      rd::ended(at);
    } else if (how == 1) {
      rd::ended_with_memory(at);
      rd::ended(at);
    } else {
      rd::put(at);
    }
  }
  if (m.below(3) == 0) rd::ended_with_memory(0x5'0000'0000ull);
  // views bound
  const u32 nv = m.below(4);
  for (u32 v = 0; v < nv; ++v) {
    const usize k = m.below(programs);
    const u32 view = m.below(3);
    const usize pick = m.below(static_cast<u32>(tops.size()) + 1);
    const u64 t = pick < tops.size() ? tops[pick].first : 0x3'7000'0000ull;
    rd::bound(k, view, t);
  }
  // rehydrated leaves
  const u32 nl = m.below(4);
  for (u32 l = 0; l < nl; ++l) {
    const u64 dest = 0x4'0000'0000ull + 0x100 * u64{m.below(16)};
    const u32 g = m.below(4);
    rt::Job job;
    job.dest = dest;
    for (u32 k = 0; k < g; ++k) {
      rt::GeometryDesc d;
      d.flags = static_cast<i32>(m.below(2));
      job.geometries.push_back(d);
    }
    const u32 leaves_kind = m.below(8);
    u32 leaves = 0;
    if (leaves_kind == 0)
      leaves = 0;
    else if (leaves_kind == 1)
      leaves = (1u << 22) + 1;
    else if (leaves_kind == 2)
      leaves = 2048 + m.below(3000);
    else
      leaves = 1 + m.below(40);
    const u32 base = 0x40 * (1 + m.below(4));
    // the source: its leaf arrays, one region a group
    const u64 source = sp.take(m, 0x80000);
    const u32 groups = (leaves + 2047) / 2048;
    const u32 lose_group = m.below(6);
    const u32 taken_group = m.below(8);
    if (leaves <= (1u << 22)) {
      for (u32 gi = 0; gi < groups; ++gi) {
        const usize n = std::min<u32>(leaves - gi * 2048, 2048);
        std::vector<u8> bytes(4 * n, 0);
        for (usize k = 0; k < n; ++k) {
          const u32 geometry_index = m.below(g + 2);
          bytes[3 * k] = static_cast<u8>(geometry_index);
          bytes[3 * k + 1] = 0;
          bytes[3 * k + 2] = 0;
          const u8 flag = static_cast<u8>(m.below(2));
          bytes[3 * n + k] = flag | 0x10;
        }
        const u64 at = source + base + u64{gi} * 0x20000;
        if (lose_group == 1 && gi + 1 == groups) continue;
        if (taken_group == 1 && gi + 1 == groups) g_taken.emplace_back(at + 4, at + 8);
        put_mem(at, std::move(bytes));
      }
    }
    const bool through_cpu = m.below(2) == 0;
    const u32 lose_header = m.below(8);
    const u64 header_at = sp.take(m, 0x38);
    if (lose_header != 0) put_mem(header_at, header_bytes(leaves, base));
    if (lose_header == 1) g_taken.emplace_back(header_at, header_at + 0x38);
    const u64 i = m.below(3);
    u64 cpu = 0;
    if (through_cpu) {
      cpu = sp.take(m, 24);
      std::vector<u8> arr;
      for (u64 k = 0; k < 3; ++k) {
        const u64 v = k == i ? header_at : 0;
        le32(arr, static_cast<u32>(v));
        le32(arr, static_cast<u32>(v >> 32));
      }
      put_mem(cpu, std::move(arr));
    }
    const u64 desc = sp.take(m, 48);
    const bool no_source = m.below(8) == 0;
    std::vector<u8> d(48, 0);
    const u64 s = no_source ? 0 : source;
    std::memcpy(d.data() + 0x20, &s, 8);
    put_mem(desc, std::move(d));
    // with no CPU array the header is at the source
    if (!through_cpu) put_mem(source, header_bytes(leaves, base));
    rd::leaf_flags(job, desc, cpu, i);
  }
  // the transforms' check
  const u32 nk = m.below(3);
  for (u32 k = 0; k < nk; ++k) {
    const u32 count = m.below(4);
    std::vector<std::pair<u64, std::array<u32, 12>>> kept;
    for (u32 j = 0; j < count; ++j) {
      std::array<u32, 12> bytes{};
      for (u32& b : bytes) b = static_cast<u32>(m.next());
      const u64 at = sp.take(m, 48);
      const u32 how = m.below(4);
      if (how != 0) {
        std::array<u32, 12> now = bytes;
        if (how == 1) now[5] ^= 1;
        std::vector<u8> v;
        for (const u32 w : now) le32(v, w);
        put_mem(at, std::move(v));
      }
      kept.emplace_back(at, bytes);
    }
    rd::transforms_checked(kept);
  }
  // the instances' counts
  const u32 ni = m.below(3);
  for (u32 k = 0; k < ni; ++k) {
    const usize entries = m.below(static_cast<u32>(bottoms.size()) + 1);
    std::vector<u64> names(bottoms.begin(), bottoms.begin() + static_cast<std::ptrdiff_t>(entries));
    std::ranges::sort(names);
    names.erase(std::unique(names.begin(), names.end()), names.end());
    std::vector<u64> table;
    std::vector<u32> offsets;
    for (const u64 a : names) {
      table.push_back(a);
      table.push_back(0xC000'0000ull + a);
      const bool none = m.below(3) == 0;
      offsets.push_back(none ? kNoneOffset : 16 * m.below(100));
    }
    const u32 count = m.below(6);
    std::vector<std::array<u32, 16>> described;
    for (u32 j = 0; j < count; ++j) described.push_back(instance(m, bottoms));
    rd::count_instances(described, table, offsets);
  }
  // programs counted
  const u32 nh = m.below(6);
  for (u32 k = 0; k < nh; ++k) {
    const std::string hash = hash_text(m);
    const usize what = m.below(4);
    rt::count(hash, what);
  }
  const u32 nw = m.below(4);
  for (u32 k = 0; k < nw; ++k) {
    const std::string hash = hash_text(m);
    rt::walks_unbuilt(hash);
  }
  // the counters
  for (usize i = 0; i < rt::kCCount; ++i) {
    if (m.below(3) == 0) rt::c(i).store(m.below(5000));
  }
  for (usize i = 0; i < rt::kPosCount; ++i) {
    if (m.below(2) == 0) rt::pos(i).fetch_add(m.below(5000));
  }
  for (usize k = 0; k < programs; ++k) {
    for (usize w = 0; w < 4; ++w) {
      if (m.below(3) == 0) rt::p(k, w).store(m.below(500));
    }
  }
  for (usize i = 0; i < 5; ++i) rt::h(i).store(m.below(50));
  rt::tables().store(m.below(100));
  rt::scratch_most().store(m.below(1u << 26));
  rt::met_at_open().store(m.below(3));
  // the map
  const u32 nm = m.below(6);
  if (nm > 0) {
    rt::Map map;
    for (u32 k = 0; k < nm; ++k) {
      rt::Structure s;
      s.size = 256 * u64{m.below(100000)};
      s.top = m.below(3) == 0;
      map.emplace(0x6'0000'0000ull + 0x1000 * u64{k}, std::move(s));
    }
    rt::with_map([&map](std::optional<rt::Map>& now) { now = std::move(map); });
  }
  // the pool
  if (m.below(4) != 0) {
    const u64 size = u64{1 + m.below(512)} * (1 << 20);
    const u64 used = m.below(1u << 30);
    const u64 most = used + m.below(1u << 20);
    const u64 copies = m.below(1000);
    const u64 copy_bytes = m.below(1u << 28);
    const u64 triangles = m.below(1u << 20);
    const u64 arrays = m.below(100);
    const u64 array_bytes = m.below(1u << 22);
    rt::set_pool(rt::Pool(size, nullptr));
    const std::scoped_lock held(rt::pool_lock());
    rt::Pool& p = *rt::pool_now();
    p.used = used;
    p.most = most;
    p.copies = copies;
    p.copy_bytes = copy_bytes;
    p.triangles = triangles;
    p.arrays = arrays;
    p.array_bytes = array_bytes;
  }
  // slabs and blocks
  {
    const u32 ns = m.below(4);
    const std::scoped_lock held(rt::slabs_lock());
    rt::Slabs& s = rt::slabs_now();
    for (u32 k = 0; k < ns; ++k) {
      const bool own = m.below(3) == 0;
      const u64 len = own ? 0x10000 * u64{1 + m.below(64)} : rt::kSlab;
      s.by_id.emplace(k, rt::Slab{nullptr, 0x7'0000'0000ull + 0x100'0000 * u64{k}, len, rt::Runs(len), 0});
    }
    s.leases = m.below(100);
    s.leased = m.below(1u << 24);
  }
  {
    const u32 nbk = m.below(4);
    const std::scoped_lock held(rt::blocks_lock());
    rt::Blocks& b = rt::blocks_now();
    for (u32 k = 0; k < nbk; ++k) {
      rt::Block block;
      block.arena = m.below(2) == 0;
      block.width = 0x10000 * u64{1 + m.below(256)};
      b.by_gpu.emplace(0x8'0000'0000ull + 0x100'0000 * u64{k}, std::move(block));
    }
  }
  // heap slots
  const u32 nslots = m.below(5);
  if (nslots > 0) {
    rt::Slots slots;
    for (u32 k = 0; k < nslots; ++k) {
      const u32 kind = m.below(3);
      std::optional<rt::Shown> shown;
      if (kind == 1) shown = rt::Shown{nullptr, empty_gpu, nullptr, nullptr};
      if (kind == 2) shown = rt::Shown{nullptr, 0x9'0000'0000ull + k, nullptr, nullptr};
      slots.by_handle.emplace(0x100 * u64{k}, std::pair<u64, std::optional<rt::Shown>>(0x3'0000'0000ull, shown));
    }
    const std::scoped_lock held(rt::heap_slots_lock());
    rt::heap_slots_now() = std::move(slots);
  }
  // the reserved buffers
  for (rd::SparseCounts& s : g_sparse) {
    s.tier = m.below(4);
    s.buffers = m.below(10);
    s.reserved = m.below(1u << 30);
    s.held = m.below(1u << 28);
    s.mapped = m.below(1000);
    s.whole = m.below(3);
    s.refused = m.below(2);
    s.maps = m.below(500);
    s.unmaps = m.below(500);
  }
  const u32 known = m.below(3);
  g_failures = known == 0 ? std::nullopt : std::optional<u64>(m.below(100));
  counts(m, buf, tops);
  const f64 frames = kFrames[m.below(6)];
  std::printf("report %s\n", std::format("{}", frames).c_str());
  rd::report(frames);
  if (m.below(4) == 0) {
    // a second report: some counts more, a failure more, more lanes
    for (usize i = 0; i < rt::kCCount; ++i) {
      if (m.below(4) == 0) rt::c(i).store(m.below(300));
    }
    const u64 more = m.below(5);
    if (g_failures) *g_failures += more;
    counts(m, buf, tops);
    const f64 again = kFrames[m.below(6)];
    std::printf("report %s\n", std::format("{}", again).c_str());
    rd::report(again);
  }
}

int cases(u64 n) {
  install();
  for (const rt::Refusal r : rt::kRefusals) line(std::format("refusal {}", rd::name(r)));
  for (u64 c = 0; c < n; ++c) one(c);
  reset();
  return 0;
}

}  // namespace

// The mode of this file; -1 where `argv[1]` is not it.
int gpu_rt_diag_run(int argc, char** argv) {
  if (argc >= 3 && std::strcmp(argv[1], "gpu-rt-diag") == 0) return cases(std::strtoull(argv[2], nullptr, 10));
  return -1;
}
