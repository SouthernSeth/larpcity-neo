// rt.rs's diagnostics (include/larp/gpu/rt_diag.h): the records the report reads, the leaves' opaque bits, the
// transforms' check, the committed hits' samples with their structures checked against title memory, and the
// report's lines.
#include "larp/gpu/rt_diag.h"

#include <algorithm>
#include <atomic>
#include <bit>
#include <charconv>
#include <cmath>
#include <cstring>
#include <deque>
#include <expected>
#include <format>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <tuple>
#include <utility>

#include "larp/core/log.h"
#include "larp/gpu/rt_map.h"
#include "larp/gpu/rt_memory.h"
#include "larp/gpu/rt_ready.h"
#include "larp/gpu/rt_show.h"

namespace larp::gpu::rt::diag {

namespace {

namespace sites = shader::emit::sites;

constexpr std::string_view kModule = "larp_gpu::rt";
constexpr auto kRelaxed = std::memory_order_relaxed;

DiagCalls g_calls;
// -1: LARP_DIAGNOSTICS decides; 0, 1: set by the tests.
std::atomic<int> g_forced{-1};
std::atomic<void (*)(std::string_view)> g_sink{nullptr};

void emit(Level level, std::string_view line) {
  if (const auto sink = g_sink.load(kRelaxed))
    sink(line);
  else
    log_text(level, kModule, line);
}

// ---- the records ----

// A bottom level's geometry as the host built it (the Rust's Geometry): the host's formats (a packed buffer: R16
// after the decode), whether it was decoded from the title's packed format 53 or quantised vertex format 16, and
// where its triangles are in title memory.
struct Built {
  u32 vertex_format = 0;
  u64 stride = 0;
  u32 vertices = 0;
  u32 index_format = 0;
  u32 indices = 0;
  bool transform = false;
  bool packed = false;
  bool quantised = false;
  bool opaque = false;
  Source source;
};
// How a bottom level's host structure was last made, and its geometries.
struct Made {
  std::string how;
  std::vector<Built> geometries;
};
using Builds = std::deque<std::shared_ptr<const std::vector<std::array<u32, 16>>>>;

std::mutex g_made_lock;
std::map<u64, Made> g_made;
// Title addresses whose structure ended with its memory and where none was mapped since.
std::mutex g_ended_lock;
std::set<u64> g_ended;
// Top levels by title address: the instance descriptions of their last kKeptBuilds builds, the last first.
std::mutex g_tops_lock;
std::map<u64, Builds> g_tops;
// The top level last bound to each (program, structure view).
std::mutex g_bound_lock;
std::map<std::pair<usize, u32>, u64> g_bound;

// Opaque bits of rehydrated leaves: structures read, their leaves, leaves whose opaque bit is set, leaves opaque
// whose geometry is not, leaves not opaque whose geometry is, leaves naming a geometry past the call's, structures
// not readable, structures whose leaf arrays lie in a buffer the card owns. [0]: since the last report (the report
// takes them), [1]: since the start.
constexpr usize kLStructures = 0;
constexpr usize kLLeaves = 1;
constexpr usize kLOpaque = 2;
constexpr usize kLLeafOnly = 3;
constexpr usize kLGeometryOnly = 4;
constexpr usize kLNoGeometry = 5;
constexpr usize kLUnreadable = 6;
constexpr usize kLTaken = 7;
std::array<std::array<std::atomic<u64>, 8>, 2> g_leaves{};
// One line for each of the first kMismatchedKept structures with a leaf whose opaque bit differs from its
// geometry's flag, and how many of them the report has said.
constexpr usize kMismatchedKept = 8;
std::mutex g_mismatched_lock;
std::vector<std::string> g_mismatched;
usize g_mismatched_said = 0;
// A leaf count above this is taken as a header misread.
constexpr u32 kMostLeaves = u32{1} << 22;

// The transforms' check since the last report: the same at the submission, changed, not readable.
constexpr usize kTSame = 0;
constexpr usize kTChanged = 1;
constexpr usize kTUnreadable = 2;
std::array<std::atomic<u64>, 3> g_transform_check{};

// rt_show's counts (the first three) of programs outside the site table, by hash, since the last report; its
// walks_unbuilt dispatches, by program.
std::mutex g_declared_lock;
std::vector<std::pair<std::string, std::array<u64, 3>>> g_declared;
std::mutex g_unbuilt_lock;
std::vector<std::pair<std::string, u64>> g_unbuilt;

// Counter values at the last report; the title's failed allocations at the last report.
std::mutex g_last_lock;
std::vector<u32> g_last;
std::atomic<u64> g_failures_seen{0};

// ---- reads ----

bool read_title(u64 at, std::span<u8> dst) { return g_calls.read_title != nullptr && g_calls.read_title(at, dst); }

// A T of title memory for the report (none at 0), with no count of a read inside a buffer the card owns.
template <class T>
std::optional<T> peek(u64 at) {
  if (at == 0) return std::nullopt;
  T v{};
  if (!read_title(at, std::span<u8>(reinterpret_cast<u8*>(&v), sizeof(T)))) return std::nullopt;
  return v;
}

const Ready* is_made() { return map_calls().made != nullptr ? map_calls().made() : nullptr; }

// ---- text ----

std::string hex(u64 v) { return std::format("{:#x}", v); }

// Rust's `{:.N}` of an f64.
std::string fixed(f64 v, int places) {
  if (std::isnan(v)) return "NaN";
  if (std::isinf(v)) return v < 0 ? "-inf" : "inf";
  return std::format("{:.{}f}", v, places);
}

std::string join(const std::vector<std::string>& parts, std::string_view with) {
  std::string out;
  for (usize i = 0; i < parts.size(); ++i) {
    if (i != 0) out += with;
    out += parts[i];
  }
  return out;
}

f32 bits(u32 w) { return std::bit_cast<f32>(w); }

// ---- the structure checks ----

using V3 = std::array<f64, 3>;
using M12 = std::array<f64, 12>;

// An IEEE half.
f64 half(u16 h) {
  const f64 sign = (h & 0x8000) != 0 ? -1.0 : 1.0;
  const int exponent = (h >> 10) & 0x1F;
  const f64 mantissa = static_cast<f64>(h & 0x3FF);
  f64 m = 0;
  if (exponent == 0) {
    m = mantissa * std::pow(2.0, -24);
  } else if (exponent == 31 && mantissa == 0.0) {
    m = INFINITY;
  } else if (exponent == 31) {
    m = NAN;
  } else {
    m = (1.0 + mantissa / 1024.0) * std::pow(2.0, exponent - 15);
  }
  return sign * m;
}

// A vertex position of a format component() takes but 16, from its bytes: x, y, z, with D3D12's third component 0
// for a two-component format.
std::optional<V3> position(u32 format, const std::array<u8, 12>& b) {
  const auto u16at = [&b](usize i) { return static_cast<u16>(b[2 * i] | (b[2 * i + 1] << 8)); };
  const auto u32at = [&b](usize i) {
    return static_cast<u32>(b[4 * i]) | (static_cast<u32>(b[4 * i + 1]) << 8) | (static_cast<u32>(b[4 * i + 2]) << 16) |
           (static_cast<u32>(b[4 * i + 3]) << 24);
  };
  const auto component_at = [&](usize kind, usize i) -> f64 {
    switch (kind) {
      case 0:
        return static_cast<f64>(bits(u32at(i)));
      case 1:
        return half(u16at(i));
      case 2:
        return std::max(static_cast<f64>(static_cast<i16>(u16at(i))) / 32767.0, -1.0);
      case 3:
        return static_cast<f64>(u16at(i)) / 65535.0;
      case 4:
        return static_cast<f64>(b[i]) / 255.0;
      default:
        return std::max(static_cast<f64>(static_cast<i8>(b[i])) / 127.0, -1.0);
    }
  };
  if (format == 24) {
    const u32 w = u32at(0);
    V3 out{};
    for (usize i = 0; i < 3; ++i) out[i] = static_cast<f64>((w >> (10 * i)) & 0x3FF) / 1023.0;
    return out;
  }
  // The formats' components (n) and their kind: float, float16, snorm16, unorm16, unorm8, snorm8.
  struct Layout {
    u32 format;
    usize n;
    usize kind;
  };
  constexpr std::array<Layout, 11> kLayouts = {{{6, 3, 0},
                                                {10, 3, 1},
                                                {34, 2, 1},
                                                {13, 3, 2},
                                                {37, 2, 2},
                                                {11, 3, 3},
                                                {35, 2, 3},
                                                {28, 3, 4},
                                                {49, 2, 4},
                                                {31, 3, 5},
                                                {51, 2, 5}}};
  const auto layout = std::ranges::find(kLayouts, format, &Layout::format);
  if (layout == kLayouts.end()) return std::nullopt;
  const usize n = layout->n;
  const usize kind = layout->kind;
  V3 out{};
  for (usize i = 0; i < 3; ++i) out[i] = i < n ? component_at(kind, i) : 0.0;
  return out;
}

// POSITIONS on the CPU: one vertex (dwords d0, d1) with its geometry's header (8 dwords).
V3 quantised(const std::array<u32, 8>& header, u32 d0, u32 d1) {
  const std::array<u32, 3> q = {d0 >> 8, ((d1 & 0xFFFF) << 8) | (d0 & 0xFF), d1 >> 16};
  std::array<f64, 3> p{};
  for (usize i = 0; i < 3; ++i) {
    const f32 scaled = static_cast<f32>(q[i]) * bits(header[4 + i]);
    const f32 placed = scaled + bits(header[i]);
    p[i] = static_cast<f64>(placed);
  }
  switch (header[3]) {
    case 0:
      return {p[2], p[1], p[0]};
    case 1:
      return {p[1], p[2], p[0]};
    default:
      return p;
  }
}

// A 3x4 row-major affine transform applied to `p`.
V3 placed_by(const M12& m, const V3& p) {
  V3 out{};
  for (usize r = 0; r < 3; ++r) out[r] = m[4 * r] * p[0] + m[4 * r + 1] * p[1] + m[4 * r + 2] * p[2] + m[4 * r + 3];
  return out;
}

V3 sub(const V3& a, const V3& b) { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }
f64 dot(const V3& a, const V3& b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
V3 cross(const V3& a, const V3& b) {
  return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}

// The determinant of a 3x4 transform's 3x3 part.
f64 det3(const M12& m) { return dot({m[0], m[1], m[2]}, cross({m[4], m[5], m[6]}, {m[8], m[9], m[10]})); }

// The ray `o + t d` against triangle `v` (Moller-Trumbore): t, the barycentrics of vertices 1 and 2, and whether the
// corners run clockwise seen along the ray; none where the ray's line passes outside the triangle or along its plane.
struct Hit {
  f64 t = 0;
  f64 b1 = 0;
  f64 b2 = 0;
  bool clockwise = false;
};
std::optional<Hit> intersect(const V3& o, const V3& d, const std::array<V3, 3>& v) {
  const V3 e1 = sub(v[1], v[0]);
  const V3 e2 = sub(v[2], v[0]);
  const V3 p = cross(d, e2);
  const f64 det = dot(e1, p);
  if (det == 0.0) return std::nullopt;
  const V3 s = sub(o, v[0]);
  const f64 b1 = dot(s, p) / det;
  const V3 q = cross(s, e1);
  const f64 b2 = dot(d, q) / det;
  if (!(b1 >= 0.0 && b1 <= 1.0) || b2 < 0.0 || b1 + b2 > 1.0) return std::nullopt;
  return Hit{dot(e2, q) / det, b1, b2, det > 0.0};
}

std::string indices_text(const std::array<u32, 3>& i) { return std::format("[{}, {}, {}]", i[0], i[1], i[2]); }

// Triangle `p` of a packed index buffer (format 53) from title memory, decoded as DECODE decodes it, with the corner
// swap.
std::expected<std::array<u32, 3>, std::string> packed(const Source& s, u32 p) {
  const u64 ib = s.indices_at;
  const auto unreadable = [](u64 at) { return std::unexpected(std::format("packed indices: {:#x} not readable", at)); };
  const std::optional<std::array<u32, 2>> hw = peek<std::array<u32, 2>>(ib);
  if (!hw) return unreadable(ib);
  const u32 head = (*hw)[0];
  const u32 words = (*hw)[1];
  if (p >= words) {
    return std::unexpected(std::format(
        "primitive {} is past the packed buffer's {} triangle dwords (decoded as 0 0 0, an inactive triangle)", p,
        words));
  }
  const u64 first = ib + 12 + 16 * u64{head & 0x1'FFFF};
  const u64 tri_at = first + 4 * u64{p};
  const std::optional<u32> tri = peek<u32>(tri_at);
  if (!tri) return unreadable(tri_at);
  const u64 record_at = ib + 12 + 16 * u64{*tri >> 21};
  const std::optional<std::array<u32, 2>> record = peek<std::array<u32, 2>>(record_at);
  if (!record) return unreadable(record_at);
  const u64 base = u64{((((*record)[0] >> 14) & 1) << 16) | ((*record)[1] & 0xFFFF)};
  const u64 at = first + 4 * u64{words};
  std::array<u32, 3> c = {*tri & 0x7F, (*tri >> 7) & 0x7F, (*tri >> 14) & 0x7F};
  if (s.swap) std::swap(c[0], c[2]);
  std::array<u32, 3> i{};
  for (usize k = 0; k < 3; ++k) {
    const u64 a = at + 2 * (base + u64{c[k]});
    const std::optional<u16> v = peek<u16>(a);
    if (!v) return unreadable(a);
    i[k] = *v;
  }
  return i;
}

// Triangle `p` of a geometry from title memory: its three indices and its vertices in the bottom level's space (the
// geometry's Transform3x4 applied), or what failed.
using Triangle = std::pair<std::array<u32, 3>, std::array<V3, 3>>;
std::expected<Triangle, std::string> triangle(const Source& s, u32 p) {
  const u32 triangles = s.index_format == 0 ? s.vertices / 3 : s.indices / 3;
  if (p >= triangles)
    return std::unexpected(std::format("primitive {} is past the geometry's {} triangles", p, triangles));
  const auto unreadable = [](u64 at) { return std::unexpected(std::format("indices at {:#x} not readable", at)); };
  std::array<u32, 3> i{};
  switch (s.index_format) {
    case 0:
      i = {3 * p, 3 * p + 1, 3 * p + 2};
      break;
    case 57: {
      const u64 at = s.indices_at + 6 * u64{p};
      const std::optional<std::array<u16, 3>> v = peek<std::array<u16, 3>>(at);
      if (!v) return unreadable(at);
      i = {(*v)[0], (*v)[1], (*v)[2]};
      break;
    }
    case 42: {
      const u64 at = s.indices_at + 12 * u64{p};
      const std::optional<std::array<u32, 3>> v = peek<std::array<u32, 3>>(at);
      if (!v) return unreadable(at);
      i = *v;
      break;
    }
    case 53: {
      const std::expected<std::array<u32, 3>, std::string> v = packed(s, p);
      if (!v) return std::unexpected(v.error());
      i = *v;
      break;
    }
    default:
      return std::unexpected(std::format("index format {} not decoded", s.index_format));
  }
  if (!component(s.vertex_format)) return std::unexpected(std::format("vertex format {} not decoded", s.vertex_format));
  // Format 16: its header, before the vertices.
  std::optional<std::array<u32, 8>> header;
  if (s.vertex_format == 16) {
    const u64 at = s.vertices_at >= kHeader ? s.vertices_at - kHeader : 0;
    header = peek<std::array<u32, 8>>(at);
    if (!header) return std::unexpected(std::format("the format 16 header at {:#x} not readable", at));
  }
  std::array<V3, 3> v{};
  for (usize c = 0; c < 3; ++c) {
    const u32 x = i[c];
    if (x >= s.vertices) {
      return std::unexpected(
          std::format("indices {}: {} is past the geometry's {} vertices", indices_text(i), x, s.vertices));
    }
    const u64 at = s.vertices_at + s.stride * u64{x};
    std::array<u8, 12> b{};
    if (at == 0 || !read_title(at, std::span<u8>(b.data(), static_cast<usize>(vertex_bytes(s.vertex_format))))) {
      return std::unexpected(std::format("indices {}: vertex {} at {:#x} not readable", indices_text(i), x, at));
    }
    if (header) {
      const auto d = [&b](usize k) {
        return static_cast<u32>(b[4 * k]) | (static_cast<u32>(b[4 * k + 1]) << 8) |
               (static_cast<u32>(b[4 * k + 2]) << 16) | (static_cast<u32>(b[4 * k + 3]) << 24);
      };
      v[c] = quantised(*header, d(0), d(1));
    } else {
      const std::optional<V3> pos = position(s.vertex_format, b);
      if (!pos) return std::unexpected(std::format("vertex format {} not decoded", s.vertex_format));
      v[c] = *pos;
    }
  }
  if (s.transform_at != 0) {
    const std::optional<std::array<f32, 12>> t = peek<std::array<f32, 12>>(s.transform_at);
    if (!t) return std::unexpected(std::format("the Transform3x4 at {:#x} not readable", s.transform_at));
    M12 m{};
    for (usize k = 0; k < 12; ++k) m[k] = static_cast<f64>((*t)[k]);
    for (V3& x : v) x = placed_by(m, x);
  }
  return Triangle{i, v};
}

// A sample's instance as a kept top-level build describes it: the top level, builds before its last (0: the last),
// of its kept builds those with the sample's ID at that index and whether they all describe the instance alike, the
// kept builds, the index, whether the top level is the one last bound to the sample's view, and the description.
struct Found {
  u64 top = 0;
  usize back = 0;
  usize with_id = 0;
  bool alike = false;
  usize kept = 0;
  u32 index = 0;
  bool bound = false;
  std::array<u32, 16> d{};

  // Which build it is, for the report.
  [[nodiscard]] std::string at() const {
    return std::format("{} of top level {:#x}{} ({} of its {} kept builds have that ID there{})",
                       back == 0 ? std::string("the last build") : std::format("{} builds before the last", back), top,
                       bound ? "" : ", not the one last bound to this view", with_id, kept,
                       with_id < 2 ? ""
                       : alike     ? ", all with the same description"
                                   : ", not all with the same description");
  }
};

// The latest kept build with instance ID `id` at instance index `index`: among the builds of the top level last
// bound to the view (`bound`) first, then among the other top levels'.
std::optional<Found> find(std::optional<u64> bound, u32 index, u32 id) {
  const std::scoped_lock held(g_tops_lock);
  std::vector<u64> order;
  if (bound) order.push_back(*bound);
  for (const auto& [t, builds] : g_tops) {
    if (!bound || t != *bound) order.push_back(t);
  }
  for (const u64 top : order) {
    const auto it = g_tops.find(top);
    if (it == g_tops.end()) continue;
    const Builds& builds = it->second;
    const auto at = [index, id](const std::vector<std::array<u32, 16>>& b) -> std::optional<std::array<u32, 16>> {
      if (index >= b.size()) return std::nullopt;
      if ((b[index][12] & 0xFF'FFFF) != id) return std::nullopt;
      return b[index];
    };
    std::optional<std::pair<usize, std::array<u32, 16>>> first;
    for (usize i = 0; i < builds.size(); ++i) {
      if (const auto d = at(*builds[i])) {
        first.emplace(i, *d);
        break;
      }
    }
    if (!first) continue;
    Found f;
    f.top = top;
    f.back = first->first;
    f.d = first->second;
    f.alike = true;
    for (const auto& b : builds) {
      if (const auto d = at(*b)) {
        ++f.with_id;
        if (*d != f.d) f.alike = false;
      }
    }
    f.kept = builds.size();
    f.index = index;
    f.bound = bound && top == *bound;
    return f;
  }
  return std::nullopt;
}

// The source of geometry `geometry` of the bottom level at `bottom` as last made: none where no structure is known
// there, an inner none where it has no such geometry.
std::optional<std::optional<Source>> source_of(u64 bottom, u32 geometry) {
  const std::scoped_lock held(g_made_lock);
  const auto it = g_made.find(bottom);
  if (it == g_made.end()) return std::nullopt;
  if (geometry >= it->second.geometries.size()) return std::optional<Source>();
  return std::optional<Source>(it->second.geometries[geometry].source);
}

// A query hit's triangle (sample record `w`) read from title memory, placed by its geometry's Transform3x4 and by
// the found instance's transform, and the sample's ray intersected with it on the CPU in double precision, beside
// the query's t and face.
std::string check(const Found& found, std::span<const u32> w) {
  const auto f = [&w](usize i) { return static_cast<f64>(bits(w[i])); };
  const u32 geometry = w[11];
  const u32 primitive = w[12];
  const u64 bottom = u64{found.d[14]} | (u64{found.d[15]} << 32);
  const std::optional<std::optional<Source>> source = source_of(bottom, geometry);
  if (!source) return std::format("triangle: no host structure is known at the bottom level's address {:#x}", bottom);
  if (!*source) return std::format("triangle: geometry {} is not among the bottom level's", geometry);
  const std::expected<Triangle, std::string> t = triangle(**source, primitive);
  if (!t) return std::format("triangle (geometry {} primitive {}): {}", geometry, primitive, t.error());
  const auto& [indices, v] = *t;
  M12 instance{};
  for (usize i = 0; i < 12; ++i) instance[i] = static_cast<f64>(bits(found.d[i]));
  std::array<V3, 3> world{};
  for (usize k = 0; k < 3; ++k) world[k] = placed_by(instance, v[k]);
  const V3 o = {f(0), f(1), f(2)};
  const V3 d = {f(3), f(4), f(5)};
  const f64 t_min = f(6);
  const f64 t_max = f(7);
  std::string cpu;
  if (const std::optional<Hit> hit = intersect(o, d, world)) {
    // D3D12 decides the face in object space: an instance transform that mirrors does not turn it round; the
    // instance flag TRIANGLE_FRONT_COUNTERCLOCKWISE (0x2) does.
    const bool front = hit->clockwise ^ (det3(instance) < 0.0) ^ (((found.d[13] >> 24) & 2) != 0);
    cpu = std::format("t {}{} (barycentrics {}, {}) {} face", fixed(hit->t, 6),
                      hit->t < t_min || hit->t > t_max ? ", outside t min..t max" : "", fixed(hit->b1, 4),
                      fixed(hit->b2, 4), front ? "front" : "back");
  } else {
    cpu = "no intersection";
  }
  const auto pt = [](const V3& p) {
    return std::format("({}, {}, {})", fixed(p[0], 4), fixed(p[1], 4), fixed(p[2], 4));
  };
  return std::format(
      "triangle (geometry {} primitive {}, indices {} {} {}; world-space vertices from title memory as it holds them "
      "now) {} {} {}; CPU: {}; query: t {} {} face",
      geometry, primitive, indices[0], indices[1], indices[2], pt(world[0]), pt(world[1]), pt(world[2]), cpu,
      detail::display(bits(w[8])), w[13] != 0 ? "front" : "back");
}

// The samples of the committed hits of site `n` (ordinal, a site with a candidate body; `k` its view's place in
// program `program`, `label` its name in the report) as report lines, from the counts buffer's mapping `counts`
// (whose sample count it clears).
std::vector<std::string> samples(volatile u32* counts, usize program, u64 hash, usize n, usize k,
                                 const std::string& label) {
  if (n >= sites::kSampleSites) return {};
  const usize area = sites::kSamplesAt + n * sites::kSiteSamples;
  const auto dword = [counts](usize i) { return counts[i]; };
  std::optional<u64> bound;
  {
    const std::scoped_lock held(g_bound_lock);
    if (const auto it = g_bound.find({program, static_cast<u32>(k)}); it != g_bound.end()) bound = it->second;
  }
  std::vector<std::string> lines;
  // The instances found, with the geometry the sample names.
  std::vector<std::pair<Found, u32>> named;
  const usize first = area + 1;
  const u32 seen = dword(area);
  const usize records = std::min(seen, sites::kSamplesKept);
  if (seen > 0)
    lines.push_back(std::format("    {:016x} {}, committed hit: {} lanes, the first {}:", hash, label, seen, records));
  for (usize r = 0; r < records; ++r) {
    std::array<u32, sites::kSampleDwords> w{};
    for (usize i = 0; i < w.size(); ++i) w[i] = dword(first + r * sites::kSampleDwords + i);
    const auto f = [&w](usize i) { return detail::display(bits(w[i])); };
    lines.push_back(std::format(
        "      origin ({}, {}, {}) direction ({}, {}, {}) t min {} t max {}; query: t {} instance index {} ID {} "
        "geometry {} primitive {} {} face",
        f(0), f(1), f(2), f(3), f(4), f(5), f(6), f(7), f(8), w[9], w[10], w[11], w[12],
        w[13] != 0 ? "front" : "back"));
    const u32 index = w[9];
    const u32 id = w[10];
    const u32 geometry = w[11];
    const std::optional<Found> found = find(bound, index, id);
    if (!found) {
      lines.push_back(std::format(
          "        instance index {} ID {}: no kept build of a top level has that ID at that index", index, id));
      continue;
    }
    lines.push_back(std::format("        instance index {} ID {}: {}; {}", index, id, found->at(), check(*found, w)));
    const bool there = std::ranges::any_of(named, [&](const std::pair<Found, u32>& e) {
      return e.first.top == found->top && e.first.back == found->back && e.first.index == index && e.second == geometry;
    });
    if (!there) named.emplace_back(*found, geometry);
  }
  // (a count of 0 again: the next lanes are kept)
  counts[area] = 0;
  if (named.empty()) return lines;
  lines.push_back(bound ? std::format("      top level last bound to this view: {:#x}", *bound)
                        : std::string("      (no top level bound to this site's view is known)"));
  for (const auto& [found, geometry] : named) {
    const std::array<u32, 16>& d = found.d;
    const u64 bottom = u64{d[14]} | (u64{d[15]} << 32);
    std::vector<std::string> rows;
    for (usize r = 0; r < 3; ++r) {
      rows.push_back(std::format("({}, {}, {}, {})", detail::display(bits(d[4 * r])),
                                 detail::display(bits(d[4 * r + 1])), detail::display(bits(d[4 * r + 2])),
                                 detail::display(bits(d[4 * r + 3]))));
    }
    lines.push_back(std::format(
        "      instance {} ({}): transform {}; ID {} mask {:#x} contribution {} flags {:#x}; bottom level {:#x}",
        found.index, found.at(), join(rows, " "), d[12] & 0xFF'FFFF, d[12] >> 24, d[13] & 0xFF'FFFF, d[13] >> 24,
        bottom));
    std::optional<Made> m;
    {
      const std::scoped_lock held(g_made_lock);
      if (const auto it = g_made.find(bottom); it != g_made.end()) m = it->second;
    }
    if (!m) {
      lines.emplace_back("        bottom level: no host structure is known at that address");
      continue;
    }
    std::string g;
    if (geometry < m->geometries.size()) {
      const Built& b = m->geometries[geometry];
      g = std::format(
          "geometry {}: vertex format {}{} stride {} vertices {}, index format {}{} indices {}, {}, {}; in title "
          "memory: vertices at {:#x}, indices at {:#x} (format {}{}), transform {}",
          geometry, b.vertex_format, b.quantised ? " (decoded from the quantised format 16)" : "", b.stride, b.vertices,
          b.index_format, b.packed ? " (decoded from the packed format)" : "", b.indices,
          b.transform ? "a Transform3x4" : "no transform", b.opaque ? "opaque" : "not opaque", b.source.vertices_at,
          b.source.indices_at, b.source.index_format, b.source.swap ? ", corners 0 and 2 swapped" : "",
          b.source.transform_at != 0 ? std::format("at {:#x}", b.source.transform_at) : std::string("none"));
    } else {
      g = std::format("geometry {}: not among them", geometry);
    }
    lines.push_back(std::format("        bottom level: {}, {} geometries; {}", m->how, m->geometries.size(), g));
  }
  return lines;
}

// ---- the report's counts ----

// The slabs now: leases, their bytes, slabs, their bytes, slabs of one structure each.
struct SlabCounts {
  u64 leases = 0;
  u64 leased = 0;
  usize slabs = 0;
  u64 bytes = 0;
  usize own = 0;
};
SlabCounts slab_counts() {
  return with_slabs([](const Slabs& s) {
    SlabCounts c;
    c.leases = s.leases;
    c.leased = s.leased;
    c.slabs = s.by_id.size();
    for (const auto& [id, b] : s.by_id) {
      c.bytes += b.len;
      if (b.len != kSlab) ++c.own;
    }
    return c;
  });
}

// The blocks alive: the arena's (blocks, bytes), the others' (blocks, bytes).
std::array<u64, 4> block_counts() {
  return with_blocks([](const Blocks& b) {
    std::array<u64, 4> c{};
    for (const auto& [gpu, block] : b.by_gpu) {
      c[block.arena ? 0 : 2] += 1;
      c[block.arena ? 1 : 3] += block.width;
    }
    return c;
  });
}

// The slots showing a host top level and the empty one, and the heap slots' counts.
std::array<u64, 7> heap_counts() {
  u64 host = 0;
  u64 empty = 0;
  const Ready* r = is_made();
  const std::optional<u64> empty_gpu = r != nullptr ? std::optional<u64>(r->empty_gpu) : std::nullopt;
  {
    const std::scoped_lock held(heap_slots_lock());
    if (const std::optional<Slots>& s = heap_slots_now()) {
      for (const auto& [handle, entry] : s->by_handle) {
        const std::optional<Shown>& now = entry.second;
        if (!now) continue;
        if (empty_gpu && now->gpu == *empty_gpu)
          ++empty;
        else
          ++host;
      }
    }
  }
  const auto hv = [](usize i) { return h(i).load(kRelaxed); };
  return {host, empty, hv(kHRetired), hv(kHRun), hv(kHUnready), hv(kHDispatches), hv(kHNoneShown)};
}

// The positions' line of the report: the pool, the copies and arrays in it, what was written, and what a
// replacement that reads positions counted (`delta` the counts buffer's dwords since the last report).
void positions_report(f64 frames, const std::vector<u32>& delta) {
  std::array<u64, kPosCount> x{};
  for (usize i = 0; i < kPosCount; ++i) x[i] = pos(i).exchange(0, kRelaxed);
  const auto per = [&](usize i) { return static_cast<f64>(x[i]) / frames; };
  const auto mb = [](u64 b) { return static_cast<f64>(b) / static_cast<f64>(1 << 20); };
  struct Now {
    u64 size, used, most, copies, copy_bytes, triangles, arrays, array_bytes;
  };
  const std::optional<Now> p = with_pool([](const Pool* pool) -> std::optional<Now> {
    if (pool == nullptr) return std::nullopt;
    return Now{pool->size,       pool->used,      pool->most,   pool->copies,
               pool->copy_bytes, pool->triangles, pool->arrays, pool->array_bytes};
  });
  if (!p) return;
  const auto d = [&delta](u32 i) -> u32 {
    const usize at = usize{kPositionCountsAt} + i;
    return at < delta.size() ? delta[at] : 0;
  };
  constexpr std::array<std::string_view, 4> kNames = {"site 1", "sites 2 and 5", "site 3", "sites 4 and 6"};
  std::vector<std::string> blocks;
  for (usize k = 0; k < kNames.size(); ++k) {
    const u32 b = static_cast<u32>(3 * k);
    blocks.push_back(std::format(
        "{}: lanes {}, with positions {}, normals of length 0 {}", kNames[k], fixed(static_cast<f64>(d(b)) / frames, 0),
        fixed(static_cast<f64>(d(b + 1)) / frames, 0), fixed(static_cast<f64>(d(b + 2)) / frames, 0)));
  }
  emit(
      Level::Debug,
      std::format(
          "  host ray tracing, vertex positions: pool {} MB, {} MB in use, at most {} MB; copies alive {} ({} MB, {} "
          "triangles), instance arrays alive {} ({} MB); per frame: copies written {} (in their own range again {}) "
          "with {} triangles, copies of a copy {}, copies refused (no room) {}, instance arrays written {}, arrays "
          "refused (no room: no host top level) {}, arrays made anew at another place for a top level that had one {} "
          "(must be 0); instances whose bottom level has a copy {}, whose bottom level has a host structure without "
          "one {}; read by replacements, lanes per frame: {}; at the facing test {}, passing it {}",
          fixed(mb(p->size), 0), fixed(mb(p->used), 1), fixed(mb(p->most), 1), p->copies, fixed(mb(p->copy_bytes), 1),
          p->triangles, p->arrays, fixed(mb(p->array_bytes), 2), fixed(per(kXWritten), 2), fixed(per(kXInPlace), 2),
          fixed(per(kXTriangles), 0), fixed(per(kXCopied), 2), fixed(per(kXRefused), 2), fixed(per(kXArrays), 2),
          fixed(per(kXArraysRefused), 2), fixed(per(kXArraysMoved), 2), fixed(per(kXWith), 1), fixed(per(kXWithout), 1),
          join(blocks, "; "), fixed(static_cast<f64>(d(12)) / frames, 0), fixed(static_cast<f64>(d(13)) / frames, 0)));
}

template <class T>
std::vector<T> take(std::mutex& lock, std::vector<T>& v) {
  const std::scoped_lock held(lock);
  return std::exchange(v, {});
}

}  // namespace

bool diagnostics() noexcept {
  const int forced = g_forced.load(kRelaxed);
#if defined(LARP_DIAGNOSTICS)
  return forced != 0;
#else
  return forced > 0;
#endif
}

std::string_view name(Refusal r) noexcept {
  switch (r) {
    case Refusal::VertexFormat:
      return "vertex format";
    case Refusal::IndexFormat:
      return "index format";
    case Refusal::Alignment:
      return "alignment";
    case Refusal::NoCopy:
      return "no host copy";
    case Refusal::Procedural:
      return "procedural";
    case Refusal::Layout:
      return "array of pointers";
    case Refusal::Unreadable:
      return "unreadable";
    case Refusal::Header:
      return "format 16 header";
  }
  return "";
}

const DiagCalls& diag_calls() noexcept { return g_calls; }
void set_diag_calls(const DiagCalls& calls) noexcept { g_calls = calls; }

// ---- the records ----

void built(const Job& job, bool rehydrate, bool updating) {
  if (!diagnostics()) return;
  if (job.top) {
    auto described = std::make_shared<const std::vector<std::array<u32, 16>>>(job.described);
    const std::scoped_lock held(g_tops_lock);
    Builds& builds = g_tops[job.dest];
    builds.push_front(std::move(described));
    if (builds.size() > kKeptBuilds) builds.resize(kKeptBuilds);
    return;
  }
  const char* how = "built";
  if (rehydrate)
    how = "rehydrated";
  else if (updating)
    how = "updated";
  else if ((job.flags & 0x20) != 0)
    how = "built (an update without a structure)";
  Made m;
  m.how = how;
  for (usize g = 0; g < job.geometries.size(); ++g) {
    const GeometryDesc& d = job.geometries[g];
    Built b;
    b.vertex_format = static_cast<u32>(d.vertex_format);
    b.stride = d.vertex_stride;
    b.vertices = d.vertex_count;
    b.index_format = static_cast<u32>(d.index_format);
    b.indices = d.index_count;
    b.transform = d.transform3x4 != 0;
    b.packed = std::ranges::any_of(job.decodes, [g](const Decode& x) { return x.geometry == g; });
    b.quantised = std::ranges::any_of(job.positions, [g](const Positions& x) { return x.geometry == g; });
    b.opaque = (d.flags & 1) != 0;
    b.source = g < job.sources.size() ? job.sources[g] : Source{};
    m.geometries.push_back(b);
  }
  const std::scoped_lock held(g_made_lock);
  g_made.insert_or_assign(job.dest, std::move(m));
}

void copied(bool top, u64 dest, u64 source) {
  if (!diagnostics()) return;
  if (top) {
    const std::scoped_lock held(g_tops_lock);
    if (const auto it = g_tops.find(source); it != g_tops.end()) {
      Builds d = it->second;
      g_tops.insert_or_assign(dest, std::move(d));
    }
    return;
  }
  const std::scoped_lock held(g_made_lock);
  std::vector<Built> geometries;
  if (const auto it = g_made.find(source); it != g_made.end()) geometries = it->second.geometries;
  g_made.insert_or_assign(dest, Made{std::format("copied from {:#x}", source), std::move(geometries)});
}

void ended(u64 at) {
  if (!diagnostics()) return;
  {
    const std::scoped_lock held(g_made_lock);
    g_made.erase(at);
  }
  const std::scoped_lock held(g_tops_lock);
  g_tops.erase(at);
}

void ended_with_memory(u64 at) {
  if (!diagnostics()) return;
  const std::scoped_lock held(g_ended_lock);
  g_ended.insert(at);
}

void put(u64 at) {
  if (!diagnostics()) return;
  const std::scoped_lock held(g_ended_lock);
  g_ended.erase(at);
}

void bound(usize program, u32 view, u64 title) {
  if (!diagnostics()) return;
  const std::scoped_lock held(g_bound_lock);
  g_bound.insert_or_assign(std::pair<usize, u32>(program, view), title);
}

void declared(std::string_view hash, usize what) {
  if (!diagnostics() || what >= 3) return;
  const std::scoped_lock held(g_declared_lock);
  const auto it = std::ranges::find_if(g_declared, [hash](const auto& e) { return e.first == hash; });
  if (it != g_declared.end()) {
    it->second[what] += 1;
  } else {
    std::array<u64, 3> n{};
    n[what] = 1;
    g_declared.emplace_back(std::string(hash), n);
  }
}

void unbuilt(std::string_view hash) {
  if (!diagnostics()) return;
  const std::scoped_lock held(g_unbuilt_lock);
  const auto it = std::ranges::find_if(g_unbuilt, [hash](const auto& e) { return e.first == hash; });
  if (it != g_unbuilt.end())
    it->second += 1;
  else
    g_unbuilt.emplace_back(std::string(hash), 1);
}

std::vector<std::array<u32, 16>> described(u64 at, u32 count) {
  std::vector<std::array<u32, 16>> d(std::min<u32>(count, u32{1} << 16));
  // Title memory holds the descriptions as the CPU wrote them, which is what the build reads, also when the ring
  // member is a buffer the GPU owns (its shader writes come after the build): not a stale read.
  if (read_title(at, std::span<u8>(reinterpret_cast<u8*>(d.data()), d.size() * 64))) return d;
  return {};
}

void count_instances(std::span<const std::array<u32, 16>> described, std::span<const u64> table,
                     std::span<const u32> offsets) {
  if (!diagnostics()) return;
  u64 with = 0;
  u64 without = 0;
  std::vector<u64> unnamed;
  for (const std::array<u32, 16>& d : described) {
    const u64 bottom = u64{d[14]} | (u64{d[15]} << 32);
    if (bottom == 0) continue;
    // (the table's title addresses are sorted, as the pass searches them)
    usize lo = 0;
    usize hi = offsets.size();
    while (lo < hi) {
      const usize mid = (lo + hi) / 2;
      if (table[2 * mid] < bottom)
        lo = mid + 1;
      else
        hi = mid;
    }
    if (lo < offsets.size() && table[2 * lo] == bottom) {
      if (offsets[lo] != kNone)
        ++with;
      else
        ++without;
    } else {
      unnamed.push_back(bottom);
    }
  }
  pos(kXWith).fetch_add(with, kRelaxed);
  pos(kXWithout).fetch_add(without, kRelaxed);
  if (!unnamed.empty()) {
    const std::scoped_lock held(g_ended_lock);
    const u64 n = static_cast<u64>(std::ranges::count_if(unnamed, [](u64 a) { return g_ended.contains(a); }));
    c(kCNamedEnded).fetch_add(n, kRelaxed);
  }
}

void leaf_flags(const Job& job, u64 desc, u64 cpu, u64 i) {
  if (!diagnostics()) return;
  const auto add = [](usize k, u64 v) {
    for (auto& row : g_leaves) row[k].fetch_add(v, kRelaxed);
  };
  const auto taken = [](u64 at, u64 len) { return g_calls.touches_taken != nullptr && g_calls.touches_taken(at, len); };
  std::vector<bool> geometry_opaque;
  for (const GeometryDesc& g : job.geometries) geometry_opaque.push_back((g.flags & 1) != 0);
  const u64 source = peek<u64>(desc + 0x20).value_or(0);
  const u64 header = cpu != 0 ? peek<u64>(cpu + 8 * i).value_or(0) : source;
  if (header != 0 && taken(header, 0x38)) {
    add(kLTaken, 1);
    return;
  }
  const std::optional<std::array<u32, 14>> h = peek<std::array<u32, 14>>(header);
  if (!h) {
    add(kLUnreadable, 1);
    return;
  }
  const u32 leaves = (*h)[3];
  const u32 base = (*h)[13];
  if (source == 0 || leaves > kMostLeaves) {
    add(kLUnreadable, 1);
    return;
  }
  std::vector<u8> bytes;
  u64 opaque = 0;
  u64 leaf_only = 0;
  u64 geometry_only = 0;
  u64 none = 0;
  const u32 groups = leaves / 2048 + (leaves % 2048 != 0 ? 1 : 0);
  for (u32 g = 0; g < groups; ++g) {
    const usize n = std::min<u32>(leaves - g * 2048, 2048);
    const u64 at = source + u64{base} + u64{g} * 0x20000;
    if (taken(at, 4 * n)) {
      add(kLTaken, 1);
      return;
    }
    bytes.assign(4 * n, 0);
    if (!read_title(at, bytes)) {
      add(kLUnreadable, 1);
      return;
    }
    for (usize l = 0; l < n; ++l) {
      const u32 geometry = static_cast<u32>(bytes[3 * l]) | (static_cast<u32>(bytes[3 * l + 1]) << 8) |
                           (static_cast<u32>(bytes[3 * l + 2]) << 16);
      const bool leaf = (bytes[3 * n + l] & 1) != 0;
      opaque += leaf ? 1 : 0;
      if (geometry >= geometry_opaque.size()) {
        ++none;
      } else if (geometry_opaque[geometry] != leaf) {
        if (leaf)
          ++leaf_only;
        else
          ++geometry_only;
      }
    }
  }
  add(kLStructures, 1);
  add(kLLeaves, leaves);
  add(kLOpaque, opaque);
  add(kLLeafOnly, leaf_only);
  add(kLGeometryOnly, geometry_only);
  add(kLNoGeometry, none);
  if (leaf_only + geometry_only > 0) {
    const std::scoped_lock held(g_mismatched_lock);
    if (g_mismatched.size() < kMismatchedKept) {
      g_mismatched.push_back(
          std::format("    structure {:#x}: {} geometries ({} opaque), {} leaves ({} opaque), {} differ from their "
                      "geometry's flag: "
                      "{} leaf opaque and geometry not, {} geometry opaque and leaf not; {} name no geometry",
                      job.dest, geometry_opaque.size(), std::ranges::count(geometry_opaque, true), leaves, opaque,
                      leaf_only + geometry_only, leaf_only, geometry_only, none));
    }
  }
}

void transforms_checked(std::span<const std::pair<u64, std::array<u32, 12>>> kept) {
  if (!diagnostics()) return;
  for (const auto& [at, bytes] : kept) {
    std::array<u32, 12> now{};
    usize i = kTSame;
    if (!read_title(at, std::span<u8>(reinterpret_cast<u8*>(now.data()), 48))) {
      i = kTUnreadable;
    } else if (now != bytes) {
      static std::atomic<u32> said{0};
      if (said.fetch_add(1, kRelaxed) < 8) {
        emit(
            Level::Warn,
            std::format("host ray tracing: a geometry transform changed in title memory between the title's build call "
                        "and the submission of its list, the build used the bytes at the call (the first 8 are said) "
                        "at={:#x}",
                        at));
      }
      i = kTChanged;
    }
    g_transform_check[i].fetch_add(1, kRelaxed);
  }
}

// ---- the report ----

void report(f64 frames) {
  if (!diagnostics()) return;
  std::array<u64, kCCount> cv{};
  for (usize i = 0; i < kCCount; ++i) cv[i] = c(i).exchange(0, kRelaxed);
  std::vector<std::array<u64, 4>> pc;
  for (usize k = 0; k < kProgramsMost; ++k) {
    std::array<u64, 4> n{};
    for (usize w = 0; w < 4; ++w) n[w] = p(k, w).exchange(0, kRelaxed);
    pc.push_back(n);
  }
  const std::vector<std::pair<std::string, std::array<u64, 3>>> declared_now = take(g_declared_lock, g_declared);
  const auto per = [&](usize i) { return static_cast<f64>(cv[i]) / frames; };
  const u64 t = tier().load(kRelaxed);
  const Ready* ready = is_made();
  if (ready == nullptr) {
    const bool hooked = g_calls.hooked != nullptr && g_calls.hooked();
    emit(Level::Debug,
         std::format(
             "  host ray tracing: not running (builder hooked {}, tier {}.{}); prebuilds answered by the console "
             "library per frame {}",
             hooked, t / 10, t % 10, fixed(per(kCPrebuildConsole), 2)));
    return;
  }
  const auto mb = [](u64 b) { return static_cast<f64>(b) / static_cast<f64>(1 << 20); };
  const auto [alive, bytes, tops] = with_map_read([](const std::optional<Map>& m) {
    std::tuple<usize, u64, usize> out{0, 0, 0};
    if (!m) return out;
    std::get<0>(out) = m->size();
    for (const auto& [at, s] : *m) {
      std::get<1>(out) += s.size;
      std::get<2>(out) += s.top ? 1 : 0;
    }
    return out;
  });
  std::vector<std::string> refused;
  for (usize i = 0; i < kRefusals.size(); ++i) {
    if (cv[kCRefused + i] > 0)
      refused.push_back(std::format("{} {}", name(kRefusals[i]), fixed(per(kCRefused + i), 2)));
  }
  // The counts buffer's mapping; shaders add to it while it is read (a count may be one behind).
  std::vector<u32> now(kCountsDwords);
  if (ready->counts_data != nullptr) {
    const volatile u32* data = ready->counts_data;
    for (usize i = 0; i < now.size(); ++i) now[i] = data[i];
  }
  std::vector<u32> delta(now.size());
  {
    const std::scoped_lock held(g_last_lock);
    if (g_last.size() != now.size()) g_last.assign(now.size(), 0);
    for (usize i = 0; i < now.size(); ++i) delta[i] = now[i] - g_last[i];
    g_last = now;
  }
  const u32 misses = delta[sites::kRtCounts];
  std::array<u64, 8> leaves{};
  std::array<u64, 8> all{};
  for (usize k = 0; k < 8; ++k) {
    leaves[k] = g_leaves[0][k].exchange(0, kRelaxed);
    all[k] = g_leaves[1][k].load(kRelaxed);
  }
  const auto lp = [&](usize k) {
    return std::format("{} ({})", fixed(static_cast<f64>(leaves[k]) / frames, 1), all[k]);
  };
  emit(
      Level::Debug,
      std::format(
          "  host ray tracing (tier {}.{}), per frame: builds {}, updates {}, top-level builds {} (the table of the "
          "bottom levels made again {} times), rehydrates {}, copies {}, rehydrates in the range of the structure they "
          "replace {}, packed index buffers decoded {}, quantised (format 16) geometries decoded {} with {} vertices; "
          "updates without a structure (full builds) {}, copies without a source {}; refused: {}; instances naming no "
          "host structure {}; structures alive {} ({} top levels), {} MB; the layer's scratch (rehydrates) at most {} "
          "MB a call; frees {} of a structure, {} of other memory; no buffer {}, not one of our lists {}; rehydrated "
          "leaves' opaque bit against their geometry's flag, per frame (since the start): structures read {}, leaves "
          "{}, opaque {}, differing {} of which leaf opaque and geometry not {} and geometry opaque and leaf not {}, "
          "naming no geometry {}; structures not read: unreadable {}, in a buffer the card owns {}",
          t / 10, t % 10, fixed(per(kCBuilds), 2), fixed(per(kCUpdates), 2), fixed(per(kCTops), 2),
          fixed(static_cast<f64>(tables().exchange(0, kRelaxed)) / frames, 2), fixed(per(kCRehydrates), 2),
          fixed(per(kCCopies), 2), fixed(per(kCInPlace), 2), fixed(per(kCDecoded), 2), fixed(per(kCPositions), 2),
          fixed(per(kCPositionVertices), 0), fixed(per(kCUpdateWithout), 2), fixed(per(kCCopyWithout), 2),
          refused.empty() ? std::string("none") : join(refused, ", "), fixed(static_cast<f64>(misses) / frames, 1),
          alive, tops, fixed(mb(bytes), 1), fixed(mb(scratch_most().load(kRelaxed)), 1), fixed(per(kCFreed), 2),
          fixed(per(kCFreedOther), 2), fixed(per(kCNoMemory), 2), fixed(per(kCNoList), 2), lp(kLStructures),
          lp(kLLeaves), lp(kLOpaque),
          std::format("{} ({})", fixed(static_cast<f64>(leaves[kLLeafOnly] + leaves[kLGeometryOnly]) / frames, 1),
                      all[kLLeafOnly] + all[kLGeometryOnly]),
          lp(kLLeafOnly), lp(kLGeometryOnly), lp(kLNoGeometry), lp(kLUnreadable), lp(kLTaken)));
  {
    const SlabCounts s = slab_counts();
    emit(Level::Debug,
         std::format(
             "  host ray tracing, prebuilt structures (rehydrated, ended with their memory): ranges held {} ({} MB) in "
             "{} buffers of the layer's ({} MB; of them {} of one structure); per frame: buffers made {}, released {}; "
             "structures ended with their memory {} (of them in no such buffer {}); rehydrates at an address where a "
             "structure stands {}; instances of top-level builds naming a structure ended with its memory {} (must be "
             "0)",
             s.leases, fixed(mb(s.leased), 1), s.slabs, fixed(mb(s.bytes), 1), s.own, fixed(per(kCSlabsMade), 2),
             fixed(per(kCSlabsReleased), 2), fixed(per(kCEndedWithMemory), 2), fixed(per(kCEndedUnleased), 2),
             fixed(per(kCRehydrateOver), 2), fixed(per(kCNamedEnded), 2)));
  }
  {
    std::array<u64, 3> tc{};
    for (usize i = 0; i < 3; ++i) tc[i] = g_transform_check[i].exchange(0, kRelaxed);
    const std::string check_text = std::format(
        "checked at the list's submission: the same as at the call {}, changed since the call {} (must be 0), not "
        "readable {}",
        fixed(static_cast<f64>(tc[kTSame]) / frames, 1), fixed(static_cast<f64>(tc[kTChanged]) / frames, 1),
        fixed(static_cast<f64>(tc[kTUnreadable]) / frames, 1));
    emit(Level::Debug,
         std::format("  host ray tracing, geometry transforms per frame: {} put in the lists' upload memory as the "
                     "title's bytes at its build and rehydrate calls ({} KB); {}",
                     fixed(per(kCTransforms), 1), fixed(per(kCTransforms) * 48.0 / 1024.0, 1), check_text));
  }
  {
    const auto [host_slots, empty_slots, retired, run, unready, dispatches, none_shown] = heap_counts();
    emit(Level::Debug,
         std::format("  host ray tracing: structures in view-heap slots (since the start): slots showing a host top "
                     "level {}, the empty one {}; made while the host side was not ready {}; remakes after a build "
                     "retired {}, run {}; dispatches of programs that pick structures from the heap {}, with no slot "
                     "showing one {}",
                     host_slots, empty_slots, unready, retired, run, dispatches, none_shown));
  }
  {
    std::vector<std::pair<std::string, u64>> unbuilt_now = take(g_unbuilt_lock, g_unbuilt);
    std::ranges::sort(unbuilt_now, [](const auto& a, const auto& b) {
      if (a.second != b.second) return a.second > b.second;
      return a.first < b.first;
    });
    std::vector<std::string> text;
    for (const auto& [hash, n] : unbuilt_now)
      text.push_back(std::format("{} {}", hash, fixed(static_cast<f64>(n) / frames, 2)));
    const std::string walks = text.empty() ? std::string("none") : join(text, ", ");
    const auto mbc = [&](usize i) { return static_cast<f64>(cv[i]) / static_cast<f64>(1 << 20); };
    const u64 given = cv[kCPostGiven] + cv[kCPostUnflagged] + cv[kCPostNoBuffer] + cv[kCPostNoCopy];
    const u64 rest = cv[kCPostAsked] > given ? cv[kCPostAsked] - given : 0;
    emit(Level::Debug,
         std::format(
             "  host ray tracing, the title's calls per frame: builds {}, rehydrates {}, copies {}; compaction copies "
             "{} ({} MB compacted to {} MB over these frames), compaction copies made as clones: source without "
             "ALLOW_COMPACTION {}, its compacted size not read back yet {}; updates of a structure whose update before "
             "left another compacted size than its build's {} (taken to be 0); copies of another mode {}; the title's "
             "asks for a compacted size {}, given (copied into its readback) {}, not given: structure without "
             "ALLOW_COMPACTION {}, no post-build buffer {}, destination with no copy the title reads {}, the rest (no "
             "host structure built) {}; asks of another type {}; dispatches of programs that walk the console's "
             "structures, which nothing builds: {}",
             fixed(per(kCCallBuilds), 2), fixed(per(kCCallRehydrates), 2), fixed(per(kCCallCopies), 2),
             fixed(per(kCCompacted), 2), fixed(mbc(kCCompactedFrom), 2), fixed(mbc(kCCompactedTo), 2),
             fixed(per(kCCompactUnflagged), 2), fixed(per(kCCompactUnread), 2), fixed(per(kCUpdateResized), 2),
             fixed(per(kCCopyOtherMode), 2), fixed(per(kCPostAsked), 2), fixed(per(kCPostGiven), 2),
             fixed(per(kCPostUnflagged), 2), fixed(per(kCPostNoBuffer), 2), fixed(per(kCPostNoCopy), 2),
             fixed(static_cast<f64>(rest) / frames, 2), fixed(per(kCPostOtherType), 2), walks));
  }
  {
    std::vector<std::string> zero;
    for (usize i = 0; i < kRefusals.size(); ++i) {
      if (cv[kCPrebuildZero + i] > 0)
        zero.push_back(std::format("{} {}", name(kRefusals[i]), fixed(per(kCPrebuildZero + i), 2)));
    }
    emit(
        Level::Debug,
        std::format("  host ray tracing, the title's prebuilds per frame: answered with the host's sizes, bottom "
                    "levels {}, top levels {}; answered 0 (the title allocates and builds nothing): {}; by the console "
                    "library {}; with a stream description {}",
                    fixed(per(kCPrebuildBottom), 2), fixed(per(kCPrebuildTop), 2),
                    zero.empty() ? std::string("none") : join(zero, ", "), fixed(per(kCPrebuildConsole), 2),
                    fixed(per(kCPrebuildStream), 2)));
  }
  {
    const auto [arena, arena_bytes, other, other_bytes] = block_counts();
    const std::optional<u64> failed = g_calls.alloc_failures != nullptr ? g_calls.alloc_failures() : std::nullopt;
    std::string failures = "not known for this build";
    if (failed) {
      const u64 seen = g_failures_seen.exchange(*failed, kRelaxed);
      const u64 d = *failed > seen ? *failed - seen : 0;
      failures = std::format("{} per frame ({} since the start)", fixed(static_cast<f64>(d) / frames, 2), *failed);
    }
    emit(Level::Debug,
         std::format(
             "  host ray tracing, the title's structure memory (host buffers named by their card address): blocks "
             "alive, the arena's {} ({} MB), the others' (top levels, cube, quad) {} ({} MB); per frame: blocks made "
             "{}, "
             "released {}, made by the title's function for want of a buffer {}; builds and copies refused: the host's "
             "size larger than the range the title gave {} (must be 0), at an address in no range the title handed "
             "out {}; frees of an address neither a range of the arena nor a block {}; structure buffers kept aside "
             "for meeting streamed memory's range {}, met it when it was reserved {} (must be 0); the title's failed "
             "allocations {}; builds refused for their scratch in the title's buffer: none named {}, not memory the "
             "card owns {}, smaller than the host's need {}, a host address not on 256 bytes {} (all must be 0)",
             arena, fixed(mb(arena_bytes), 1), other, fixed(mb(other_bytes), 1), fixed(per(kCBlocksMade), 2),
             fixed(per(kCBlocksReleased), 2), fixed(per(kCBlocksTitle), 2), fixed(per(kCLarger), 2),
             fixed(per(kCUnplaced), 2), fixed(per(kCFreedNeither), 2), fixed(per(kCAside), 2),
             met_at_open().load(kRelaxed), failures, fixed(per(kCScratchNone), 2), fixed(per(kCScratchNotOwned), 2),
             fixed(per(kCScratchShort), 2), fixed(per(kCScratchUnaligned), 2)));
  }
  constexpr std::array<std::pair<sparse::Class, std::string_view>, 2> kClasses = {
      {{sparse::Class::Positions, "the positions' pool"},
       {sparse::Class::Structures, "blocks of the title's structure memory"}}};
  for (const auto& [cls, what] : kClasses) {
    const SparseCounts n = g_calls.sparse_counts != nullptr ? g_calls.sparse_counts(cls) : SparseCounts{};
    emit(Level::Debug,
         std::format("  host ray tracing, {} as reserved buffers mapped where they are used (tiled resources tier {}): "
                     "reserved buffers alive {} ({} MB reserved, {} MB with memory, {} chunks mapped); per frame: "
                     "chunks mapped {}, unmapped {}; since the start: spans refused for want of heap memory {} (must "
                     "be 0), buffers made whole in place of reserved ones {}",
                     what, n.tier, n.buffers, fixed(mb(n.reserved), 1), fixed(mb(n.held), 1), n.mapped,
                     fixed(static_cast<f64>(n.maps) / frames, 2), fixed(static_cast<f64>(n.unmaps) / frames, 2),
                     n.refused, n.whole));
  }
  positions_report(frames, delta);
  {
    const std::scoped_lock held(g_mismatched_lock);
    if (g_mismatched.size() > g_mismatched_said) {
      const std::vector<std::string> fresh(g_mismatched.begin() + static_cast<std::ptrdiff_t>(g_mismatched_said),
                                           g_mismatched.end());
      emit(Level::Debug,
           std::format("  host ray tracing, rehydrated structures whose leaves' opaque bit differs from their "
                       "geometry's flag (the first {}):\n{}",
                       kMismatchedKept, join(fresh, "\n")));
      g_mismatched_said = g_mismatched.size();
    }
  }
  // Per program: its bindings, then each site's agreement.
  std::vector<std::string> programs;
  std::vector<std::string> examples;
  const usize listed = g_calls.sites_listed != nullptr ? g_calls.sites_listed() : 0;
  for (usize k = 0; k < pc.size(); ++k) {
    const std::optional<u64> hash = g_calls.program_hash != nullptr ? g_calls.program_hash(k) : std::nullopt;
    if (!hash) break;
    const std::array<u64, 4>& n = pc[k];
    std::vector<std::string> site_lines;
    for (usize s = 0; s < listed; ++s) {
      const std::optional<sites::CounterSite> cs =
          g_calls.counter_site != nullptr ? g_calls.counter_site(s) : std::nullopt;
      if (!cs) break;
      if (cs->hash != *hash) continue;
      // Numbered from 1, as the design numbers them, with the entry offset.
      const std::string label = std::format("site {} of {} (E {:#x})", cs->place + 1, cs->sites, cs->entry);
      const auto cell = [&delta, s](usize i) -> u32 { return 4 * s + i < delta.size() ? delta[4 * s + i] : 0; };
      // (a site without a candidate body counts nothing)
      if (g_calls.has_body == nullptr || !g_calls.has_body(s)) continue;
      // The structure slot the site's view is bound at.
      const std::optional<u32> view_slot =
          g_calls.view_slot != nullptr ? g_calls.view_slot(static_cast<u32>(s)) : std::nullopt;
      const usize view = view_slot.value_or(0);
      // (lanes traced, candidates, commits, committed hits)
      const u32 lanes = cell(0);
      if (lanes == 0) continue;
      const auto per_lane = [&](usize i) { return static_cast<f64>(cell(i)) / static_cast<f64>(lanes); };
      site_lines.push_back(std::format(
          "{} (candidate body): {} lanes traced, {} candidates ({} per lane), {} commits ({} per lane), committed "
          "hits {}%",
          label, lanes, cell(1), fixed(per_lane(1), 2), cell(2), fixed(per_lane(2), 2), fixed(100.0 * per_lane(3), 2)));
      std::vector<std::string> more = samples(ready->counts_data, k, *hash, s, view, label);
      examples.insert(examples.end(), std::make_move_iterator(more.begin()), std::make_move_iterator(more.end()));
    }
    if (std::ranges::all_of(n, [](u64 v) { return v == 0; }) && site_lines.empty()) continue;
    const auto pper = [&](usize i) { return static_cast<f64>(n[i]) / frames; };
    programs.push_back(std::format(
        "{:016x}: structure views bound to a host top level {}, to the empty one {}, dispatches dropped before the "
        "host side was ready {}, bound with its walks {}; sites with a candidate body (lanes over these frames): {}",
        *hash, fixed(pper(kPBoundHost), 2), fixed(pper(kPBoundEmpty), 2), fixed(pper(kPDropped), 2),
        fixed(pper(kPWalksBound), 2), site_lines.empty() ? std::string("none") : join(site_lines, "; ")));
  }
  for (const auto& [hash, n] : declared_now) {
    const auto pper = [&](usize i) { return static_cast<f64>(n[i]) / frames; };
    programs.push_back(std::format(
        "{}: (a replacement with declared structure views) structure views bound to a host top level {}, to the "
        "empty one {}, dispatches dropped before the host side was ready {}",
        hash, fixed(pper(kPBoundHost), 2), fixed(pper(kPBoundEmpty), 2), fixed(pper(kPDropped), 2)));
  }
  emit(Level::Debug, std::format("  host ray tracing, query programs per frame: {}",
                                 programs.empty() ? std::string("none") : join(programs, " | ")));
  if (!examples.empty()) {
    emit(Level::Debug, std::format("  host ray tracing, committed hits' samples (lanes since the last report):\n{}",
                                   join(examples, "\n")));
  }
}

namespace detail {

void set_diagnostics(std::optional<bool> on) noexcept { g_forced.store(on ? (*on ? 1 : 0) : -1, kRelaxed); }

void set_line_sink(void (*sink)(std::string_view line)) noexcept { g_sink.store(sink, kRelaxed); }

void reset_diagnostics() {
  {
    const std::scoped_lock held(g_made_lock);
    g_made.clear();
  }
  {
    const std::scoped_lock held(g_ended_lock);
    g_ended.clear();
  }
  {
    const std::scoped_lock held(g_tops_lock);
    g_tops.clear();
  }
  {
    const std::scoped_lock held(g_bound_lock);
    g_bound.clear();
  }
  for (auto& row : g_leaves)
    for (auto& v : row) v.store(0, kRelaxed);
  {
    const std::scoped_lock held(g_mismatched_lock);
    g_mismatched.clear();
    g_mismatched_said = 0;
  }
  for (auto& v : g_transform_check) v.store(0, kRelaxed);
  {
    const std::scoped_lock held(g_declared_lock);
    g_declared.clear();
  }
  {
    const std::scoped_lock held(g_unbuilt_lock);
    g_unbuilt.clear();
  }
  {
    const std::scoped_lock held(g_last_lock);
    g_last.clear();
  }
  g_failures_seen.store(0, kRelaxed);
}

Sizes sizes() {
  Sizes s;
  {
    const std::scoped_lock held(g_made_lock);
    s.made = g_made.size();
  }
  {
    const std::scoped_lock held(g_tops_lock);
    s.tops = g_tops.size();
  }
  {
    const std::scoped_lock held(g_ended_lock);
    s.ended = g_ended.size();
  }
  {
    const std::scoped_lock held(g_bound_lock);
    s.bound = g_bound.size();
  }
  {
    const std::scoped_lock held(g_declared_lock);
    s.declared = g_declared.size();
  }
  {
    const std::scoped_lock held(g_unbuilt_lock);
    s.unbuilt = g_unbuilt.size();
  }
  s.leaves_read = g_leaves[1][kLStructures].load(kRelaxed);
  return s;
}

std::string display(f32 v) {
  if (std::isnan(v)) return "NaN";
  if (std::isinf(v)) return v < 0 ? "-inf" : "inf";
  const bool negative = std::signbit(v);
  const f32 abs = std::fabs(v);
  if (abs == 0.0f) return negative ? "-0" : "0";
  // The shortest digits that read back as `v`, as d.ddde[+-]XX.
  std::array<char, 64> buffer{};
  const auto done = std::to_chars(buffer.data(), buffer.data() + buffer.size(), abs, std::chars_format::scientific);
  const std::string_view text(buffer.data(), static_cast<usize>(done.ptr - buffer.data()));
  const usize e = text.find('e');
  std::string digits;
  for (const char ch : text.substr(0, e))
    if (ch != '.') digits += ch;
  int exponent = 0;
  const std::string_view exp_text = text.substr(e + 1);
  std::from_chars(exp_text.data() + (exp_text.starts_with('+') ? 1 : 0), exp_text.data() + exp_text.size(), exponent);
  // Where two texts of that length read back as `v` and `v` lies exactly between them, Rust takes the upper one
  // (to_chars takes the even one).
  {
    std::array<char, 200> exact{};
    const auto whole =
        std::to_chars(exact.data(), exact.data() + exact.size(), abs, std::chars_format::scientific, 150);
    std::string_view rest(exact.data(), static_cast<usize>(whole.ptr - exact.data()));
    rest = rest.substr(0, rest.find('e'));
    std::string every;
    for (const char ch : rest)
      if (ch != '.') every += ch;
    const std::string_view tail = std::string_view(every).substr(std::min(digits.size(), every.size()));
    const bool tie = tail.starts_with('5') && tail.find_first_not_of('0', 1) == std::string_view::npos;
    if (tie && every.compare(0, digits.size(), digits) == 0 && digits.find_first_not_of('9') != std::string::npos) {
      std::string upper = digits;
      for (usize i = upper.size(); i-- > 0;) {
        if (upper[i] != '9') {
          ++upper[i];
          break;
        }
        upper[i] = '0';
      }
      const std::string text_up =
          upper.substr(0, 1) + (upper.size() > 1 ? "." + upper.substr(1) : "") + "e" + std::to_string(exponent);
      f32 back = 0;
      const auto read = std::from_chars(text_up.data(), text_up.data() + text_up.size(), back);
      if (read.ec == std::errc() && back == abs) digits = std::move(upper);
    }
  }
  std::string out = negative ? "-" : "";
  const int point = exponent + 1;
  if (point <= 0) {
    out += "0.";
    out.append(static_cast<usize>(-point), '0');
    out += digits;
  } else if (static_cast<usize>(point) >= digits.size()) {
    out += digits;
    out.append(static_cast<usize>(point) - digits.size(), '0');
  } else {
    out += digits.substr(0, static_cast<usize>(point));
    out += '.';
    out += digits.substr(static_cast<usize>(point));
  }
  return out;
}

}  // namespace detail

}  // namespace larp::gpu::rt::diag
