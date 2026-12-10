// `refdiff gpu-descriptor-diag <n>` (refdiff-rs gpu_descriptor_diag:
// descriptor.rs and descriptor/stage.rs as they are, and descriptor/host.rs's
// raw view shifts to `shifts_line` as they are, built with the diagnostics
// feature; its src/driver.rs draws the same): with no host heap and no
// device, three heaps in memory of ours (a shader-visible view heap, a
// shader-visible sampler heap, a view heap shaders do not see); constant
// buffer views and placed views of buffers and textures written (whole in
// their records or table entries), some of mip handles (an event's record),
// placed views written on another thread (their shapes found in the index),
// views of resource objects and their release; what a slot's record names
// (`named`), the slot scribbled over now and then; changes and leavings told
// to the stage, lists made live and ended; raw view shifts stored to a table;
// bursts of placed buffer views (their ways counted); the counts the host side
// adds (makings, records); and the report: the makings line, `stage::line`
// (with the shifts', shapes' and records' lines first) and `views_kept` but
// its byte estimate (which counts each program's own containers).
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <memory>
#include <string>
#include <thread>
#include <variant>
#include <vector>

#include "larp/gpu/descriptor.h"
#include "larp/gpu/descriptor_host.h"
#include "larp/gpu/descriptor_stage.h"

using namespace larp;

namespace {

namespace ds = gpu::descriptor;
namespace st = gpu::descriptor::stage;

struct Mix {
  u64 s;
  u64 next() {
    u64 z = (s += 0x9e37'79b9'7f4a'7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58'476d'1ce4'e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d0'49bb'1331'11ebull;
    return z ^ (z >> 31);
  }
  u32 below(u32 n) { return static_cast<u32>(next() % n); }
};

constexpr u64 kMip = u64{1} << 62;
constexpr std::array<u64, 6> kPlaces = {0x10'0000,     0x10'0040,    0x20'0000,
                                        0x3'0000'0000, u64{1} << 41, kMip | u64{5} << 24 | 1};
constexpr std::array<u32, 3> kWidths = {0x100, 0x1000, 0x1'0000};
constexpr std::array<u32, 3> kFormats = {0, 39, 28};
constexpr std::array<u32, 2> kStrides = {0, 16};
constexpr std::array<u64, 4> kCbvAddresses = {0x1000, 0x7f'1234'5600, u64{1} << 47, 0x2000'0000};
constexpr std::array<u32, 5> kCbvSizes = {0x100, 0x300, (u32{1} << 14) + 1, 0x1'0000, 0x40'0000};
constexpr std::array<usize, 4> kResources = {0x1'0000, 0x2'0000, 0x3'0000, 0x4'0000};
constexpr std::array<u64, 3> kChangeStarts = {0x10'0000, 0x20'0000, 0x3'0000'0000};
constexpr std::array<u64, 3> kChangeLens = {1, 0x100, 0x10'0000};
constexpr std::array<u32, 4> kShifts = {0, 4, 8, 12};
constexpr std::array<u32, 3> kScribbles = {0, 0x1234, ds::kViewTag};
constexpr std::array<f64, 4> kFrames = {1.0, 2.0, 4.0, 0.5};

void sink(std::string_view line) {
  std::fwrite(line.data(), 1, line.size(), stdout);
  std::fputc('\n', stdout);
}

// Memory of ours for a heap's descriptors, 64-byte aligned (kept for the run).
u64 arena(usize bytes) {
  auto* const v = new u64[bytes / 8 + 8]();
  return (reinterpret_cast<u64>(v) + 63) & ~u64{63};
}

// A heap's description and the placement newer titles pass after it.
struct Described {
  ds::HeapDesc desc;
  ds::Placement placement;
};

u64 heap(u32 kind, u32 count, u32 flags, u64 step) {
  const u64 start = arena(static_cast<usize>(count * step));
  const Described d{{kind, count, flags, 0}, {start, count * step}};
  gpu::object::This out = nullptr;
  (void)ds::create_heap(nullptr, &d.desc, &ds::kHeapIids[0], &out);
  return start;
}

std::string words(std::span<const u32> w) {
  std::string out;
  for (usize i = 0; i < w.size(); ++i) out += std::format("{}{:x}", i == 0 ? "" : ",", w[i]);
  return out;
}

std::string desc_text(const std::optional<std::array<u32, 10>>& d) { return d ? words(*d) : std::string("-"); }

std::string view_text(const ds::View& v) {
  if (const auto* c = std::get_if<ds::Constant>(&v)) return std::format("constant {:x} {}", c->address, c->size);
  if (const auto* s = std::get_if<ds::Shader>(&v))
    return std::format("shader {:x} {}", s->resource, desc_text(s->desc));
  if (const auto* u = std::get_if<ds::Unordered>(&v))
    return std::format("unordered {:x} {:x} {}", u->resource, u->counter, desc_text(u->desc));
  if (const auto* s = std::get_if<ds::Sampler>(&v)) return "sampler " + words(s->desc);
  if (const auto* s = std::get_if<ds::ConsoleSampler>(&v)) return "console sampler " + words(s->desc);
  const auto& p = std::get<ds::Placed>(v);
  return std::format("placed {} {} {}", p.unordered ? 1 : 0, words(p.resource), words(p.desc));
}

std::string named(u64 handle) {
  const ds::Named n = ds::named(handle);
  switch (n.kind) {
    case ds::Named::Kind::Outside:
      return "outside";
    case ds::Named::Kind::None:
      return std::format("none {:x}", n.word);
    case ds::Named::Kind::Ended:
      return "ended";
    case ds::Named::Kind::View:
      return "view " + view_text(*n.view);
  }
  return {};
}

struct Placed {
  std::array<u32, 14> resource{};
  std::array<u32, 16> desc{};
};

// A placed view's descriptions: of a buffer (`texture` false) or a 2D
// texture, at place `place`.
Placed placed(Mix& m, bool texture, u64 place) {
  const u32 width = kWidths[m.below(3)];
  const u32 junk = m.below(4);
  const u32 format = kFormats[m.below(3)];
  const u32 stride = kStrides[m.below(2)];
  const u32 flags = m.below(2);
  Placed p;
  p.resource[0] = texture ? 3 : 1;
  p.resource[1] = junk;
  p.resource[4] = width;
  p.resource[13] = junk;
  p.desc[0] = format;
  p.desc[1] = texture ? 4 : 1;
  p.desc[2] = 0x1688;
  p.desc[6] = width / 16;
  p.desc[7] = stride;
  p.desc[8] = flags;
  p.desc[10] = static_cast<u32>(place);
  p.desc[11] = static_cast<u32>(place >> 32);
  return p;
}

int cases(u64 n) {
  ds::detail::set_diagnostics(true);
  ds::detail::set_line_sink(&sink);
  st::install();
  const u64 views = heap(ds::kViews, 64, ds::kShaderVisible, 32);
  const u64 samplers = heap(ds::kSamplers, 8, ds::kShaderVisible, 16);
  const u64 quiet = heap(ds::kViews, 8, 0, 32);
  const ds::host::Shifts shifts(reinterpret_cast<u32*>(arena(usize{4} << 21)));
  const u64 outside = arena(64);
  std::vector<std::unique_ptr<st::Live>> lives;
  Mix m{4404};
  for (u64 c = 0; c < n; ++c) {
    std::printf("%llu ", static_cast<unsigned long long>(c));
    const u32 what = m.below(18);
    if (what == 0) {
      const u64 slot = views + u64{m.below(64)} * 32;
      const u64 address = kCbvAddresses[m.below(4)];
      const u32 size = kCbvSizes[m.below(5)];
      const std::array<u32, 4> desc = {static_cast<u32>(address), static_cast<u32>(address >> 32), size, 0};
      ds::create_cbv(nullptr, &desc, slot);
      std::printf("cbv %s\n", named(slot).c_str());
    } else if (what == 1 || what == 2) {
      const u64 slot = views + u64{m.below(64)} * 32;
      const u64 place = kPlaces[m.below(6)];
      const Placed p = placed(m, false, place);
      if (what == 1)
        ds::create_placed_srv(nullptr, &p.resource, &p.desc, slot);
      else
        ds::create_placed_uav(nullptr, &p.resource, &p.desc, slot);
      std::printf("placed %u %s\n", what, named(slot).c_str());
    } else if (what == 3) {
      const u64 slot = views + u64{m.below(64)} * 32;
      const u64 place = kPlaces[m.below(5)];
      const Placed p = placed(m, true, place);
      ds::create_placed_srv(nullptr, &p.resource, &p.desc, slot);
      std::printf("texture %s\n", named(slot).c_str());
    } else if (what == 4) {
      const u64 slot = views + u64{m.below(64)} * 32;
      const u64 index = m.below(3);
      const u64 generation = u64{m.below(2)} + 1;
      const Placed p = placed(m, true, kMip | generation << 24 | index);
      ds::write_mip_view(slot, ds::Placed{false, p.resource, p.desc});
      std::printf("mip %s\n", named(slot).c_str());
    } else if (what == 5) {
      const u64 slot = views + u64{m.below(64)} * 32;
      const usize r = kResources[m.below(4)];
      const bool with = m.below(2) == 1;
      const std::array<u32, 10> desc = {28, 4, 0x1688, 0, 0, 1, 0, 0, 0, 0};
      ds::create_srv(nullptr, reinterpret_cast<gpu::object::This>(r), with ? &desc : nullptr, slot);
      std::printf("srv %s\n", named(slot).c_str());
    } else if (what == 6) {
      ds::forget(kResources[m.below(4)]);
      std::printf("forget %llu\n", static_cast<unsigned long long>(ds::ended_count()));
    } else if (what == 7) {
      u64 handle = outside;
      switch (m.below(4)) {
        case 0:
          handle = views + u64{m.below(64)} * 32;
          break;
        case 1:
          handle = samplers + u64{m.below(8)} * 16;
          break;
        case 2:
          handle = quiet + u64{m.below(8)} * 32;
          break;
        default:
          break;
      }
      std::printf("named %s\n", named(handle).c_str());
    } else if (what == 8) {
      const u64 slot = views + u64{m.below(64)} * 32;
      const u32 word = kScribbles[m.below(3)];
      const u32 i = m.below(8);
      u32 generation = 0;
      switch (m.below(4)) {
        case 0:
          generation = 1;
          break;
        case 1:
          generation = 2;
          break;
        case 2:
          generation = u32{1} << 30 | m.below(4);
          break;
        default:
          generation = u32{2} << 30 | m.below(4) << 8;
          break;
      }
      const std::array<u32, 3> w = {word, i, generation};
      std::memcpy(reinterpret_cast<void*>(slot), w.data(), sizeof w);
      std::printf("scribble %s\n", named(slot).c_str());
    } else if (what == 9) {
      const u64 start = kChangeStarts[m.below(3)];
      const u64 len = kChangeLens[m.below(3)];
      st::changed(start, start + len);
      std::printf("changed %llu\n", static_cast<unsigned long long>(st::seq()));
    } else if (what == 10) {
      const u64 start = kChangeStarts[m.below(3)];
      const u64 len = kChangeLens[m.below(3)];
      st::left(start, start + len);
      std::printf("left\n");
    } else if (what == 11) {
      if (lives.size() < 3 && m.below(2) == 0) {
        auto live = std::make_unique<st::Live>();
        const u64 serial = live->begin();
        lives.push_back(std::move(live));
        std::printf("live %llu\n", static_cast<unsigned long long>(serial));
      } else if (!lives.empty()) {
        const usize at = m.below(static_cast<u32>(lives.size()));
        lives[at]->end();
        lives.erase(lives.begin() + static_cast<std::ptrdiff_t>(at));
        std::printf("end\n");
      } else {
        std::printf("none live\n");
      }
    } else if (what == 12) {
      const u32 index = m.below(8);
      const u32 shift = kShifts[m.below(4)];
      const bool none = m.below(8) == 0;
      ds::host::write_shift(none ? nullptr : &shifts, index, shift);
      std::printf("shift\n");
    } else if (what == 13) {
      const u64 slot = views + u64{m.below(64)} * 32;
      const u64 place = kPlaces[m.below(4)];
      const Placed p = placed(m, false, place);
      std::thread([&] { ds::create_placed_srv(nullptr, &p.resource, &p.desc, slot); }).join();
      std::printf("elsewhere %s\n", named(slot).c_str());
    } else if (what == 14) {
      const usize k = m.below(5);
      const u32 times = m.below(3) + 1;
      for (u32 t = 0; t < times; ++t) ds::makings::add(k);
      std::printf("making %zu\n", k);
    } else if (what == 15) {
      const usize k = 2 + usize{m.below(4)};
      ds::records::add(k);
      std::printf("record %zu\n", k);
    } else if (what == 16) {
      // Enough placed buffer views that a thread's counts of their ways go to
      // the totals (stage::ways::kTogether).
      const u64 slot = views + u64{m.below(64)} * 32;
      for (int k = 0; k < 40; ++k) {
        const u64 place = kPlaces[m.below(4)];
        const bool unordered = m.below(4) == 0;
        const Placed p = placed(m, false, place);
        if (unordered)
          ds::create_placed_uav(nullptr, &p.resource, &p.desc, slot);
        else
          ds::create_placed_srv(nullptr, &p.resource, &p.desc, slot);
      }
      std::printf("burst %s\n", named(slot).c_str());
    } else {
      const f64 frames = kFrames[m.below(4)];
      std::printf("%s", std::format("report {}\n", frames).c_str());
      ds::makings::line();
      st::line(frames);
      const std::array<u64, 8> v = ds::views_kept();
      std::printf("views kept %llu %llu %llu %llu %llu %llu %llu\n", static_cast<unsigned long long>(v[0]),
                  static_cast<unsigned long long>(v[1]), static_cast<unsigned long long>(v[3]),
                  static_cast<unsigned long long>(v[4]), static_cast<unsigned long long>(v[5]),
                  static_cast<unsigned long long>(v[6]), static_cast<unsigned long long>(v[7]));
    }
  }
  return 0;
}

}  // namespace

// The mode of this file; -1 where `argv[1]` is not it.
int gpu_descriptor_diag_run(int argc, char** argv) {
  if (argc >= 3 && std::strcmp(argv[1], "gpu-descriptor-diag") == 0) return cases(std::strtoull(argv[2], nullptr, 10));
  return -1;
}
