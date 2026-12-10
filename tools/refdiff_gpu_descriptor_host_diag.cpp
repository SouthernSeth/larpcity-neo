// `refdiff gpu-descriptor-host-diag <n>` (refdiff-rs gpu_descriptor_host_diag:
// descriptor.rs and descriptor/stage.rs as they are, and the items of
// descriptor/host.rs and resource.rs its build.rs names, copied as they are,
// built with the diagnostics feature; its src/driver.rs draws the same): a
// title view heap in memory of ours written with constant views, placed
// views of buffers and textures (some the registry's, by the hooks' rule),
// null views of the title's and views of objects, the objects let go; then of
// descriptor_host.h's diagnostics: what describe_pick, pick_key and
// describe_slot say of a slot made from a slot's record, from nothing, from a
// record named another texture since or from no view, holding a host resource
// or none (its shape; real resources on the Rust's side), its null reason,
// with the title's slots clamped or not; what make_from tells slotfree when a
// slot is made null; buffer views left null (told at each doubling),
// refusals, structured views off 16 bytes, buffer views made by how, buffer
// views made null; drawstat's counts, spans and fewest free slots, joined
// every 256 binds, and its report with the device writes; and the texture
// check of staged views' kept textures. Times (`<n>.<n> ms`) are said as
// `T ms`: they are the processor's. The parts of HostHeap that read its own
// state (under its locks) are tests/unit/gpu/descriptor_host_diag_test.cpp's.
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include "larp/gpu/descriptor.h"
#include "larp/gpu/descriptor_host.h"
#include "larp/gpu/resource.h"

using namespace larp;

namespace {

namespace ds = gpu::descriptor;
namespace dh = gpu::descriptor::host;
namespace dw = gpu::descriptor::host::drawstat;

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

constexpr std::array<u64, 5> kPlaces = {0x10'0000, 0x10'0040, 0x20'0000, 0x3'0000'0000, 0x10'0080};
constexpr std::array<u32, 3> kWidths = {0x100, 0x1000, 0x1'0000};
constexpr std::array<u32, 3> kFormats = {0, 39, 28};
constexpr std::array<u32, 2> kStrides = {0, 16};
constexpr std::array<u64, 3> kCbvAddresses = {0x1000, 0x7f'1234'5600, 0x2000'0000};
constexpr std::array<usize, 2> kResources = {0x1'0000, 0x2'0000};
constexpr std::array<u8, 7> kWhys = {0, 1, 5, 9, 19, 14, 4};
constexpr std::array<u8, 8> kBufferWhys = {11, 12, 13, 14, 15, 16, 17, 18};
constexpr std::array<u64, 4> kAddresses = {0x1000, 0x10'0000, 0x7f'0000'1230, u64{1} << 40};
constexpr std::array<u64, 3> kLens = {16, 0x100, 0x1'0000};
constexpr std::array<u64, 3> kElements = {4, 12, 16};
constexpr std::array<u32, 10> kRefusalFormats = {0, 1, 2, 27, 28, 39, 40, 53, 61, 10};
constexpr std::array<u64, 4> kFirsts = {0, 1, 5, u64{1} << 40};
constexpr std::array<u32, 3> kCounts = {0, 1, 64};
constexpr std::array<u64, 5> kUnits = {0, 1, 4, 12, 16};
constexpr std::array<u64, 3> kWidthsHost = {0, 0x100, 0x1000};
constexpr std::array<u64, 5> kOffsets = {0, 4, 8, 16, 20};
constexpr std::array<u64, 3> kShapeFirsts = {0, 1, 3};
constexpr std::array<u32, 3> kShapeCounts = {1, 3, 4};
constexpr std::array<u32, 4> kShapeStrides = {0, 4, 12, 16};
constexpr std::array<u32, 4> kHowFormats = {0, 39, 28, 2};
constexpr std::array<std::pair<usize, usize>, 5> kSpans = {{{dw::kTables, dw::kTablesT},
                                                            {dw::kMade, dw::kMadeT},
                                                            {dw::kLockWaits, dw::kLockT},
                                                            {dw::kReadable, dw::kReadableT},
                                                            {dw::kListBinds, dw::kListT}}};
constexpr std::array<f64, 4> kFrames = {1.0, 2.0, 4.0, 0.5};
constexpr std::array<u64, 3> kHighest = {0, 5, 64};
// The shapes of the Rust's host resources: a buffer, 2D, 2D array, 3D and 1D textures.
constexpr std::array<dh::detail::KeptShape, 5> kKept = {
    {{1, 4096, 1, 1, 1, 0}, {3, 64, 32, 1, 1, 28}, {3, 16, 16, 4, 3, 2}, {4, 8, 8, 4, 1, 10}, {2, 128, 1, 1, 2, 61}}};

// `<n>.<n> ms` as `T ms` (the processor's times).
std::string times(std::string_view line) {
  std::string out;
  usize i = 0;
  const auto digit = [](char c) { return c >= '0' && c <= '9'; };
  while (i < line.size()) {
    if (digit(line[i]) && (i == 0 || !digit(line[i - 1]))) {
      usize j = i;
      while (j < line.size() && digit(line[j])) ++j;
      if (j + 5 <= line.size() && line[j] == '.' && digit(line[j + 1]) && line.substr(j + 2, 3) == " ms") {
        out += "T ms";
        i = j + 5;
        continue;
      }
      out += line.substr(i, j - i);
      i = j;
      continue;
    }
    out += line[i++];
  }
  return out;
}

void sink(std::string_view line) {
  const std::string text = times(line);
  std::fwrite(text.data(), 1, text.size(), stdout);
  std::fputc('\n', stdout);
}

std::array<std::array<u64, 11>, 2> g_how{};

std::string_view why_name(u8 why) {
  static constexpr std::array<std::string_view, 6> kNames = {"none",      "no entry", "another description",
                                                             "no memory", "refused",  "not filled"};
  if (why <= 5) return kNames[why];
  if (why == 19) return "structured, read raw";
  if (why >= 10) return "a buffer's reason";
  return "an old reason";
}

u64 arena(usize bytes) {
  auto* const v = new u64[bytes / 8 + 8]();
  return (reinterpret_cast<u64>(v) + 63) & ~u64{63};
}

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

struct Placed {
  std::array<u32, 14> resource{};
  std::array<u32, 16> desc{};
};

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
  p.resource[6] = 16;
  p.resource[8] = 28;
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

// The record key a slot holds (0 for no view record).
u64 key_of(u64 handle) {
  u32 w[3];
  ds::read_record(handle, w);
  return w[0] == ds::kViewTag ? u64{w[2]} << 32 | u64{w[1]} : 0;
}

// A view of an object (whose host side this program cannot ask for).
bool of_object(const std::optional<ds::View>& v) {
  if (!v) return false;
  if (const auto* s = std::get_if<ds::Shader>(&*v)) return s->resource != 0;
  if (const auto* u = std::get_if<ds::Unordered>(&*v)) return u->resource != 0;
  return false;
}

void hooks() {
  ds::DescriptorHooks d = ds::descriptor_hooks();
  d.texevents_takes = [](const ds::View& v) {
    const auto* p = std::get_if<ds::Placed>(&v);
    return p != nullptr && !p->unordered && p->resource[0] != 1 && p->resource[4] == 0x1000;
  };
  ds::set_descriptor_hooks(d);
  dh::HostHooks h = dh::host_hooks();
  h.texevents_peek_ready = [](const ds::View& v) -> std::optional<bool> {
    const auto* p = std::get_if<ds::Placed>(&v);
    if (p == nullptr) return std::nullopt;
    switch (p->desc[0]) {
      case 0:
        return true;
      case 39:
        return false;
      default:
        return std::nullopt;
    }
  };
  h.nullviews_made = [](u8 why) { std::printf("nullviews made %u\n", unsigned{why}); };
  h.nullviews_made_null = [](u8 why) { std::printf("nullviews made null %u\n", unsigned{why}); };
  h.nullviews_name = &why_name;
  h.nullviews_count_how = [](bool unordered, usize how) { ++g_how[unordered ? 1 : 0][how]; };
  // A copy at every address whose 4 KiB page is not a multiple of 3, on the
  // card at the address plus 2^40.
  h.shadow_find = [](u64 address, u64) -> dh::Shadow {
    if ((address >> 12) % 3 == 0) return nullptr;
    return std::make_shared<int>(0);
  };
  h.shadow_gpu = [](const void*, u64 address) { return address + (u64{1} << 40); };
  h.tablefill_line = [](f64 frames) { sink(std::format("  tablefill line {}", frames)); };
  dh::set_host_hooks(h);
}

int cases(u64 n) {
  dh::detail::set_diagnostics(true);
  dh::detail::set_line_sink(&sink);
  dh::detail::reset_diagnostics();
  hooks();
  const u64 views = heap(ds::kViews, 64, ds::kShaderVisible, 32);
  const u64 outside = arena(64);
  Mix m{5150};
  for (u64 c = 0; c < n; ++c) {
    std::printf("%llu ", static_cast<unsigned long long>(c));
    std::fflush(stdout);
    const u32 what = m.below(16);
    if (what == 0) {
      const u64 slot = views + u64{m.below(64)} * 32;
      const u64 address = kCbvAddresses[m.below(3)];
      const std::array<u32, 4> desc = {static_cast<u32>(address), static_cast<u32>(address >> 32), 0x100, 0};
      ds::create_cbv(nullptr, &desc, slot);
      std::printf("cbv %llx\n", static_cast<unsigned long long>(key_of(slot)));
    } else if (what >= 1 && what <= 3) {
      const u64 slot = views + u64{m.below(64)} * 32;
      const u64 place = kPlaces[m.below(5)];
      const Placed p = placed(m, what == 3, place);
      if (what == 2)
        ds::create_placed_uav(nullptr, &p.resource, &p.desc, slot);
      else
        ds::create_placed_srv(nullptr, &p.resource, &p.desc, slot);
      std::printf("placed %u %llx\n", what, static_cast<unsigned long long>(key_of(slot)));
    } else if (what == 4) {
      const u64 slot = views + u64{m.below(64)} * 32;
      const u32 object = m.below(3);
      const bool with = m.below(2) == 1;
      const std::array<u32, 10> desc = {28, 4, 0x1688, 0, 0, 1, 0, 0, 0, 0};
      const usize r = object == 0 ? kResources[m.below(2)] : 0;
      ds::create_srv(nullptr, reinterpret_cast<gpu::object::This>(r), with ? &desc : nullptr, slot);
      std::printf("srv %llx\n", static_cast<unsigned long long>(key_of(slot)));
    } else if (what == 5) {
      ds::forget(kResources[m.below(2)]);
      std::printf("forget\n");
    } else if (what == 6 || what == 7) {
      // A slot of a heap, what it was made from, what it holds.
      const bool sampler = m.below(8) == 0;
      const u32 limit = m.below(3) == 0 ? 60 : 0;
      const u32 index = m.below(72);
      const u64 from = views + u64{m.below(64)} * 32;
      std::optional<u64> handle;
      switch (m.below(5)) {
        case 0:
          break;
        case 1:
          handle = 0;
          break;
        case 2:
          handle = views + u64{m.below(64)} * 32;
          break;
        case 3:
          handle = from;
          break;
        default:
          handle = outside;
          break;
      }
      u64 made = 0;
      switch (m.below(5)) {
        case 0:
          break;
        case 1:
        case 2:
          made = key_of(from);
          break;
        case 3:
          made = ~u32{0};
          break;
        default:
          made = u64{0x7fff'fff0} << 32 | 5;
          break;
      }
      const u32 held = m.below(6);
      const u8 why = kWhys[m.below(7)];
      const dh::By by = std::array{dh::By::Write, dh::By::Draw, dh::By::Drain}[m.below(3)];
      const bool again = m.below(2) == 1;
      ds::set_view_title_limit(limit);
      // The Rust's heap: 64 title slots, 70 in all; no null reasons in a sampler heap.
      const bool in_title = index < 64;
      const u64 made_at = in_title ? made : 0;
      std::optional<dh::detail::KeptShape> kept;
      if (index < 70 && held < 5) kept = kKept[held];
      const u8 why_at = !sampler && index < 70 ? why : 0;
      std::optional<ds::View> made_view;
      if (made == key_of(from) && made != 0) made_view = ds::view(from);
      if (what == 6) {
        std::printf("pick %s\n", dh::detail::describe_pick(sampler, 64, index, handle, made_at, kept, why_at).c_str());
        const dh::HostHeap::PickKey key =
            dh::detail::pick_key(sampler, 64, index, handle, made_at, kept ? usize{1} : usize{0});
        std::printf("key %llx %s %llx %u\n", static_cast<unsigned long long>(key.made),
                    key.kept != 0 ? "true" : "false", static_cast<unsigned long long>(key.title), unsigned{key.ready});
        if (of_object(made_view)) {
          std::printf("slot skipped\n");
        } else {
          const std::optional<std::string> slot = in_title ? dh::detail::describe_slot(made_at) : std::nullopt;
          std::printf("%s\n", slot ? ("slot " + *slot).c_str() : "slot none");
        }
      } else if (of_object(made_view) || !in_title) {
        std::printf("nulled skipped\n");
      } else {
        std::printf("nulled %s\n", dh::detail::nulled_what(made).c_str());
        std::printf("how %s\n", dh::detail::nulled_how(made, by, again, kept.has_value(), why_at).c_str());
      }
      ds::set_view_title_limit(0);
    } else if (what == 8) {
      const u8 why = kBufferWhys[m.below(8)];
      const bool unordered = m.below(2) == 1;
      const u64 address = kAddresses[m.below(4)];
      const u64 len = kLens[m.below(3)];
      const u64 element = kElements[m.below(3)];
      const u64 first = m.below(4);
      dh::detail::left_null(why, unordered, address, len, element, first);
      std::printf("left\n");
    } else if (what == 9) {
      const u32 format = kRefusalFormats[m.below(10)];
      const u64 first = kFirsts[m.below(4)];
      const u32 count = kCounts[m.below(3)];
      const bool raw = m.below(2) == 1;
      const u64 unit = kUnits[m.below(5)];
      const u64 width = kWidthsHost[m.below(3)];
      const u64 offset = kOffsets[m.below(5)];
      const u64 sfirst = kShapeFirsts[m.below(3)];
      const u32 scount = kShapeCounts[m.below(3)];
      const u32 stride = kShapeStrides[m.below(4)];
      std::printf("refusal %u off16 %s\n", unsigned{dh::detail::refusal(format, first, count, raw, unit, width)},
                  dh::detail::structured_off_16(offset, sfirst, scount, stride) ? "true" : "false");
    } else if (what == 10) {
      const bool unordered = m.below(2) == 1;
      const u32 format = kHowFormats[m.below(4)];
      const u64 first = kShapeFirsts[m.below(3)];
      const u32 count = kShapeCounts[m.below(3)];
      const u32 stride = kShapeStrides[m.below(4)];
      const bool title_raw = m.below(2) == 1;
      std::optional<u32> shift;
      if (const u32 s = m.below(5); s != 0) shift = (s - 1) * 4;
      const u64 offset = kOffsets[m.below(5)];
      dh::detail::made_how(unordered, format, first, count, stride, title_raw, shift, offset);
      std::string row;
      for (const u64 k : g_how[unordered ? 1 : 0]) row += std::format("{}{}", row.empty() ? "" : " ", k);
      std::printf("how %s\n", row.c_str());
    } else if (what == 11) {
      dh::detail::null_buffer(kBufferWhys[m.below(8)]);
      std::printf("null buffer\n");
    } else if (what == 12) {
      const u32 adds = m.below(6);
      for (u32 k = 0; k < adds; ++k) {
        const usize at = m.below(static_cast<u32>(dw::kN));
        const u64 by = m.below(1000);
        dw::add(at, by);
      }
      const u32 spans = m.below(4);
      for (u32 k = 0; k < spans; ++k) {
        const auto [count, time] = kSpans[m.below(5)];
        const dw::Span span(count, time);
      }
      if (m.below(4) == 0) dw::free_left(m.below(5000));
      if (m.below(3) == 0)
        for (int k = 0; k < 256; ++k) const dw::Span span(dw::kTables, dw::kTablesT);
      std::printf("drawstat\n");
    } else if (what == 13 && m.below(3) != 0) {
      std::printf("no report\n");
    } else if (what == 13) {
      const f64 frames = kFrames[m.below(4)];
      const u64 highest = kHighest[m.below(3)];
      const u64 past = m.below(3);
      const u32 limit = m.below(2) == 0 ? 60 : 0;
      dh::g_device_writes[0].store(highest);
      dh::g_device_writes[1].store(past);
      ds::set_view_title_limit(limit);
      std::printf("%s", std::format("report {}\n", frames).c_str());
      std::fflush(stdout);
      dw::line(frames);
      ds::set_view_title_limit(0);
    } else {
      const u64 slot = views + u64{m.below(64)} * 32;
      const u32 placed_as = m.below(3);
      const bool cast = m.below(2) == 1;
      const bool twin = m.below(4) == 0;
      const bool alias = m.below(3) == 0;
      const std::optional<ds::View> view = ds::view(slot);
      // (Neo's texture_at makes an object for a placed texture's memory, which
      // the Rust's stand-in does not: those views are left out.)
      const auto* const p = view ? std::get_if<ds::Placed>(&*view) : nullptr;
      const bool placed_texture = p != nullptr && !p->unordered && p->resource[0] != 1 && p->resource[4] != 0x1000;
      if (view && !of_object(view) && !placed_texture) {
        dh::TextureUse kept;
        if (placed_as == 1) kept.placed = *view;
        if (placed_as == 2) kept.placed = ds::View(ds::Shader{0, std::nullopt});
        kept.side.cast = cast;
        if (twin) kept.side.twin = std::make_shared<gpu::resource::Twin>();
        if (alias) kept.side.alias = 0x1234;
        dh::texture_check::compare(*view, kept);
        std::printf("check\n");
      } else {
        std::printf("check skipped\n");
      }
    }
    std::fflush(stdout);
  }
  dh::detail::set_line_sink(nullptr);
  dh::detail::set_diagnostics(std::nullopt);
  return 0;
}

}  // namespace

// The mode of this file; -1 where `argv[1]` is not it.
int gpu_descriptor_host_diag_run(int argc, char** argv) {
  if (argc >= 3 && std::strcmp(argv[1], "gpu-descriptor-host-diag") == 0)
    return cases(std::strtoull(argv[2], nullptr, 10));
  return -1;
}
