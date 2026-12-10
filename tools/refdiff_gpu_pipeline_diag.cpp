// `refdiff gpu-pipeline-diag <n>` (refdiff-rs gpu_pipeline_diag: the
// diagnostics of pipeline.rs, pipeline/make.rs and pipeline/blobs.rs, each
// item as it is; its src/driver.rs draws the same): ten shaders of the cases'
// own (named and unnamed containers, two of them skipped by
// LARP_SKIP_PIPELINES, two of the decoration bake's), each translated, not
// translated or not yet tried; title pipelines of none to three of them (some
// the structure builder's); drops noted of them (none set, skipped, refused,
// not translated, being made), and for reasons alone; pipelines made, with a
// host pipeline or without; frames; the drops taken; shaders of the table
// translated through a stand-in translator or not, with LDS meetings, killed
// lanes going on with their quad and cross-lane reads; the blobs' counts; and
// the report's lines.
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "larp/gpu/pipeline_parts.h"
#include "larp/gpu/shader_cache.h"

using namespace larp;

namespace {

namespace pl = gpu::pipeline;
namespace sc = gpu::shader_cache;

constexpr std::string_view kSkipped = "0123456789abcdef, FEDCBA9876543210";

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

constexpr std::array<std::pair<std::string_view, std::string_view>, 10> kPool = {{
    {"vertex", "1111111111111111"},
    {"pixel", "c0a7fe77b1862e10"},
    {"pixel", "2222222222222222"},
    {"compute", "3333333333333333"},
    {"compute", "fedcba9876543210"},
    {"pixel", "0123456789abcdef"},
    {"vertex", "4444444444444444"},
    {"pixel", "280967ad158cee0b"},
    {"compute", "5555555555555555"},
    {"pixel", "6666666666666666"},
}};
constexpr std::array<std::string_view, 7> kNames = {
    std::string_view("\x00\x01PS_Shadow_abc123_Wrapped\x00rest", 31),
    "VS_Main_Wrapped tail",
    "no name here",
    "\xff"
    "CS_\xe9x_Wrapped..",
    "short",
    "A_Wrapped B_Wrapped",
    "_Wrapped!",
};
constexpr std::array<std::string_view, 6> kReasons = {
    "indirect kind 3: no signature",
    "a stage of the console's ray-tracing structure builder, which never runs",
    "list closed",
    "dispatch: no root signature",
    "zz last",
    "\xc3\x84 non-ascii",
};
constexpr std::array<std::string_view, 3> kStages = {"vertex", "pixel", "compute"};
constexpr std::array<i32, 4> kCodes = {static_cast<i32>(0x887a'0005u), static_cast<i32>(0x8007'0057u), 0, 1};

u64 g_frame = 0;

void line(std::string_view text) { std::printf("%.*s\n", static_cast<int>(text.size()), text.data()); }

u32 word_at(std::span<const u8> c, usize at) {
  if (c.size() < at + 4) return 0;
  u32 v;
  std::memcpy(&v, c.data() + at, 4);
  return v;
}

// The stand-in translator: the case's container says whether it translates,
// and its LDS meetings, kills and cross-lane reads.
sc::Translation translate(std::span<const u8> c) {
  if (word_at(c, 0x20) == 0) return std::unexpected(std::string("no such program"));
  gpu::HostShader h;
  h.lds_meetings = {word_at(c, 0x24), word_at(c, 0x28)};
  return h;
}

void word(std::vector<u8>& bytes, u32 v) {
  const auto* p = reinterpret_cast<const u8*>(&v);
  bytes.insert(bytes.end(), p, p + 4);
}

void drops() {
  line("drops:");
  for (const auto& [why, n] : pl::take_drops()) line(std::format("  {}: {}", why, n));
}

void reports(u32 which) {
  if (which == 0 || which == 4) pl::lds_meetings_report();
  if (which == 1 || which == 4) pl::lane_reads_report();
  if (which == 2 || which == 4) pl::live_quads_report();
  if (which == 3 || which == 4) pl::blobs_report();
}

int cases(u64 n) {
  pl::detail::set_diagnostics(true);
  pl::detail::set_line_sink(&line);
  pl::detail::set_skip_hashes(pl::detail::parse_skip_hashes(kSkipped));
  pl::PipelineHooks hooks;
  hooks.capture_op = [](usize list, const std::function<std::string()>& what) {
    line(std::format("  capture {}: {}", list, what()));
  };
  hooks.frame_current = [] { return g_frame; };
  pl::set_pipeline_hooks(hooks);
  sc::TranslatorHooks translator;
  translator.translate = translate;
  translator.live_quad_kills = [](std::span<const u8> c) -> usize { return word_at(c, 0x2c); };
  translator.lane_reads = [](std::span<const u8> c) {
    return std::array<usize, 3>{word_at(c, 0x30), word_at(c, 0x34), word_at(c, 0x38)};
  };
  sc::set_translator_hooks(translator);

  Mix m{0x5eed'0e1d};
  std::vector<std::shared_ptr<pl::Shader>> pool;
  for (usize i = 0; i < kPool.size(); ++i) {
    const auto [stage, hash] = kPool[i];
    const std::string_view name = kNames[i % kNames.size()];
    auto s = std::make_shared<pl::Shader>(stage, std::string(hash), std::vector<u8>(name.begin(), name.end()));
    const u32 state = m.below(3);
    if (state == 1) (void)s->translated();
    if (state == 2) s->set_translated(pl::Translated{});
    line(std::format("shader {}: {} {} {}", i, stage, hash,
                     std::array<std::string_view, 3>{"untried", "fails", "translated"}[state]));
    pool.push_back(std::move(s));
  }
  std::vector<std::pair<pl::This, std::shared_ptr<pl::make::Pending>>> pipelines;
  for (u64 c = 0; c < n; ++c) {
    const u32 op = m.below(16);
    if (op <= 2) {
      const bool none = pipelines.empty() || m.below(8) == 0;
      if (none) {
        line(std::format("case {}: note_drop none", c));
        pl::note_drop(nullptr);
      } else {
        const usize k = m.below(static_cast<u32>(pipelines.size()));
        line(std::format("case {}: note_drop p{}", c, k));
        pl::note_drop(pipelines[k].first);
      }
    } else if (op == 3) {
      const std::string_view why = kReasons[m.below(static_cast<u32>(kReasons.size()))];
      line(std::format("case {}: note_why {}", c, why));
      pl::note_why(std::string(why));
    } else if (op == 4) {
      const bool none = pipelines.empty() || m.below(8) == 0;
      const std::string_view why = kReasons[m.below(static_cast<u32>(kReasons.size()))];
      if (none) {
        line(std::format("case {}: note_why_of none {}", c, why));
        pl::note_why_of(nullptr, std::string(why));
      } else {
        const usize k = m.below(static_cast<u32>(pipelines.size()));
        line(std::format("case {}: note_why_of p{} {}", c, k, why));
        pl::note_why_of(pipelines[k].first, std::string(why));
      }
    } else if (op <= 6) {
      if (pipelines.empty()) {
        line(std::format("case {}: make nothing", c));
        continue;
      }
      const usize k = m.below(static_cast<u32>(pipelines.size()));
      const bool host = m.below(2) == 1;
      line(std::format("case {}: make p{} {}", c, k, host ? "with a host pipeline" : "without"));
      pl::make::Pending& p = *pipelines[k].second;
      const bool set = p.made.set(host ? std::make_unique<pl::HostPipeline>() : nullptr);
      pl::make::made_after_drops(p);
      if (!set) line("  made before");
    } else if (op == 7) {
      g_frame += m.below(3);
      line(std::format("case {}: frame {}", c, g_frame));
    } else if (op == 8) {
      std::printf("case %llu: ", static_cast<unsigned long long>(c));
      drops();
    } else if (op <= 10) {
      const std::string_view stage = kStages[m.below(3)];
      const bool ok = m.below(4) != 0;
      const u32 a = m.below(3);
      const u32 made = a == 0 ? m.below(5) : 0;
      const u32 b = m.below(3);
      const u32 left = b == 0 ? m.below(4) : 0;
      const u32 k = m.below(3);
      const u32 kills = k == 0 ? m.below(6) : 0;
      std::array<u32, 3> reads{};
      for (u32& r : reads) {
        const u32 d = m.below(3);
        r = d == 0 ? m.below(5) : 0;
      }
      std::vector<u8> bytes = {'D', 'X', 'B', 'C'};
      for (usize i = 0; i < 8; ++i) bytes.push_back(static_cast<u8>(c >> (8 * i)));
      bytes.insert(bytes.end(), 8, 0);
      bytes.insert(bytes.end(), {1, 0, 0, 0});
      word(bytes, 0x20);
      word(bytes, 0);
      word(bytes, ok ? 1 : 0);
      word(bytes, made);
      word(bytes, left);
      word(bytes, kills);
      for (const u32 r : reads) word(bytes, r);
      line(std::format("case {}: translate {} {} lds {}/{} kills {} reads {}/{}/{}", c, stage, ok ? "ok" : "fails",
                       made, left, kills, reads[0], reads[1], reads[2]));
      const auto s = pl::shader(stage, bytes);
      (void)s->translated();
      line(std::format("  as {}", s->hash));
    } else if (op == 11) {
      const u32 which = m.below(5);
      line(std::format("case {}: report {}", c, which));
      reports(which);
    } else if (op <= 13) {
      namespace bl = pl::blobs::detail;
      const u32 what = m.below(4);
      if (what == 0) {
        const u32 count = m.below(8);
        const u64 v = u64{m.below(1000)} * 12345;
        line(std::format("case {}: blobs count {} + {}", c, count, v));
        bl::add_count(static_cast<bl::Count>(count), v);
      } else if (what == 1) {
        const u32 t = m.below(5);
        const u32 kind = m.below(3);
        const u64 us = m.below(3'000'000);
        line(std::format("case {}: blobs time {} kind {} {} us", c, t, kind, us));
        bl::add_time(static_cast<bl::Time>(t), kind, us);
      } else if (what == 2) {
        const u32 kind = m.below(3);
        const u64 v = u64{m.below(8)} * 250'000;
        line(std::format("case {}: blobs bytes kind {} + {}", c, kind, v));
        bl::add_blob_bytes(kind, v);
      } else {
        const i32 code = kCodes[m.below(static_cast<u32>(kCodes.size()))];
        line(std::format("case {}: blobs refused {}", c, code));
        bl::add_refused(code);
      }
    } else {
      const bool empty = m.below(8) == 0;
      const usize count = empty ? 0 : 1 + usize{m.below(3)};
      pl::Shaders shaders;
      for (usize j = 0; j < count; ++j) shaders.push_back(pool[m.below(static_cast<u32>(pool.size()))]);
      const bool builder = m.below(6) == 0;
      std::string hashes;
      for (const auto& s : shaders) hashes += (hashes.empty() ? "" : ", ") + s->hash;
      line(std::format("case {}: pipeline p{} of [{}]{}", c, pipelines.size(), hashes, builder ? " (builder)" : ""));
      auto host = pl::make::Pending::described(shaders, nullptr, "");
      const pl::This self = pl::detail::new_pipeline(std::move(shaders), host, builder);
      pipelines.emplace_back(self, std::move(host));
    }
  }
  line("end:");
  drops();
  reports(4);
  std::fflush(stdout);
  return 0;
}

}  // namespace

// The mode of this file; -1 where `argv[1]` is not it.
int gpu_pipeline_diag_run(int argc, char** argv) {
  if (argc >= 3 && std::strcmp(argv[1], "gpu-pipeline-diag") == 0) return cases(std::strtoull(argv[2], nullptr, 10));
  return -1;
}
