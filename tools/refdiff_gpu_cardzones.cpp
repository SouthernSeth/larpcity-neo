// `refdiff gpu-cardzones <n>` (refdiff-rs gpu_cardzones: cardzones.rs on a WARP
// device, its src/driver.rs draws the same cases): the program and pipeline
// names from a names file, then cases of marks on four host lists (by kind
// and name, the layer's own, under the title's phases), closes, landings on
// either host queue with the card's timestamps drawn, discards, waits put on
// the queues, sends and what they noted, the layer's own lists (begun,
// closed, placed, sent with a flight, landed, unread) and a list its owner
// lands; each case ends with frames presented and the report. The trace of a
// case says what the calls gave: the phase before, a landed list's close, a
// send's note, a flight's layers, the layers left in it.
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <format>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "larp/gpu/cardzones.h"
#include "larp/gpu/pipeline.h"

using namespace larp;

namespace {

namespace cz = gpu::cardzones;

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

// LARP_SHADER_NAMES's file: a name, a line ending in CR LF, an empty name, a
// third column, a line with no tab, a hash named twice (the last wins).
constexpr const char* kNamesFile =
    "0aa1\tShadowVS\n0bb1\tLightPS\r\n0cc1\t\n0dd1\tBlur\textra\nbadline\n0bb1\tLightPS2\n";

constexpr std::array<const char*, 8> kMarkNames = {
    "draws: vs 0aa1 + ps 0bb1",
    "draws: vs 0aa2 + ps 0bb1",
    "draws: vs 0aa3 + ps 0bb2",
    "draws: ms 0cc1 + ps 0bb3",
    "cs 0dd1",
    "cs 0dd2",
    "targets 1",
    "targets 2",
};
constexpr const char* kOwnCopy = "layer: a copy of ours";
const std::array<const char*, 3> kOwnNames = {cz::kStart, cz::kAfterUpscaler, kOwnCopy};
constexpr std::array<const char*, 4> kScopes = {nullptr, "phase: shadows", "phase: lights", "phase: post"};
constexpr std::array<const char*, 3> kLayerNames = {"layer: uploads", "layer: card copies",
                                                    "layer: the present's copy"};
constexpr std::array<const char*, 3> kOwnerNames = {"owner: inputs", "owner: copies", "owner: a third"};
constexpr std::array<usize, 5> kRuns = {0, 1, 2, 3, std::numeric_limits<usize>::max()};
constexpr std::array<u32, 5> kFramesAtEnd = {0, 1, 2, 4, 8};

constexpr u64 kNone = std::numeric_limits<u64>::max();
std::array<u64, 2> g_clock{};
std::array<u64, 2> g_hz{kNone, kNone};

// The read-backs the stand-in stamps map: what the card would write is written there.
std::deque<std::vector<u64>> g_backs;

bool make(u32 count, cz::Stamps* out) {
  auto& back = g_backs.emplace_back(usize{count} * 2, 0);
  *out = cz::Stamps{&back, &back, back.data(), count};
  return true;
}
void release(const cz::Stamps&) {}
void end_query(void*, void*, u32) {}
void resolve(void*, void*, u32, u32, void*, u64) {}

bool host_present() { return true; }
bool queue_clock(usize queue, u64* now, u64* hz) {
  if (g_hz[queue] == kNone) return false;
  *now = g_clock[queue];
  *hz = g_hz[queue];
  return true;
}
void line(std::string_view text) { std::printf("%.*s\n", static_cast<int>(text.size()), text.data()); }
void framewaits_report(f64 frames) { std::printf("  (framewaits::report %s)\n", std::format("{}", frames).c_str()); }
void tablefill_report(f64 frames) { std::printf("  (tablefill::report %s)\n", std::format("{}", frames).c_str()); }
void ways_report(f64 frames) {
  std::printf("  (descriptor::stage::ways::report %s)\n", std::format("{}", frames).c_str());
}

// The card's timestamps for a closed list, on host queue `queue`: its start
// after the queue's last start, each mark after the one before, the probed
// read-back's behind the close.
void fill(const cz::detail::Closed& c, usize queue, std::array<u64, 2>& g, Mix& m) {
  if (c.closed == 0) return;
  const usize n = c.closed + (c.probed ? 1 : 0);
  u64 t = g[queue];
  g[queue] += 1 + u64{m.below(1u << 26)};
  for (usize i = 0; i < n; ++i) {
    if (i > 0) t += i < c.closed ? 1 + u64{m.below(1u << 24)} : u64{m.below(1u << 16)};
    c.at[i] = t;
  }
}

std::shared_ptr<gpu::pipeline::Shader> shader(std::string_view stage, std::string hash) {
  return std::make_shared<gpu::pipeline::Shader>(stage, std::move(hash), std::vector<u8>{});
}

int gpu_cardzones_cases(u64 n) {
  cz::detail::set_times(true);
  cz::detail::set_line_sink(&line);
  cz::detail::set_shader_names(std::string(kNamesFile));
  cz::set_stamp_calls({.make = &make, .release = &release, .end_query = &end_query, .resolve = &resolve});
  cz::set_cardzones_hooks({.host_present = &host_present,
                           .host_queue_clock = &queue_clock,
                           .framewaits_report = &framewaits_report,
                           .tablefill_report = &tablefill_report,
                           .stage_ways_report = &ways_report});

  static std::array<int, 7> lists{};
  std::array<cz::OnList, 4> hl;
  const auto hl_list = [](usize i) -> void* { return &lists[i]; };
  const auto ll = [](usize i) -> void* { return &lists[4 + i]; };
  void* const oll = &lists[6];
  cz::OwnerLanded ol;

  for (const auto& [stage, hash] : {std::pair{"vs", "0aa1"}, std::pair{"ps", "0bb1"}, std::pair{"ps", "0cc1"},
                                    std::pair{"cs", "0dd1"}, std::pair{"vs", "ffff"}})
    std::printf("program %s\n", cz::program(stage, hash).c_str());
  std::array<gpu::pipeline::HostPipeline, 4> pipelines;
  pipelines[0].stages.push_back(gpu::pipeline::Stage{.shader = shader("vs", "0aa1")});
  pipelines[0].stages.push_back(gpu::pipeline::Stage{.shader = shader("ps", "0bb1")});
  pipelines[2].compute = true;
  pipelines[2].stages.push_back(gpu::pipeline::Stage{.shader = shader("cs", "0dd1")});
  pipelines[3].compute = true;
  for (const auto& p : pipelines) std::printf("pipeline %s\n", cz::pipeline(p).c_str());
  std::printf("pipeline again %s\n", cz::pipeline(pipelines[0]).c_str());

  Mix m{7177};
  std::array<u64, 2> g{u64{1} << 32, u64{1} << 32};
  cz::Sending sent;
  cz::Layers flight;
  for (u64 c = 0; c < n; ++c) {
    std::string out;
    g_hz[0] = std::array<u64, 2>{u64{1} << 20, u64{1} << 24}[m.below(2)];
    g_hz[1] = std::array<u64, 3>{kNone, u64{1} << 20, 0}[m.below(3)];
    const u32 ops = 8 + m.below(48);
    for (u32 op = 0; op < ops; ++op) {
      for (usize q = 0; q < 2; ++q) g_clock[q] = g[q] - m.below(1u << 25);
      switch (m.below(14)) {
        case 0:
        case 1:
        case 2:
        case 3: {
          const usize l = m.below(4);
          if (m.below(2) == 0) {
            const u64 what = 1 + u64{m.below(6)};
            const usize k = m.below(8);
            cz::mark(hl[l], hl_list(l), what, [k] { return std::string(kMarkNames[k]); });
          } else {
            const usize o = m.below(3);
            cz::own(hl[l], hl_list(l), kOwnNames[o]);
          }
          break;
        }
        case 4: {
          const usize s = m.below(4);
          const char* prev = cz::title_records(kScopes[s]);
          usize at = 0;
          while (kScopes[at] != prev) ++at;
          out += std::format(" t{}", at);
          break;
        }
        case 5: {
          const usize l = m.below(4);
          cz::close(hl[l], hl_list(l));
          break;
        }
        case 6: {
          const usize l = m.below(4);
          const usize q = m.below(2);
          cz::close(hl[l], hl_list(l));
          fill(cz::detail::closed(hl[l]), q, g, m);
          const auto z = cz::detail::closed(hl[l]);
          out += std::format(" c{}{}/{}", z.closed, z.probed ? 1 : 0, z.marks);
          cz::landed(q, hl[l], sent);
          cz::discard(hl[l]);
          break;
        }
        case 7:
          cz::discard(hl[m.below(4)]);
          break;
        case 8: {
          const usize q = m.below(2);
          const u8 w = std::array<u8, 3>{cz::kWaitCopy, cz::kWaitOther, cz::kWaitFetch}[m.below(3)];
          cz::behind(q, w);
          break;
        }
        case 9:
          cz::sending(m.below(2));
          break;
        case 10:
          sent = cz::sent_at();
          out += std::format(" s{}:{}:{}", sent.submission, sent.clock, sent.behind);
          break;
        case 11:
          switch (m.below(3)) {
            case 0: {
              const usize i = m.below(2);
              const bool ahead = m.below(2) == 0;
              const usize k = m.below(3);
              cz::layer(ll(i), ahead, kLayerNames[k]);
              if (m.below(2) == 0) cz::layer_close(ll(i));
              break;
            }
            case 1:
              cz::layer_close(ll(m.below(2)));
              break;
            default: {
              const usize run = m.below(4);
              const usize q = m.below(2);
              cz::layers_before(run, q);
              break;
            }
          }
          break;
        case 12:
          switch (m.below(3)) {
            case 0: {
              const usize runs = m.below(4);
              const usize q = m.below(2);
              cz::Layers got = cz::layers_sent(runs, q);
              out += " f";
              for (const auto& l : got) out += std::format("{}{}{}", l->at.value_or(9), l->ahead ? 1 : 0, l->queue);
              for (auto& l : got) flight.push_back(std::move(l));
              break;
            }
            case 1: {
              for (const auto& l : flight) fill(cz::detail::closed(l->zones), l->queue, g, m);
              const usize run = kRuns[m.below(5)];
              cz::layers_landed(flight, run, sent);
              out += std::format(" r{}", flight.size());
              break;
            }
            default:
              cz::layers_unread();
              break;
          }
          break;
        default:
          switch (m.below(5)) {
            case 0:
              ol.begin(oll, kOwnerNames[m.below(3)]);
              break;
            case 1:
              ol.mark(oll, kOwnerNames[m.below(3)]);
              break;
            case 2:
              ol.close(oll);
              break;
            case 3:
              if (m.below(2) == 0) ol.close(oll);
              fill(cz::detail::closed(ol), cz::kGraphics, g, m);
              ol.landed();
              break;
            default:
              ol.not_sent();
              break;
          }
          break;
      }
    }
    for (u32 f = kFramesAtEnd[m.below(5)]; f > 0; --f) cz::frame();
    std::printf("case %llu:%s\n", static_cast<unsigned long long>(c), out.c_str());
    cz::report();
  }
  cz::detail::set_line_sink(nullptr);
  return 0;
}

}  // namespace

// The modes of this file; -1 where `argv[1]` is none of them.
int gpu_cardzones_run(int argc, char** argv) {
  if (argc < 3) return -1;
  if (std::strcmp(argv[1], "gpu-cardzones") == 0) return gpu_cardzones_cases(std::strtoull(argv[2], nullptr, 10));
  return -1;
}
