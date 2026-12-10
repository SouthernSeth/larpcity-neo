// texevents.rs's diagnostics with no host: off they keep nothing; on, the
// counts of the events and lookups, the pieces of title memory not there by
// reader, a miss counted when it is taken, the report's lines, the mip
// counts and their reversals, the return chains and descriptions as lines
// say them. (The registry's own diagnostics on a device are refdiff
// gpu-texevents-diag's.)
#include <array>
#include <cstring>
#include <string>
#include <string_view>
#include <vector>

#include "check.h"
#include "larp/gpu/descriptor.h"
#include "larp/gpu/formats.h"
#include "larp/gpu/texevents.h"

using namespace larp;
namespace tx = larp::gpu::texevents;
namespace td = larp::gpu::texevents::detail;
namespace ts = larp::gpu::texevents::stats;
namespace rs = larp::gpu::resource;
namespace ds = larp::gpu::descriptor;

#define CK(...) CHECK((__VA_ARGS__))

namespace {

std::vector<std::string> g_lines;
void sink(std::string_view line) { g_lines.emplace_back(line); }

void start(bool on) {
  tx::set_texevents_hooks({});
  td::reset();
  td::reset_diagnostics();
  td::set_diagnostics(on);
  td::set_line_sink(&sink);
  g_lines.clear();
}

void stop() {
  td::reset();
  td::reset_diagnostics();
  td::set_diagnostics(std::nullopt);
  td::set_line_sink(nullptr);
  tx::set_texevents_hooks({});
}

rs::Words tex2d(u64 width, u32 height, u32 format, u16 mips) {
  rs::ResourceDesc d{};
  d.dimension = gpu::formats::kTexture2d;
  d.width = width;
  d.height = height;
  d.depth_or_array_size = 1;
  d.mip_levels = mips;
  d.format = format;
  d.sample_count = 1;
  rs::Words w;
  std::memcpy(w.data(), &d, sizeof d);
  return w;
}

ds::View view_of(const rs::Words& key, u64 address, u32 first = 0) {
  ds::Placed p;
  p.resource = key;
  p.desc[0] = key[8];
  p.desc[1] = 4;
  p.desc[4] = first;
  p.desc[5] = ~u32{0};
  p.desc[10] = static_cast<u32>(address);
  p.desc[11] = static_cast<u32>(address >> 32);
  return p;
}

bool any_count() {
  for (const u64 c : td::take_counts())
    if (c != 0) return true;
  return false;
}

}  // namespace

TEST(gpu_texevents_diag_off_keeps_nothing) {
  start(false);
  CK(!tx::diagnostics());
  const rs::Words key = tex2d(64, 64, 28, 1);
  tx::placed(view_of(key, 0));
  tx::placed(view_of(key, 0x10'0000));
  (void)tx::lookup(view_of(key, 0x20'0000));
  tx::video_skipped(tx::VideoSkip::SetIndex);
  tx::nulled();
  tx::flips_took(12);
  td::add(ts::DRAINS, 3);
  td::waited(4, false);
  std::vector<u8> texinfo(16, 0);
  tx::mips::asked(reinterpret_cast<usize>(texinfo.data()), 3, 1, 0);
  tx::picked(view_of(key, 0x10'0000));
  tx::nulled_naming(nullptr);
  CK(!any_count());
  CK(g_lines.empty());
  // Turned on, it finds nothing kept from before.
  td::set_diagnostics(true);
  CK(tx::diagnostics() && !any_count());
  tx::report(1.0);
  CK(g_lines.size() == 12);
  CK(g_lines[0].starts_with("  texture events' copies per frame by frames from the event to the drain") &&
     g_lines[0].find("an entry's first 0.0/0.0/0.0/0.0/0.0/0.0") != std::string::npos);
  stop();
}

TEST(gpu_texevents_diag_counts_events_and_lookups) {
  start(true);
  const rs::Words key = tex2d(64, 64, 28, 1);
  // No memory, no console layout, no host (refused).
  tx::placed(view_of(key, 0));
  tx::placed(view_of(tex2d(64, 64, 999, 1), 0x10'0000));
  tx::placed(view_of(key, 0x20'0000));
  // No entry, a mip handle's creation view, no memory (not counted).
  (void)tx::lookup(view_of(key, 0x30'0000));
  (void)tx::lookup(view_of(key, ds::kMipHandle | 0x40));
  (void)tx::lookup(view_of(key, 0));
  tx::video_skipped(tx::VideoSkip::NotPlaying);
  tx::nulled();
  tx::flips_took(25);
  const auto c = td::take_counts();
  CK(c[ts::NO_MEMORY] == 1 && c[ts::NO_LAYOUT] == 1 && c[ts::REFUSED] == 1 && c[ts::EVENTS + tx::kNew] == 1);
  CK(c[ts::NO_TEXTURE_NONE] == 1 && c[ts::CREATION_NULL] == 1 && c[ts::NO_TEXTURE_OTHER] == 0);
  CK(c[ts::VIDEO_SKIP_NOT_PLAYING] == 1 && c[ts::NULLED] == 1 && c[ts::FLIP_US] == 25);
  // A miss judged by a hold is counted only when it is taken, once.
  const tx::Hold hold = tx::hold(7, 1, view_of(key, 0x30'0000), false);
  CK(!any_count());
  tx::Found found = hold.found;
  found.take();
  found.take();
  const auto taken = td::take_counts();
  CK(taken[ts::NO_TEXTURE_NONE] == 1);
  stop();
}

TEST(gpu_texevents_diag_title_reads_by_reader) {
  start(true);
  tx::TexeventsHooks hooks;
  hooks.host_read_title = [](const u8*, u8*, usize) { return false; };
  hooks.texture_mapped_bytes = [](const u8*, usize len) { return static_cast<u64>(len / 4); };
  tx::set_texevents_hooks(hooks);
  const std::array<std::pair<u64, u64>, 2> runs = {{{0, 64}, {128, 64}}};
  u64 missing = 0;
  const auto bytes = td::title_runs(0x1000, 256, runs, td::Reader::Check, missing);
  CK(bytes.size() == 256 && bytes[0] == 0 && bytes[150] == 0);
  CK(missing == 2 * (64 - 16));
  (void)td::title_runs(0x1000, 256, runs, td::Reader::Drain, missing);
  const auto c = td::take_counts();
  CK(c[ts::UNREADABLE + 3] == 2 && c[ts::UNREADABLE + 1] == 2 && c[ts::UNREADABLE] == 0);
  // Off: nothing counted, nothing missing.
  td::set_diagnostics(false);
  u64 none = 0;
  (void)td::title_runs(0x1000, 256, runs, td::Reader::Thread, none);
  CK(none == 0);
  td::set_diagnostics(true);
  CK(!any_count());
  stop();
}

TEST(gpu_texevents_diag_lines_say_chains_and_descriptions) {
  start(true);
  CK(td::chain_text({0x1400'0000, 0x1400'0010, 0, 0x99, 0, 0}) == "0x14000000 < 0x14000010");
  CK(td::chain_text({}).empty());
  const tx::LevelsTex t = td::brief_of(tex2d(0x1'0000'0040, 32, 71, 6));
  CK(t.width == 0x1'0000'0040 && t.height == 32 && t.slices == 1 && t.mips == 6 && t.format == 71);
  tx::TexeventsHooks hooks;
  hooks.writers_title_chain = [] { return std::array<u64, 6>{7, 8, 0, 0, 0, 0}; };
  tx::set_texevents_hooks(hooks);
  CK(td::title_chain()[1] == 8);
  // The waits: a first copy drained 3 frames on, a later one 9; the picks.
  td::waited(3, false);
  td::waited(9, true);
  td::pick_counted(true, false);
  td::pick_counted(false, true);
  td::waits_report(1.0);
  REQUIRE(g_lines.size() == 1);
  CK(g_lines[0].find("an entry's first 0.0/0.0/0.0/1.0/0.0/0.0, a later one 0.0/0.0/0.0/0.0/0.0/1.0; the most 9 "
                     "frames; stage binds' picks of a registry texture 2.0, of them with a copy queued and not "
                     "drained: its first 1.0, a later one 0.0") != std::string::npos);
  stop();
}

TEST(gpu_texevents_diag_mip_counts_follow_reversals) {
  start(true);
  // The title's globals, one slot and its texture.
  std::vector<u64> globals(64, 0);
  std::vector<u8> slots(16 * 4, 0), texture(0x48, 0), texinfo(16, 0);
  const usize g = reinterpret_cast<usize>(globals.data());
  const usize t = reinterpret_cast<usize>(texture.data());
  const usize base = reinterpret_cast<usize>(slots.data());
  std::memcpy(reinterpret_cast<void*>(g), &base, sizeof base);
  std::memcpy(slots.data() + 16 * 2, &t, sizeof t);
  const u16 w = 128, h = 64;
  std::memcpy(texture.data() + 0x38, &w, 2);
  std::memcpy(texture.data() + 0x3A, &h, 2);
  texture[0x3F] = 71;
  texture[0x42] = 8;
  const u16 index = 2;
  std::memcpy(texinfo.data() + 6, &index, 2);
  tx::mips::Globals at;
  at.slots = g;
  at.classes = g + 8 * 30;
  at.limits = g + 8 * 2;
  at.starved = g + 8 * 4;
  at.pressure = g + 8 * 5;
  at.reserve = g + 8 * 6;
  at.used = g + 8 * 7;
  at.budget = g + 8 * 8;
  at.step = g + 8 * 9;
  at.view = g + 8 * 10;
  at.scales = g + 8 * 12;
  at.mip_bias = g + 8 * 14;
  at.motion = g + 8 * 16;
  // Not hooked: no lines.
  tx::mips::report(1.0);
  CK(g_lines.empty());
  tx::mips::hooked(at);
  u64 frame = 10;
  tx::TexeventsHooks hooks;
  static u64* now = nullptr;
  now = &frame;
  hooks.frame_current = [] { return *now; };
  tx::set_texevents_hooks(hooks);
  const usize info = reinterpret_cast<usize>(texinfo.data());
  tx::mips::swapped(info, 4);  // the first: no change
  frame = 20;
  tx::mips::swapped(info, 6);  // a load
  frame = 50;
  tx::mips::swapped(info, 3);  // a drop within 120 frames: a reversal
  tx::mips::band_set(4, 2);
  tx::mips::band_set(1, 4);
  tx::mips::expiring(true);
  tx::mips::released();
  tx::mips::expiring(false);
  tx::mips::released();
  tx::mips::report(1.0);
  REQUIRE(g_lines.size() == 4);
  CK(
      g_lines[0].starts_with("  mip slots: changed 1 (swap-ins per frame: loads 1.0, drops 1.0, no change 1.0); "
                             "reversed within 120 frames 1 slots, 1 times"));
  CK(g_lines[2].find("records timed out per frame 1.0, other handle releases 1.0") != std::string::npos &&
     g_lines[2].find("owner band changes per frame finer 1.0, coarser 1.0") != std::string::npos);
  CK(g_lines[3] ==
     "  mip slot 2 reversed 1 times (1 since the start): 128x64 format 71 8 levels; last events (+n load to n "
     "levels, -n drop, =n no change, ?n asked, @frame) =4@10 +6@20 -3@50");
  stop();
}
