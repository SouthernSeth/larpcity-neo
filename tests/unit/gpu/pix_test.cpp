// pix/: the Rust's own tests of the module (wire.rs's golden PIX3 V2 byte
// vectors and its call-decides-the-kind rules, mod.rs's LARP_PIX_MARKERS words
// and flags, events.rs's interleaved queues), with_utf16_nul's bounds and
// install(). The decoders, the formatter and the event stack against the
// Rust on drawn payloads are refdiff_gpu_pix.
#include "larp/gpu/pix.h"

#include <string>
#include <vector>

#include "check.h"

using namespace larp;
namespace px = larp::gpu::pix;
using px::EventKind;
using px::MarkerColor;

namespace {

// PIXEncodeEventInfo(ts=0x0123_4567_89AB, BeginEvent, size=9, meta=0xF3); ARGB
// 0xFF11_2233; "Pass %s #%d %.1f"; an ANSI string "Sky"; -7; 2.5.
const std::vector<u8> kBeginAnsiV2 = {
    0x89, 0x30, 0xBF, 0x9A, 0x78, 0x56, 0x34, 0x12, 0x33, 0x22, 0x11, 0xFF, 0x00, 0x00, 0x00, 0x00, 'P',  'a',
    's',  's',  ' ',  '%',  's',  ' ',  '#',  '%',  'd',  ' ',  '%',  '.',  '1',  'f',  0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x40, 0x04, 'S',  'k',  'y',  0x00, 0x00, 0x00,
    0x00, 0x00, 0xF9, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x04, 0x40,
};
// SetMarker, size 5, meta 0x31 (on context, indexed colour 3); L"Cue:%ls"; L"Sun".
const std::vector<u8> kMarkerUtf16Indexed = {
    0x05, 0x11, 0x03, 0x00, 0x00, 0x00, 0x00, 0x00,  // (0x31 << 12) | (0x02 << 7) | 0x05
    'C',  0x00, 'u',  0x00, 'e',  0x00, ':',  0x00,  // L"Cue:%ls\0"
    '%',  0x00, 'l',  0x00, 's',  0x00, 0x00, 0x00,  //
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x04,  // PIXEncodeStringInfo: (8 << 55)
    'S',  0x00, 'u',  0x00, 'n',  0x00, 0x00, 0x00,  // L"Sun\0"
};
// EndEvent, timestamp 0x42, size 1; and one with timestamp 0.
const std::vector<u8> kEndV2 = {0x01, 0x00, 0x20, 0x04, 0x00, 0x00, 0x00, 0x00};
const std::vector<u8> kGpuEndV2 = {0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00};

}  // namespace

TEST(pix_golden_pix3_v2_vectors_and_trailing_bytes) {
  const auto begin = px::decode_marker(EventKind::BeginEvent, px::kMetadataPix3BlobV2, kBeginAnsiV2);
  REQUIRE(begin.has_value());
  CHECK(begin->kind == EventKind::BeginEvent);
  CHECK(begin->name == "Pass Sky #-7 2.5");
  CHECK((begin->color == MarkerColor{MarkerColor::Kind::Argb, 0xFF11'2233}));
  CHECK(begin->timestamp == 0x0123'4567'89AB);

  const auto marker = px::decode_marker(EventKind::SetMarker, px::kMetadataPix3Blob, kMarkerUtf16Indexed);
  REQUIRE(marker.has_value());
  CHECK(marker->name == "Cue:Sun");
  CHECK((marker->color == MarkerColor{MarkerColor::Kind::Indexed, 3}));
  CHECK(marker->timestamp == 0);
  // The same blob given with D3D12_EVENT_METADATA (0).
  CHECK(px::decode_marker(EventKind::SetMarker, px::kMetadataUnicode, kMarkerUtf16Indexed) == marker);

  const auto end = px::decode_gpu_marker(px::kEventEnd, kEndV2);
  REQUIRE(end.has_value());
  CHECK(end->kind == EventKind::EndEvent && end->name.empty() && end->timestamp == 0x42);

  // A blob followed by PIXEventsBlockEndMarker and other bytes stops at its size.
  std::vector<u8> trailing = kBeginAnsiV2;
  trailing.insert(trailing.end(),
                  {0x80, 0xFF, 0x0F, 0x00, 0x00, 0x00, 0x00, 0x00, 0xFF, 0xDE, 0xAD, 0xBE, 0xEF, 0x13, 0x37});
  CHECK(px::decode_marker(EventKind::BeginEvent, px::kMetadataPix3BlobV2, trailing) == begin);
  CHECK(px::decode_gpu_marker(px::kEventBegin, trailing) == begin);
}

TEST(pix_the_call_decides_the_kind_and_unknown_gpu_opcodes_are_refused) {
  for (const u32 meta : {px::kMetadataPix3Blob, px::kMetadataPix3BlobV2, px::kMetadataUnicode, 999u}) {
    const auto m = px::decode_marker(EventKind::SetMarker, meta, kGpuEndV2);
    REQUIRE(m.has_value());
    CHECK(m->kind == EventKind::SetMarker);
    const auto b = px::decode_marker(EventKind::BeginEvent, meta, kMarkerUtf16Indexed);
    REQUIRE(b.has_value());
    CHECK(b->kind == EventKind::BeginEvent && b->name == "Cue:Sun");
  }
  const auto set_with_end = px::decode_gpu_marker(px::kEventMarker, kEndV2);
  REQUIRE(set_with_end.has_value());
  CHECK(set_with_end->kind == EventKind::SetMarker && set_with_end->timestamp == 0x42);
  const std::vector<u8> plain = {'P', 'l', 'a', 'i', 'n', 'L', 'a', 'b', 'e', 'l', 0};
  for (const u8 bad : {u8{3}, u8{4}, u8{7}, u8{0x7F}, u8{0xFF}}) {
    CHECK(!px::decode_gpu_marker(bad, kBeginAnsiV2));
    CHECK(!px::decode_gpu_marker(bad, kMarkerUtf16Indexed));
    CHECK(!px::decode_gpu_marker(bad, plain));
    CHECK(!px::decode_gpu_marker(bad, {}));
  }
}

TEST(pix_env_switch_words_and_flags) {
  using px::detail::EnvMode;
  const auto parse = [](const char* v) { return px::detail::parse_env(std::string_view(v)); };
  CHECK(px::detail::parse_env(std::nullopt) == EnvMode::Default);
  for (const char* v : {"", " ", "\t\r\n"}) CHECK(parse(v) == EnvMode::Default);
  for (const char* v : {"0", " 0 ", "0\r", "off", "OFF", "false", "No"}) CHECK(parse(v) == EnvMode::Disabled);
  for (const char* v : {"1", " 1 ", "on", "ON", "true", "YES"}) CHECK(parse(v) == EnvMode::Forward);
  for (const char* v : {"log", " LOG ", "Log\r"}) CHECK(parse(v) == EnvMode::LogOnly);
  for (const char* v : {"all", " ALL ", "All\r"}) CHECK(parse(v) == EnvMode::ForwardAndLog);
  for (const char* v : {"garbage", "2", "1,log", "both", "trace"}) CHECK(parse(v) == EnvMode::Default);

  using px::detail::compute_flags;
  CHECK(compute_flags(EnvMode::LogOnly, true) == px::detail::kFlagLog);
  CHECK(compute_flags(EnvMode::LogOnly, false) == px::detail::kFlagLog);
  CHECK(compute_flags(EnvMode::Default, true) == px::detail::kFlagForward);
  CHECK(compute_flags(EnvMode::Default, false) == 0);
  CHECK(compute_flags(EnvMode::Disabled, true) == px::detail::kFlagDisabled);
  CHECK(compute_flags(EnvMode::Forward, false) == px::detail::kFlagForward);
  CHECK(compute_flags(EnvMode::ForwardAndLog, false) == (px::detail::kFlagForward | px::detail::kFlagLog));
}

// Two title queues on one host queue: closing the outer one's scope closes
// both on the host and opens the inner one's again.
TEST(pix_host_queue_stack_interleaved_begin_end) {
  px::QueueEventStack stack;
  std::vector<std::string> ops;
  const auto begin = [&](std::string_view n) { ops.push_back("B" + std::string(n)); };
  const auto end = [&] { ops.push_back("E"); };
  CHECK(stack.begin(1, "A", begin) == px::BeginOutcome::Pushed);
  CHECK(stack.begin(2, "B", begin) == px::BeginOutcome::Pushed);
  CHECK(stack.end(1, begin, end));
  CHECK((ops == std::vector<std::string>{"BA", "BB", "E", "E", "BB"}));
  CHECK(stack.depth() == 1);
  CHECK(!stack.end(1, begin, end));
  CHECK(stack.drop_owner(2, begin, end) == 1);
  CHECK(stack.depth() == 0);
}

TEST(pix_utf16_nul_drops_nuls_and_keeps_1024_units) {
  const std::string text = std::string("a\0b", 3) + "\xF0\x9F\x98\x80";
  px::with_utf16_nul(text, [](std::span<const u16> w) {
    CHECK((std::vector<u16>(w.begin(), w.end()) == std::vector<u16>{'a', 'b', 0xD83D, 0xDE00, 0}));
  });
  px::with_utf16_nul(std::string(2000, 'x'), [](std::span<const u16> w) {
    CHECK(w.size() == px::kMaxOutputChars + 1);
    CHECK(w.back() == 0);
  });
}

TEST(pix_install_fills_the_hooks) {
  const px::PixHooks before = px::pix_hooks();
  px::install();
  const px::PixHooks h = px::pix_hooks();
  CHECK(h.capturing != nullptr && h.enabled != nullptr && h.forward_enabled != nullptr);
  CHECK(h.decode_marker_ptr != nullptr && h.decode_gpu_marker_ptr != nullptr);
  CHECK(h.log_marker != nullptr && h.log_timing_marker != nullptr);
  CHECK(!px::capturing());
  px::set_pix_hooks(before);
}
