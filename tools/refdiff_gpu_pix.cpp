// `refdiff gpu-pix <n>` (refdiff-rs gpu_pix: pix/mod.rs, wire.rs, format.rs and
// events.rs as they are; its src/driver.rs draws the same cases): payloads
// of SetMarker, BeginEvent, EndEvent (metadata 0, 1, 2, the PIX3 V2 value,
// another) and InsertGpuMarker (opcodes 0 to 3), empty, plain (ANSI text with
// invalid UTF-8, UTF-16LE text with lone surrogates, bytes) or PIX3 blobs
// (colours, ANSI or UTF-16 format strings of every conversion the formatter
// knows and some it does not, positional ones, arguments of both kinds drawn
// for them and now and then not, sizes, bytes and content spoiled); each
// decoded name as its UTF-8 bytes and as with_utf16_nul gives it. Then a
// host queue's stack of open events: begins, ends and owners' ends of five
// title queues, some after a flood past its depth.
#include <array>
#include <bit>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "larp/gpu/pix.h"

using namespace larp;

namespace {

namespace px = gpu::pix;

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

struct Word {
  std::vector<u8> bytes;
  std::vector<u16> units;
};
// Pieces of text: their ANSI bytes and their UTF-16 units (invalid UTF-8 and
// lone surrogates among them).
const std::array<Word, 12> kWords = {{
    {{'P', 'a', 's', 's', ' '}, {0x50, 0x61, 0x73, 0x73, 0x20}},
    {{'#'}, {0x23}},
    {{' ', 'x'}, {0x20, 0x78}},
    {{0xC3, 0xA9}, {0xE9}},
    {{0xE6, 0x97, 0xA5, 0xE6, 0x9C, 0xAC}, {0x65E5, 0x672C}},
    {{0xF0, 0x9F, 0x98, 0x80}, {0xD83D, 0xDE00}},
    {{0xC3, 0x28}, {0xD800, 0x28}},
    {{0xE2, 0x82}, {0xDC00}},
    {{0xF0, 0x9F, 0x98}, {0xDBFF}},
    {{0xFF}, {0xFFFF}},
    {{0xED, 0xA0, 0x80}, {0xFFFE}},
    {{'\t'}, {0x09}},
}};

// Conversions and the arguments they take in order (n scalar, s string).
constexpr std::array<std::pair<std::string_view, std::string_view>, 62> kSpecs = {{
    {"%d", "n"},    {"%5d", "n"},    {"%-5d", "n"},       {"%+d", "n"},    {"% d", "n"},   {"%05d", "n"},
    {"%.3d", "n"},  {"%i", "n"},     {"%u", "n"},         {"%x", "n"},     {"%#x", "n"},   {"%X", "n"},
    {"%#X", "n"},   {"%o", "n"},     {"%#o", "n"},        {"%.0o", "n"},   {"%#.0o", "n"}, {"%lld", "n"},
    {"%hd", "n"},   {"%hhd", "n"},   {"%I64x", "n"},      {"%zu", "n"},    {"%s", "s"},    {"%.2s", "s"},
    {"%10s", "s"},  {"%-10s", "s"},  {"%S", "s"},         {"%ls", "s"},    {"%c", "n"},    {"%hhc", "n"},
    {"%C", "n"},    {"%p", "n"},     {"%10p", "n"},       {"%f", "n"},     {"%.2f", "n"},  {"%.0f", "n"},
    {"%#.0f", "n"}, {"%e", "n"},     {"%.3E", "n"},       {"%g", "n"},     {"%G", "n"},    {"%#g", "n"},
    {"%.10g", "n"}, {"%10.4f", "n"}, {"%-+12.3e", "n"},   {"%*d", "nn"},   {"%.*f", "nn"}, {"%*.*s", "nns"},
    {"%-*d", "nn"}, {"%n", "n"},     {"%%", ""},          {"%q", ""},      {"%k", ""},     {"%3$*1$.*2$f", "nnn"},
    {"%1$s", "s"},  {"%2$d", "n"},   {"%2$s %1$d", "ns"}, {"%05.1f", "n"}, {"% .3e", "n"}, {"%+g", "n"},
    {"%#.3x", "n"}, {"%LF", "n"},
}};

const std::array<f64, 23> kFloats = {0.0,
                                     -0.0,
                                     1.5,
                                     2.5,
                                     0.125,
                                     0.375,
                                     1e18,
                                     9.99999e17,
                                     1e-5,
                                     0.0001,
                                     123456.789,
                                     std::numeric_limits<f64>::quiet_NaN(),
                                     -std::numeric_limits<f64>::infinity(),
                                     std::numeric_limits<f64>::infinity(),
                                     1e300,
                                     5e-324,
                                     0.1,
                                     9.995,
                                     0.5,
                                     1234567.0,
                                     100000.0,
                                     999999.5,
                                     -2.25e-7};
constexpr std::array<u16, 9> kUnits = {0x41, 0x42, 0xE9, 0x65E5, 0xD83D, 0xDE00, 0xD800, 0xDC00, 0x20};
constexpr std::array<std::string_view, 4> kNames = {"frame", "shadows", "post", "ui"};

void put_u64(std::vector<u8>& out, u64 v) {
  for (int i = 0; i < 8; ++i) out.push_back(static_cast<u8>(v >> (8 * i)));
}
void put_u16(std::vector<u8>& out, u16 v) {
  out.push_back(static_cast<u8>(v));
  out.push_back(static_cast<u8>(v >> 8));
}
void pad8(std::vector<u8>& b) {
  while (b.size() % 8 != 0) b.push_back(0);
}

u64 scalar(Mix& m) {
  switch (m.below(7)) {
    case 0:
      return static_cast<u64>(static_cast<i64>(m.below(2001)) - 1000);
    case 1:
      return m.below(256);
    case 2:
      return m.next();
    case 3:
      return static_cast<u64>(static_cast<i64>(static_cast<i32>(static_cast<u32>(m.next()))));
    case 4:
      return std::bit_cast<u64>(kFloats[m.below(23)]);
    case 5:
      return m.next();
    default:
      return std::array<u64, 6>{0x41, 0xE9, 0x65E5, 0xD800, 0x1F600, 0}[m.below(6)];
  }
}

void string_arg(Mix& m, std::vector<u8>& out) {
  switch (m.below(10)) {
    case 0:
      put_u64(out, 0);
      return;
    case 1:
      put_u64(out, (u64{1} << 53) | (u64{8} << 55));
      return;
    case 2:
      put_u64(out, m.next() & 0x003F'FFFF'FFFF'FFFF);
      return;
    default:
      break;
  }
  const bool ansi = m.below(2) == 0;
  u64 chunk = std::array<u64, 6>{8, 8, 8, 16, 24, 0}[m.below(6)];
  if (chunk == 0) chunk = 1 + u64{m.below(31)};
  const u64 alignment = m.below(4) == 0 ? u64{m.below(16)} : 0;
  put_u64(out, (alignment << 60) | (chunk << 55) | (ansi ? u64{1} << 54 : 0));
  std::vector<u8> body(alignment, 0);
  const u32 words = m.below(4);
  for (u32 i = 0; i < words; ++i) {
    if (ansi) {
      const auto& w = kWords[m.below(12)].bytes;
      body.insert(body.end(), w.begin(), w.end());
    } else {
      put_u16(body, kUnits[m.below(9)]);
    }
  }
  if (m.below(10) != 0) {
    body.push_back(0);
    if (!ansi) body.push_back(0);
  }
  pad8(body);
  out.insert(out.end(), body.begin(), body.end());
}

// A PIX3 blob: header, colour, format string, arguments; its size, bytes and
// sometimes its content spoiled.
std::vector<u8> blob(Mix& m) {
  const u64 kind = std::array<u64, 7>{0, 1, 2, 1, 2, 3, 31}[m.below(7)];
  u64 meta = 0;
  if (m.below(8) == 0) {
    meta = m.below(256);
  } else {
    u64 colour = 0;
    switch (m.below(3)) {
      case 0:
        break;
      case 1:
        colour = (1 + u64{m.below(7)}) << 4;
        break;
      default:
        colour = 0xF0;
        break;
    }
    const u64 ansi = m.below(2) == 0 ? 0x02 : 0;
    const u64 ctx = m.below(2) == 0 ? 0x01 : 0;
    meta = colour | ansi | ctx;
  }
  const u64 ts = m.below(3) == 0 ? 0 : (m.next() & 0xFFF'FFFF'FFFF);
  std::vector<u8> body;
  if ((meta & 0xF0) == 0xF0) put_u64(body, m.next());
  const bool ansi = (meta & 0x02) != 0;
  std::vector<u8> fmt;
  std::string kinds;
  const u32 tokens = 1 + m.below(6);
  for (u32 t = 0; t < tokens; ++t) {
    if (m.below(3) == 0) {
      const Word& w = kWords[m.below(12)];
      if (ansi)
        fmt.insert(fmt.end(), w.bytes.begin(), w.bytes.end());
      else
        for (const u16 u : w.units) put_u16(fmt, u);
    } else {
      const auto& [s, k] = kSpecs[m.below(62)];
      for (const char b : s) {
        if (ansi)
          fmt.push_back(static_cast<u8>(b));
        else
          put_u16(fmt, static_cast<u16>(static_cast<u8>(b)));
      }
      kinds += k;
    }
  }
  if (m.below(10) == 0) {
    if (ansi)
      fmt.push_back('%');
    else
      put_u16(fmt, '%');
  }
  fmt.push_back(0);
  if (!ansi) fmt.push_back(0);
  pad8(fmt);
  body.insert(body.end(), fmt.begin(), fmt.end());
  if (m.below(3) == 0) kinds.push_back(m.below(2) == 0 ? 'n' : 's');
  if (m.below(4) == 0 && !kinds.empty()) kinds.pop_back();
  for (char k : kinds) {
    if (m.below(10) == 0) k = k == 'n' ? 's' : 'n';
    if (k == 'n')
      put_u64(body, scalar(m));
    else
      string_arg(m, body);
  }
  const u64 qwords = body.size() / 8 + 1;
  const u64 size = m.below(8) == 0 ? u64{m.below(128)} : std::min<u64>(qwords, 127);
  std::vector<u8> bytes;
  put_u64(bytes, (ts << 20) | (meta << 12) | (kind << 7) | size);
  bytes.insert(bytes.end(), body.begin(), body.end());
  if (m.below(6) == 0) bytes.resize(m.below(static_cast<u32>(bytes.size()) + 1));
  if (m.below(8) == 0 && !bytes.empty()) {
    const usize at = m.below(static_cast<u32>(bytes.size()));
    bytes[at] = static_cast<u8>(m.below(256));
  }
  return bytes;
}

// A plain payload: ANSI text, UTF-16LE text, or bytes.
std::vector<u8> plain(Mix& m) {
  std::vector<u8> out;
  switch (m.below(3)) {
    case 0: {
      for (u32 i = 0, n = m.below(6); i < n; ++i) {
        const auto& w = kWords[m.below(12)].bytes;
        out.insert(out.end(), w.begin(), w.end());
      }
      if (m.below(2) == 0) {
        out.push_back(0);
        for (u32 i = 0, n = m.below(4); i < n; ++i) out.push_back(static_cast<u8>(m.below(256)));
      }
      break;
    }
    case 1: {
      for (u32 i = 0, n = m.below(8); i < n; ++i) put_u16(out, kUnits[m.below(9)]);
      if (m.below(2) == 0) put_u16(out, 0);
      if (m.below(5) == 0) out.push_back(static_cast<u8>(m.below(256)));
      break;
    }
    default:
      for (u32 i = 0, n = m.below(40); i < n; ++i) out.push_back(static_cast<u8>(m.below(256)));
      break;
  }
  return out;
}

u64 fnv(std::span<const u8> bytes) {
  u64 h = 0xcbf2'9ce4'8422'2325ull;
  for (const u8 b : bytes) h = (h ^ b) * 0x100'0000'01b3ull;
  return h;
}

const char* kind_name(px::EventKind k) {
  switch (k) {
    case px::EventKind::EndEvent:
      return "EndEvent";
    case px::EventKind::BeginEvent:
      return "BeginEvent";
    case px::EventKind::SetMarker:
      break;
  }
  return "SetMarker";
}

std::string shown(const std::optional<px::DecodedMarker>& r) {
  if (!r) return "none";
  std::string hex;
  for (const char b : r->name) hex += std::format("{:02x}", static_cast<u8>(b));
  std::string colour = "None";
  if (r->color.kind == px::MarkerColor::Kind::Indexed) colour = std::format("Indexed({})", r->color.value);
  if (r->color.kind == px::MarkerColor::Kind::Argb) colour = std::format("Argb({})", r->color.value);
  const auto [n, h] = px::with_utf16_nul(r->name, [](std::span<const u16> w) {
    std::vector<u8> bytes;
    for (const u16 u : w) put_u16(bytes, u);
    return std::pair{w.size(), fnv(bytes)};
  });
  return std::format("{} {} {} {} u16 {} {:x}", kind_name(r->kind), colour, r->timestamp, hex, n, h);
}

int gpu_pix_cases(u64 n) {
  Mix m{3301};
  for (u64 c = 0; c < n; ++c) {
    std::vector<u8> payload;
    if (m.below(10) == 0) {
      // empty
    } else if (m.below(2) == 0) {
      payload = blob(m);
    } else {
      payload = plain(m);
    }
    std::optional<px::DecodedMarker> r;
    if (m.below(4) != 0) {
      const px::EventKind kind = std::array<px::EventKind, 3>{px::EventKind::EndEvent, px::EventKind::BeginEvent,
                                                              px::EventKind::SetMarker}[m.below(3)];
      const u32 metadata = std::array<u32, 5>{0, 1, 2, 6'345'127, 7}[m.below(5)];
      std::printf("case %llu marker %s %u %zu: ", static_cast<unsigned long long>(c), kind_name(kind), metadata,
                  payload.size());
      r = px::decode_marker(kind, metadata, payload);
    } else {
      const u8 opcode = static_cast<u8>(m.below(4));
      std::printf("case %llu gpu %u %zu: ", static_cast<unsigned long long>(c), opcode, payload.size());
      r = px::decode_gpu_marker(opcode, payload);
    }
    std::printf("%s\n", shown(r).c_str());
  }
  for (u64 c = 0; c < n / 4; ++c) {
    px::QueueEventStack stack;
    std::vector<u8> log;
    const auto begin = [&log](std::string_view name) {
      log.push_back('B');
      log.insert(log.end(), name.begin(), name.end());
    };
    const auto end = [&log] { log.push_back('E'); };
    std::string said;
    if (m.below(10) == 0) {
      const u64 owner = 1 + u64{m.below(3)};
      for (int i = 0; i < 1030; ++i) (void)stack.begin(owner, "flood", begin);
    }
    const u32 ops = 5 + m.below(60);
    for (u32 op = 0; op < ops; ++op) {
      const u64 owner = 1 + u64{m.below(5)};
      switch (m.below(3)) {
        case 0: {
          const std::string_view name = kNames[m.below(4)];
          switch (stack.begin(owner, name, begin)) {
            case px::BeginOutcome::Pushed:
              said.push_back('P');
              break;
            case px::BeginOutcome::Overflowed:
              said.push_back('O');
              break;
            case px::BeginOutcome::Dropped:
              said.push_back('D');
              break;
          }
          break;
        }
        case 1:
          said.push_back(stack.end(owner, begin, end) ? 'e' : 'x');
          break;
        default:
          said += std::format("d{}", stack.drop_owner(owner, begin, end));
          break;
      }
    }
    std::printf("stack %llu: %s | %zu %llx\n", static_cast<unsigned long long>(c), said.c_str(), log.size(),
                static_cast<unsigned long long>(fnv(log)));
  }
  return 0;
}

}  // namespace

// The modes of this file; -1 where `argv[1]` is none of them.
int gpu_pix_run(int argc, char** argv) {
  if (argc < 3) return -1;
  if (std::strcmp(argv[1], "gpu-pix") == 0) return gpu_pix_cases(std::strtoull(argv[2], nullptr, 10));
  return -1;
}
