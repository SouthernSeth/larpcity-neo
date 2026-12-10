// larp-gpu pix/wire.rs and pix/format.rs: the PIX markers' wire formats and
// the printf style formatting of a PIX3 blob's name (include/larp/gpu/pix.h).
// Strings are UTF-8 as the Rust's String is: what is decoded lossily is
// decoded as Rust's from_utf8_lossy and from_utf16_lossy decode it.
#include <algorithm>
#include <bit>
#include <charconv>
#include <cmath>
#include <cstring>
#include <format>

#include "larp/gpu/pix.h"

namespace larp::gpu::pix {

namespace {

// PIXEncodeEventInfo bitfields.
constexpr u64 kEventSizeMask = 0x7F;
constexpr u32 kEventTypeShift = 7;
constexpr u64 kEventTypeMask = 0x1F;
constexpr u32 kEventMetaShift = 12;
constexpr u64 kEventMetaMask = 0xFF;
constexpr u32 kEventTimestampShift = 20;
constexpr u64 kEventTimestampMask = 0x0000'0FFF'FFFF'FFFF;
// PIX_EVENT_METADATA flags.
constexpr u8 kMetaStringIsAnsi = 0x02;
constexpr u8 kMetaHasColor = 0xF0;
// PIXEncodeStringInfo bitfields.
constexpr u32 kStringAlignmentShift = 60;
constexpr u64 kStringAlignmentMask = 0x0F;
constexpr u32 kStringChunkSizeShift = 55;
constexpr u64 kStringChunkSizeMask = 0x1F;
constexpr u64 kStringIsAnsiBit = u64{1} << 54;
constexpr u64 kStringIsShortcutBit = u64{1} << 53;

constexpr usize kMaxSpecifiers = 64;
constexpr usize kMaxWidthPrec = 256;
constexpr usize kMaxPositionalArgs = 64;

constexpr std::string_view kReplacement = "\xEF\xBF\xBD";

void push_utf8(std::string& out, u32 cp) {
  if (cp < 0x80) {
    out.push_back(static_cast<char>(cp));
  } else if (cp < 0x800) {
    out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
    out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  } else if (cp < 0x10000) {
    out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
    out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  } else {
    out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
    out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  }
}

// The length of the UTF-8 character starting at `s[i]` (valid UTF-8).
usize char_len(std::string_view s, usize i) {
  const u8 b = static_cast<u8>(s[i]);
  if (b < 0x80) return 1;
  if (b < 0xE0) return 2;
  if (b < 0xF0) return 3;
  return 4;
}

u32 decode_at(std::string_view s, usize i, usize n) {
  const auto b = [&](usize k) { return static_cast<u32>(static_cast<u8>(s[i + k])); };
  switch (n) {
    case 1:
      return b(0);
    case 2:
      return ((b(0) & 0x1F) << 6) | (b(1) & 0x3F);
    case 3:
      return ((b(0) & 0x0F) << 12) | ((b(1) & 0x3F) << 6) | (b(2) & 0x3F);
    default:
      return ((b(0) & 0x07) << 18) | ((b(1) & 0x3F) << 12) | ((b(2) & 0x3F) << 6) | (b(3) & 0x3F);
  }
}

usize char_count(std::string_view s) {
  usize n = 0;
  for (usize i = 0; i < s.size(); i += char_len(s, i)) ++n;
  return n;
}

// The first `count` characters of `s`.
std::string_view take_chars(std::string_view s, usize count) {
  usize i = 0;
  for (usize n = 0; n < count && i < s.size(); ++n) i += char_len(s, i);
  return s.substr(0, i);
}

std::optional<u64> read_le_u64(std::span<const u8> data, usize qword) {
  if (qword > (~usize{0}) / 8) return std::nullopt;
  const usize offset = qword * 8;
  if (offset > data.size() || data.size() - offset < 8) return std::nullopt;
  u64 v = 0;
  std::memcpy(&v, data.data() + offset, 8);
  return v;
}

std::string decode_plain_ansi(std::span<const u8> data) {
  usize end = data.size();
  for (usize i = 0; i < data.size(); ++i)
    if (data[i] == 0) {
      end = i;
      break;
    }
  const std::string lossy = detail::utf8_lossy(data.first(std::min(end, kMaxOutputChars * 4)));
  std::string out;
  usize chars = 0;
  for (usize i = 0; i < lossy.size();) {
    if (chars >= kMaxOutputChars) break;
    const usize n = char_len(lossy, i);
    if (!(n == 1 && lossy[i] == '\0')) {
      out.append(lossy, i, n);
      chars += 1;
    }
    i += n;
  }
  return out;
}

std::string decode_plain_utf16le(std::span<const u8> data) {
  std::vector<u16> units;
  for (usize i = 0; i + 1 < data.size(); i += 2) {
    const u16 unit = static_cast<u16>(data[i] | (data[i + 1] << 8));
    if (unit == 0) break;
    units.push_back(unit);
    if (units.size() >= kMaxOutputChars) break;
  }
  return detail::utf16_lossy(units);
}

std::string decode_plain_unicode_or_ascii(std::span<const u8> data) {
  if (data.size() >= 2 && data.size() % 2 == 0) {
    // UTF-16LE strings of ASCII text have 0x00 in odd bytes, and any
    // NUL-terminated UTF-16LE string ends with a 0x0000 code unit.
    bool zero_high = false;
    for (usize i = 1; i < data.size(); i += 2) zero_high = zero_high || data[i] == 0;
    bool ascii = true;
    for (const u8 b : data) ascii = ascii && (b == 0 || (b >= 0x20 && b <= 0x7E) || b == '\t');
    if (zero_high || !ascii) return decode_plain_utf16le(data);
  }
  return decode_plain_ansi(data);
}

// Whether `data`, given with D3D12_EVENT_METADATA (0), is a PIX3 GPU blob
// and not a plain UTF-16LE string.
bool looks_like_pix3_gpu_blob(std::span<const u8> data) {
  if (data.size() < 8 || data.size() % 8 != 0) return false;
  const auto header = read_le_u64(data, 0);
  if (!header) return false;
  const usize size = static_cast<usize>(*header & kEventSizeMask);
  const u8 type = static_cast<u8>((*header >> kEventTypeShift) & kEventTypeMask);
  const u8 meta = static_cast<u8>((*header >> kEventMetaShift) & kEventMetaMask);
  const u64 timestamp = (*header >> kEventTimestampShift) & kEventTimestampMask;
  return size == data.size() / 8 && size >= 1 && type <= kEventMarker && (meta & 0x0C) == 0 &&
         ((meta & kMetaHasColor) == kMetaHasColor || (meta & 0x80) == 0) && timestamp == 0;
}

// Reads a NUL-terminated ANSI or UTF-16LE string from a PIX3 blob and moves
// `cursor` (in qwords) past the chunks it took.
std::string read_blob_string(std::span<const u8> data, usize& cursor, usize qword_limit, usize max_bytes, bool is_ansi,
                             usize alignment, usize chunk_size) {
  const usize byte_start = cursor > (~usize{0}) / 8 ? ~usize{0} : cursor * 8;
  const usize byte_end = std::min(max_bytes, data.size());
  if (byte_start >= byte_end) {
    cursor = std::min(cursor, qword_limit);
    return {};
  }
  const std::span<const u8> slice = data.subspan(byte_start, byte_end - byte_start);
  if (alignment >= slice.size()) {
    cursor = qword_limit;
    return {};
  }
  const std::span<const u8> str = slice.subspan(alignment);
  std::string text;
  usize consumed = 0;
  if (is_ansi) {
    usize nul = str.size();
    for (usize i = 0; i < str.size(); ++i)
      if (str[i] == 0) {
        nul = i;
        break;
      }
    consumed = nul == str.size() ? str.size() : nul + 1;
    text = decode_plain_ansi(str.first(nul));
  } else {
    std::vector<u16> units;
    consumed = str.size();
    for (usize i = 0; i + 1 < str.size(); i += 2) {
      const u16 unit = static_cast<u16>(str[i] | (str[i + 1] << 8));
      if (unit == 0) {
        consumed = i + 2;
        break;
      }
      if (units.size() < kMaxOutputChars) units.push_back(unit);
    }
    text = detail::utf16_lossy(units);
  }
  const usize total = alignment + consumed;  // both bounded by the payload's bytes
  const usize chunk = std::max<usize>(chunk_size, 8);
  const usize aligned = (total + chunk - 1) / chunk * chunk;
  const usize used = std::max<usize>((aligned + 7) / 8, 1);
  cursor = std::min(cursor + used, qword_limit);
  return text;
}

// ---- format.rs ----

enum class LengthMod : u8 { None, Hh, H, L, Ll };

struct Count {
  bool inline_ = false;  // Inline(n) or Arg(pos)
  usize n = 0;           // the inline count
  std::optional<usize> pos;
};

struct FmtSpec {
  std::optional<usize> pos;
  bool left_align = false, plus = false, space = false, alt = false, zero_pad = false;
  std::optional<Count> width, precision;
  LengthMod length = LengthMod::None;
  char spec = 0;
};

struct FmtItem {
  enum class Kind : u8 { Literal, Percent, Spec } kind;
  std::string_view literal;
  FmtSpec spec;
};

enum class ArgKind : u8 { Scalar, Str };

struct ArgVal {
  bool scalar = true;
  u64 value = 0;
  std::optional<std::string> text;  // Str: none is (null)
};

// The output with a running count of its characters, bounded by kMaxOutputChars.
struct BoundedOut {
  std::string buf;
  usize chars = 0;
  [[nodiscard]] bool full() const { return chars >= kMaxOutputChars; }
  void push_bounded(std::string_view text) {
    for (usize i = 0; i < text.size();) {
      const usize n = char_len(text, i);
      if (chars >= kMaxOutputChars) break;
      if (!(n == 1 && text[i] == '\0')) {
        buf.append(text.substr(i, n));
        chars += 1;
      }
      i += n;
    }
  }
  void push_repeat(char ch, usize count) {
    const usize n = std::min(count, kMaxOutputChars - std::min(chars, kMaxOutputChars));
    buf.append(n, ch);
    chars += n;
  }
  void push_padded(std::string_view prefix, std::string_view body, usize width, bool left, bool zero) {
    const usize total = char_count(prefix) + char_count(body);
    const usize pad = std::min(width > total ? width - total : 0, kMaxWidthPrec);
    if (left) {
      push_bounded(prefix);
      push_bounded(body);
      push_repeat(' ', pad);
    } else if (zero) {
      push_bounded(prefix);
      push_repeat('0', pad);
      push_bounded(body);
    } else {
      push_repeat(' ', pad);
      push_bounded(prefix);
      push_bounded(body);
    }
  }
};

std::optional<usize> parse_uint(std::string_view b, usize& i) {
  const usize start = i;
  usize val = 0;
  while (i < b.size() && b[i] >= '0' && b[i] <= '9') {
    const usize d = static_cast<usize>(b[i] - '0');
    val = val > ((~usize{0}) - d) / 10 ? ~usize{0} : val * 10 + d;
    ++i;
  }
  if (i > start) return val;
  return std::nullopt;
}

bool starts_at(std::string_view b, usize i, std::string_view what) {
  return i <= b.size() && b.size() - i >= what.size() && b.substr(i, what.size()) == what;
}

std::pair<std::vector<FmtItem>, bool> parse_format_items(std::string_view fmt) {
  std::vector<FmtItem> items;
  bool any_positional = false;
  usize i = 0, lit_start = 0, spec_count = 0;
  const auto literal = [&](std::string_view s) { items.push_back({FmtItem::Kind::Literal, s, {}}); };
  while (i < fmt.size()) {
    if (fmt[i] != '%') {
      ++i;
      continue;
    }
    if (i > lit_start) literal(fmt.substr(lit_start, i - lit_start));
    const usize pct_at = i;
    ++i;
    if (i >= fmt.size()) {
      items.push_back({FmtItem::Kind::Percent, {}, {}});
      lit_start = i;
      break;
    }
    if (fmt[i] == '%') {
      items.push_back({FmtItem::Kind::Percent, {}, {}});
      ++i;
      lit_start = i;
      continue;
    }
    if (spec_count >= kMaxSpecifiers) {
      literal(fmt.substr(pct_at));
      lit_start = fmt.size();
      break;
    }
    FmtSpec s;
    // Optional `<pos>$`.
    {
      const usize saved = i;
      const auto n = parse_uint(fmt, i);
      if (n && i < fmt.size() && fmt[i] == '$') {
        if (*n > 0) {
          s.pos = *n;
          any_positional = true;
        }
        ++i;
      } else {
        i = saved;
      }
    }
    // Flags.
    for (; i < fmt.size(); ++i) {
      const char c = fmt[i];
      if (c == '-')
        s.left_align = true;
      else if (c == '+')
        s.plus = true;
      else if (c == ' ')
        s.space = true;
      else if (c == '#')
        s.alt = true;
      else if (c == '0')
        s.zero_pad = true;
      else
        break;
    }
    // Width: `*`, `*<pos>$`, or digits.
    const auto starred = [&]() -> Count {
      const usize saved = i;
      const auto n = parse_uint(fmt, i);
      if (n && i < fmt.size() && fmt[i] == '$') {
        ++i;
        any_positional = true;
        return Count{false, 0, *n};
      }
      i = saved;
      return Count{false, 0, std::nullopt};
    };
    if (i < fmt.size() && fmt[i] == '*') {
      ++i;
      s.width = starred();
    } else if (const auto w = parse_uint(fmt, i)) {
      s.width = Count{true, std::min(*w, kMaxWidthPrec), std::nullopt};
    }
    // Precision.
    if (i < fmt.size() && fmt[i] == '.') {
      ++i;
      if (i < fmt.size() && fmt[i] == '*') {
        ++i;
        s.precision = starred();
      } else {
        const usize p = parse_uint(fmt, i).value_or(0);
        s.precision = Count{true, std::min(p, kMaxWidthPrec), std::nullopt};
      }
    }
    // Length modifier.
    if (starts_at(fmt, i, "hh")) {
      i += 2;
      s.length = LengthMod::Hh;
    } else if (starts_at(fmt, i, "ll")) {
      i += 2;
      s.length = LengthMod::Ll;
    } else if (starts_at(fmt, i, "I64")) {
      i += 3;
      s.length = LengthMod::Ll;
    } else if (starts_at(fmt, i, "I32")) {
      i += 3;
      s.length = LengthMod::None;
    } else if (i < fmt.size()) {
      switch (fmt[i]) {
        case 'h':
          ++i;
          s.length = LengthMod::H;
          break;
        case 'l':
        case 'w':
          ++i;
          s.length = LengthMod::L;
          break;
        case 'I':
        case 'z':
        case 't':
        case 'j':
        case 'q':
          ++i;
          s.length = LengthMod::Ll;
          break;
        case 'L':
          ++i;
          break;
        default:
          break;
      }
    }
    // Conversion.
    if (i >= fmt.size()) {
      literal(fmt.substr(pct_at));
      lit_start = fmt.size();
      break;
    }
    const char spec = fmt[i];
    if (std::string_view("sSdiuoxXpfFeEgGcCn").find(spec) != std::string_view::npos) {
      ++i;
      spec_count += 1;
      s.spec = spec;
      items.push_back({FmtItem::Kind::Spec, {}, s});
      lit_start = i;
    } else {
      // Unknown: emitted as it is, taking no argument.
      const usize end = i + char_len(fmt, i);
      literal(fmt.substr(pct_at, end - pct_at));
      i = end;
      lit_start = i;
    }
  }
  if (lit_start < fmt.size()) literal(fmt.substr(lit_start));
  return {std::move(items), any_positional};
}

std::optional<ArgVal> read_arg(ArgKind kind, std::span<const u8> data, usize& cursor, usize qword_limit,
                               usize max_bytes) {
  if (cursor >= qword_limit) return std::nullopt;
  const auto word = read_le_u64(data, cursor);
  if (!word) return std::nullopt;
  cursor += 1;
  if (kind == ArgKind::Scalar) return ArgVal{true, *word, std::nullopt};
  if (*word == 0) return ArgVal{false, 0, std::nullopt};
  const usize alignment = static_cast<usize>((*word >> kStringAlignmentShift) & kStringAlignmentMask);
  const usize chunk_size = static_cast<usize>((*word >> kStringChunkSizeShift) & kStringChunkSizeMask);
  const bool is_ansi = (*word & kStringIsAnsiBit) != 0;
  if ((*word & kStringIsShortcutBit) != 0) return ArgVal{false, 0, std::string("<shortcut>")};
  // Not a PIXEncodeStringInfo header (corrupt, or a scalar given to %s).
  if (chunk_size == 0) return ArgVal{false, 0, std::format("<0x{:x}>", *word)};
  return ArgVal{false, 0, read_blob_string(data, cursor, qword_limit, max_bytes, is_ansi, alignment, chunk_size)};
}

std::pair<usize, bool> dynamic_width(u64 raw) {
  const i32 v = static_cast<i32>(static_cast<u32>(raw));
  if (v < 0) return {std::min<usize>(static_cast<usize>(0u - static_cast<u32>(v)), kMaxWidthPrec), true};
  return {std::min<usize>(static_cast<usize>(v), kMaxWidthPrec), false};
}

std::optional<usize> dynamic_precision(u64 raw) {
  const i32 v = static_cast<i32>(static_cast<u32>(raw));
  if (v < 0) return std::nullopt;
  return std::min<usize>(static_cast<usize>(v), kMaxWidthPrec);
}

std::string format_uint_digits(u64 val, u32 radix, bool upper, std::optional<usize> precision) {
  if (precision == 0 && val == 0) return {};
  std::string raw = radix == 8    ? std::format("{:o}", val)
                    : radix == 16 ? (upper ? std::format("{:X}", val) : std::format("{:x}", val))
                                  : std::format("{}", val);
  if (precision && raw.size() < *precision) {
    const usize pad = std::min(*precision - raw.size(), kMaxWidthPrec);
    raw.insert(0, pad, '0');
  }
  return raw;
}

// Rust's {:.prec$e} / {:.prec$E}, its exponent then written e+04 / e-04.
std::string format_sci(f64 mag, usize prec, bool upper, bool alt) {
  const std::string s = std::format("{:.{}e}", mag, prec);
  const usize pos = s.rfind('e');
  std::string mantissa = s.substr(0, pos);
  const std::string_view exp = std::string_view(s).substr(pos + 1);
  const char sign = exp.front() == '-' ? '-' : '+';
  u32 value = 0;
  const std::string_view digits = exp.substr(exp.front() == '-' || exp.front() == '+' ? 1 : 0);
  std::from_chars(digits.data(), digits.data() + digits.size(), value);
  if (alt && prec == 0 && mantissa.find('.') == std::string::npos) mantissa.push_back('.');
  return std::format("{}{}{}{:02}", mantissa, upper ? 'E' : 'e', sign, value);
}

void trim_sci_zeros(std::string& s) {
  const usize pos = s.find_last_of("eE");
  if (pos == std::string::npos) return;
  const std::string tail = s.substr(pos);
  std::string head = s.substr(0, pos);
  if (head.find('.') != std::string::npos) {
    while (!head.empty() && head.back() == '0') head.pop_back();
    if (!head.empty() && head.back() == '.') head.pop_back();
  }
  s = head + tail;
}

std::pair<std::string_view, std::string> format_float(f64 val, char spec, std::optional<usize> precision, bool plus,
                                                      bool space, bool alt, bool upper) {
  const std::string_view prefix = std::signbit(val) ? "-" : plus ? "+" : space ? " " : "";
  if (std::isnan(val)) return {prefix, upper ? "NAN" : "nan"};
  const f64 mag = std::fabs(val);
  if (std::isinf(mag)) return {prefix, upper ? "INF" : "inf"};
  const usize prec = std::min<usize>(precision.value_or(6), 32);
  std::string body;
  if (spec == 'f' || spec == 'F') {
    if (mag >= 1e18) {
      body = format_sci(mag, prec, upper, alt);
    } else {
      body = std::format("{:.{}f}", mag, prec);
      if (alt && prec == 0 && body.find('.') == std::string::npos) body.push_back('.');
    }
  } else if (spec == 'e' || spec == 'E') {
    body = format_sci(mag, prec, upper, alt);
  } else {
    // %g / %G: significant digits prec.max(1).
    const usize sig = std::max<usize>(prec, 1);
    const i32 exp = mag == 0.0 ? 0 : static_cast<i32>(std::floor(std::log10(mag)));
    if (exp < -4 || exp >= static_cast<i32>(sig)) {
      body = format_sci(mag, sig - 1, upper, alt);
      if (!alt) trim_sci_zeros(body);
    } else {
      const usize frac = static_cast<usize>(std::max<i32>(static_cast<i32>(sig) - 1 - exp, 0));
      body = std::format("{:.{}f}", mag, frac);
      if (!alt && body.find('.') != std::string::npos) {
        while (!body.empty() && body.back() == '0') body.pop_back();
        if (!body.empty() && body.back() == '.') body.pop_back();
      } else if (alt && body.find('.') == std::string::npos) {
        body.push_back('.');
      }
    }
  }
  if (body.size() > kMaxOutputChars) body.resize(kMaxOutputChars);  // ASCII
  return {prefix, body};
}

void render_spec(BoundedOut& out, const FmtSpec& spec, std::optional<std::pair<usize, bool>> width_opt,
                 std::optional<std::pair<usize, bool>> prec_raw, const ArgVal* val) {
  if (spec.spec == 'n') return;
  if (val == nullptr) {
    out.push_bounded("<missing>");
    return;
  }
  const auto [width, dyn_left] = width_opt.value_or(std::pair<usize, bool>{0, false});
  const bool left = spec.left_align || dyn_left;
  std::optional<usize> precision;
  if (prec_raw && !prec_raw->second) precision = prec_raw->first;

  switch (spec.spec) {
    case 's':
    case 'S': {
      if (val->scalar) {
        out.push_padded("", std::format("<0x{:x}>", val->value), width, left, false);
        return;
      }
      const std::string_view text = val->text ? std::string_view(*val->text) : std::string_view("(null)");
      out.push_padded("", precision ? take_chars(text, *precision) : text, width, left, false);
      return;
    }
    case 'c':
    case 'C': {
      if (!val->scalar) return;
      const u32 code = spec.length == LengthMod::Hh ? static_cast<u8>(val->value) : static_cast<u16>(val->value);
      std::string ch;
      if (code != 0 && !(code >= 0xD800 && code <= 0xDFFF)) push_utf8(ch, code);
      out.push_padded("", ch, width, left, false);
      return;
    }
    case 'd':
    case 'i': {
      if (!val->scalar) return;
      i64 v = 0;
      switch (spec.length) {
        case LengthMod::Ll:
          v = static_cast<i64>(val->value);
          break;
        case LengthMod::H:
          v = static_cast<i16>(val->value);
          break;
        case LengthMod::Hh:
          v = static_cast<i8>(val->value);
          break;
        default:
          v = static_cast<i32>(val->value);
          break;
      }
      const std::string_view sign = v < 0 ? "-" : spec.plus ? "+" : spec.space ? " " : "";
      const u64 mag = v < 0 ? 0 - static_cast<u64>(v) : static_cast<u64>(v);
      out.push_padded(sign, format_uint_digits(mag, 10, false, precision), width, left, spec.zero_pad && !precision);
      return;
    }
    case 'u':
    case 'o':
    case 'x':
    case 'X': {
      if (!val->scalar) return;
      u64 v = 0;
      switch (spec.length) {
        case LengthMod::Ll:
          v = val->value;
          break;
        case LengthMod::H:
          v = static_cast<u16>(val->value);
          break;
        case LengthMod::Hh:
          v = static_cast<u8>(val->value);
          break;
        default:
          v = static_cast<u32>(val->value);
          break;
      }
      const u32 radix = spec.spec == 'o' ? 8 : (spec.spec == 'x' || spec.spec == 'X') ? 16 : 10;
      std::string digits = format_uint_digits(v, radix, spec.spec == 'X', precision);
      std::string_view prefix;
      if (spec.alt && v != 0) {
        if (spec.spec == 'x')
          prefix = "0x";
        else if (spec.spec == 'X')
          prefix = "0X";
        else if (spec.spec == 'o' && !digits.starts_with('0'))
          digits.insert(0, 1, '0');
      } else if (spec.alt && spec.spec == 'o' && precision == 0 && v == 0) {
        prefix = "0";
      }
      out.push_padded(prefix, digits, width, left, spec.zero_pad && !precision);
      return;
    }
    case 'p': {
      if (!val->scalar) return;
      out.push_padded("0x", std::format("{:016x}", val->value), width, left, spec.zero_pad);
      return;
    }
    case 'f':
    case 'F':
    case 'e':
    case 'E':
    case 'g':
    case 'G': {
      if (!val->scalar) return;
      const f64 f = std::bit_cast<f64>(val->value);
      const bool upper = spec.spec == 'F' || spec.spec == 'E' || spec.spec == 'G';
      const auto [prefix, body] = format_float(f, spec.spec, precision, spec.plus, spec.space, spec.alt, upper);
      out.push_padded(prefix, body, width, left, spec.zero_pad && std::isfinite(f));
      return;
    }
    default:
      return;
  }
}

std::string format_pix_string(std::string_view fmt, std::span<const u8> data, usize cursor, usize qword_limit,
                              usize max_bytes) {
  const auto [items, any_positional] = parse_format_items(fmt);
  BoundedOut out;
  const auto next_scalar = [&]() -> std::optional<u64> {
    const auto v = read_arg(ArgKind::Scalar, data, cursor, qword_limit, max_bytes);
    if (v && v->scalar) return v->value;
    return std::nullopt;
  };
  const auto resolve_seq = [&](const std::optional<Count>& c) -> std::optional<std::pair<usize, bool>> {
    if (!c) return std::nullopt;
    if (c->inline_) return std::pair<usize, bool>{c->n, false};
    const auto v = next_scalar();
    if (!v) return std::nullopt;
    return dynamic_width(*v);
  };

  if (!any_positional) {
    for (const FmtItem& item : items) {
      if (out.full()) break;
      switch (item.kind) {
        case FmtItem::Kind::Literal:
          out.push_bounded(item.literal);
          break;
        case FmtItem::Kind::Percent:
          out.push_bounded("%");
          break;
        case FmtItem::Kind::Spec: {
          const auto width = resolve_seq(item.spec.width);
          const auto precision = resolve_seq(item.spec.precision);
          const ArgKind kind = (item.spec.spec == 's' || item.spec.spec == 'S') ? ArgKind::Str : ArgKind::Scalar;
          const auto val = read_arg(kind, data, cursor, qword_limit, max_bytes);
          render_spec(out, item.spec, width, precision, val ? &*val : nullptr);
          break;
        }
      }
    }
    return out.buf;
  }

  // Positional (`%N$`): the kinds of slots 1..=max, the arguments decoded in
  // wire order, then rendered.
  std::vector<ArgKind> slot_kinds;
  usize next_seq = 1;
  const auto record_slot = [&](std::optional<usize> idx, ArgKind kind) -> usize {
    const usize slot = idx ? *idx : next_seq++;
    if (slot > 0 && slot <= kMaxPositionalArgs) {
      if (slot > slot_kinds.size()) slot_kinds.resize(slot, ArgKind::Scalar);
      slot_kinds[slot - 1] = kind;
    }
    return slot;
  };
  struct Slots {
    std::optional<usize> w, p;
    usize v;
  };
  std::vector<Slots> resolved;
  for (const FmtItem& item : items) {
    if (item.kind != FmtItem::Kind::Spec) continue;
    const FmtSpec& s = item.spec;
    std::optional<usize> w, p;
    if (s.width && !s.width->inline_) w = record_slot(s.width->pos, ArgKind::Scalar);
    if (s.precision && !s.precision->inline_) p = record_slot(s.precision->pos, ArgKind::Scalar);
    const ArgKind kind = (s.spec == 's' || s.spec == 'S') ? ArgKind::Str : ArgKind::Scalar;
    resolved.push_back({w, p, record_slot(s.pos, kind)});
  }
  std::vector<std::optional<ArgVal>> args;
  args.reserve(slot_kinds.size());
  for (const ArgKind kind : slot_kinds) args.push_back(read_arg(kind, data, cursor, qword_limit, max_bytes));
  const auto get_scalar = [&](std::optional<usize> slot) -> std::optional<u64> {
    if (!slot || *slot == 0 || *slot > args.size()) return std::nullopt;
    const auto& a = args[*slot - 1];
    if (!a || !a->scalar) return std::nullopt;
    return a->value;
  };
  usize spec_idx = 0;
  for (const FmtItem& item : items) {
    if (out.full()) break;
    switch (item.kind) {
      case FmtItem::Kind::Literal:
        out.push_bounded(item.literal);
        break;
      case FmtItem::Kind::Percent:
        out.push_bounded("%");
        break;
      case FmtItem::Kind::Spec: {
        const Slots& sl = resolved[spec_idx++];
        const FmtSpec& s = item.spec;
        std::optional<std::pair<usize, bool>> width, precision;
        if (s.width) {
          if (s.width->inline_)
            width = std::pair<usize, bool>{s.width->n, false};
          else if (const auto v = get_scalar(sl.w))
            width = dynamic_width(*v);
        }
        if (s.precision) {
          if (s.precision->inline_)
            precision = std::pair<usize, bool>{s.precision->n, false};
          else if (const auto v = get_scalar(sl.p))
            if (const auto pr = dynamic_precision(*v)) precision = std::pair<usize, bool>{*pr, false};
        }
        const ArgVal* val = (sl.v > 0 && sl.v <= args.size() && args[sl.v - 1]) ? &*args[sl.v - 1] : nullptr;
        render_spec(out, s, width, precision, val);
        break;
      }
    }
  }
  return out.buf;
}

// Decodes a PIX3 binary event blob.
std::optional<DecodedMarker> decode_pix3_blob(std::span<const u8> data) {
  const auto header = read_le_u64(data, 0);
  if (!header) return std::nullopt;
  const usize size = static_cast<usize>(*header & kEventSizeMask);
  const u8 raw_type = static_cast<u8>((*header >> kEventTypeShift) & kEventTypeMask);
  const u8 meta = static_cast<u8>((*header >> kEventMetaShift) & kEventMetaMask);
  const u64 timestamp = (*header >> kEventTimestampShift) & kEventTimestampMask;
  EventKind kind;
  switch (raw_type) {
    case kEventEnd:
      kind = EventKind::EndEvent;
      break;
    case kEventBegin:
      kind = EventKind::BeginEvent;
      break;
    case kEventMarker:
      kind = EventKind::SetMarker;
      break;
    default:
      return std::nullopt;
  }
  if (size == 0) return std::nullopt;
  if (kind == EventKind::EndEvent) return DecodedMarker{kind, {}, {}, timestamp};
  const usize max_bytes = std::min(size * 8, data.size());
  const usize qword_limit = max_bytes / 8;
  if (qword_limit == 0) return std::nullopt;
  usize cursor = 1;
  MarkerColor color;
  if ((meta & kMetaHasColor) == kMetaHasColor) {
    if (cursor >= qword_limit) return std::nullopt;
    const auto argb = read_le_u64(data, cursor);
    if (!argb) return std::nullopt;
    cursor += 1;
    color = {MarkerColor::Kind::Argb, *argb};
  } else {
    const u8 index = (meta >> 4) & 0x07;
    if (index != 0) color = {MarkerColor::Kind::Indexed, index};
  }
  // (PIX_EVENT_METADATA_ON_CONTEXT is set on Xbox with no context pointer
  // before the format string.)
  const bool fmt_is_ansi = (meta & kMetaStringIsAnsi) != 0;
  if (cursor * 8 >= max_bytes) return std::nullopt;
  const std::string fmt = read_blob_string(data, cursor, qword_limit, max_bytes, fmt_is_ansi, 0, 8);
  std::string name = format_pix_string(fmt, data, cursor, qword_limit, max_bytes);
  return DecodedMarker{kind, std::move(name), color, timestamp};
}

DecodedMarker plain(EventKind kind, std::string name = {}) { return DecodedMarker{kind, std::move(name), {}, 0}; }

}  // namespace

std::span<const u8> wire_bytes(const void* data, u32 size) noexcept {
  const usize len = std::min<usize>(size, kMaxWireBytes);
  if (data == nullptr || len == 0) return {};
  return {static_cast<const u8*>(data), len};
}

std::optional<DecodedMarker> decode_marker(EventKind default_kind, u32 metadata, std::span<const u8> data) {
  if (data.empty()) {
    if (default_kind != EventKind::SetMarker) return plain(default_kind);
    return std::nullopt;
  }
  if (metadata == kMetadataPix3Blob || metadata == kMetadataPix3BlobV2) {
    if (auto m = decode_pix3_blob(data)) {
      m->kind = default_kind;
      return m;
    }
    if (default_kind == EventKind::BeginEvent) return plain(EventKind::BeginEvent);
    return std::nullopt;
  }
  if (metadata == kMetadataAnsi) return plain(default_kind, decode_plain_ansi(data));
  // METADATA_UNICODE (0, D3D12_EVENT_METADATA) and other values.
  if (looks_like_pix3_gpu_blob(data))
    if (auto m = decode_pix3_blob(data)) {
      m->kind = default_kind;
      return m;
    }
  return plain(default_kind, decode_plain_unicode_or_ascii(data));
}

std::optional<DecodedMarker> decode_gpu_marker(u8 opcode, std::span<const u8> data) {
  EventKind kind;
  switch (opcode) {
    case kEventEnd: {
      const auto m = decode_pix3_blob(data);
      return DecodedMarker{EventKind::EndEvent, {}, {}, m ? m->timestamp : 0};
    }
    case kEventBegin:
      kind = EventKind::BeginEvent;
      break;
    case kEventMarker:
      kind = EventKind::SetMarker;
      break;
    default:
      return std::nullopt;
  }
  if (auto m = decode_pix3_blob(data)) {
    m->kind = kind;
    return m;
  }
  if (!data.empty()) return plain(kind, decode_plain_unicode_or_ascii(data));
  if (kind == EventKind::BeginEvent) return plain(EventKind::BeginEvent);
  return std::nullopt;
}

std::span<const u16> utf16_nul_scratch(std::string_view text) {
  thread_local std::vector<u16> scratch;
  scratch.clear();
  for (usize i = 0; i < text.size() && scratch.size() < kMaxOutputChars;) {
    const usize n = char_len(text, i);
    u32 cp = decode_at(text, i, n);
    i += n;
    if (cp >= 0x10000) {
      cp -= 0x10000;
      const u16 hi = static_cast<u16>(0xD800 + (cp >> 10));
      const u16 lo = static_cast<u16>(0xDC00 + (cp & 0x3FF));
      scratch.push_back(hi);
      if (scratch.size() < kMaxOutputChars) scratch.push_back(lo);
    } else if (cp != 0) {
      scratch.push_back(static_cast<u16>(cp));
    }
  }
  scratch.push_back(0);
  return scratch;
}

namespace detail {

std::string utf8_lossy(std::span<const u8> s) {
  // Rust's Utf8Chunks: each invalid sequence (the longest prefix of a valid
  // one, or one byte) is one U+FFFD.
  std::string out;
  out.reserve(s.size());
  usize i = 0;
  const auto at = [&](usize k) -> u8 { return k < s.size() ? s[k] : 0; };
  const auto cont = [&](usize k) { return static_cast<i8>(at(k)) < -64; };
  while (i < s.size()) {
    const usize start = i;
    const u8 b = s[i++];
    if (b < 0x80) {
      out.push_back(static_cast<char>(b));
      continue;
    }
    bool ok = false;
    if (b >= 0xC2 && b <= 0xDF) {
      if (cont(i)) {
        ++i;
        ok = true;
      }
    } else if (b >= 0xE0 && b <= 0xEF) {
      const u8 n = at(i);
      const bool second = (b == 0xE0 && n >= 0xA0 && n <= 0xBF) || (b >= 0xE1 && b <= 0xEC && n >= 0x80 && n <= 0xBF) ||
                          (b == 0xED && n >= 0x80 && n <= 0x9F) || (b >= 0xEE && n >= 0x80 && n <= 0xBF);
      if (second) {
        ++i;
        if (cont(i)) {
          ++i;
          ok = true;
        }
      }
    } else if (b >= 0xF0 && b <= 0xF4) {
      const u8 n = at(i);
      const bool second = (b == 0xF0 && n >= 0x90 && n <= 0xBF) || (b >= 0xF1 && b <= 0xF3 && n >= 0x80 && n <= 0xBF) ||
                          (b == 0xF4 && n >= 0x80 && n <= 0x8F);
      if (second) {
        ++i;
        if (cont(i)) {
          ++i;
          if (cont(i)) {
            ++i;
            ok = true;
          }
        }
      }
    }
    if (ok)
      out.append(reinterpret_cast<const char*>(s.data() + start), i - start);
    else
      out.append(kReplacement);
  }
  return out;
}

std::string utf16_lossy(std::span<const u16> units) {
  std::string out;
  for (usize i = 0; i < units.size(); ++i) {
    const u16 u = units[i];
    if (u >= 0xD800 && u <= 0xDBFF && i + 1 < units.size() && units[i + 1] >= 0xDC00 && units[i + 1] <= 0xDFFF) {
      push_utf8(out, 0x10000 + ((u - 0xD800) << 10) + (units[i + 1] - 0xDC00));
      ++i;
    } else if (u >= 0xD800 && u <= 0xDFFF) {
      out.append(kReplacement);
    } else {
      push_utf8(out, u);
    }
  }
  return out;
}

}  // namespace detail

}  // namespace larp::gpu::pix
