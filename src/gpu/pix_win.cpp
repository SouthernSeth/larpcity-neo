// larp-gpu pix/mod.rs: the switches of PIX markers (LARP_PIX_MARKERS) and of
// PIX's capture libraries (LARP_PIX), the fast path that says whether markers
// are looked at, their log lines, the decoders where markers are enabled, and
// install() (include/larp/gpu/pix.h).
#include <windows.h>

#include <array>
#include <atomic>
#include <filesystem>
#include <format>
#include <mutex>
#include <system_error>

#include "env_win.h"
#include "larp/core/log.h"
#include "larp/core/switch.h"
#include "larp/gpu/pix.h"

namespace larp::gpu::pix {

namespace {

constexpr std::string_view kModule = "larp_gpu::pix";
constexpr auto kRelaxed = std::memory_order_relaxed;
constexpr u8 kFlagUninit = 1 << 7;

// PIX's GPU capture library is in this process (the host then takes only
// compiled pipelines made with it there, and without it only those made
// without); any capture library (GPU or timing) is attached.
std::atomic<bool> g_capturing{false};
std::atomic<bool> g_attached{false};
// The fast path's flags (kFlagUninit until first read).
std::atomic<u8> g_flags{kFlagUninit};

constexpr std::array<std::string_view, 10> kPixMarkerWords = {"0",  "off",  "false", "no",  "1",
                                                              "on", "true", "yes",   "log", "all"};

detail::EnvMode env_mode() {
  static const detail::EnvMode mode = [] {
    const auto value = env::var(L"LARP_PIX_MARKERS");
    const detail::EnvMode m =
        detail::parse_env(value ? std::optional<std::string_view>(*value) : std::optional<std::string_view>());
    switch (m) {
      case detail::EnvMode::Default:
        break;
      case detail::EnvMode::Disabled:
        log_text(Level::Info, kModule, "pix markers: disabled (LARP_PIX_MARKERS=0)");
        break;
      case detail::EnvMode::Forward:
        log_text(Level::Info, kModule, "pix markers: forwarding enabled (LARP_PIX_MARKERS=1)");
        break;
      case detail::EnvMode::LogOnly:
        log_text(Level::Info, kModule, "pix markers: tracing log enabled (LARP_PIX_MARKERS=log)");
        break;
      case detail::EnvMode::ForwardAndLog:
        log_text(Level::Info, kModule, "pix markers: forwarding and tracing log enabled (LARP_PIX_MARKERS=all)");
        break;
    }
    return m;
  }();
  return mode;
}

u8 refresh_flags() {
  const bool attached = g_capturing.load(kRelaxed) || g_attached.load(kRelaxed);
  const u8 f = detail::compute_flags(env_mode(), attached);
  g_flags.store(f, kRelaxed);
  return f;
}

u8 flags() {
  const u8 f = g_flags.load(kRelaxed);
  return (f & kFlagUninit) != 0 ? refresh_flags() : f;
}

// Trace lines are on: a LARP_DIAGNOSTICS build logging at Trace.
bool tracing_trace() {
#if defined(LARP_DIAGNOSTICS)
  return log_cap() >= Level::Trace;
#else
  return false;
#endif
}

// larp_core::switch::on: unset or an off word is off; an on word on; anything else on, with a warning.
bool switch_on(const wchar_t* name, std::string_view shown) {
  const auto raw = env::var(name);
  if (!raw) return false;
  std::string said(switches::detail::trimmed(*raw));
  for (char& ch : said)
    if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch + ('a' - 'A'));
  if (said == "1" || said == "on" || said == "true" || said == "yes") return true;
  if (said.empty() || said == "0" || said == "off" || said == "false" || said == "no") return false;
  log_text(Level::Warn, "larp_core::switch",
           std::format("{}: \"{}\" is not a switch word, read as on; use 1 or 0", shown, *raw));
  return true;
}

// The newest version folder of PIX's installation.
std::optional<std::filesystem::path> installed() {
  const auto program_files = env::var(L"ProgramFiles");
  if (!program_files) return std::nullopt;
  std::error_code ec;
  const std::filesystem::path root =
      std::filesystem::path(
          std::u8string_view(reinterpret_cast<const char8_t*>(program_files->data()), program_files->size())) /
      "Microsoft PIX";
  std::optional<std::filesystem::path> newest;
  for (std::filesystem::directory_iterator it(root, ec), end; !ec && it != end; it.increment(ec)) {
    const std::filesystem::path p = it->path();
    std::error_code fe;
    if (!std::filesystem::is_regular_file(p / "WinPixGpuCapturer.dll", fe)) continue;
    if (!newest || *newest < p) newest = p;
  }
  return newest;
}

std::string_view kind_message(EventKind kind) {
  switch (kind) {
    case EventKind::BeginEvent:
      return "pix: begin event";
    case EventKind::SetMarker:
      return "pix: set marker";
    case EventKind::EndEvent:
      break;
  }
  return "pix: end event";
}

}  // namespace

namespace detail {

EnvMode parse_env(std::optional<std::string_view> value) {
  const auto word = switches::word_in("LARP_PIX_MARKERS", value, kPixMarkerWords);
  if (!word) return EnvMode::Default;
  if (*word == "0" || *word == "off" || *word == "false" || *word == "no") return EnvMode::Disabled;
  if (*word == "1" || *word == "on" || *word == "true" || *word == "yes") return EnvMode::Forward;
  if (*word == "log") return EnvMode::LogOnly;
  return EnvMode::ForwardAndLog;
}

u8 compute_flags(EnvMode mode, bool attached) noexcept {
  switch (mode) {
    case EnvMode::Disabled:
      return kFlagDisabled;
    case EnvMode::Default:
      return attached ? kFlagForward : 0;
    case EnvMode::Forward:
      return kFlagForward;
    case EnvMode::LogOnly:
      return kFlagLog;
    case EnvMode::ForwardAndLog:
      break;
  }
  return kFlagForward | kFlagLog;
}

}  // namespace detail

namespace module {

bool capturing() noexcept { return g_capturing.load(kRelaxed); }

void mark_attached() noexcept {
  g_attached.store(true, kRelaxed);
  refresh_flags();
}

bool enabled() noexcept {
  const u8 f = flags();
  if ((f & detail::kFlagDisabled) != 0) return false;
  return (f & (detail::kFlagForward | detail::kFlagLog)) != 0 || tracing_trace();
}

bool forward_enabled() noexcept {
  const u8 f = flags();
  return (f & detail::kFlagDisabled) == 0 && (f & detail::kFlagForward) != 0;
}

void log_marker(std::string_view source, const DecodedMarker& marker) {
  const bool info = (flags() & detail::kFlagLog) != 0;
#if defined(LARP_DIAGNOSTICS)
  const bool trace = !info;
#else
  const bool trace = false;
#endif
  if (!info && !trace) return;
  const std::string text = marker.kind == EventKind::EndEvent
                               ? std::format("{} source={}", kind_message(marker.kind), source)
                               : std::format("{} source={} name={}", kind_message(marker.kind), source, marker.name);
  log_text(info ? Level::Info : Level::Trace, kModule, text);
}

void log_timing_marker(std::string_view source, u8 opcode) {
  const bool info = (flags() & detail::kFlagLog) != 0;
#if defined(LARP_DIAGNOSTICS)
  const bool trace = !info;
#else
  const bool trace = false;
#endif
  if (!info && !trace) return;
  log_text(info ? Level::Info : Level::Trace, kModule,
           std::format("pix: timing marker source={} opcode={}", source, opcode));
}

std::optional<DecodedMarker> decode_marker_ptr(EventKind default_kind, u32 metadata, const void* data, u32 size) {
  if (!enabled()) return std::nullopt;
  return pix::decode_marker(default_kind, metadata, wire_bytes(data, size));
}

std::optional<DecodedMarker> decode_gpu_marker_ptr(u8 opcode, const void* data, u32 size) {
  if (!enabled()) return std::nullopt;
  return pix::decode_gpu_marker(opcode, wire_bytes(data, size));
}

void load() {
  if (!switch_on(L"LARP_PIX", "LARP_PIX")) return;
  const auto folder = installed();
  if (!folder) {
    log_text(Level::Warn, kModule,
             "PIX (LARP_PIX): no WinPixGpuCapturer.dll under %ProgramFiles%\\Microsoft PIX; not loaded");
    return;
  }
  for (const std::wstring_view name :
       {std::wstring_view(L"WinPixGpuCapturer.dll"), std::wstring_view(L"WinPixTimingCapturer.dll")}) {
    const std::filesystem::path path = *folder / name;
    const HMODULE module = LoadLibraryW(path.c_str());
    if (module == nullptr) {
      const DWORD error = GetLastError();
      log_text(Level::Warn, kModule,
               std::format("PIX (LARP_PIX): a capture library did not load path={} error={} (os error {})",
                           path.string(), std::system_category().message(static_cast<int>(error)), error));
    } else {
      if (name == L"WinPixGpuCapturer.dll") g_capturing.store(true, kRelaxed);
      mark_attached();
      log_text(
          Level::Debug, kModule,
          std::format("PIX (LARP_PIX): capture library loaded; PIX can attach to the process path={}", path.string()));
    }
  }
}

}  // namespace module

void install() noexcept {
  set_pix_hooks({.capturing = [] { return module::capturing(); },
                 .enabled = [] { return module::enabled(); },
                 .forward_enabled = [] { return module::forward_enabled(); },
                 .decode_marker_ptr = &module::decode_marker_ptr,
                 .decode_gpu_marker_ptr = &module::decode_gpu_marker_ptr,
                 .log_marker = &module::log_marker,
                 .log_timing_marker = &module::log_timing_marker});
}

}  // namespace larp::gpu::pix
