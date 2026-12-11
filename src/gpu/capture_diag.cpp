// capture.rs's diagnostics (larp-gpu at 06c7b857; gpu/capture.h): the operations' lines of the captured frames
// (op, last_op, keep_last_op), the ring of lines before the world (written by frame_drew), and the probe of a shown
// picture (probeable, probe, black, recent_levels). Built always, kept when diagnostics().
// shader_replace.h first: its `interface` names are a macro once windows.h is in (capture.h).
// clang-format off
#include "larp/gpu/shader_replace.h"
#include "larp/gpu/capture.h"
// clang-format on

#include <algorithm>
#include <atomic>
#include <deque>
#include <format>
#include <mutex>
#include <utility>

namespace larp::gpu::capture {

namespace {

constexpr auto kRelaxed = std::memory_order_relaxed;
constexpr u64 kNone = ~u64{0};

// The last lines of op before the world, at most kRingLines.
constexpr usize kRingLines = 6000;
// The most lines of one frame the ring takes.
constexpr u32 kInFrame = 300;
// The ops files kept open.
constexpr usize kOpen = 3;
// The probe's grid: pixels per side; bytes between its pixels in the readback buffer (placement alignment).
constexpr u32 kGrid = 4;
constexpr u64 kSlot = 512;
// The levels kept.
constexpr usize kLevels = 12;

// -1: LARP_DIAGNOSTICS decides; 0, 1: set by the tests.
std::atomic<int> g_forced{-1};

std::mutex g_ring_mu;
std::deque<std::string> g_ring;

// The frame of the ring's lines being counted, and its count.
std::mutex g_in_frame_mu;
std::pair<u64, u32> g_in_frame{0, 0};

// The newest frames' files, each with its count of lines.
struct OpsFile {
  u64 frame = 0;
  u64 n = 0;
  void* file = nullptr;
};
std::mutex g_files_mu;
std::vector<OpsFile> g_files;

thread_local u64 t_last_op = 0;

std::mutex g_levels_mu;
std::deque<u8> g_levels;

const CaptureCalls& C() { return capture_calls(); }

}  // namespace

bool diagnostics() noexcept {
  const int forced = g_forced.load(kRelaxed);
#if defined(LARP_DIAGNOSTICS)
  return forced != 0;
#else
  return forced > 0;
#endif
}

std::optional<u64> detail::recorded(u64 window) {
  if (listed(window)) return window;
  if (detail::now() == window + 1) return window + 1;
  return std::nullopt;
}

void op(usize list, const std::function<std::string()>& what) {
  if (!diagnostics()) return;
  const u64 window = C().presented() + 1;
  const u64 frame = detail::recorded(window).value_or(window);
  if (!detail::recorded(window)) {
    // Before the world: the last lines are kept, and written out when it starts (before-world-ops.txt).
    if (detail::world_on() && detail::world() == kNone) {
      // At most 300 lines of a frame: the world's first frame alone (thousands of operations, recorded before it
      // is known to be the world's) pushed everything before it out.
      {
        const std::lock_guard guard(g_in_frame_mu);
        if (g_in_frame.first != frame) g_in_frame = {frame, 0};
        g_in_frame.second += 1;
        if (g_in_frame.second > kInFrame) return;
      }
      std::string w = what();
      const std::lock_guard guard(g_ring_mu);
      if (g_ring.size() >= kRingLines) g_ring.pop_front();
      g_ring.push_back(std::format("frame {} list {:#x} {}", frame, list, w));
    }
    return;
  }
  const std::optional<std::string>& f = folder();
  if (!f) return;
  // More than one file stays open: the title records on several threads, and one that took its frame before a
  // present adds its line after another has begun the next frame's file.
  const std::string w = what();
  const std::lock_guard guard(g_files_mu);
  auto at = std::ranges::find(g_files, frame, &OpsFile::frame);
  if (at == g_files.end()) {
    // A frame older than every open one: its file is closed and is not made anew.
    if (std::ranges::any_of(g_files, [frame](const OpsFile& o) { return o.frame > frame; })) return;
    void* made = C().create_file(shader_replace::wpath::join(*f, std::format("frame-{}-ops.txt", frame)));
    if (made == nullptr) return;
    if (g_files.size() == kOpen) {
      C().close_file(g_files.front().file);
      g_files.erase(g_files.begin());
    }
    g_files.push_back(OpsFile{frame, 0, made});
    at = g_files.end() - 1;
  }
  at->n += 1;
  C().append_file(at->file, std::format("{} list {:#x} {}\n", at->n, list, w));
  t_last_op = at->n;
}

u64 last_op() noexcept { return t_last_op; }

void detail::set_last_op(u64 n) noexcept { t_last_op = n; }

void detail::write_ring() {
  if (!diagnostics()) return;
  const std::optional<std::string>& f = folder();
  if (!f) return;
  std::deque<std::string> lines;
  {
    const std::lock_guard guard(g_ring_mu);
    lines.swap(g_ring);
  }
  // The lines joined by line breaks.
  std::string text;
  for (usize i = 0; i < lines.size(); ++i) {
    if (i != 0) text += '\n';
    text += lines[i];
  }
  (void)C().write_file(shader_replace::wpath::join(*f, "before-world-ops.txt"),
                       std::span<const u8>(reinterpret_cast<const u8*>(text.data()), text.size()));
}

bool detail::probeable(i32 format, u32 samples, i32 dimension, u64 width, u64 height) noexcept {
  const bool colour = (format >= 27 && format <= 29) || format == 87 || format == 90 || format == 91;
  return colour && samples == 1 && dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D && width >= 64 && height >= 64;
}

ID3D12Resource* probe(ID3D12Device* device, ID3D12GraphicsCommandList* list, ID3D12Resource* texture) {
  if (!diagnostics()) return nullptr;
  const D3D12_RESOURCE_DESC d = C().get_desc(texture);
  if (!detail::probeable(d.Format, d.SampleDesc.Count, d.Dimension, d.Width, d.Height)) return nullptr;
  D3D12_RESOURCE_DESC desc{};
  desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
  desc.Width = kSlot * kGrid * kGrid;
  desc.Height = 1;
  desc.DepthOrArraySize = 1;
  desc.MipLevels = 1;
  desc.SampleDesc = DXGI_SAMPLE_DESC{1, 0};
  desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
  D3D12_HEAP_PROPERTIES heap{};
  heap.Type = D3D12_HEAP_TYPE_READBACK;
  ID3D12Resource* buffer = nullptr;
  if (FAILED(C().create_committed(device, heap, D3D12_HEAP_FLAG_NONE, desc, D3D12_RESOURCE_STATE_COPY_DEST, &buffer))) {
    return nullptr;
  }
  if (buffer == nullptr) return nullptr;
  C().committed(heap, buffer);
  // The Rust's arithmetic: u32, the width cut to 32 bits.
  const auto width = static_cast<u32>(d.Width);
  for (u32 i = 0; i < kGrid * kGrid; ++i) {
    const u32 x = (2 * (i % kGrid) + 1) * width / (2 * kGrid);
    const u32 y = (2 * (i / kGrid) + 1) * d.Height / (2 * kGrid);
    D3D12_TEXTURE_COPY_LOCATION to{};
    to.pResource = buffer;
    to.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
    to.PlacedFootprint.Offset = kSlot * i;
    to.PlacedFootprint.Footprint = D3D12_SUBRESOURCE_FOOTPRINT{d.Format, 1, 1, 1, 256};
    D3D12_TEXTURE_COPY_LOCATION from{};
    from.pResource = texture;
    from.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
    from.SubresourceIndex = 0;
    const D3D12_BOX pixel{x, y, 0, x + 1, y + 1, 1};
    C().copy_texture_box(list, to, from, pixel);
  }
  return buffer;
}

bool black(ID3D12Resource* buffer) {
  if (!diagnostics()) return false;
  void* data = nullptr;
  if (FAILED(C().map(buffer, &data))) return false;
  const auto* bytes = static_cast<const u8*>(data);
  u8 level = 0;
  for (u64 at = 0; at < kSlot * kGrid * kGrid; at += kSlot) {
    level = std::max({level, bytes[at], bytes[at + 1], bytes[at + 2]});
  }
  C().unmap(buffer);
  const std::lock_guard guard(g_levels_mu);
  if (g_levels.size() == kLevels) g_levels.pop_front();
  g_levels.push_back(level);
  return level < 8;
}

std::vector<u8> recent_levels() {
  const std::lock_guard guard(g_levels_mu);
  return {g_levels.begin(), g_levels.end()};
}

void detail::set_diagnostics(std::optional<bool> on) noexcept { g_forced.store(on ? (*on ? 1 : 0) : -1, kRelaxed); }

std::vector<std::string> detail::ring() {
  const std::lock_guard guard(g_ring_mu);
  return {g_ring.begin(), g_ring.end()};
}

void detail::forget_diagnostics_for_tests() {
  {
    const std::lock_guard guard(g_files_mu);
    for (const OpsFile& o : g_files) C().close_file(o.file);
    g_files.clear();
  }
  {
    const std::lock_guard guard(g_ring_mu);
    g_ring.clear();
  }
  {
    const std::lock_guard guard(g_in_frame_mu);
    g_in_frame = {0, 0};
  }
  {
    const std::lock_guard guard(g_levels_mu);
    g_levels.clear();
  }
  t_last_op = 0;
  detail::forget_dumps_for_tests();
}

}  // namespace larp::gpu::capture
