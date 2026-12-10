// larp-gpu cardzones.rs, the host's side: a list's timestamp heap and
// read-back buffer on the host device (cardzones.rs's `stamps`), the
// timestamps recorded and resolved on a host list, the host queues' clocks
// (host.rs's queue_clock), LARP_CARD_TIMES and LARP_SHADER_NAMES, and install().
#include <d3d12.h>
#include <windows.h>

#include <fstream>
#include <iterator>

#include "env_win.h"
#include "larp/gpu/cardzones.h"
#include "larp/gpu/descriptor_stage.h"
#include "larp/gpu/draw.h"
#include "larp/gpu/framewaits.h"
#include "larp/gpu/heapfeed.h"
#include "larp/gpu/host.h"
#include "larp/gpu/hostmem.h"

namespace larp::gpu::cardzones {

bool read_times_switch() noexcept {
  const auto value = env::var(L"LARP_CARD_TIMES");
  return value && !value->empty() && *value != "0";
}

std::optional<std::string> read_shader_names() {
  const auto path = env::var(L"LARP_SHADER_NAMES");
  if (!path) return std::nullopt;
  const int wide =
      MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path->data(), static_cast<int>(path->size()), nullptr, 0);
  std::wstring name(static_cast<usize>(wide > 0 ? wide : 0), L'\0');
  if (wide > 0)
    MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path->data(), static_cast<int>(path->size()), name.data(), wide);
  std::ifstream file(name, std::ios::binary);
  if (!file) return std::nullopt;
  std::string text((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
  // read_to_string: a file that is not UTF-8 gives no names.
  if (!text.empty() &&
      MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, text.data(), static_cast<int>(text.size()), nullptr, 0) == 0)
    return std::nullopt;
  return text;
}

namespace {

bool make(u32 count, Stamps* out) {
  host::Host* const h = host::host();
  if (h == nullptr || h->device == nullptr) return false;
  ID3D12Device* const device = h->device;
  D3D12_QUERY_HEAP_DESC heap_desc{};
  heap_desc.Type = D3D12_QUERY_HEAP_TYPE_TIMESTAMP;
  heap_desc.Count = count;
  ID3D12QueryHeap* heap = nullptr;
  if (FAILED(device->CreateQueryHeap(&heap_desc, IID_PPV_ARGS(&heap)))) return false;
  D3D12_HEAP_PROPERTIES readback{};
  readback.Type = D3D12_HEAP_TYPE_READBACK;
  D3D12_RESOURCE_DESC desc{};
  desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
  desc.Width = u64{count} * 8 * 2;
  desc.Height = 1;
  desc.DepthOrArraySize = 1;
  desc.MipLevels = 1;
  desc.SampleDesc.Count = 1;
  desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
  ID3D12Resource* back = nullptr;
  if (FAILED(device->CreateCommittedResource(&readback, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COPY_DEST,
                                             nullptr, IID_PPV_ARGS(&back)))) {
    heap->Release();
    return false;
  }
  void* at = nullptr;
  if (FAILED(back->Map(0, nullptr, &at))) {
    back->Release();
    heap->Release();
    return false;
  }
  hostmem::committed(hostmem::Pool::Diagnostics, readback, back);
  *out = Stamps{heap, back, static_cast<const u64*>(at), count};
  return true;
}

void release(const Stamps& s) {
  if (s.back != nullptr) static_cast<ID3D12Resource*>(s.back)->Release();
  if (s.heap != nullptr) static_cast<ID3D12QueryHeap*>(s.heap)->Release();
}

void end_query(void* list, void* heap, u32 index) {
  static_cast<ID3D12GraphicsCommandList*>(list)->EndQuery(static_cast<ID3D12QueryHeap*>(heap),
                                                          D3D12_QUERY_TYPE_TIMESTAMP, index);
}

void resolve(void* list, void* heap, u32 start, u32 count, void* back, u64 offset) {
  static_cast<ID3D12GraphicsCommandList*>(list)->ResolveQueryData(static_cast<ID3D12QueryHeap*>(heap),
                                                                  D3D12_QUERY_TYPE_TIMESTAMP, start, count,
                                                                  static_cast<ID3D12Resource*>(back), offset);
}

// host.rs's Host::queue_clock, of the host if it was made.
bool queue_clock(usize queue, u64* now, u64* hz) {
  host::Host* const h = host::host_if_initialized();
  if (h == nullptr || queue >= h->queues.size() || h->queues[queue] == nullptr) return false;
  auto* const q = static_cast<ID3D12CommandQueue*>(h->queues[queue]);
  u64 card = 0, ours = 0, frequency = 0;
  if (FAILED(q->GetClockCalibration(&card, &ours))) return false;
  if (FAILED(q->GetTimestampFrequency(&frequency))) return false;
  *now = card;
  *hz = frequency;
  return true;
}

bool host_present() { return host::host_if_initialized() != nullptr; }

bool times_hook() { return times(); }

std::string pipeline_hook(const pipeline::HostPipeline& p) { return pipeline(p); }

}  // namespace

void install() noexcept {
  set_stamp_calls({.make = &make, .release = &release, .end_query = &end_query, .resolve = &resolve});
  set_cardzones_hooks({.host_present = &host_present,
                       .host_queue_clock = &queue_clock,
                       .framewaits_report = &framewaits::report,
                       .tablefill_report = nullptr,
                       .stage_ways_report = &descriptor::stage::ways::report});
  framewaits::set_framewaits_hooks({.cardzones_times = &times_hook});
  heapfeed::HeapfeedHooks hf = heapfeed::heapfeed_hooks();
  hf.cardzones_times = &times_hook;
  heapfeed::set_heapfeed_hooks(hf);
  descriptor::stage::StageHooks st = descriptor::stage::stage_hooks();
  st.cardzones_times = &times_hook;
  descriptor::stage::set_stage_hooks(st);
  draw::DrawHooks d = draw::draw_hooks();
  d.cardzones_draws_by_pipeline = &times_hook;
  d.cardzones_pipeline = &pipeline_hook;
  draw::set_draw_hooks(d);
}

}  // namespace larp::gpu::cardzones
