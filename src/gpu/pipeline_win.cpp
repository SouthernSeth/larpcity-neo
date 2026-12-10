#include "larp/gpu/pipeline.h"

#include <windows.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <map>
#include <unordered_map>

#include "larp/core/hash.h"
#include "larp/core/log.h"
#include "larp/gpu/frame.h"
#include "larp/gpu/list.h"
#include "larp/gpu/pipeline_parts.h"
#include "larp/gpu/pipeline_state.h"
#include "larp/shader/dxbc.h"
#include "larp/shader/spill.h"

namespace larp::gpu::pipeline {
namespace {

PipelineHooks g_hooks;

// Every container seen, by full content hash. Never let go.
struct ShaderTable {
  std::mutex mu;
  std::map<std::array<u8, 32>, std::shared_ptr<Shader>> shaders;
};
ShaderTable& shader_table() {
  static ShaderTable& table = *new ShaderTable;
  return table;
}
// Containers kept and their bytes.
std::atomic<u64> g_kept_containers{0}, g_kept_container_bytes{0};

std::atomic<u64> g_alive{0};

struct Pipeline {
  object::Object header;
  std::array<u32, 8> packet{};
  // Each used stage's container.
  Shaders shaders;
  // Whether a list has bound it yet (its shaders are logged then).
  std::atomic<bool> bound{false};
  // What its host pipeline is made from, and the host pipeline once made (by
  // a worker: the title may release the pipeline meanwhile).
  std::shared_ptr<make::Pending> host;
  // Its quad mask variant's: the one queued at the start if the list had it,
  // else queued when a draw first asks for it.
  detail::OnceCell<std::shared_ptr<make::Pending>> quad;
  // One of the ray-tracing structure builder's: never made nor run.
  bool builder = false;

  explicit Pipeline(const object::Fn* table) : header(table) { g_alive.fetch_add(1, std::memory_order_relaxed); }
  ~Pipeline() { g_alive.fetch_sub(1, std::memory_order_relaxed); }
};
static_assert(offsetof(Pipeline, packet) == 0x10);

// Stage names, in description order.
constexpr std::array<std::string_view, 5> kGraphicsStages = {"vertex", "pixel", "domain", "hull", "geometry"};

const Pipeline& pipeline_of(This self) { return *reinterpret_cast<const Pipeline*>(self); }

// The console's ray-tracing structure builder (XboxBvhBuilder.dll; its
// programs are the ones with a spilled user-data table) never runs: its
// calls are answered by host structures, so its stages are dispatched only
// when those calls are not hooked. Its pipelines are created by the DLL as
// any other; none gets a host pipeline, and a dispatch of one is dropped.
// Whether `shaders` are a pipeline of the structure builder.
bool of_builder(std::span<const std::shared_ptr<Shader>> shaders) {
  if (shaders.size() != 1 || shaders[0]->stage != "compute") return false;
  const auto c = shader::Container::parse(shaders[0]->container());
  if (!c) return false;
  const shader::Part* const part = c->part(shader::fourcc::kDxil);
  if (part == nullptr) return false;
  const auto programs = shader::native_programs(part->data);
  return programs && std::ranges::any_of(*programs, shader::spill::is_spilled);
}

struct Skips {
  std::mutex mu;
  std::optional<std::vector<std::string>> hashes;
};
Skips& skips() {
  static Skips& s = *new Skips;
  return s;
}

// The hash of the first of `shaders` that is skipped, if any.
std::optional<std::string> skipped_shader(std::span<const std::shared_ptr<Shader>> shaders) {
  Skips& s = skips();
  std::lock_guard lock(s.mu);
  if (!s.hashes) s.hashes = detail::parse_skip_hashes(detail::env("LARP_SKIP_PIPELINES").value_or(std::string()));
  if (s.hashes->empty()) return std::nullopt;
  for (const auto& shader : shaders)
    if (std::ranges::find(*s.hashes, shader->hash) != s.hashes->end()) return shader->hash;
  return std::nullopt;
}

// ---- Diagnostics' state ----

// -1: LARP_DIAGNOSTICS decides; 0, 1: set by the tests.
std::atomic<int> g_diag_forced{-1};
std::atomic<void (*)(std::string_view)> g_sink{nullptr};

// Draws and dispatches dropped since the last take_drops, by reason.
struct Drops {
  std::mutex mu;
  std::unordered_map<std::string, u64> by_why;
};
Drops& drops() {
  static Drops& d = *new Drops;
  return d;
}

// The stage's container, if it has one.
std::shared_ptr<Shader> copy(std::string_view stage, const Bytecode& code) {
  if (code.code == nullptr || code.size == 0) return nullptr;
  return shader(stage, std::span<const u8>(code.code, code.size));
}

Hresult query(This self, const Iid* iid, This* out) {
  return object::answer(object::kPipeline, iid, object::is(iid, kPipelineIids) ? self : nullptr, out);
}
u32 release(This self) { return object::release_owned<Pipeline>(self); }

// IUnknown 3, object 4, device child 1, pipeline 3.
const auto kFunctions = [] {
  auto f = object::d3d12_object(object::missing_table<object::kPipeline, 24>());
  f[0] = reinterpret_cast<object::Fn>(&query);
  f[2] = reinterpret_cast<object::Fn>(&release);
  f[7] = reinterpret_cast<object::Fn>(&object::parent_device);  // 0x38
  return f;
}();

Hresult hand_out(Shaders shaders, std::shared_ptr<const GraphicsState> graphics, created::Record record,
                 const Iid* iid, This* out) {
  LARP_LOG(Trace, "gpu", "pipeline: created", log_arg("shaders", named(shaders)));
  auto host = std::make_shared<make::Pending>(shaders, std::move(graphics));
  const bool builder = of_builder(shaders);
  // The structure builder's are never made; every other is queued for the
  // workers now, and listed for the next start.
  if (!builder && !shaders.empty()) {
    for (const auto& s : shaders) record.shader(*s);
    created::note(host->key(), record, shaders);
    host = make::created(std::move(host));
  }
  auto* const pipeline = new Pipeline(kFunctions.data());
  pipeline->host = std::move(host);
  pipeline->builder = builder;
  pipeline->shaders = std::move(shaders);
  return object::hand_out(object::kPipeline, pipeline, iid, kPipelineIids, out);
}

}  // namespace

void set_pipeline_hooks(const PipelineHooks& hooks) noexcept { g_hooks = hooks; }
const PipelineHooks& pipeline_hooks() noexcept { return g_hooks; }

std::string Shader::text() const {
  std::string out(stage);
  out += ' ';
  out += hash;
  return out;
}

std::string named(std::span<const std::shared_ptr<Shader>> shaders) {
  std::string out = "[";
  for (usize i = 0; i < shaders.size(); ++i) {
    if (i != 0) out += ", ";
    out += shaders[i]->text();
  }
  out += ']';
  return out;
}

std::shared_ptr<Shader> shader(std::string_view stage, std::span<const u8> bytes) {
  return detail::shader_hashed(stage, bytes, blake3_256(bytes));
}

std::shared_ptr<Shader> detail::shader_hashed(std::string_view stage, std::span<const u8> bytes,
                                              const std::array<u8, 32>& full) {
  ShaderTable& table = shader_table();
  std::lock_guard lock(table.mu);
  auto& entry = table.shaders[full];
  if (entry == nullptr) {
    g_kept_containers.fetch_add(1, std::memory_order_relaxed);
    g_kept_container_bytes.fetch_add(bytes.size(), std::memory_order_relaxed);
    entry = std::make_shared<Shader>(stage, hex(std::span<const u8>(full).first(8)),
                                     std::vector<u8>(bytes.begin(), bytes.end()));
  }
  return entry;
}

std::optional<Subobject> subobject(u32 kind) noexcept {
  switch (kind) {
    case 1: return Subobject{24, "vertex"};
    case 2: return Subobject{24, "pixel"};
    case 3: return Subobject{24, "domain"};
    case 4: return Subobject{24, "hull"};
    case 5: return Subobject{24, "geometry"};
    case 6: return Subobject{24, "compute"};
    case 23: return Subobject{24, "amplification"};
    case 24: return Subobject{24, "mesh"};
    case 0: return Subobject{16, {}};
    case 12:
    case 19: return Subobject{24, {}};
    case 7:
    case 15: return Subobject{40, {}};
    case 8: return Subobject{336, {}};
    case 10: return Subobject{48, {}};
    case 11: return Subobject{56, {}};
    case 17: return Subobject{16, {}};
    case 21: return Subobject{64, {}};
    case 22: return Subobject{32, {}};
    case 9:
    case 13:
    case 14:
    case 16:
    case 18:
    case 20: return Subobject{8, {}};
    default: return std::nullopt;
  }
}

usize subobject_data_size(u32 kind, usize padded_size) noexcept {
  switch (kind) {
    case 8: return 4 + sizeof(D3D12_BLEND_DESC);
    case 17: return 4 + sizeof(DXGI_SAMPLE_DESC);
    default: return padded_size;
  }
}

std::optional<usize> subobject_end(usize at, usize padded_size, usize data_size, usize total) noexcept {
  constexpr usize kMax = ~usize{0};
  if (data_size > kMax - at || padded_size > kMax - at) return std::nullopt;
  const usize data_end = at + data_size;
  const usize padded_end = at + padded_size;
  if (padded_end <= total) return padded_end;
  if (data_end == total) return data_end;
  return std::nullopt;
}

Hresult create_graphics(This, const GraphicsHead* desc, const Iid* iid, This* out) {
  // The title passes a description (null is tolerated).
  if (desc == nullptr) return object::kInvalidArg;
  Shaders shaders;
  for (usize i = 0; i < kGraphicsStages.size(); ++i)
    if (auto s = copy(kGraphicsStages[i], desc->stages[i])) shaders.push_back(std::move(s));
  return hand_out(std::move(shaders), nullptr, created::Record(false), iid, out);
}

Hresult create_compute(This, const ComputeHead* desc, const Iid* iid, This* out) {
  if (desc == nullptr) return object::kInvalidArg;
  Shaders shaders;
  if (auto s = copy("compute", desc->stage)) shaders.push_back(std::move(s));
  return hand_out(std::move(shaders), nullptr, created::Record(false), iid, out);
}

Hresult create_compute_x(This device, const ComputeHead* desc, u32, const u8*, const Iid* iid, This* out) {
  return create_compute(device, desc, iid, out);
}

Hresult create_stream(This, const StreamDesc* desc, const Iid* iid, This* out) {
  if (desc == nullptr || desc->stream == nullptr) return object::kInvalidArg;
  Shaders shaders;
  auto graphics = std::make_shared<GraphicsState>();
  created::Record record(true);
  usize at = 0;
  while (desc->size >= at && desc->size - at >= 8) {
    // Inside the stream the title passes.
    u32 kind;
    std::memcpy(&kind, desc->stream + at, sizeof kind);
    const auto sub = subobject(kind);
    if (!sub) {
      LARP_LOG(Warn, "gpu", "pipeline subobject: of unknown size, the rest of the description is ignored",
               log_arg("kind", kind), log_arg("at", at));
      break;
    }
    const usize data_size = subobject_data_size(kind, sub->size);
    const auto end = subobject_end(at, sub->size, data_size, desc->size);
    if (!end) {
      LARP_LOG(Warn, "gpu", "pipeline subobject: truncated, the description is rejected", log_arg("kind", kind),
               log_arg("at", at), log_arg("size", sub->size), log_arg("data_size", data_size),
               log_arg("total", desc->size));
      return object::kInvalidArg;
    }
    if (!sub->stage.empty()) {
      // A shader subobject has its bytecode at +8.
      Bytecode code;
      std::memcpy(&code, desc->stream + at + 8, sizeof code);
      if (auto s = copy(sub->stage, code)) shaders.push_back(std::move(s));
    }
    // The subobject's data bytes, `data_size`, were checked above.
    if (graphics->read(kind, desc->stream + at)) record.subobject(kind, desc->stream + at, data_size);
    at = *end;
  }
  return hand_out(std::move(shaders), std::move(graphics), std::move(record), iid, out);
}

void bound(This self) {
  if (self == nullptr) return;
  const Pipeline& p = pipeline_of(self);
  if (const_cast<Pipeline&>(p).bound.exchange(true, std::memory_order_relaxed)) return;
  const u64 current = frame::current();
  for (const auto& s : p.shaders)
    LARP_LOG(Trace, "gpu", "pipeline: first bind", log_arg("pipeline", static_cast<const void*>(self)),
             log_arg("frame", current), log_arg("stage", s->stage), log_arg("size", s->container().size()),
             log_arg("hash", s->hash));
}

const HostPipeline* host_pipeline(This self) {
  if (self == nullptr) return nullptr;
  return make::ready(pipeline_of(self).host);
}

const HostPipeline* quad_pipeline(This self) {
  if (self == nullptr) return nullptr;
  auto& p = const_cast<Pipeline&>(pipeline_of(self));
  return make::ready(p.quad.get_or_init([&] { return make::shared(make::Pending::quad_of(p.host)); }));
}

bool is_builder(This self) { return self != nullptr && pipeline_of(self).builder; }

bool is_skipped(This self) { return self != nullptr && skipped_shader(pipeline_of(self).shaders).has_value(); }

std::span<const std::shared_ptr<Shader>> shaders_of(This self) {
  if (self == nullptr) return {};
  return pipeline_of(self).shaders;
}

void install() noexcept {
  list::ListHooks h = list::list_hooks();
  h.pipeline_bound = &bound;
  list::set_list_hooks(h);
}

// ---- Diagnostics ----

bool diagnostics() noexcept {
  const int forced = g_diag_forced.load(std::memory_order_relaxed);
#if defined(LARP_DIAGNOSTICS)
  return forced != 0;
#else
  return forced > 0;
#endif
}

void note_drop(This self) {
  if (!diagnostics()) return;
  std::optional<std::string> why;
  if (self == nullptr) {
    why = "no pipeline set";
  } else {
    const Pipeline& p = pipeline_of(self);
    if (const auto hash = skipped_shader(p.shaders)) {
      why = "skipped shader " + *hash;
    } else {
      why = make::missing(*p.host);
      if (why == "being made") make::note_dropped(*p.host);
    }
  }
  if (why) note_why_of(self, std::move(*why));
}

void note_why(std::string why) { note_why_of(nullptr, std::move(why)); }

void note_why_of(This self, std::string why) {
  if (!diagnostics()) return;
  if (g_hooks.capture_op != nullptr)
    g_hooks.capture_op(0, [&] {
      std::string line = "DROPPED " + why;
      if (self != nullptr) {
        const Pipeline& p = pipeline_of(self);
        for (const auto& shader : p.shaders) {
          line += " | ";
          line += shader->hash;
          if (p.builder) line += " (the structure builder's)";
        }
      }
      return line;
    });
  Drops& d = drops();
  std::lock_guard lock(d.mu);
  d.by_why[std::move(why)] += 1;
}

std::vector<std::pair<std::string, u64>> take_drops() {
  std::unordered_map<std::string, u64> taken;
  {
    Drops& d = drops();
    std::lock_guard lock(d.mu);
    taken.swap(d.by_why);
  }
  std::vector<std::pair<std::string, u64>> out(std::make_move_iterator(taken.begin()),
                                               std::make_move_iterator(taken.end()));
  // Frame reports only show the first 40 reasons: ties are ordered, so the
  // map's order cannot change which reasons appear.
  std::ranges::sort(out, [](const auto& a, const auto& b) {
    if (a.second != b.second) return a.second > b.second;
    return a.first < b.first;
  });
  return out;
}

void blobs_report() { blobs::report(); }

namespace detail {

void set_diagnostics(std::optional<bool> on) noexcept {
  g_diag_forced.store(on ? (*on ? 1 : 0) : -1, std::memory_order_relaxed);
}

void set_line_sink(void (*sink)(std::string_view line)) noexcept { g_sink.store(sink, std::memory_order_relaxed); }

void reset_diagnostics() {
  {
    Drops& d = drops();
    std::lock_guard lock(d.mu);
    d.by_why.clear();
  }
  reset_translation_counts();
}

void diag_line(Level level, std::string_view text) {
  if (const auto sink = g_sink.load(std::memory_order_relaxed))
    sink(text);
  else
    log_text(level, "gpu", text);
}

u64 diag_frame() noexcept { return g_hooks.frame_current != nullptr ? g_hooks.frame_current() : frame::current(); }

This new_pipeline(Shaders shaders, std::shared_ptr<make::Pending> host, bool builder) {
  auto* const pipeline = new Pipeline(kFunctions.data());
  pipeline->host = std::move(host);
  pipeline->builder = builder;
  pipeline->shaders = std::move(shaders);
  object::add_ref(&pipeline->header);
  return &pipeline->header;
}

}  // namespace detail

namespace detail {

std::optional<u64> hex_u64(std::string_view text) noexcept {
  if (text.starts_with('+')) text.remove_prefix(1);
  if (text.empty()) return std::nullopt;
  u64 v = 0;
  for (const char c : text) {
    u64 digit;
    if (c >= '0' && c <= '9')
      digit = static_cast<u64>(c - '0');
    else if (c >= 'a' && c <= 'f')
      digit = static_cast<u64>(c - 'a' + 10);
    else if (c >= 'A' && c <= 'F')
      digit = static_cast<u64>(c - 'A' + 10);
    else
      return std::nullopt;
    if ((v >> 60) != 0) return std::nullopt;
    v = v << 4 | digit;
  }
  return v;
}

std::string hex(std::span<const u8> bytes) {
  static constexpr char kDigits[] = "0123456789abcdef";
  std::string out;
  out.reserve(bytes.size() * 2);
  for (const u8 b : bytes) {
    out += kDigits[b >> 4];
    out += kDigits[b & 15];
  }
  return out;
}

std::optional<std::vector<u8>> read_file(const Path& path, bool* missing) {
  if (missing != nullptr) *missing = false;
  const HANDLE file = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                                  nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
  if (file == INVALID_HANDLE_VALUE) {
    const DWORD why = GetLastError();
    if (missing != nullptr) *missing = why == ERROR_FILE_NOT_FOUND || why == ERROR_PATH_NOT_FOUND;
    return std::nullopt;
  }
  std::vector<u8> bytes;
  LARGE_INTEGER size{};
  bool ok = GetFileSizeEx(file, &size) != 0;
  if (ok) bytes.resize(static_cast<usize>(size.QuadPart));
  usize at = 0;
  while (ok && at < bytes.size()) {
    const DWORD want = static_cast<DWORD>(std::min<usize>(bytes.size() - at, usize{1} << 30));
    DWORD got = 0;
    ok = ReadFile(file, bytes.data() + at, want, &got, nullptr) != 0;
    if (got == 0) break;
    at += got;
  }
  CloseHandle(file);
  if (!ok) return std::nullopt;
  bytes.resize(at);
  return bytes;
}

std::optional<std::string> env(const char* name) {
  std::string value(256, '\0');
  for (;;) {
    SetLastError(ERROR_SUCCESS);
    const DWORD n = GetEnvironmentVariableA(name, value.data(), static_cast<DWORD>(value.size()));
    if (n == 0) return GetLastError() == ERROR_ENVVAR_NOT_FOUND ? std::nullopt : std::optional<std::string>("");
    if (n < value.size()) {
      value.resize(n);
      return value;
    }
    value.resize(n);
  }
}

namespace {
struct Spawned {
  std::string name;
  std::function<void()> body;
  bool below_normal;
};
DWORD WINAPI run_spawned(void* arg) {
  const std::unique_ptr<Spawned> s(static_cast<Spawned*>(arg));
  thread::set_name(s->name);
  // Below the title's own threads (loading, recording).
  if (s->below_normal) SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
  s->body();
  return 0;
}
}  // namespace

bool spawn(std::string name, std::function<void()> body, bool below_normal, usize stack) {
  auto* const s = new Spawned{std::move(name), std::move(body), below_normal};
  // (`stack`: reserved, not committed; 0 is the default.)
  const HANDLE thread =
      CreateThread(nullptr, stack, &run_spawned, s, stack != 0 ? STACK_SIZE_PARAM_IS_A_RESERVATION : 0, nullptr);
  if (thread == nullptr) {
    delete s;
    return false;
  }
  CloseHandle(thread);
  return true;
}

std::vector<std::string> parse_skip_hashes(std::string_view value) {
  std::vector<std::string> out;
  const auto is_space = [](char c) { return c == ' ' || (c >= '\t' && c <= '\r'); };
  const auto is_hex = [](char c) {
    return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
  };
  for (usize at = 0; at <= value.size();) {
    const usize comma = std::min(value.find(',', at), value.size());
    std::string_view hash = value.substr(at, comma - at);
    at = comma + 1;
    while (!hash.empty() && is_space(hash.front())) hash.remove_prefix(1);
    while (!hash.empty() && is_space(hash.back())) hash.remove_suffix(1);
    if (hash.empty()) continue;
    if (hash.size() == 16 && std::ranges::all_of(hash, is_hex)) {
      std::string lower(hash);
      for (char& c : lower)
        if (c >= 'A' && c <= 'F') c = static_cast<char>(c + 32);
      out.push_back(std::move(lower));
    } else {
      LARP_LOG(Warn, "gpu", "LARP_SKIP_PIPELINES: expects 16-digit shader hashes, this one is ignored",
               log_arg("hash", hash));
    }
  }
  return out;
}

void set_skip_hashes(std::vector<std::string> hashes) {
  Skips& s = skips();
  std::lock_guard lock(s.mu);
  s.hashes = std::move(hashes);
}

u64 alive() noexcept { return g_alive.load(std::memory_order_relaxed); }

u64 kept_containers(usize which) noexcept {
  return (which == 0 ? g_kept_containers : g_kept_container_bytes).load(std::memory_order_relaxed);
}

std::optional<std::string> skipped(std::span<const std::shared_ptr<Shader>> shaders) { return skipped_shader(shaders); }

}  // namespace detail

}  // namespace larp::gpu::pipeline
