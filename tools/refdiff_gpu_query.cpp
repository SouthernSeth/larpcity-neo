// `refdiff gpu-query <n>` and `refdiff gpu-query-diag <n>` (refdiff-rs
// gpu_query: query.rs as it is, built as a release and with its `diagnostics`
// feature; its src/driver.rs draws the same cases): three host lists whose
// command lists are fakes that record BeginQuery, EndQuery and
// ResolveQueryData, four title heaps (occlusion 8, occlusion 4, timestamp 4,
// occlusion 100); per case the title's Begin and End of every query type,
// draws inside queries, the layer's own work, a list's queries handed over to
// another, closes, resets, answers landed, now and then 70 queries begun on
// one list. Each case's commands and deferred writes are printed by name
// (host query heaps by first appearance, answers by heap and index), then
// each list's open and has_work; in the diagnostics mode, the report.
#include <windows.h>

#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <memory>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "larp/gpu/query.h"

using namespace larp;

namespace {

namespace q = gpu::query;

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

struct Write {
  usize list;
  uptr at;
  gpu::queue::Written what;
};
struct Command {
  usize list;
  char op;
  uptr heap;
  u64 a;
};
std::vector<std::variant<Write, Command>> g_events;

struct FakeList {
  void* const* vtbl;
  usize id;
  q::OnList queries;
};

HRESULT STDMETHODCALLTYPE qi(void* self, REFIID, void** out) {
  *out = self;
  return S_OK;
}
ULONG STDMETHODCALLTYPE one(void*) { return 1; }
long STDMETHODCALLTYPE nop() { return 0; }
void STDMETHODCALLTYPE begin_query(FakeList* self, uptr heap, i32, u32 index) {
  g_events.push_back(Command{self->id, 'B', heap, index});
}
void STDMETHODCALLTYPE end_query(FakeList* self, uptr heap, i32, u32 index) {
  g_events.push_back(Command{self->id, 'E', heap, index});
}
void STDMETHODCALLTYPE resolve_query(FakeList* self, uptr heap, i32, u32, u32 count, void*, u64) {
  g_events.push_back(Command{self->id, 'R', heap, count});
}

void* const* fake_table() {
  auto* t = new std::vector<void*>(81, reinterpret_cast<void*>(&nop));
  (*t)[0] = reinterpret_cast<void*>(&qi);
  (*t)[1] = reinterpret_cast<void*>(&one);
  (*t)[2] = reinterpret_cast<void*>(&one);
  (*t)[52] = reinterpret_cast<void*>(&begin_query);
  (*t)[53] = reinterpret_cast<void*>(&end_query);
  (*t)[54] = reinterpret_cast<void*>(&resolve_query);
  return t->data();
}

// The stand-in chunks: a fake heap, a fake buffer, its own qwords.
struct MadeChunk {
  uptr heap;
  const u64* data;
};
std::vector<MadeChunk> g_chunks;

bool make_chunk(q::Chunk* out) {
  auto* data = new u64[q::kChunk]{};
  auto* heap = new u8(0);
  auto* back = new u8(0);
  g_chunks.push_back({reinterpret_cast<uptr>(heap), data});
  *out = q::Chunk{reinterpret_cast<ID3D12QueryHeap*>(heap), reinterpret_cast<ID3D12Resource*>(back), data};
  return true;
}
void release_chunk(const q::Chunk&) {}

FakeList* fake(const gpu::list::HostList* list) {
  return reinterpret_cast<FakeList*>(const_cast<gpu::list::HostList*>(list));
}

constexpr std::array<const char*, 3> kDescs = {"vs 1 + ps 2 -> rt0", "vs 3 + ps 4 -> rt0+ds", "ms 5 + ps 6 -> ds"};
constexpr std::array<u32, 7> kKinds = {
    q::kOcclusion, q::kOcclusion, q::kOcclusion, q::kBinaryOcclusion, q::kTimestamp, q::kPipelineStatistics, 7};

int cases(u64 n, bool diagnostics) {
  q::detail::set_diagnostics(diagnostics);
  q::set_query_hooks(
      {.host_list_queries = [](const gpu::list::HostList* l) { return &fake(l)->queries; },
       .host_list_commands =
           [](const gpu::list::HostList* l) { return reinterpret_cast<ID3D12GraphicsCommandList*>(fake(l)); },
       .host_list_defer_write =
           [](const gpu::list::HostList* l, u8* at, gpu::queue::Written what, usize bytes) {
             if (bytes != 8) std::abort();
             g_events.push_back(Write{fake(l)->id, reinterpret_cast<uptr>(at), what});
           },
       .make_chunk = &make_chunk,
       .release_chunk = &release_chunk});
  void* const* const table = fake_table();
  std::array<std::unique_ptr<FakeList>, 3> lists;
  for (usize i = 0; i < 3; ++i) lists[i].reset(new FakeList{table, i, {}});
  const auto host = [&](usize i) { return reinterpret_cast<const gpu::list::HostList*>(lists[i].get()); };

  // Title heaps: occlusion 8, occlusion 4, timestamp 4 (kind 1), occlusion 100.
  const std::array<std::pair<u32, u32>, 4> descs = {{{0, 8}, {0, 4}, {1, 4}, {0, 100}}};
  std::vector<gpu::object::This> heaps;
  struct AnswerAt {
    uptr at;
    usize heap;
    u32 index;
  };
  std::vector<AnswerAt> answers;
  for (usize h = 0; h < descs.size(); ++h) {
    const q::Desc desc{descs[h].first, descs[h].second, 0};
    gpu::object::This out = nullptr;
    (void)q::create(nullptr, &desc, &q::kHeapIids[0], &out);
    heaps.push_back(out);
    if (const auto r = q::resolved(out, q::kOcclusion, 0, desc.count))
      for (usize i = 0; i < r->at.size(); ++i) answers.push_back({r->at[i], h, static_cast<u32>(i)});
  }
  std::vector<uptr> chunk_ids;
  const auto chunk_of = [&chunk_ids](uptr heap) -> usize {
    for (usize i = 0; i < chunk_ids.size(); ++i)
      if (chunk_ids[i] == heap) return i;
    chunk_ids.push_back(heap);
    return chunk_ids.size() - 1;
  };
  Mix m{6007};
  for (u64 c = 0; c < n; ++c) {
    const u32 ops = 5 + m.below(40);
    for (u32 op = 0; op < ops; ++op) {
      const usize l = m.below(3);
      const auto* list = host(l);
      const u32 what = m.below(13);
      if (what <= 5) {
        const usize h = m.below(4);
        const u32 kind = kKinds[m.below(7)];
        const u32 index = m.below(10);
        if (what <= 2)
          q::begin(list, heaps[h], kind, index);
        else
          q::end(list, heaps[h], kind, index);
      } else if (what == 6) {
        const bool ran = m.below(4) != 0;
        const usize d = m.below(3);
        q::drawn(
            list, ran, [](const void* ctx) { return std::string(*static_cast<const char* const*>(ctx)); }, &kDescs[d]);
      } else if (what == 7) {
        q::outside(list, [] {});
      } else if (what == 8) {
        const usize to = m.below(3);
        q::take_over(host(to), q::hand_over(list));
      } else if (what == 9) {
        q::close(list);
      } else if (what == 10) {
        q::reset(list);
      } else if (what == 11) {
        const usize h = m.below(2);
        const u32 i = m.below(descs[h].second);
        uptr at = 0;
        for (const AnswerAt& a : answers)
          if (a.heap == h && a.index == i) {
            at = a.at;
            break;
          }
        g_events.push_back(Command{9, 'L', static_cast<uptr>(q::landed(at)), 0});
      } else if (m.below(8) == 0) {
        for (u32 i = 0; i < 70; ++i) q::begin(list, heaps[3], q::kOcclusion, i);
      }
    }
    // The case's events, named.
    const auto events = std::exchange(g_events, {});
    std::string out;
    for (const auto& e : events) {
      if (const auto* cmd = std::get_if<Command>(&e)) {
        if (cmd->list == 9 && cmd->op == 'L')
          out += std::format(" L{}", cmd->heap);
        else
          out += std::format(" {}{}:{}:{}", cmd->op, cmd->list, chunk_of(cmd->heap), cmd->a);
        continue;
      }
      const Write& w = std::get<Write>(e);
      std::string target = std::format("?{:x}", w.at);
      for (const AnswerAt& a : answers)
        if (a.at == w.at || a.at + 8 == w.at) {
          target = std::format("h{}i{}{}", a.heap, a.index, w.at == a.at ? "" : "p");
          break;
        }
      std::string value;
      switch (w.what.kind) {
        case gpu::queue::Written::Kind::Own:
          value = std::format("o{}", w.what.value);
          break;
        case gpu::queue::Written::Kind::Add: {
          value = "a?";
          const uptr from = static_cast<uptr>(w.what.value);
          for (const MadeChunk& mc : g_chunks) {
            const uptr base = reinterpret_cast<uptr>(mc.data);
            if (from >= base && from < base + q::kChunk * 8)
              value = std::format("a{}:{}", chunk_of(mc.heap), (from - base) / 8);
          }
          break;
        }
        default:
          value = "other";
          break;
      }
      out += std::format(" W{}:{}={}", w.list, target, value);
    }
    std::string flags;
    for (usize i = 0; i < 3; ++i) {
      if (i > 0) flags += ",";
      flags += std::format("{}{}", lists[i]->queries.open() ? 1 : 0, lists[i]->queries.has_work() ? 1 : 0);
    }
    std::printf("case %llu:%s | %s\n", static_cast<unsigned long long>(c), out.c_str(), flags.c_str());
    if (diagnostics) {
      const f64 frames = std::array<f64, 3>{1.0, 2.0, 4.0}[m.below(3)];
      std::printf("%s\n", q::detail::report_line(frames).c_str());
    }
  }
  q::set_query_hooks({});
  q::detail::set_diagnostics(false);
  return 0;
}

}  // namespace

// The modes of this file; -1 where `argv[1]` is none of them.
int gpu_query_run(int argc, char** argv) {
  if (argc < 3) return -1;
  if (std::strcmp(argv[1], "gpu-query") == 0) return cases(std::strtoull(argv[2], nullptr, 10), false);
  if (std::strcmp(argv[1], "gpu-query-diag") == 0) return cases(std::strtoull(argv[2], nullptr, 10), true);
  return -1;
}
