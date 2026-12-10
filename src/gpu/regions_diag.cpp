// regions.rs's diagnostics (include/larp/gpu/regions.h): `log_pool`, the line
// of what the alias pool's reservation holds on the card and in physical
// pages, and its dump (LARP_ALIAS_POOL_DUMP=1).
#include <algorithm>
#include <array>
#include <atomic>
#include <cstdlib>
#include <format>
#include <iterator>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "larp/core/log.h"
#include "larp/gpu/regions.h"

namespace larp::gpu::regions {

namespace {

constexpr std::string_view kModule = "larp_gpu::regions";
constexpr auto kRelaxed = std::memory_order_relaxed;
// The pool's pages: what the hle layer maps, and the steps shadow.rs makes
// its copies in the card's memory by.
constexpr usize kPage = usize{64} << 10;

// -1: LARP_DIAGNOSTICS (LARP_ALIAS_POOL_DUMP) decides; 0, 1: set by the tests.
std::atomic<int> g_forced{-1};
std::atomic<int> g_dump_forced{-1};
std::atomic<void (*)(std::string_view)> g_sink{nullptr};

void emit(std::string_view line) {
  if (const auto sink = g_sink.load(kRelaxed))
    sink(line);
  else
    log_text(Level::Debug, kModule, line);
}

bool pool_dump() {
  const int forced = g_dump_forced.load(kRelaxed);
  if (forced >= 0) return forced > 0;
  static const bool env = [] {
    const char* v = std::getenv("LARP_ALIAS_POOL_DUMP");  // NOLINT(concurrency-mt-unsafe): read once
    return v != nullptr && std::string_view(v) == "1";
  }();
  return env;
}

f64 mib(u64 v) { return static_cast<f64>(v) / static_cast<f64>(u64{1} << 20); }
f64 page_mib(u64 n) { return mib(n * kPage); }

// `v.next_multiple_of(kPage)`, wrapping as the Rust's release build does.
u64 next_page_multiple(u64 v) {
  const u64 r = v % kPage;
  return r == 0 ? v : v + (kPage - r);
}

// The ranges of a kind of host copy, by start, each with the highest end up
// to it (windows may overlap): an address page lies under one of them if the
// highest end among those starting before the page's end is past the page's
// start.
std::vector<Range> under(std::vector<Range> ranges) {
  std::sort(ranges.begin(), ranges.end());
  usize high = 0;
  for (Range& r : ranges) {
    high = std::max(high, r.second);
    r.second = high;
  }
  return ranges;
}

bool lies(const std::vector<Range>& ranges, usize at) {
  const auto i =
      std::partition_point(ranges.begin(), ranges.end(), [at](const Range& r) { return r.first < at + kPage; });
  return i != ranges.begin() && std::prev(i)->second > at;
}

// The dump's numbers of the physical pages under `[start, end)` from the page
// `start` lies in, in address order, as runs `a-b` joined by `,`.
std::string runs_of(const std::map<usize, usize>& by_address, usize start, usize end) {
  std::string runs;
  std::optional<std::pair<usize, usize>> run;
  const auto close = [&runs](std::pair<usize, usize> r) {
    if (!runs.empty()) runs.push_back(',');
    runs += r.first == r.second ? std::to_string(r.first) : std::format("{}-{}", r.first, r.second);
  };
  const usize from = start & ~(kPage - 1);
  if (from < end) {
    for (auto it = by_address.lower_bound(from); it != by_address.end() && it->first < end; ++it) {
      const usize page = it->second;
      if (run && page == run->second + 1) {
        run->second = page;
      } else {
        if (run) close(*run);
        run = std::pair{page, page};
      }
    }
  }
  if (run) close(*run);
  return runs;
}

std::string kind_name(const RegionsHooks& hooks, usize kind) {
  return hooks.texture_kind != nullptr ? std::string(hooks.texture_kind(kind)) : std::format("kind {}", kind);
}

}  // namespace

bool diagnostics() noexcept {
  const int forced = g_forced.load(kRelaxed);
#if defined(LARP_DIAGNOSTICS)
  return forced != 0;
#else
  return forced > 0;
#endif
}

void log_pool(std::span<const std::tuple<usize, usize, u64>> textures,
              std::span<const std::tuple<usize, usize, u64, usize>> all) {
  if (!diagnostics()) return;
  const std::vector<Range> pool = pool_ranges();
  if (pool.empty()) {
    emit("memory of the alias pool: no reservation of it alive");
    return;
  }
  usize reserved = 0;
  for (const auto& [s, e] : pool) reserved += e - s;
  const RegionsHooks hooks = regions_hooks();
  // Buffers' copies and windows', each as shadow.rs makes it in the card's
  // memory (64 KiB steps): count, bytes; count, bytes.
  std::array<u64, 4> buffers{};
  std::vector<Range> buffer_ranges;
  std::vector<Range> window_ranges;
  for (const auto& [from, to] : pool) {
    if (hooks.owned_in == nullptr) continue;
    for (const OwnedCopy& c : hooks.owned_in(u64{from}, u64{to})) {
      const usize i = c.window ? 2 : 0;
      buffers[i] += 1;
      buffers[i + 1] += next_page_multiple(c.len);
      const Range range{static_cast<usize>(c.start), static_cast<usize>(c.start + c.len)};
      (c.window ? window_ranges : buffer_ranges).push_back(range);
    }
  }
  const std::vector<Range> buffer_raw = buffer_ranges;
  buffer_ranges = under(std::move(buffer_ranges));
  window_ranges = under(std::move(window_ranges));
  std::vector<Range> texture_list;
  u64 texture_host = 0;
  u64 texture_title = 0;
  for (const auto& [s, e, host] : textures) {
    texture_list.emplace_back(s, e);
    texture_host += host;
    texture_title += u64{e - s};
  }
  const std::vector<Range> texture_ranges = under(std::move(texture_list));
  std::string pages;
  if (const MappedPages ask = detail::mapped_pages(); ask == nullptr) {
    pages = "physical pages not known: larp_hle gave no way to ask";
  } else {
    // Asked with no lock of ours held: the hle layer calls into this module
    // under its own lock.
    std::vector<MappedPage> mapped;
    bool known = true;
    for (const auto& [from, to] : pool) {
      if (!ask(from, to, mapped)) {
        known = false;
        break;
      }
    }
    if (known && pool_dump()) {
      // The physical pages by a number of this dump's, in the order of their
      // own names.
      std::vector<std::array<usize, 2>> names;
      names.reserve(mapped.size());
      for (const MappedPage& m : mapped) names.push_back(m.page);
      std::sort(names.begin(), names.end());
      names.erase(std::unique(names.begin(), names.end()), names.end());
      std::map<usize, usize> by_address;
      for (const MappedPage& m : mapped)
        by_address.insert_or_assign(
            m.at, static_cast<usize>(std::lower_bound(names.begin(), names.end(), m.page) - names.begin()));
      const auto line = [&](std::string_view kind, usize start, usize end, u64 host) {
        emit(std::format("alias pool dump: {} at {:#x} title bytes {} host bytes {} pages {}", kind, start, end - start,
                         host, runs_of(by_address, start, end)));
      };
      emit(std::format("alias pool dump: begins, {} physical pages, {} textures, {} buffers", names.size(), all.size(),
                       buffer_raw.size()));
      for (const auto& [start, end, host, kind] : all) line(kind_name(hooks, kind), start, end, host);
      for (const auto& [start, end] : buffer_raw) line("buffer", start, end, next_page_multiple(u64{end - start}));
      emit("alias pool dump: ends");
    }
    // Per address page: under a buffer's copy (1), a texture's (2), a
    // window's (4). Per physical page: how many address pages show it, and
    // the kinds of copy any of them lies under.
    std::array<u64, 4> by_address{};
    std::map<std::array<usize, 2>, std::pair<u64, u8>> physical;
    for (const MappedPage& m : mapped) {
      const u8 kinds = static_cast<u8>((lies(buffer_ranges, m.at) ? 1u : 0u) | (lies(texture_ranges, m.at) ? 2u : 0u) |
                                       (lies(window_ranges, m.at) ? 4u : 0u));
      for (usize bit = 0; bit < 3; ++bit) by_address[bit] += (kinds >> bit) & 1u;
      by_address[3] += kinds == 0 ? 1 : 0;
      auto& entry = physical[m.page];
      entry.first += 1;
      entry.second = static_cast<u8>(entry.second | kinds);
    }
    u64 shared = 0;
    u64 most = 0;
    // Distinct physical pages any of whose address pages lies under a
    // buffer's copy, a texture's, either, a window's, none of these at any
    // address.
    std::array<u64, 5> distinct{};
    for (const auto& [page, p] : physical) {
      if (p.first > 1) shared += p.first;
      most = std::max(most, p.first);
      const u8 kinds = p.second;
      distinct[0] += (kinds & 1) != 0 ? 1 : 0;
      distinct[1] += (kinds & 2) != 0 ? 1 : 0;
      distinct[2] += (kinds & 3) != 0 ? 1 : 0;
      distinct[3] += (kinds & 4) != 0 ? 1 : 0;
      distinct[4] += kinds == 0 ? 1 : 0;
    }
    const auto [b, t, e, w, none] = distinct;
    if (!known) {
      pages = "physical pages not known this time: a mapping call held their table";
    } else {
      pages = std::format(
          "address pages mapped {} ({:.1f} MiB) of {}; distinct physical pages under them {} ({:.1f} MiB); "
          "address pages whose physical page another address page of the pool shows too {}, the most address "
          "pages one physical page shows at {}; distinct physical pages any of whose address pages lies "
          "under a buffer's host copy {} ({:.1f} MiB), a texture's {} ({:.1f} MiB), either {} ({:.1f} MiB), a "
          "window's {} ({:.1f} MiB), none of these at any address {} ({:.1f} MiB); address pages under a "
          "buffer's host copy {}, a texture's {}, a window's {}, none {}",
          mapped.size(), page_mib(mapped.size()), reserved / kPage, physical.size(), page_mib(physical.size()), shared,
          most, b, page_mib(b), t, page_mib(t), e, page_mib(e), w, page_mib(w), none, page_mib(none), by_address[0],
          by_address[1], by_address[2], by_address[3]);
    }
  }
  std::string ranges;
  for (const auto& [s, e] : pool) {
    if (!ranges.empty()) ranges += ", ";
    ranges += std::format("{:#x}+{:#x}", s, e - s);
  }
  emit(
      std::format("memory of the alias pool: reserved {} ({:.1f} MiB); host copies of buffers in it {} {:.1f} MiB, of "
                  "windows outside buffers {} {:.1f} MiB, of textures {} {:.1f} MiB ({:.1f} MiB of title memory); {}",
                  ranges, mib(reserved), buffers[0], mib(buffers[1]), buffers[2], mib(buffers[3]), textures.size(),
                  mib(texture_host), mib(texture_title), pages));
}

namespace detail {

void set_diagnostics(std::optional<bool> on) noexcept { g_forced.store(on ? (*on ? 1 : 0) : -1, kRelaxed); }

void set_pool_dump(std::optional<bool> on) noexcept { g_dump_forced.store(on ? (*on ? 1 : 0) : -1, kRelaxed); }

void set_line_sink(void (*sink)(std::string_view line)) noexcept { g_sink.store(sink, kRelaxed); }

}  // namespace detail

}  // namespace larp::gpu::regions
