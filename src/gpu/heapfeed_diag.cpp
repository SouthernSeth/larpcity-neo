// heapfeed.rs's diagnostics (include/larp/gpu/heapfeed.h): the check of
// LARP_HEAP_CHECK=1 at each flip and at each list's submission, the programs,
// queues and released parts its lines name, the differing ranges it follows
// to the title's announcements, and its report.
#include "heapfeed_diag.h"

#include <windows.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstring>
#include <format>
#include <mutex>
#include <string>
#include <tuple>
#include <vector>

#include "env_win.h"
#include "larp/core/log.h"
#include "larp/gpu/frame.h"
#include "larp/gpu/heapfeed.h"
#include "larp/gpu/host_retire.h"
#include "larp/gpu/queues.h"

namespace larp::gpu::heapfeed {

using namespace detail;

namespace {

constexpr std::string_view kModule = "larp_gpu::heapfeed";
constexpr auto kRelaxed = std::memory_order_relaxed;
using diag::Range;

// -1: LARP_DIAGNOSTICS (LARP_HEAP_CHECK) decides; 0, 1: set by the tests.
std::atomic<int> g_forced{-1};
std::atomic<int> g_check_forced{-1};
std::atomic<void (*)(std::string_view)> g_sink{nullptr};

// LARP_HEAP_CHECK=1, read once.
bool check_asked() {
  static const bool on = [] {
    const auto value = env::var(L"LARP_HEAP_CHECK");
    return value && *value == "1";
  }();
  return on;
}

// `v` with `precision` decimals, as the Rust's `{:.N}` says it (NaN so,
// whatever its sign).
std::string num(f64 v, int precision) {
  if (std::isnan(v)) return "NaN";
  return std::format("{:.{}f}", v, precision);
}

// The check's counts since the last report: flips checked, bytes that
// differed, the 4 KiB pages they lay in, and of the bytes those in the
// card's own ranges.
std::array<std::atomic<u64>, 4> g_checked{};
// The frame heaps' flips since the check began (flipped): the clock the
// check measures lists and announcements by.
std::atomic<u64> g_flips{0};
// The reads' counts since the last report (kReads*).
std::array<std::atomic<u64>, 10> g_reads{};

// With the check: the program whose stage this thread binds (Binding); the
// submission this thread prepares: its host queue (Submitting, usize's most:
// none), and whether its lists are a part a queue held behind a wait and
// released (Released).
thread_local std::optional<Program> t_program;
thread_local std::pair<usize, bool> t_submitting{~usize{0}, false};

// Who asked for a range: the bind's kind (askwhy), and the program whose bind
// it was.
struct Asker {
  std::string_view who;
  std::optional<Program> program;
  bool operator==(const Asker&) const = default;
};

// The list being submitted, for the check (Reads::check): its host queue
// (usize's most: not known), whether it is a part a queue held and released,
// its submission's number (host::started), and the flips when its binds were
// recorded.
struct Sent {
  usize queue = 0;
  bool held = false;
  u64 number = 0;
  u64 recorded = 0;
};

// A reader of a differing range in the tally: who asked, the heap's part, the
// host queue, whether the list was a released part, and whether it was
// submitted after a flip that followed the recording of its binds.
struct ReaderKey {
  Asker asker;
  std::string_view part;
  usize queue = 0;
  bool held = false;
  bool late = false;
  bool operator==(const ReaderKey&) const = default;
};
// The differing ranges and their differing bytes since the last report, by
// reader, in the order first met.
std::mutex g_reads_by_mu;
std::vector<std::pair<ReaderKey, std::pair<u64, u64>>> g_reads_by;

// The differing ranges said in full so far (their first address and bytes),
// and how many of each part of the heap since the last report (kSaidMost).
std::mutex g_said_mu;
std::vector<std::pair<usize, usize>> g_said_ranges;
std::vector<std::pair<std::string_view, u32>> g_said_parts;

// Whether the differing range [a, b) in `part` is to be said in full: not
// said before, and its part's count not full.
bool say(usize a, usize b, std::string_view part) {
  const std::lock_guard guard(g_said_mu);
  if (g_said_ranges.size() >= kSaidInAll ||
      std::find(g_said_ranges.begin(), g_said_ranges.end(), Range{a, b - a}) != g_said_ranges.end())
    return false;
  auto at = std::find_if(g_said_parts.begin(), g_said_parts.end(), [&](const auto& p) { return p.first == part; });
  if (at == g_said_parts.end()) {
    g_said_parts.emplace_back(part, 0);
    at = g_said_parts.end() - 1;
  }
  if (at->second >= kSaidMost) return false;
  at->second += 1;
  g_said_ranges.emplace_back(a, b - a);
  return true;
}

// The outcome of a settled range, by its first run: stated before the list's
// flight landed (the same bytes, other bytes), after it landed and before the
// next flip (same, other), by flip kFollowFlips (same, other), or not by then.
constexpr usize kOutcomes = 7;

// An announcement (written) that covered the first byte of a run of
// differing bytes after the list's submission.
struct Stated {
  Event event = Event::WriteBack;
  // Whether the list's flight had landed (host::finished).
  bool landed = false;
  // Flips between the submission and the announcement.
  u64 flips = 0;
  // Whether the announcement carried, from the run's start, the bytes title
  // memory held at the submission.
  bool same = false;
};

usize outcome(const std::optional<Stated>& stated) {
  if (!stated) return 6;
  const usize other = stated->same ? 0 : 1;
  if (!stated->landed) return other;
  if (stated->flips == 0) return 2 + other;
  return 4 + other;
}

// The ranges settled since the last report, by the heap's part, whether the
// list was submitted after a flip that followed its recording, and whether it
// was a released part (outcome); and the differing ranges not followed
// (kFollowMost).
struct OutcomeKey {
  std::string_view part;
  bool late = false;
  bool held = false;
  bool operator==(const OutcomeKey&) const = default;
};
std::mutex g_settled_mu;
std::vector<std::pair<OutcomeKey, std::array<u64, kOutcomes>>> g_settled;
std::atomic<u64> g_unfollowed{0};

// A run of differing bytes of a followed range: title memory [from, to), the
// first kSample bytes from `from` at the submission (`n` of them), and the
// first announcement that covered `from`.
struct Run {
  usize from = 0;
  usize to = 0;
  std::array<u8, kSample> now{};
  u8 n = 0;
  std::optional<Stated> stated;
};

// A host queue's name for the check's lines.
std::string_view queue_words(usize queue) {
  if (queue == ~usize{0}) return "unknown";
  return queues::name(queue);
}

// A differing range of a list's reads, followed from the list's submission
// until each of its runs is stated or kFollowFlips flips have passed.
struct Followed {
  // Its number in the lines.
  u64 id = 0;
  // Whether the range was said in full: its outcome is said too.
  bool said = false;
  // Title memory [at, at + len), in the heap's part `part`.
  usize at = 0;
  usize len = 0;
  std::string_view part;
  Asker asker;
  Sent sent;
  // The flips at the submission.
  u64 flip = 0;
  std::vector<Run> runs;
  // The range's runs beyond those followed.
  u32 more = 0;

  // The line said when a range said in full is settled.
  [[nodiscard]] std::string line() const {
    const usize stated =
        static_cast<usize>(std::count_if(runs.begin(), runs.end(), [](const Run& r) { return r.stated.has_value(); }));
    std::string all;
    for (const Run& r : runs) {
      if (!all.empty()) all += ", ";
      const std::string place = std::format("+{:#x} ({} bytes)", r.from - at, r.to - r.from);
      if (!r.stated) {
        all += std::format("{}: not stated", place);
      } else {
        const Stated& s = *r.stated;
        all += std::format("{}: {} {} {} flips after the submission, {} bytes", place, words(s.event),
                           s.landed ? "after its flight landed," : "before its flight landed,", s.flips,
                           s.same ? "the same" : "other");
      }
    }
    return std::format(
        "the fed graphics heap's range {} ({:#x} bytes at {:#x} in {}, read by a {} of {}, submission {}) followed to "
        "the title's statements: {} of its first {} runs of differing bytes (of {}) stated by the flip {} after the "
        "submission: {}",
        id, len, at, part, asker.who, program_words(asker.program), sent.number, stated, runs.size(),
        runs.size() + more, kFollowFlips, all);
  }
};

// The differing ranges being followed, under the feed's lock: a range is
// added at its list's submission (compare), every announcement queued marks
// the runs whose first byte it covers (stated), and at each flip the ranges
// whose runs are all stated, or whose kFollowFlips flips have passed, are
// settled (flipped).
struct Follow {
  std::vector<Followed> ranges;
  // Each followed run's first byte, its range's place in `ranges` and its
  // place in that range's runs; sorted by the first byte when `sorted`.
  std::vector<std::tuple<usize, u32, u8>> index;
  bool sorted = true;
  u64 next = 0;

  // A differing range [at, at + now.size()) of a list's reads at its
  // submission: `runs` its first runs of differing bytes (offsets from `at`),
  // `more` the others, `now` title memory over it. Its number, unless
  // kFollowMost are followed already.
  std::optional<u64> add(usize at, std::span<const u8> now, std::string_view part, const Asker& asker, const Sent& sent,
                         std::span<const Range> runs, u32 more, bool said) {
    if (ranges.size() >= kFollowMost) {
      g_unfollowed.fetch_add(1, kRelaxed);
      return std::nullopt;
    }
    const u64 id = next++;
    const u32 place = static_cast<u32>(ranges.size());
    std::vector<Run> kept;
    kept.reserve(runs.size());
    for (usize k = 0; k < runs.size(); ++k) {
      const auto [from, to] = runs[k];
      const usize n = std::min(kSample, now.size() - from);
      Run run{at + from, at + to, {}, static_cast<u8>(n), std::nullopt};
      std::memcpy(run.now.data(), now.data() + from, n);
      index.emplace_back(at + from, place, static_cast<u8>(k));
      kept.push_back(run);
    }
    sorted = false;
    ranges.push_back(
        Followed{id, said, at, now.size(), part, asker, sent, g_flips.load(kRelaxed), std::move(kept), more});
    return id;
  }

  // An announcement `event` of [from, to) was queued, its bytes now in
  // `model` (the heap's from `start`): each followed run whose first byte it
  // covers and that nothing stated yet is stated by it.
  void stated(usize from, usize to, Event event, std::span<const u8> model, usize start) {
    if (index.empty()) return;
    if (!sorted) {
      std::sort(index.begin(), index.end(),
                [](const auto& a, const auto& b) { return std::get<0>(a) < std::get<0>(b); });
      sorted = true;
    }
    const u64 flips = g_flips.load(kRelaxed);
    const u64 finished = host::finished();
    auto it = std::partition_point(index.begin(), index.end(), [&](const auto& r) { return std::get<0>(r) < from; });
    for (; it != index.end() && std::get<0>(*it) < to; ++it) {
      const auto [at, place, k] = *it;
      Followed& range = ranges[place];
      Run& run = range.runs[k];
      if (run.stated) continue;
      const usize n = std::min(usize{run.n}, to - at);
      run.stated = Stated{event, finished >= range.sent.number, flips > range.flip ? flips - range.flip : 0,
                          std::memcmp(model.data() + (at - start), run.now.data(), n) == 0};
    }
  }

  // Flip `now`: the ranges whose runs are all stated, or whose kFollowFlips
  // flips have passed, are settled and counted; the lines of those said in
  // full come back.
  std::vector<std::string> flipped(u64 now) {
    std::vector<std::string> lines;
    const usize before = ranges.size();
    {
      const std::lock_guard guard(g_settled_mu);
      std::vector<Followed> kept;
      kept.reserve(ranges.size());
      for (Followed& r : ranges) {
        if (now < r.flip + kFollowFlips &&
            std::any_of(r.runs.begin(), r.runs.end(), [](const Run& run) { return !run.stated; })) {
          kept.push_back(std::move(r));
          continue;
        }
        const OutcomeKey key{r.part, r.flip > r.sent.recorded, r.sent.held};
        auto at = std::find_if(g_settled.begin(), g_settled.end(), [&](const auto& s) { return s.first == key; });
        if (at == g_settled.end()) {
          g_settled.emplace_back(key, std::array<u64, kOutcomes>{});
          at = g_settled.end() - 1;
        }
        at->second[outcome(r.runs.empty() ? std::nullopt : r.runs.front().stated)] += 1;
        if (r.said) lines.push_back(r.line());
      }
      ranges = std::move(kept);
    }
    if (ranges.size() != before) {
      index.clear();
      for (usize place = 0; place < ranges.size(); ++place)
        for (usize k = 0; k < ranges[place].runs.size(); ++k)
          index.emplace_back(ranges[place].runs[k].from, static_cast<u32>(place), static_cast<u8>(k));
      sorted = false;
    }
    return lines;
  }
};

// Under the feed's lock (diag::locked, diag::with_model, or the feed's own
// sections that call diag::stated).
Follow g_follow;

void add_read(usize at, u64 n) { g_reads[at].fetch_add(n, kRelaxed); }

// The ranges a list being submitted reads in the fed heap (the first address,
// the bytes, who asked), outside the card's own: title memory now against the
// model, under the feed's lock (every announcement so far is in the model,
// and its copy goes ahead of the submission). A range that differs is counted
// by its reader, followed, and the first kSaidMost apart ones of each part
// since the last report are said with the list's submission, the runs of
// differing bytes, and sixteen bytes of both from the first that differs.
void compare(std::span<const Reads::Noted> noted, const Sent& sent) {
  (void)diag::with_model([&](const diag::FeedView& feed) {
    const Range transient = diag::transient();
    const u64 flips = g_flips.load(kRelaxed);
    const u64 late = flips > sent.recorded ? flips - sent.recorded : 0;
    std::vector<u8> now;
    for (const Reads::Noted& read : noted) {
      const Asker asker{read.who, read.program};
      const u64 reach = read.address > ~u64{0} - read.len ? ~u64{0} : read.address + read.len;
      const usize from = std::max(static_cast<usize>(read.address), feed.start);
      const usize to = std::min(static_cast<usize>(reach), feed.end);
      if (from >= to) continue;
      const OutsidePieces pieces = outside(from, to, feed.cards_own);
      usize kept_bytes = 0;
      for (usize i = 0; i < pieces.size(); ++i) kept_bytes += pieces[i].second - pieces[i].first;
      if (kept_bytes < to - from) add_read(kReadsOwn, 1);
      for (usize p = 0; p < pieces.size(); ++p) {
        const auto [a, b] = pieces[p];
        now.resize(b - a, 0);
        if (!diag::read(a, now.data(), b - a)) {
          add_read(kReadsUnread, 1);
          continue;
        }
        add_read(kReadsRanges, 1);
        add_read(kReadsBytes, b - a);
        const std::span<const u8> went = feed.model.subspan(a - feed.start, b - a);
        if (std::memcmp(now.data(), went.data(), b - a) == 0) continue;
        // The differing bytes, and their runs (offsets from `a`): the first
        // kRuns kept, the others counted.
        std::vector<Range> runs;
        u64 differing = 0;
        u32 more = 0;
        std::optional<usize> end;
        bool kept = false;
        for (usize i = 0; i < now.size(); ++i) {
          if (now[i] == went[i]) continue;
          differing += 1;
          if (end && i < *end + kRunGap) {
            if (kept && !runs.empty()) runs.back().second = i + 1;
          } else {
            kept = runs.size() < kRuns;
            if (kept)
              runs.emplace_back(i, i + 1);
            else
              more += 1;
          }
          end = i + 1;
        }
        const usize first = runs.empty() ? 0 : runs.front().first;
        const bool in_transient = transient.first <= a && a < transient.second;
        std::string_view part = "elsewhere in the heap";
        if (in_transient) {
          part = "the transient pool";
        } else {
          const auto r = std::find_if(feed.regions.begin(), feed.regions.end(),
                                      [&](const Region& region) { return region.from <= a && a < region.to; });
          if (r != feed.regions.end()) part = r->name;
        }
        add_read(kReadsDiffer, 1);
        add_read(kReadsDifferBytes, differing);
        add_read(kReadsDifferTransient, in_transient ? 1 : 0);
        {
          const ReaderKey key{asker, part, sent.queue, sent.held, late > 0};
          const std::lock_guard guard(g_reads_by_mu);
          const auto it =
              std::find_if(g_reads_by.begin(), g_reads_by.end(), [&](const auto& e) { return e.first == key; });
          if (it != g_reads_by.end()) {
            it->second.first += 1;
            it->second.second += differing;
          } else {
            g_reads_by.emplace_back(key, std::pair<u64, u64>{1, differing});
          }
        }
        const bool said = say(a, b, part);
        const std::optional<u64> id = g_follow.add(a, now, part, asker, sent, runs, more, said);
        if (!said) continue;
        const auto hex = [&](std::span<const u8> bytes) {
          std::string out;
          for (usize i = first; i < std::min(bytes.size(), first + 16); ++i) out += std::format("{:02x}", bytes[i]);
          return out;
        };
        std::string places;
        for (const auto& [x, y] : runs) {
          if (!places.empty()) places += ", ";
          places += std::format("+{:#x} ({} bytes)", x, y - x);
        }
        const HeapfeedHooks hooks = heapfeed_hooks();
        const u64 frame = hooks.frame_current != nullptr ? hooks.frame_current() : frame::current();
        diag::emit(
            Level::Warn,
            std::format(
                "the fed graphics heap at a list's submission (frame {}, submission {} to the {} queue{}, {} "
                "flips after its binds were recorded): the {:#x} bytes at {:#x} in {} that a {} of {} reads "
                "differ from what went up in {} bytes, in {} runs (bytes under {} apart are one run), the "
                "first {}; at +{:#x}: went up {}, there now {}; the ask was {:#x} bytes at {:#x}; {}",
                frame, sent.number, queue_words(sent.queue),
                sent.held ? ", a part held behind a wait and released" : "", late, b - a, a, part, asker.who,
                program_words(asker.program), differing, runs.size() + more, kRunGap, places, first, hex(went),
                hex(now), read.len, read.address,
                id ? std::format("followed as range {}", *id) : std::format("not followed ({} are)", kFollowMost)));
      }
    }
  });
}

// At a flip, with the check: title memory over the heap's range but the
// transient pool against the model, under the feed's lock (no announcement
// changes either meanwhile). One line when something differs: the bytes, the
// 4 KiB pages they lie in, those in the card's own ranges, and the first
// sixteen differing bytes with what went up and what is there now.
void check() {
  constexpr usize kChunk = usize{1} << 20;
  bool known = false;
  u64 bytes = 0, pages = 0, in_own = 0, unread = 0;
  std::string parts;
  // The first differing bytes: the address, what went up, what title memory
  // holds.
  std::vector<std::tuple<usize, u8, u8>> first;
  const bool ran = diag::with_model([&](const diag::FeedView& feed) {
    const Range transient = diag::transient();
    // Not before the transient pool is known: its pages would be compared.
    if (transient.first >= transient.second) return;
    known = true;
    const std::array<Range, 1> skip{transient};
    // The bytes that differ, by named part; the last count is of those in
    // none.
    std::vector<u64> by_part(feed.regions.size() + 1, 0);
    const auto own = [&](usize at) {
      const auto i = std::partition_point(feed.cards_own.begin(), feed.cards_own.end(),
                                          [&](const Range& r) { return r.second <= at; });
      return i != feed.cards_own.end() && i->first <= at;
    };
    std::vector<u8> now(kChunk);
    usize last_page = ~usize{0};
    const OutsidePieces pieces = outside(feed.start, feed.end, skip);
    for (usize p = 0; p < pieces.size(); ++p) {
      const auto [a, b] = pieces[p];
      usize at = a;
      while (at < b) {
        const usize n = std::min(b - at, kChunk);
        if (!diag::read(at, now.data(), n)) {
          unread += n;
          at += n;
          continue;
        }
        const u8* const was = feed.model.data() + (at - feed.start);
        if (std::memcmp(now.data(), was, n) != 0) {
          for (usize i = 0; i < n; ++i) {
            if (now[i] == was[i]) continue;
            const usize address = at + i;
            bytes += 1;
            if (address >> 12 != last_page) {
              last_page = address >> 12;
              pages += 1;
            }
            in_own += own(address) ? 1 : 0;
            const auto r = std::find_if(feed.regions.begin(), feed.regions.end(), [&](const Region& region) {
              return region.from <= address && address < region.to;
            });
            by_part[static_cast<usize>(r - feed.regions.begin())] += 1;
            if (first.size() < 16) first.emplace_back(address, was[i], now[i]);
          }
        }
        at += n;
      }
    }
    for (usize i = 0; i < by_part.size(); ++i) {
      if (by_part[i] == 0) continue;
      if (!parts.empty()) parts += ", ";
      parts += std::format("{} {}",
                           i < feed.regions.size() ? std::string_view(feed.regions[i].name) : "elsewhere in the heap",
                           by_part[i]);
    }
  });
  if (!ran || !known) return;
  const std::array<u64, 4> add{1, bytes, pages, in_own};
  for (usize i = 0; i < add.size(); ++i) g_checked[i].fetch_add(add[i], kRelaxed);
  if (bytes > 0 || unread > 0) {
    std::string firsts;
    for (const auto& [a, went, is] : first) {
      if (!firsts.empty()) firsts += ", ";
      firsts += std::format("{:#x} {:02x}>{:02x}", a, went, is);
    }
    diag::emit(
        Level::Debug,
        std::format("the fed graphics heap at the flip: {} bytes of title memory differ from what went up, in {} "
                    "pages of 4 KiB, {} of them in the card's own ranges; by part: {}; the first (address, the "
                    "byte that went up > the byte there now) {}; {} bytes could not be read",
                    bytes, pages, in_own, parts, firsts, unread));
  }
}

// host.rs's KEEP_BYTES: a container reused keeps no more room than this.
constexpr usize kKeepBytes = usize{256} << 10;

}  // namespace

bool diagnostics() noexcept {
  const int forced = g_forced.load(kRelaxed);
#if defined(LARP_DIAGNOSTICS)
  return forced != 0;
#else
  return forced > 0;
#endif
}

bool check_on() noexcept {
  if (!diagnostics()) return false;
  const int forced = g_check_forced.load(kRelaxed);
  return forced >= 0 ? forced > 0 : check_asked();
}

std::string_view words(Event event) noexcept {
  switch (event) {
    case Event::WriteBack:
      return "a cache write-back";
    case Event::Flip:
      return "the frame heaps' flip";
    case Event::TransientRelease:
      return "a transient release";
    case Event::TransientKick:
      return "a transient kick";
    case Event::TransientRetired:
      return "a retired transient page at an enqueue";
    case Event::Material:
      return "the material constants";
    case Event::RecordPool:
      return "the record pool";
    case Event::InstanceLists:
      return "a view's instance lists";
    case Event::Layer:
      return "a write of ours";
  }
  return "";
}

Binding Binding::stage(std::string_view stage, std::string_view hash) {
  if (!check_on()) return Binding(false, std::nullopt);
  const std::optional<Program> before = std::exchange(t_program, Program{stage, hash_prefix(hash)});
  return Binding(true, before);
}

Binding::~Binding() {
  if (set_) t_program = before_;
}

Submitting Submitting::to(usize queue) {
  if (!check_on()) return Submitting(std::nullopt);
  const usize before = t_submitting.first;
  t_submitting.first = queue;
  return Submitting(before);
}

Submitting::~Submitting() {
  if (before_) t_submitting.first = *before_;
}

Released Released::part() {
  if (!check_on()) return Released(std::nullopt);
  const bool before = t_submitting.second;
  t_submitting.second = true;
  return Released(before);
}

Released::~Released() {
  if (before_) t_submitting.second = *before_;
}

void Reads::note(u64 address, u64 len, const Asked& ask) {
  if (ask.card_writes_or_whole) {
    add_read(kReadsKind, 1);
    return;
  }
  if (!ask.declared) {
    add_read(kReadsNoSize, 1);
    return;
  }
  len = std::min(len, *ask.declared);
  if (len > kWidest) {
    add_read(kReadsWide, 1);
    return;
  }
  if (len != 0 && seen_.insert({address, len}).second) {
    if (ranges_.empty()) recorded_ = g_flips.load(kRelaxed);
    ranges_.push_back(Noted{address, len, ask.who, t_program});
  }
}

void Reads::check() {
  if (!ranges_.empty()) {
    const auto [queue, held] = t_submitting;
    compare(ranges_, Sent{queue, held, host::started(), recorded_});
  }
  ranges_.clear();
  seen_.clear();
}

void Reads::reuse() {
  if (ranges_.capacity() * sizeof(Noted) > kKeepBytes)
    ranges_ = {};
  else
    ranges_.clear();
  if (seen_.bucket_count() * sizeof(std::pair<u64, u64>) > kKeepBytes)
    seen_ = {};
  else
    seen_.clear();
}

void flipped() {
  if (!diagnostics()) return;
  if (const HeapfeedHooks hooks = heapfeed_hooks(); hooks.passrec_flip != nullptr) hooks.passrec_flip();
  if (!check_on() || !on()) return;
  check();
  const u64 flips = g_flips.fetch_add(1, kRelaxed) + 1;
  std::vector<std::string> lines;
  diag::locked([&] { lines = g_follow.flipped(flips); });
  for (const std::string& line : lines) diag::emit(Level::Debug, line);
}

void report(f64 frames) {
  if (!check_on()) return;
  std::array<f64, 4> c;
  for (usize i = 0; i < c.size(); ++i) c[i] = static_cast<f64>(g_checked[i].exchange(0, kRelaxed)) / frames;
  diag::emit(
      Level::Debug,
      std::format("the fed graphics heap's check per frame: {} flips checked, {} bytes of title memory differing "
                  "from what went up, in {} pages of 4 KiB, {} of the bytes in the card's own ranges",
                  num(c[0], 2), num(c[1], 0), num(c[2], 1), num(c[3], 0)));
  std::array<f64, 10> r;
  for (usize i = 0; i < r.size(); ++i) r[i] = static_cast<f64>(g_reads[i].exchange(0, kRelaxed)) / frames;
  std::vector<std::pair<ReaderKey, std::pair<u64, u64>>> by;
  {
    const std::lock_guard guard(g_reads_by_mu);
    by = std::move(g_reads_by);
    g_reads_by = {};
  }
  // The release sorts with sort_unstable, which sorts up to 20 rows by
  // insertion: those keep their order where they tie, as here.
  std::stable_sort(by.begin(), by.end(), [](const auto& a, const auto& b) { return a.second.first > b.second.first; });
  const usize named = std::min(by.size(), kReadersSaid);
  std::string readers;
  for (usize i = 0; i < named; ++i) {
    const auto& [key, n] = by[i];
    if (!readers.empty()) readers += ", ";
    readers +=
        std::format("a {} of {} in {}, {} queue{}{}: {} ({} bytes)", key.asker.who, program_words(key.asker.program),
                    key.part, queue_words(key.queue), key.held ? ", released parts" : "",
                    key.late ? ", submitted after a flip since their recording" : "", n.first, n.second);
  }
  if (by.size() > named) {
    u64 ranges = 0, bytes = 0;
    for (usize i = named; i < by.size(); ++i) {
      ranges += by[i].second.first;
      bytes += by[i].second.second;
    }
    if (!readers.empty()) readers += ", ";
    readers += std::format("{} other readers: {} ({} bytes)", by.size() - named, ranges, bytes);
  }
  usize said = 0;
  {
    const std::lock_guard guard(g_said_mu);
    said = g_said_ranges.size();
  }
  diag::emit(
      Level::Debug,
      std::format("the fed graphics heap's reads at lists' submissions per frame: {} ranges ({} MB) of binds "
                  "compared with what went up, {} differing ({} bytes), {} of them in the transient pool; not "
                  "compared: {} asks with no size, {} of what the card writes or of a whole copy, {} wider than {} "
                  "bytes, {} ranges cut for the card's own memory, {} not readable; differing since the last line, "
                  "by reader (ranges, not per frame): [{}]; said in full since the start {} (at most {} apart ones "
                  "of each part between two lines)",
                  num(r[kReadsRanges], 1), num(r[kReadsBytes] / 1e6, 2), num(r[kReadsDiffer], 2),
                  num(r[kReadsDifferBytes], 1), num(r[kReadsDifferTransient], 2), num(r[kReadsNoSize], 1),
                  num(r[kReadsKind], 1), num(r[kReadsWide], 1), kWidest, num(r[kReadsOwn], 2), num(r[kReadsUnread], 2),
                  readers, said, kSaidMost));
  {
    const std::lock_guard guard(g_said_mu);
    g_said_parts.clear();
  }
  std::vector<std::pair<OutcomeKey, std::array<u64, kOutcomes>>> settled;
  {
    const std::lock_guard guard(g_settled_mu);
    settled = std::move(g_settled);
    g_settled = {};
  }
  std::string rows;
  for (const auto& [key, n] : settled) {
    if (!rows.empty()) rows += "; ";
    rows += std::format(
        "{}, lists submitted {}{}: before their flights landed {}/{}, after and before the next flip {}/{}, by flip {} "
        "{}/{}, not stated {}",
        key.part, key.late ? "after a flip since their recording" : "in the frame they were recorded in",
        key.held ? ", released parts" : "", n[0], n[1], n[2], n[3], kFollowFlips, n[4], n[5], n[6]);
  }
  diag::emit(
      Level::Debug,
      std::format("the fed graphics heap's differing ranges settled since the last line (ranges, not per frame), "
                  "by the first announcement after the submission that covered the first byte of their first run "
                  "of differing bytes, the same/other bytes as title memory held there at the submission: [{}]; {} "
                  "differing ranges not followed",
                  rows, g_unfollowed.exchange(0, kRelaxed)));
}

namespace diag {

void emit(Level level, std::string_view line) {
  if (const auto sink = g_sink.load(kRelaxed))
    sink(line);
  else
    log_text(level, kModule, line);
}

void stated(usize from, usize to, Event event, std::span<const u8> model, usize start) {
  g_follow.stated(from, to, event, model, start);
}

void reset() {
  for (auto& c : g_checked) c.store(0, kRelaxed);
  for (auto& c : g_reads) c.store(0, kRelaxed);
  g_flips.store(0, kRelaxed);
  g_unfollowed.store(0, kRelaxed);
  {
    const std::lock_guard guard(g_reads_by_mu);
    g_reads_by.clear();
  }
  {
    const std::lock_guard guard(g_said_mu);
    g_said_ranges.clear();
    g_said_parts.clear();
  }
  {
    const std::lock_guard guard(g_settled_mu);
    g_settled.clear();
  }
  locked([] { g_follow = {}; });
  t_program.reset();
  t_submitting = {~usize{0}, false};
}

}  // namespace diag

namespace detail {

std::string program_words(std::optional<Program> program) {
  if (!program) return "no program (a bind outside a stage's roots and tables)";
  return std::format("{} {:016x}", program->stage, program->hash);
}

u64 hash_prefix(std::string_view hash) noexcept {
  // hash.get(..16): none where it is shorter or 16 falls inside a character.
  if (hash.size() < 16 || (hash.size() > 16 && (static_cast<u8>(hash[16]) & 0xc0) == 0x80)) return 0;
  std::string_view digits = hash.substr(0, 16);
  if (digits.front() == '+') digits.remove_prefix(1);
  u64 value = 0;
  for (const char ch : digits) {
    u64 d = 0;
    if (ch >= '0' && ch <= '9')
      d = static_cast<u64>(ch - '0');
    else if (ch >= 'a' && ch <= 'f')
      d = static_cast<u64>(ch - 'a' + 10);
    else if (ch >= 'A' && ch <= 'F')
      d = static_cast<u64>(ch - 'A' + 10);
    else
      return 0;
    value = value << 4 | d;
  }
  return value;
}

u64 flips() noexcept { return g_flips.load(kRelaxed); }

std::array<u64, 10> reads() noexcept {
  std::array<u64, 10> out;
  for (usize i = 0; i < out.size(); ++i) out[i] = g_reads[i].load(kRelaxed);
  return out;
}

std::array<u64, 4> checked() noexcept {
  std::array<u64, 4> out;
  for (usize i = 0; i < out.size(); ++i) out[i] = g_checked[i].load(kRelaxed);
  return out;
}

usize followed() noexcept {
  usize n = 0;
  diag::locked([&] { n = g_follow.ranges.size(); });
  return n;
}

usize readers() noexcept {
  const std::lock_guard guard(g_reads_by_mu);
  return g_reads_by.size();
}

void set_diagnostics(std::optional<bool> on) noexcept { g_forced.store(on ? (*on ? 1 : 0) : -1, kRelaxed); }

void set_heap_check(std::optional<bool> on) noexcept { g_check_forced.store(on ? (*on ? 1 : 0) : -1, kRelaxed); }

void set_line_sink(void (*sink)(std::string_view line)) noexcept { g_sink.store(sink, kRelaxed); }

}  // namespace detail
}  // namespace larp::gpu::heapfeed
