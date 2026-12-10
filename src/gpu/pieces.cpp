// Port of larp-gpu pieces.rs (rel-src 06c7b857): see gpu/pieces.h.
#include "larp/gpu/pieces.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <format>
#include <mutex>
#include <shared_mutex>
#include <string_view>
#include <unordered_map>

#include "larp/core/log.h"

namespace larp::gpu::pieces {

namespace {

constexpr std::string_view kModule = "larp_gpu::pieces";
constexpr auto kRelaxed = std::memory_order_relaxed;

PiecesCalls g_calls;

// The reserved range: start and length (0 before `open`).
std::atomic<u64> g_range[2] = {0, 0};
std::atomic<usize> g_classes[2] = {0, 0};

// A piece's kind, by its buffer object's class; for the diagnostics only. The class of placed buffers is also that
// of the title's plain buffer objects whose bind has no vertex, index or constant bit.
enum class Kind : u8 { Placed = 0, VertexCopy = 1, Other = 2 };

constexpr std::string_view kKinds[3] = {"placed", "vertex copy", "other"};
// Kind's Debug.
constexpr std::string_view kKindNames[3] = {"Placed", "VertexCopy", "Other"};

Kind kind_of(usize vtable) {
  if (vtable != 0 && vtable == g_classes[0].load(kRelaxed)) return Kind::Placed;
  if (vtable != 0 && vtable == g_classes[1].load(kRelaxed)) return Kind::VertexCopy;
  return Kind::Other;
}

// ---- Diagnostics' state ----

// -1: LARP_DIAGNOSTICS decides; 0, 1: set by the tests.
std::atomic<int> g_diag_forced{-1};
// The counts since the last report (pieces.rs's FRAME).
std::atomic<u64> g_frame[counts::kCounts]{};

void add(usize i, u64 n) noexcept {
  if (diagnostics()) g_frame[i].fetch_add(n, kRelaxed);
}

// Counts by where in our code they were asked (the Rust's `Askers`: a `&'static Location` and its count, 32 places
// at most, kept from their first note; the counts taken at each report).
class Askers {
 public:
  void note(const std::source_location& at, u64 n) {
    std::lock_guard g(lock_);
    for (Slot& slot : slots_) {
      if (slot.line == at.line() && slot.column == at.column() &&
          std::string_view(slot.file) == std::string_view(at.file_name())) {
        slot.n += n;
        return;
      }
    }
    if (slots_.size() < 32) slots_.push_back(Slot{at.file_name(), at.line(), at.column(), n});
  }

  // The counts since the last take, largest first (the first met first among equals), as "where n".
  std::pair<f64, std::string> take(f64 frames) {
    std::vector<std::pair<std::string, u64>> v;
    {
      std::lock_guard g(lock_);
      for (Slot& slot : slots_) {
        const u64 n = std::exchange(slot.n, 0);
        if (n > 0) v.emplace_back(std::format("{}:{}:{}", slot.file, slot.line, slot.column), n);
      }
    }
    std::stable_sort(v.begin(), v.end(), [](const auto& x, const auto& y) { return x.second > y.second; });
    u64 sum = 0;
    for (const auto& a : v) sum += a.second;
    std::string named;
    for (usize i = 0; i < v.size() && i < 8; ++i) {
      if (i > 0) named += ", ";
      named += std::format("{} {:.1f}", v[i].first, static_cast<f64>(v[i].second) / frames);
    }
    return {static_cast<f64>(sum) / frames, std::move(named)};
  }

  void clear() {
    std::lock_guard g(lock_);
    slots_.clear();
  }

 private:
  struct Slot {
    const char* file;
    u32 line;
    u32 column;
    u64 n;
  };
  std::mutex lock_;
  std::vector<Slot> slots_;
};

Askers g_answered;
Askers g_arena_askers;
Askers g_writers;
// The first 64 KiB blocks of the arena asked for with no piece since the last line.
std::mutex g_first_arena_lock;
std::vector<u64> g_first_arena;
// Pieces made by bind bit, since the last line.
std::atomic<u64> g_bind_bits[16]{};
// Shader writes declared by the piece's bind, since the last line.
std::mutex g_write_binds_lock;
std::map<u16, u64> g_write_binds;
// The classes of the pieces of kind "other" seen, each named once.
std::mutex g_other_classes_lock;
std::vector<usize> g_other_classes;
// Since the start: buffer objects made over bytes of a live piece, by whether the bytes are the first object's
// exactly or only meet them, and by whether the first object's header is still as it was made; the first of them
// named (24 since the start).
std::atomic<u64> g_over[4]{};
std::mutex g_over_named_lock;
std::vector<std::string> g_over_named;
std::atomic<u64> g_named{0};
std::atomic<bool> g_said_vertex_constant{false};

struct Piece {
  // Which making this is (a copy queued for an older one is dropped).
  u64 id = 0;
  // The slot of its buffer, its offset there and its bytes (on 256).
  u32 slot = 0;
  u64 offset = 0;
  u64 len = 0;
  // The system copy: the buffer object's memory, and the bytes it uses.
  usize system = 0;
  usize used = 0;
  usize object = 0;
  u16 bind = 0;
  Kind kind = Kind::Other;
  // A program was declared to write it.
  bool written = false;
  // The chunks of its buffer it lies on, where the buffer is a reserved one.
  HostRef span;
  // A bind was answered from it (diagnostics).
  bool bound = false;

  [[nodiscard]] bool meets(usize a, usize b) const noexcept { return system < b && a < system + std::max<usize>(used, 1); }
};

// What waits for the submissions started at a release to finish: units of a large buffer (slot, first, n, span),
// or an own buffer's slots.
struct Rest {
  bool own = false;
  u32 slot = 0;
  u32 first = 0;
  u32 n = 0;
  HostRef span;
};

struct Upload {
  HostRef buffer;
  u8* data = nullptr;
  u64 used = 0;
};

// Upload memory a cut lacks: a buffer of its own of `len` bytes, or a new upload buffer.
struct Want {
  bool own = false;
  u64 len = 0;
};

// Upload memory made for a Want.
struct Made {
  bool own = false;
  HostRef buffer;
  u8* data = nullptr;
  Upload upload;
};

// A cut of upload memory: the buffer, the offset in it, where the CPU writes the bytes.
struct Cut {
  HostRef buffer;
  u64 offset = 0;
  u8* data = nullptr;
};

std::pair<u64, u64> submissions() { return g_calls.submissions ? g_calls.submissions() : std::pair<u64, u64>{0, 0}; }

bool in_arena(usize at, usize len) { return g_calls.in_arena && g_calls.in_arena(at, len); }

void say(bool warn, const std::string& text) {
  if (g_calls.log) {
    g_calls.log(warn, text);
  } else {
    log_text(warn ? Level::Warn : Level::Debug, kModule, text);
  }
}

// The host copy object of each slot (an own buffer's in each of its slots), read at every bind without the state's
// lock.
std::shared_mutex g_shadows_lock;
std::vector<ShadowRef> g_shadows;

u32 slot_of(u64 address) { return static_cast<u32>((address - g_range[0].load(kRelaxed)) / kLarge); }

u64 slot_address(u32 slot) { return g_range[0].load(kRelaxed) + u64{slot} * kLarge; }

// Once per process (the Rust's static Onces).
std::atomic<bool> g_said_slots{false};
std::atomic<bool> g_said_buffer{false};
std::atomic<bool> g_said_upload{false};
std::atomic<bool> g_said_refused[3] = {false, false, false};

void said_once(std::atomic<bool>& once, const char* text) {
  if (!once.exchange(true)) say(true, text);
}

// Diagnostics: buffer object `object` is made over bytes of the live piece `old` at `address`: counted by what the
// two are, the first 24 named with the title's chain at the second making. Whether the first object is still there
// is read from its header: its memory (+0x18) the piece's system copy and, unless it is a constant buffer (whose
// +0x38 is a view record), its +0x38 the piece's address. A header that changed is a placed object whose chunk was
// used again with no end.
void made_over(u64 address, const Piece& old, u64 made, usize object, usize vtable, usize system, usize len, u16 bind) {
  const auto word = [&](usize at) -> std::optional<u64> {
    u8 held[8] = {};
    if (!g_calls.read_title || !g_calls.read_title(reinterpret_cast<const u8*>(old.object + at), held)) {
      return std::nullopt;
    }
    u64 v = 0;
    std::memcpy(&v, held, sizeof v);
    return v;
  };
  const bool as_made = word(0x18) == u64{old.system} && ((old.bind & 4) != 0 || word(0x38) == address);
  const bool same_bytes = old.system == system && old.used == len;
  const usize which = usize{!same_bytes} * 2 + usize{!as_made};
  g_over[which].fetch_add(1, kRelaxed);
  if (g_named.fetch_add(1, kRelaxed) < 24) {
    const std::string chain = g_calls.title_chain_text ? g_calls.title_chain_text() : std::string();
    std::string line = std::format(
        "first: object {:#x} {} bind {:#x} memory {:#x}+{:#x} made {} makings ago, its header {}; second: object "
        "{:#x} {} bind {:#x} memory {:#x}+{:#x}; by {}",
        old.object, kKindNames[static_cast<usize>(old.kind)], old.bind, old.system, old.used,
        made > old.id ? made - old.id : 0, as_made ? "as it was made" : "changed", object,
        kKindNames[static_cast<usize>(kind_of(vtable))], bind, system, len, chain);
    std::lock_guard g(g_over_named_lock);
    g_over_named.push_back(std::move(line));
  }
}

// Diagnostics: a piece made with bind `bind`: counted by bit; one with a vertex or index bit and the constant-buffer
// bit (its +0x38 a record, which the rewritten loads would bind as an address) is named once; a class of kind
// "other" is named once.
void made_bind(u16 bind, Kind kind, usize vtable) {
  for (usize bit = 0; bit < 16; ++bit) {
    if (((bind >> bit) & 1) != 0) g_bind_bits[bit].fetch_add(1, kRelaxed);
  }
  if ((bind & 3) != 0 && (bind & 4) != 0) {
    add(counts::kVertexConstant, 1);
    if (!g_said_vertex_constant.exchange(true)) {
      say(true, std::format("pieces: a buffer with a vertex or index bind and the constant-buffer bit has a piece; its "
                            "+0x38 is a view record, which the root view loads take for an address (said once; "
                            "counted) bind={:#x} vtable={:#x}",
                            bind, vtable));
    }
  }
  if (kind == Kind::Other) {
    bool first = false;
    {
      std::lock_guard g(g_other_classes_lock);
      if (std::find(g_other_classes.begin(), g_other_classes.end(), vtable) == g_other_classes.end()) {
        g_other_classes.push_back(vtable);
        first = true;
      }
    }
    if (first) {
      say(false, std::format("pieces: a piece of a buffer object of another class than placed buffers and vertex "
                             "buffers (said once per class) vtable={:#x} bind={:#x}",
                             vtable, bind));
    }
  }
}

struct State {
  // By first slot.
  std::map<u32, Buffer> buffers;
  // Slots taken, by any buffer.
  std::vector<bool> taken;
  // By address.
  std::map<u64, Piece> pieces;
  // By each kReach bytes of the arena its system copy meets.
  std::unordered_map<usize, std::vector<u64>> by_system;
  // A buffer object's piece.
  std::unordered_map<usize, u64> by_object;
  std::deque<std::pair<u64, Rest>> resting;
  // Copies waiting for the next submission, and their bytes.
  std::vector<CopyUp> copies;
  u64 bytes = 0;
  std::optional<Upload> upload;
  u64 next_id = 0;
  u64 large_made = 0;
  u64 own_made = 0;

  // The piece holding `address`.
  [[nodiscard]] const std::pair<const u64, Piece>* at(u64 address) const {
    auto it = pieces.upper_bound(address);
    if (it == pieces.begin()) return nullptr;
    --it;
    if (address < it->first + std::max(it->second.len, kUnit)) return &*it;
    return nullptr;
  }

  // Live pieces whose system range meets `[a, b)`, by address.
  [[nodiscard]] std::vector<u64> meeting(usize a, usize b) const {
    std::vector<u64> found;
    const usize last = (std::max(b, a + 1) - 1) / kReach;
    for (usize part = a / kReach; part <= last; ++part) {
      const auto there = by_system.find(part);
      if (there == by_system.end()) continue;
      for (const u64 address : there->second) {
        const auto p = pieces.find(address);
        if (p != pieces.end() && p->second.meets(a, b)) found.push_back(address);
      }
    }
    std::sort(found.begin(), found.end());
    found.erase(std::unique(found.begin(), found.end()), found.end());
    return found;
  }

  void store_next_rest() {
    next_rest().store(resting.empty() ? ~u64{0} : resting.front().first, std::memory_order_release);
  }

  static std::atomic<u64>& next_rest();

  // What waited for submissions that have now finished is free again; what is let go, for the caller to drop
  // outside the lock.
  std::vector<SettledDrop> settle() {
    const u64 finished = submissions().second;
    std::vector<SettledDrop> dropped;
    while (!resting.empty() && resting.front().first <= finished) {
      Rest rest = std::move(resting.front().second);
      resting.pop_front();
      add(counts::kSettled, 1);
      if (!rest.own) {
        const auto b = buffers.find(rest.slot);
        if (b != buffers.end() && b->second.free) detail::give(*b->second.free, rest.first, rest.n);
        if (rest.span) dropped.push_back(SettledDrop{false, std::move(rest.span), {}});
      } else {
        const auto b = buffers.find(rest.slot);
        if (b != buffers.end()) {
          Buffer buffer = std::move(b->second);
          buffers.erase(b);
          std::unique_lock shadows(g_shadows_lock);
          for (u32 s = rest.slot; s < rest.slot + buffer.slots; ++s) {
            taken[s] = false;
            if (s < g_shadows.size()) g_shadows[s] = nullptr;
          }
          // Views staged there answer no more.
          const u64 start = slot_address(rest.slot);
          if (g_calls.stage_changed) g_calls.stage_changed(start, start + u64{buffer.slots} * kLarge);
          dropped.push_back(SettledDrop{true, {}, std::move(buffer)});
        }
      }
    }
    store_next_rest();
    return dropped;
  }

  // The first run of `n` free slots.
  [[nodiscard]] std::optional<u32> free_slots(u32 n) const {
    u32 run = 0;
    for (usize i = 0; i < taken.size(); ++i) {
      run = taken[i] ? 0 : run + 1;
      if (run == n) return static_cast<u32>(i + 1 - n);
    }
    return std::nullopt;
  }

  // A buffer of `slots` slots, `size` bytes, its host copy over its slots' addresses; `large` with all its units free.
  std::optional<u32> new_buffer(u32 slots, u64 size, bool large) {
    if (taken.empty()) taken.assign(static_cast<usize>(g_range[1].load(kRelaxed) / kLarge), false);
    const auto slot = free_slots(slots);
    if (!slot) {
      add(counts::kNoSlot, 1);
      said_once(g_said_slots,
                "pieces: their address range is full; buffers made from now on are served from title memory (said "
                "once; counted)");
      return std::nullopt;
    }
    if (!g_calls.host_present || !g_calls.host_present()) return std::nullopt;
    // A large buffer is a reserved one where the host can: in the common state, as a committed one is.
    HostRef sparse;
    if (large) {
      if (g_calls.sparse_new) sparse = g_calls.sparse_new(size);
      if (!sparse && g_calls.sparse_whole) g_calls.sparse_whole();
    }
    HostRef resource;
    if (sparse) {
      if (g_calls.note_buffer) {
        g_calls.note_buffer("streamed geometry's pieces, reserved", g_calls.sparse_resource(sparse), size);
      }
      resource = g_calls.sparse_resource(sparse);
    } else if (g_calls.uav_buffer) {
      resource = g_calls.uav_buffer(size);
    }
    if (!resource) {
      add(counts::kNoBuffer, 1);
      said_once(g_said_buffer,
                "pieces: no buffer on the card for more pieces; buffers made from now on are served from title "
                "memory (said once; counted)");
      return std::nullopt;
    }
    const u64 start = slot_address(*slot);
    if (g_calls.name) {
      g_calls.name(resource, std::format("pieces {:#x}+{:#x}, {}", start, size, large ? "large" : "a piece's own"));
    }
    ShadowRef shadow = g_calls.make_shadow ? g_calls.make_shadow(resource, start, size) : nullptr;
    {
      std::unique_lock shadows(g_shadows_lock);
      for (u32 s = *slot; s < *slot + slots; ++s) {
        taken[s] = true;
        if (s < g_shadows.size()) g_shadows[s] = shadow;
      }
      if (g_calls.stage_changed) g_calls.stage_changed(start, start + u64{slots} * kLarge);
    }
    Buffer b{std::move(resource), slots, std::nullopt, std::move(sparse)};
    if (large) b.free = std::map<u32, u32>{{0u, kUnits}};
    buffers.insert_or_assign(*slot, std::move(b));
    if (large) {
      ++large_made;
      add(counts::kLargeMade, 1);
    } else {
      ++own_made;
      add(counts::kOwnMade, 1);
    }
    return slot;
  }

  struct Room {
    u32 slot = 0;
    u64 offset = 0;
    HostRef span;
  };

  // Room for a piece of `len` bytes: its slot and offset, and the chunks it holds of a reserved buffer.
  std::optional<Room> room(u64 len) {
    if (len > kOwn) {
      const u64 size = (len + kTail + 0xFFFF) / 0x10000 * 0x10000;
      const auto slot = new_buffer(static_cast<u32>((size + kLarge - 1) / kLarge), size, false);
      if (!slot) return std::nullopt;
      return Room{*slot, 0, nullptr};
    }
    const u32 n = static_cast<u32>(len / kUnit);
    std::optional<std::pair<u32, u32>> found;
    for (auto& [slot, b] : buffers) {
      if (!b.free) continue;
      if (const auto first = detail::take_units(*b.free, n)) {
        found = std::pair{slot, *first};
        break;
      }
    }
    if (!found) {
      const auto slot = new_buffer(1, kLarge, true);
      if (!slot) return std::nullopt;
      const auto b = buffers.find(*slot);
      if (b == buffers.end() || !b->second.free) return std::nullopt;
      const auto first = detail::take_units(*b->second.free, n);
      if (!first) return std::nullopt;
      found = std::pair{*slot, *first};
    }
    const auto [slot, first] = *found;
    const u64 offset = u64{first} * kUnit;
    const auto b = buffers.find(slot);
    if (b == buffers.end()) return std::nullopt;
    HostRef span;
    if (b->second.sparse) {
      span = g_calls.sparse_span ? g_calls.sparse_span(b->second.sparse, offset, len) : nullptr;
      if (!span) {
        if (b->second.free) detail::give(*b->second.free, first, n);
        add(counts::kNoBuffer, 1);
        return std::nullopt;
      }
    }
    return Room{slot, offset, std::move(span)};
  }

  // The piece at `address` is released: its space rests until the submissions started now have finished, and the
  // staged views' entries of the views the title made of it end.
  void release(u64 address) {
    const auto it = pieces.find(address);
    if (it == pieces.end()) return;
    Piece p = std::move(it->second);
    pieces.erase(it);
    if (g_calls.stage_left) g_calls.stage_left(address, address + std::max<u64>(p.len, 1));
    const usize last = (p.system + std::max<usize>(p.used, 1) - 1) / kReach;
    for (usize part = p.system / kReach; part <= last; ++part) {
      const auto there = by_system.find(part);
      if (there == by_system.end()) continue;
      std::erase(there->second, address);
      if (there->second.empty()) by_system.erase(there);
    }
    if (const auto o = by_object.find(p.object); o != by_object.end() && o->second == address) by_object.erase(o);
    const u64 started = submissions().first;
    const auto b = buffers.find(p.slot);
    const bool own = b != buffers.end() && !b->second.free;
    Rest rest;
    if (own) {
      rest = Rest{true, p.slot, 0, 0, nullptr};
    } else {
      rest = Rest{false, p.slot, static_cast<u32>(p.offset / kUnit), static_cast<u32>(p.len / kUnit), std::move(p.span)};
    }
    resting.emplace_back(started, std::move(rest));
    store_next_rest();
  }

  // `len` bytes of upload memory cut from the current upload buffer, or what must be made first (`want`). `made`:
  // memory made for an earlier Want of the same `len`. What is not used any more is handed back in `spare`.
  bool cut(u64 len, std::optional<Made> made, Cut& out, std::optional<Made>& spare, Want& want) {
    if (len > kOwnUpload) {
      if (made && made->own) {
        out = Cut{std::move(made->buffer), 0, made->data};
        return true;
      }
      want = Want{true, len};
      return false;
    }
    const u64 len16 = (len + 15) / 16 * 16;
    if (!upload || upload->used + len16 > kUpload) {
      if (made && !made->own) {
        std::optional<Upload> old = std::move(upload);
        upload = std::move(made->upload);
        if (old) spare = Made{false, nullptr, nullptr, std::move(*old)};
      } else {
        want = Want{false, 0};
        return false;
      }
    } else {
      spare = std::move(made);
    }
    if (!upload) {
      want = Want{false, 0};
      return false;
    }
    const u64 at = upload->used;
    upload->used += len16;
    out = Cut{upload->buffer, at, upload->data + at};
    return true;
  }
};

std::mutex g_state_lock;
std::optional<State> g_state;
// Lock-free mirrors of State::copies non-empty and the earliest State::resting submission number, so take skips the
// lock when idle.
std::atomic<bool> g_has_copies{false};
std::atomic<u64> g_next_rest{~u64{0}};
// Signalled when a submission took what waited.
std::condition_variable g_drained;

std::atomic<u64>& State::next_rest() { return g_next_rest; }

State& state_or_new() {
  if (!g_state) g_state.emplace();
  return *g_state;
}

void reap(std::vector<SettledDrop>&& dropped) {
  if (g_calls.reap_now) g_calls.reap_now(std::move(dropped));
}

// The upload memory `want` asks for. Called with no lock held: a creation is a driver call.
std::optional<Made> make_upload(const Want& want) {
  if (!g_calls.host_present || !g_calls.host_present()) return std::nullopt;
  if (!g_calls.upload_buffer) return std::nullopt;
  if (want.own) {
    auto made = g_calls.upload_buffer(want.len);
    if (!made) return std::nullopt;
    return Made{true, std::move(made->first), made->second, {}};
  }
  auto made = g_calls.upload_buffer(kUpload);
  if (!made) return std::nullopt;
  if (g_calls.name) g_calls.name(made->first, "the pieces' upload memory");
  return Made{false, nullptr, nullptr, Upload{std::move(made->first), made->second, 0}};
}

// `len` bytes of upload memory. The lock protects the table only: memory to be made is made with the lock let go,
// then the cut is made with it (the spare let go after the lock).
std::optional<Cut> upload(u64 len) {
  Want want;
  {
    std::lock_guard g(g_state_lock);
    Cut cut;
    std::optional<Made> spare;
    if (state_or_new().cut(len, std::nullopt, cut, spare, want)) return cut;
  }
  std::optional<Made> made = make_upload(want);
  if (!made) return std::nullopt;
  Cut cut;
  std::optional<Made> spare;
  Want again;
  {
    std::lock_guard g(g_state_lock);
    if (!state_or_new().cut(len, std::move(made), cut, spare, again)) return std::nullopt;
  }
  spare.reset();
  return cut;
}

void wait_for_room(u64 len) {
  std::unique_lock g(g_state_lock);
  const auto full = [len] { return g_state && g_state->bytes > 0 && g_state->bytes + len > kMost; };
  if (full()) {
    add(counts::kWaits, 1);
    const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(1);
    while (full()) {
      if (std::chrono::steady_clock::now() >= until) {
        add(counts::kWaitTimeouts, 1);
        break;
      }
      g_drained.wait_until(g, until);
    }
  }
  state_or_new().bytes += len;
}

void release_room(u64 len) {
  std::lock_guard g(g_state_lock);
  if (g_state) g_state->bytes = g_state->bytes > len ? g_state->bytes - len : 0;
}

void go_up(u64 address, u64 id, usize system, usize len, u64 at) {
  if (len == 0) return;
  wait_for_room(len);
  const auto cut = upload(len);
  if (!cut) {
    add(counts::kNoUpload, 1);
    said_once(g_said_upload, "pieces: no upload memory; a piece's bytes did not go up (said once; counted)");
    release_room(len);
    return;
  }
  if (!g_calls.read_title || !g_calls.read_title(reinterpret_cast<const u8*>(system), std::span<u8>(cut->data, len))) {
    add(counts::kUnreadable, 1);
  }
  std::lock_guard g(g_state_lock);
  State& s = state_or_new();
  const auto p = s.pieces.find(address);
  const Buffer* b = nullptr;
  if (p != s.pieces.end() && p->second.id == id) {
    const auto bi = s.buffers.find(p->second.slot);
    if (bi != s.buffers.end()) b = &bi->second;
  }
  if (b == nullptr) {
    s.bytes = s.bytes > len ? s.bytes - len : 0;
    return;
  }
  s.copies.push_back(CopyUp{kCopyClassPieces, b->resource, cut->buffer, cut->offset, p->second.offset + at, len});
  g_has_copies.store(true, std::memory_order_release);
}

}  // namespace

const PiecesCalls& pieces_calls() noexcept { return g_calls; }
void set_pieces_calls(const PiecesCalls& calls) noexcept { g_calls = calls; }

void open(usize base, usize len) {
  const u64 slots = u64{len} / kLarge;
  g_range[0].store(base, kRelaxed);
  g_range[1].store(slots * kLarge, kRelaxed);
  {
    std::unique_lock shadows(g_shadows_lock);
    g_shadows.assign(static_cast<usize>(slots), nullptr);
  }
  say(false, std::format("pieces: buffers of streamed memory are named by addresses in this range base={:#x} len={:#x} "
                         "slots={}",
                         base, slots * kLarge, slots));
}

void not_reserved(usize len) {
  say(true, std::format("pieces: their address range could not be reserved; streamed buffers are served from title "
                        "memory len={:#x}",
                        len));
}

bool holds(u64 at, u64 len) noexcept {
  (void)len;
  return at - g_range[0].load(kRelaxed) < g_range[1].load(kRelaxed);
}

void classes(usize placed, usize vertex) noexcept {
  g_classes[0].store(placed, kRelaxed);
  g_classes[1].store(vertex, kRelaxed);
}

std::optional<u64> make(usize object, usize vtable, usize system, usize len, u16 bind) {
  if (g_range[1].load(kRelaxed) == 0) return std::nullopt;
  if (!in_arena(system, std::max<usize>(len, 1))) {
    // The object was made before, over memory in the arena, and not ended since: that piece is not its any more.
    std::lock_guard g(g_state_lock);
    if (g_state) {
      if (const auto old = g_state->by_object.find(object); old != g_state->by_object.end()) {
        g_state->release(old->second);
        add(counts::kRemade, 1);
      }
    }
    return std::nullopt;
  }
  const bool diag = diagnostics();
  const auto began = diag ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  const Kind kind = kind_of(vtable);
  const u64 plen = (std::max<u64>(len, 1) + kUnit - 1) / kUnit * kUnit;
  std::vector<SettledDrop> settled_drop;
  u64 address = 0;
  u64 id = 0;
  {
    std::lock_guard g(g_state_lock);
    State& s = state_or_new();
    settled_drop = s.settle();
    // The same object made again with no end between: its piece is not the title's any more.
    if (const auto old = s.by_object.find(object); old != s.by_object.end()) {
      s.release(old->second);
      add(counts::kRemade, 1);
    }
    if (diag) {
      const std::vector<u64> meeting = s.meeting(system, system + std::max<usize>(len, 1));
      if (!meeting.empty()) {
        add(counts::kOverLive, 1);
        usize twice = 0;
        for (const u64 a : meeting) {
          const auto p = s.pieces.find(a);
          if (p == s.pieces.end()) continue;
          const usize to = std::min(system + len, p->second.system + p->second.used);
          const usize from = std::max(system, p->second.system);
          twice = std::max(twice, to > from ? to - from : 0);
        }
        add(counts::kOverBytes, twice);
        for (const u64 a : meeting) {
          const auto p = s.pieces.find(a);
          if (p != s.pieces.end()) made_over(a, p->second, s.next_id, object, vtable, system, len, bind);
        }
      }
    }
    auto room = s.room(plen);
    if (!room) {
      add(counts::kRefused, 1);
      return std::nullopt;
    }
    address = slot_address(room->slot) + room->offset;
    s.next_id += 1;
    id = s.next_id;
    s.pieces.insert_or_assign(address, Piece{id, room->slot, room->offset, plen, system, len, object, bind, kind, false,
                                             std::move(room->span), false});
    const usize last = (system + std::max<usize>(len, 1) - 1) / kReach;
    for (usize part = system / kReach; part <= last; ++part) s.by_system[part].push_back(address);
    s.by_object[object] = address;
  }
  if (!settled_drop.empty()) reap(std::move(settled_drop));
  add(counts::kMade + static_cast<usize>(kind), 1);
  if (diag) made_bind(bind, kind, vtable);
  go_up(address, id, system, len, 0);
  add(counts::kMadeBytes, len);
  if (diag) {
    const auto us = std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - began);
    add(counts::kMadeUs, static_cast<u64>(us.count()));
  }
  return address;
}

void unmade(u64 address) {
  std::lock_guard g(g_state_lock);
  if (g_state) g_state->release(address);
}

void ended(usize object, usize system) {
  if (g_range[1].load(kRelaxed) == 0) return;
  std::lock_guard g(g_state_lock);
  if (!g_state) return;
  if (const auto a = g_state->by_object.find(object); a != g_state->by_object.end()) {
    g_state->release(a->second);
    add(counts::kEnded, 1);
  } else if (in_arena(system, 1)) {
    add(counts::kEndedNoPiece, 1);
  }
}

std::vector<CopyUp> take() {
  if (!g_has_copies.load(std::memory_order_acquire) &&
      g_next_rest.load(std::memory_order_acquire) > submissions().second) {
    return {};
  }
  std::vector<SettledDrop> settled_drop;
  std::vector<CopyUp> copies;
  u64 had = 0;
  {
    std::lock_guard g(g_state_lock);
    if (!g_state) return {};
    settled_drop = g_state->settle();
    copies = std::move(g_state->copies);
    g_state->copies.clear();
    g_has_copies.store(false, std::memory_order_release);
    had = g_state->bytes;
    g_state->bytes = 0;
  }
  if (!settled_drop.empty()) reap(std::move(settled_drop));
  if (had != 0) g_drained.notify_all();
  return copies;
}

void filled(usize system, usize len) {
  if (g_range[1].load(kRelaxed) == 0 || len == 0) return;
  struct Found {
    u64 address;
    u64 id;
    usize from;
    usize n;
    u64 at;
  };
  std::vector<Found> found;
  {
    std::lock_guard g(g_state_lock);
    if (!g_state) return;
    const bool diag = diagnostics();
    const usize a = system;
    const usize b = system + len;
    for (const u64 address : g_state->meeting(a, b)) {
      const auto p = g_state->pieces.find(address);
      if (p == g_state->pieces.end()) continue;
      if (diag && p->second.bound) {
        add(counts::kFilledBound, 1);
        p->second.bound = false;
      }
      const usize from = std::max(a, p->second.system);
      const usize to = std::min(b, p->second.system + p->second.used);
      if (to > from) found.push_back(Found{address, p->second.id, from, to - from, u64{from - p->second.system}});
    }
  }
  if (found.empty()) add(counts::kFillsNoPiece, 1);
  for (const Found& f : found) {
    go_up(f.address, f.id, f.from, f.n, f.at);
    add(counts::kFills, 1);
    add(counts::kFillBytes, f.n);
  }
}

void released(usize system, usize len) {
  if (g_range[1].load(kRelaxed) == 0) return;
  std::lock_guard g(g_state_lock);
  if (!g_state) return;
  for (const u64 address : g_state->meeting(system, system + std::max<usize>(len, 1))) {
    g_state->release(address);
    add(counts::kReleased, 1);
  }
}

ShadowRef answer(u64 address, const std::source_location& caller) {
  if (!holds(address, 1)) return nullptr;
  ShadowRef shadow;
  {
    std::shared_lock shadows(g_shadows_lock);
    const u32 slot = slot_of(address);
    if (slot >= g_shadows.size()) return nullptr;
    shadow = g_shadows[slot];
  }
  if (diagnostics()) {
    g_answered.note(caller, 1);
    std::lock_guard g(g_state_lock);
    if (g_state) {
      if (const auto* p = g_state->at(address)) g_state->pieces.find(p->first)->second.bound = true;
    }
  }
  return shadow;
}

void arena_asked(u64 address, const std::source_location& caller) {
  if (!diagnostics()) return;
  g_arena_askers.note(caller, 1);
  std::lock_guard g(g_first_arena_lock);
  if (g_first_arena.size() < 8 &&
      std::find(g_first_arena.begin(), g_first_arena.end(), address >> 16) == g_first_arena.end()) {
    g_first_arena.push_back(address >> 16);
  }
}

std::optional<u64> system(u64 address) {
  if (!holds(address, 1)) return std::nullopt;
  std::lock_guard g(g_state_lock);
  if (!g_state) return std::nullopt;
  const auto* p = g_state->at(address);
  if (p == nullptr) return std::nullopt;
  return u64{p->second.system} + (address - p->first);
}

u64 readable(u64 at, u64 len, Reader reader) {
  if (!holds(at, len)) return at;
  std::lock_guard g(g_state_lock);
  const auto* p = g_state ? g_state->at(at) : nullptr;
  if (p == nullptr) {
    add(counts::kReadNoPiece, 1);
    return at;
  }
  add(counts::kReads + static_cast<usize>(reader), 1);
  if (p->second.written) add(counts::kReadsWritten + static_cast<usize>(reader), 1);
  return u64{p->second.system} + (at - p->first);
}

std::optional<u64> readable_unwritten(u64 at, u64 len, Reader reader) {
  if (!holds(at, len)) return at;
  std::lock_guard g(g_state_lock);
  const auto* p = g_state ? g_state->at(at) : nullptr;
  if (p == nullptr) {
    add(counts::kReadNoPiece, 1);
    return at;
  }
  if (p->second.written) return std::nullopt;
  add(counts::kReads + static_cast<usize>(reader), 1);
  return u64{p->second.system} + (at - p->first);
}

void gpu_written(u64 address, u64 len, const std::source_location& caller) {
  std::unique_lock g(g_state_lock);
  if (!g_state) return;
  const auto* p = g_state->at(address);
  if (p == nullptr) {
    add(counts::kWritesNoPiece, 1);
    return;
  }
  Piece& piece = g_state->pieces.find(p->first)->second;
  piece.written = true;
  if (diagnostics()) {
    g_writers.note(caller, 1);
    add(counts::kWrites + static_cast<usize>(piece.kind), 1);
    add(counts::kWriteBytes, len);
    const u16 bind = piece.bind;
    g.unlock();
    std::lock_guard binds(g_write_binds_lock);
    g_write_binds[bind] += 1;
  }
}

void refused(Refused what, u64 at, u64 len) {
  static constexpr const char* kRefusals[3] = {"post-build sizes", "list writes", "title copies in memory"};
  const usize k = static_cast<usize>(what);
  add(counts::kRefusedWrites + k, 1);
  if (!g_said_refused[k].exchange(true)) {
    say(true, std::format("pieces: a write of the layer's own at a piece's address is refused ({}; said once per "
                          "kind, counted) at={:#x} len={}",
                          kRefusals[k], at, len));
  }
}

std::optional<u64> alias_source(usize object, u64 size) {
  if (g_range[1].load(kRelaxed) == 0) return std::nullopt;
  std::lock_guard g(g_state_lock);
  if (!g_state) return std::nullopt;
  const auto a = g_state->by_object.find(object);
  if (a == g_state->by_object.end()) {
    add(counts::kAliasNoPiece, 1);
    return std::nullopt;
  }
  if (const auto* p = g_state->at(a->second); p != nullptr && a->second - p->first + size > p->second.len) {
    add(counts::kAliasPastEnd, 1);
  }
  return a->second;
}

// ---- Diagnostics ----

bool diagnostics() noexcept {
  const int forced = g_diag_forced.load(kRelaxed);
#if defined(LARP_DIAGNOSTICS)
  return forced != 0;
#else
  return forced > 0;
#endif
}

void ours(usize at, usize len, Ours kind) {
  if (!diagnostics()) return;
  if (g_range[1].load(kRelaxed) == 0 || !in_arena(at, std::max<usize>(len, 1))) return;
  bool meets = false;
  {
    std::lock_guard g(g_state_lock);
    meets = g_state && !g_state->meeting(at, at + std::max<usize>(len, 1)).empty();
  }
  if (meets) add(counts::kOurs + static_cast<usize>(kind), 1);
}

void header(u64 header, u64 vb) {
  if (!diagnostics() || !holds(vb, 1)) return;
  std::lock_guard g(g_state_lock);
  if (!g_state) return;
  const auto* h = g_state->at(header);
  const auto* v = g_state->at(vb);
  if (h == nullptr || v == nullptr || h->first != v->first) add(counts::kHeaderOutside, 1);
}

void copies_waited() noexcept { add(counts::kCopyWaits, 1); }

void rects_gone() noexcept { add(counts::kRectsGone, 1); }

void sent(std::span<const CopyUp> copies) noexcept {
  if (!diagnostics()) return;
  u64 bytes = 0;
  for (const CopyUp& c : copies) bytes += c.len;
  add(counts::kUploaded, copies.size());
  add(counts::kUploadedBytes, bytes);
}

void report(f64 frames) {
  if (!diagnostics() || g_range[1].load(kRelaxed) == 0) return;
  namespace k = counts;
  std::array<u64, k::kCounts> c{};
  for (usize i = 0; i < k::kCounts; ++i) c[i] = g_frame[i].exchange(0, kRelaxed);
  const auto per = [&](usize i) { return static_cast<f64>(c[i]) / frames; };
  const auto mb = [&](usize i) { return static_cast<f64>(c[i]) / 1e6 / frames; };
  usize live = 0;
  u64 live_bytes = 0;
  usize large = 0;
  usize own = 0;
  usize resting = 0;
  u64 waiting = 0;
  {
    std::lock_guard g(g_state_lock);
    if (g_state) {
      live = g_state->pieces.size();
      for (const auto& [a, p] : g_state->pieces) live_bytes += p.len;
      for (const auto& [slot, b] : g_state->buffers) (b.free ? large : own) += 1;
      resting = g_state->resting.size();
      waiting = g_state->bytes;
    }
  }
  say(false,
      std::format(
          "  pieces per frame: made {:.2f} placed, {:.2f} vertex copies, {:.2f} other ({:.2f} MB, {:.2f} ms on the "
          "making threads); vertex copies' fills {:.2f} ({:.3f} MB), fills with no piece {:.2f}; copies sent up {:.2f} "
          "({:.2f} MB); released by the allocator {:.2f}, at their object's end {:.2f} (ends of objects in the arena "
          "with no piece {:.2f}), at their object's making again {:.2f}; spaces free again once the submissions "
          "started at their release finished {:.2f}; buffer objects made over bytes a live piece has {:.2f} ({:.3f} "
          "MB of such bytes); large buffers made {:.3f}, own buffers made {:.3f}; now {} pieces ({} MB), {} large "
          "buffers, {} own buffers, {} spaces waiting, {:.1f} MB up waiting; refused (served from title memory) {}: "
          "no slot {}, no buffer {}; upload memory refused {}, reads not all there {}, waits for upload memory {:.2f} "
          "({:.2f} gave up after 1 s)",
          per(k::kMade), per(k::kMade + 1), per(k::kMade + 2), mb(k::kMadeBytes),
          static_cast<f64>(c[k::kMadeUs]) / 1e3 / frames, per(k::kFills), mb(k::kFillBytes), per(k::kFillsNoPiece),
          per(k::kUploaded), mb(k::kUploadedBytes), per(k::kReleased), per(k::kEnded), per(k::kEndedNoPiece),
          per(k::kRemade), per(k::kSettled), per(k::kOverLive), mb(k::kOverBytes), per(k::kLargeMade), per(k::kOwnMade),
          live, live_bytes >> 20, large, own, resting, static_cast<f64>(waiting) / 1e6, c[k::kRefused], c[k::kNoSlot],
          c[k::kNoBuffer], c[k::kNoUpload], c[k::kUnreadable], per(k::kWaits), per(k::kWaitTimeouts)));
  const SparseCounts n = g_calls.sparse_counts ? g_calls.sparse_counts() : SparseCounts{};
  const auto mib = [](u64 b) { return static_cast<f64>(b) / static_cast<f64>(u64{1} << 20); };
  // What the live pieces would hold with memory in steps of each size: the steps any piece lies on (the pieces are
  // in address order).
  constexpr u64 kSteps[4] = {u64{64} << 10, u64{256} << 10, u64{1} << 20, u64{4} << 20};
  u64 on_steps[4] = {};
  {
    std::lock_guard g(g_state_lock);
    if (g_state) {
      u64 next[4] = {};
      for (const auto& [address, p] : g_state->pieces) {
        for (usize i = 0; i < 4; ++i) {
          const u64 step = kSteps[i];
          const u64 first = std::max(address / step, next[i]);
          const u64 end = (address + p.len + step - 1) / step;
          if (end > first) {
            on_steps[i] += (end - first) * step;
            next[i] = end;
          }
        }
      }
    }
  }
  say(false, std::format(
                 "  pieces, the large buffers as reserved buffers with memory where pieces lie (tiled resources tier "
                 "{}; from tier 2): {} alive ({:.0f} MB reserved, {:.1f} MB with memory in {} chunks mapped); per "
                 "frame: chunks mapped {:.2f}, unmapped {:.2f}, the copy queue told to wait for mappings {:.2f}; since "
                 "the start: pieces refused for want of a chunk's memory {} (expected 0), large buffers made whole "
                 "instead {}; the live pieces lie on {:.0f} MB in steps of 64 KiB, {:.0f} of 256 KiB, {:.0f} of 1 "
                 "MiB, {:.0f} of 4 MiB (own buffers with them)",
                 n.tier, n.buffers, mib(n.reserved), mib(n.held), n.mapped, static_cast<f64>(n.maps) / frames,
                 static_cast<f64>(n.unmaps) / frames, per(k::kCopyWaits), n.refused, n.whole, mib(on_steps[0]),
                 mib(on_steps[1]), mib(on_steps[2]), mib(on_steps[3])));
  const auto [answered, answerers] = g_answered.take(frames);
  const auto [arena, arena_askers] = g_arena_askers.take(frames);
  std::vector<u64> first;
  {
    std::lock_guard g(g_first_arena_lock);
    first = std::exchange(g_first_arena, {});
  }
  std::string blocks;
  for (usize i = 0; i < first.size(); ++i) blocks += std::format("{}{:#x}", i > 0 ? ", " : "", first[i] << 16);
  say(false, std::format("  pieces per frame, lookups answered from pieces {:.0f} ({}; a bind kept by a draw's memo or "
                         "a staged view asks once); arena addresses with no piece answered as title memory {:.1f} ({}; "
                         "the first blocks: {})",
                         answered, answerers, arena, arena_askers, blocks));
  const auto [writes, writers] = g_writers.take(frames);
  std::map<u16, u64> binds;
  {
    std::lock_guard g(g_write_binds_lock);
    binds = std::exchange(g_write_binds, {});
  }
  std::string kinds;
  for (usize i = 0; i < 3; ++i) kinds += std::format("{}{} {:.2f}", i > 0 ? ", " : "", kKinds[i], per(k::kWrites + i));
  std::string by_bind;
  for (const auto& [b, m] : binds) {
    by_bind += std::format("{}{:#x} {:.2f}", by_bind.empty() ? "" : ", ", b, static_cast<f64>(m) / frames);
  }
  say(false, std::format("  pieces per frame, shader writes declared into pieces {:.2f} ({}; {:.2f} MB), by kind {}, "
                         "by bind {}; into the range with no piece {:.2f}",
                         writes, writers, mb(k::kWriteBytes), kinds, by_bind, per(k::kWritesNoPiece)));
  constexpr std::string_view kReaders[6] = {"fills",          "constant views", "rectangles",
                                            "vertex headers", "packed indices", "maps"};
  constexpr std::string_view kRefusals[3] = {"post-build sizes", "list writes", "title copies in memory"};
  std::string reads;
  std::string reads_written;
  for (usize i = 0; i < 6; ++i) {
    reads += std::format("{}{} {:.2f}", i > 0 ? ", " : "", kReaders[i], per(k::kReads + i));
    reads_written += std::format("{}{} {:.2f}", i > 0 ? ", " : "", kReaders[i], per(k::kReadsWritten + i));
  }
  std::string refusals;
  for (usize i = 0; i < 3; ++i) {
    refusals += std::format("{}{} {:.2f}", i > 0 ? ", " : "", kRefusals[i], per(k::kRefusedWrites + i));
  }
  say(false, std::format("  pieces per frame, the layer's reads at a piece's address, from its system copy: {}; of "
                         "pieces a program was declared to write (the card's bytes differ): {}; at an address of the "
                         "range with no piece {:.2f}; rectangles whose system copy was gone at submission (not drawn) "
                         "{:.2f}; writes of ours refused (expected 0): {}; writes of ours into a live piece's system "
                         "copy (expected 0): bottom-of-pipe {:.2f}, title copies {:.2f}",
                         reads, reads_written, per(k::kReadNoPiece), per(k::kRectsGone), refusals, per(k::kOurs),
                         per(k::kOurs + 1)));
  std::string bits;
  for (usize bit = 0; bit < 16; ++bit) {
    const u64 m = g_bind_bits[bit].exchange(0, kRelaxed);
    if (m > 0) {
      bits += std::format("{}{:#x} {:.2f}", bits.empty() ? "" : ", ", u32{1} << bit, static_cast<f64>(m) / frames);
    }
  }
  say(false, std::format("  pieces per frame, the title's premises: pieces made by bind bit {}; with a vertex or index "
                         "bit and the constant-buffer bit {:.2f} (expected 0); vertex copies filled again after a "
                         "lookup answered from them {:.2f} (expected 0); ray-tracing vertex headers outside the vertex "
                         "buffer's piece {:.2f}; compute graph sources with no piece {:.2f}, asking past their piece's "
                         "end {:.2f}",
                         bits.empty() ? std::string("none") : bits, per(k::kVertexConstant), per(k::kFilledBound),
                         per(k::kHeaderOutside), per(k::kAliasNoPiece), per(k::kAliasPastEnd)));
  u64 over[4];
  for (usize i = 0; i < 4; ++i) over[i] = g_over[i].load(kRelaxed);
  if (over[0] > 0 || over[1] > 0 || over[2] > 0 || over[3] > 0) {
    say(false, std::format("  pieces, buffer objects made over bytes of a live piece since the start: over the same "
                           "bytes, the first object's header as it was made {}, changed {}; over other bytes that "
                           "meet them, as it was made {}, changed {}",
                           over[0], over[1], over[2], over[3]));
    std::vector<std::string> named;
    {
      std::lock_guard g(g_over_named_lock);
      named = std::exchange(g_over_named, {});
    }
    for (const std::string& line : named)
      say(false, "  pieces, a buffer object made over bytes of a live piece: " + line);
  }
}

namespace detail {

void set_diagnostics(std::optional<bool> on) noexcept { g_diag_forced.store(on ? (*on ? 1 : 0) : -1, kRelaxed); }

std::array<u64, counts::kCounts> frame_counts() noexcept {
  std::array<u64, counts::kCounts> c{};
  for (usize i = 0; i < counts::kCounts; ++i) c[i] = g_frame[i].load(kRelaxed);
  return c;
}

void reset_diagnostics() {
  for (auto& c : g_frame) c.store(0, kRelaxed);
  g_answered.clear();
  g_arena_askers.clear();
  g_writers.clear();
  {
    std::lock_guard g(g_first_arena_lock);
    g_first_arena.clear();
  }
  for (auto& b : g_bind_bits) b.store(0, kRelaxed);
  {
    std::lock_guard g(g_write_binds_lock);
    g_write_binds.clear();
  }
  {
    std::lock_guard g(g_other_classes_lock);
    g_other_classes.clear();
  }
  for (auto& o : g_over) o.store(0, kRelaxed);
  {
    std::lock_guard g(g_over_named_lock);
    g_over_named.clear();
  }
  g_named.store(0, kRelaxed);
  g_said_vertex_constant.store(false, kRelaxed);
}

void reset_for_tests() {
  {
    std::lock_guard g(g_state_lock);
    g_state.reset();
  }
  {
    std::unique_lock shadows(g_shadows_lock);
    g_shadows.clear();
  }
  g_range[0].store(0, kRelaxed);
  g_range[1].store(0, kRelaxed);
  g_classes[0].store(0, kRelaxed);
  g_classes[1].store(0, kRelaxed);
  g_has_copies.store(false);
  g_next_rest.store(~u64{0});
}

std::optional<u32> take_units(std::map<u32, u32>& free, u32 n) {
  const auto it = std::find_if(free.begin(), free.end(), [n](const auto& e) { return e.second >= n; });
  if (it == free.end()) return std::nullopt;
  const u32 first = it->first;
  const u32 len = it->second;
  free.erase(it);
  if (len > n) free.insert_or_assign(first + n, len - n);
  return first;
}

void give(std::map<u32, u32>& free, u32 first, u32 n) {
  auto it = free.lower_bound(first);
  if (it != free.begin()) {
    const auto before = std::prev(it);
    if (before->first + before->second == first) {
      first = before->first;
      n += before->second;
      free.erase(before);
    }
  }
  if (const auto after = free.find(first + n); after != free.end()) {
    n += after->second;
    free.erase(after);
  }
  free.insert_or_assign(first, n);
}

}  // namespace detail

}  // namespace larp::gpu::pieces
