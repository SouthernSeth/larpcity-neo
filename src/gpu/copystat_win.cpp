// copystat.rs's platform calls (include/larp/gpu/copystat.h): the clock, the
// thread's id, the thread's and the process's processor times, the page
// faults, a region's memory type.
#include "larp/gpu/copystat.h"

#include <windows.h>
#include <psapi.h>

#include <chrono>

namespace larp::gpu::copystat::detail {

namespace {

u64 filetime(const FILETIME& t) { return (u64{t.dwHighDateTime} << 32) | t.dwLowDateTime; }

}  // namespace

i64 platform_now_ns() noexcept {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

u32 platform_thread_id() noexcept { return GetCurrentThreadId(); }

std::array<u64, 2> platform_thread_times() noexcept {
  FILETIME created{};
  FILETIME exited{};
  FILETIME kernel{};
  FILETIME user{};
  // Our own thread and four valid out pointers.
  GetThreadTimes(GetCurrentThread(), &created, &exited, &kernel, &user);
  return {filetime(user), filetime(kernel)};
}

std::array<u64, 2> platform_process_times() noexcept {
  FILETIME created{};
  FILETIME exited{};
  FILETIME kernel{};
  FILETIME user{};
  // Our own process and four valid out pointers.
  GetProcessTimes(GetCurrentProcess(), &created, &exited, &kernel, &user);
  return {filetime(user), filetime(kernel)};
}

u64 platform_page_faults() noexcept {
  PROCESS_MEMORY_COUNTERS c{};
  c.cb = sizeof(c);
  // Our own process and a sized structure.
  K32GetProcessMemoryInfo(GetCurrentProcess(), &c, c.cb);
  return c.PageFaultCount;
}

u32 platform_memory_type(usize at) noexcept {
  MEMORY_BASIC_INFORMATION info{};
  // A valid out pointer of the right size; zeroed (type 0) when the query fails.
  VirtualQuery(reinterpret_cast<const void*>(at), &info, sizeof(info));
  return info.Type;
}

}  // namespace larp::gpu::copystat::detail
