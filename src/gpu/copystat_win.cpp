// copystat.rs's platform calls (include/larp/gpu/copystat.h): the clock, the
// thread's id, the thread's and the process's processor times, the page
// faults, a region's memory type; and the memory line's: the process's and the
// PC's memory, a region of the address space, the pages in the working set.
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

std::array<u64, 2> platform_process_memory() noexcept {
  PROCESS_MEMORY_COUNTERS c{};
  c.cb = sizeof(c);
  // Our own process and a sized structure.
  K32GetProcessMemoryInfo(GetCurrentProcess(), &c, c.cb);
  return {c.WorkingSetSize, c.PagefileUsage};
}

std::array<u64, 2> platform_system_memory() noexcept {
  MEMORYSTATUSEX m{};
  m.dwLength = sizeof(m);
  // A sized structure.
  GlobalMemoryStatusEx(&m);
  return {m.ullAvailPhys, m.ullAvailPageFile};
}

bool platform_query_region(usize at, MemoryRegion& out) noexcept {
  MEMORY_BASIC_INFORMATION m{};
  // A valid out pointer of the right size.
  if (VirtualQuery(reinterpret_cast<const void*>(at), &m, sizeof(m)) == 0) return false;
  out.allocation_base = reinterpret_cast<usize>(m.AllocationBase);
  out.base = reinterpret_cast<usize>(m.BaseAddress);
  out.size = m.RegionSize;
  out.state = m.State;
  out.type = m.Type;
  out.protect = m.Protect;
  return true;
}

bool platform_query_working_set(std::span<std::array<usize, 2>> asked) noexcept {
  static_assert(sizeof(std::array<usize, 2>) == sizeof(PSAPI_WORKING_SET_EX_INFORMATION));
  // Our own process; `asked` holds that many entries of two words each
  // (address, attributes), as the call fills them in.
  return K32QueryWorkingSetEx(GetCurrentProcess(), asked.data(), static_cast<DWORD>(asked.size() * 16)) != 0;
}

}  // namespace larp::gpu::copystat::detail
