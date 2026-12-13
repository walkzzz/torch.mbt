/*
 * procstat.c - process memory statistics for walkzzz/torch (native only).
 *
 * The MoonBit native backend links this stub directly, so the platform API is
 * resolved at build time: PSAPI on Windows, /proc/self/status on Linux, and
 * getrusage(RUSAGE_SELF) elsewhere.
 *
 * Units are bytes. Both functions return -1 when the platform query fails, so
 * callers can distinguish "not supported" from a genuine zero reading.
 */

#include "moonbit.h"

#if defined(_WIN32)

#include <windows.h>
#include <psapi.h>

int64_t mt_current_rss_bytes(void) {
  PROCESS_MEMORY_COUNTERS_EX pmc;
  pmc.cb = sizeof(pmc);
  if (!GetProcessMemoryInfo(GetCurrentProcess(),
                            (PROCESS_MEMORY_COUNTERS *)&pmc, sizeof(pmc)))
    return -1;
  return (int64_t)pmc.WorkingSetSize;
}

int64_t mt_peak_rss_bytes(void) {
  PROCESS_MEMORY_COUNTERS_EX pmc;
  pmc.cb = sizeof(pmc);
  if (!GetProcessMemoryInfo(GetCurrentProcess(),
                            (PROCESS_MEMORY_COUNTERS *)&pmc, sizeof(pmc)))
    return -1;
  return (int64_t)pmc.PeakWorkingSetSize;
}

#elif defined(__linux__)

#include <stdio.h>
#include <string.h>

/* Read one "VmHWM:" / "VmRSS:" style line, whose value is in kB. */
static int64_t mt_read_status_kb(const char *key) {
  FILE *f = fopen("/proc/self/status", "r");
  if (f == NULL)
    return -1;
  char line[256];
  int64_t kb = -1;
  size_t key_len = strlen(key);
  while (fgets(line, sizeof(line), f) != NULL) {
    if (strncmp(line, key, key_len) == 0) {
      long long value = 0;
      if (sscanf(line + key_len, "%lld", &value) == 1)
        kb = (int64_t)value;
      break;
    }
  }
  fclose(f);
  return kb;
}

int64_t mt_current_rss_bytes(void) {
  int64_t kb = mt_read_status_kb("VmRSS:");
  return kb < 0 ? -1 : kb * 1024;
}

int64_t mt_peak_rss_bytes(void) {
  int64_t kb = mt_read_status_kb("VmHWM:");
  return kb < 0 ? -1 : kb * 1024;
}

#else

#include <sys/resource.h>

int64_t mt_current_rss_bytes(void) { return -1; }

/* ru_maxrss is bytes on the BSDs, kilobytes on macOS. */
int64_t mt_peak_rss_bytes(void) {
  struct rusage usage;
  if (getrusage(RUSAGE_SELF, &usage) != 0)
    return -1;
  int64_t raw = (int64_t)usage.ru_maxrss;
#if defined(__APPLE__)
  return raw;
#else
  return raw * 1024;
#endif
}

#endif