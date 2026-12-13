///|
/// `sysinfo` exposes process-level memory statistics for the native target.
///
/// Requirement 13.3 asks for peak memory of the benchmark workloads. MoonBit
/// has no portable allocator hook that reports resident memory, so the values
/// come from the operating system through a small C stub (`procstat.c`):
/// `GetProcessMemoryInfo` on Windows, `/proc/self/status` on Linux and
/// `getrusage(RUSAGE_SELF)` elsewhere. Other targets do not build this package.
extern "C" fn proc_current_rss() -> Int64 = "mt_current_rss_bytes"

///|
extern "C" fn proc_peak_rss() -> Int64 = "mt_peak_rss_bytes"

///|
/// Current resident set size in bytes, or -1 when the platform query fails.
pub fn current_rss_bytes() -> Int64 {
  proc_current_rss()
}

///|
/// Peak resident set size in bytes since process start, or -1 when the
/// platform query fails.
pub fn peak_rss_bytes() -> Int64 {
  proc_peak_rss()
}

///|
/// Format a byte count as a human-readable `MiB` string.
pub fn format_bytes(bytes : Int64) -> String {
  if bytes < 0 {
    return "n/a"
  }
  let mib = bytes.to_double() / (1024.0 * 1024.0)
  if mib >= 1.0 {
    "\{((mib * 100.0).round() / 100.0)} MiB"
  } else {
    "\{((bytes.to_double() / 1024.0) * 100.0).round() / 100.0} KiB"
  }
}
