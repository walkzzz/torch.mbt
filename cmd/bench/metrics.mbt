// Latency statistics for requirement 13.3: P50/P95/P99, cold vs steady state,
// and graph compilation time. Wall-clock resolution comes from `@bench` and is
// microseconds, so per-iteration samples are in milliseconds.

///|
const SAMPLE_COUNT : Int32 = 30

///|
/// Aggregated latency of one workload, all values in milliseconds.
struct LatencySummary {
  min : Double
  p50 : Double
  p95 : Double
  p99 : Double
  max : Double
  mean : Double
}

///|
fn sort_copy(values : Array[Double]) -> Array[Double] {
  let out = values.copy()
  let n = out.length()
  let mut i = 1
  while i < n {
    let v = out[i]
    let mut j = i - 1
    while j >= 0 && out[j] > v {
      out[j + 1] = out[j]
      j = j - 1
    }
    out[j + 1] = v
    i = i + 1
  }
  out
}

///|
/// Nearest-rank percentile over an ascending sample array.
fn percentile(sorted : Array[Double], p : Double) -> Double {
  let n = sorted.length()
  if n == 0 {
    return 0.0
  }
  let mut rank = (p / 100.0 * n.to_double()).ceil().to_int()
  if rank < 1 {
    rank = 1
  }
  if rank > n {
    rank = n
  }
  sorted[rank - 1]
}

///|
fn summarize(samples : Array[Double]) -> LatencySummary {
  let sorted = sort_copy(samples)
  let n = sorted.length()
  let mut total = 0.0
  for s in sorted {
    total = total + s
  }
  {
    min: if n == 0 {
      0.0
    } else {
      sorted[0]
    },
    p50: percentile(sorted, 50.0),
    p95: percentile(sorted, 95.0),
    p99: percentile(sorted, 99.0),
    max: if n == 0 {
      0.0
    } else {
      sorted[n - 1]
    },
    mean: if n == 0 {
      0.0
    } else {
      total / n.to_double()
    },
  }
}

///|
/// Format a duration already expressed in milliseconds.
fn format_latency(ms : Double) -> String {
  if ms >= 1.0 {
    ((ms * 100.0).round() / 100.0).to_string()
  } else {
    ((ms * 10000.0).round() / 10000.0).to_string()
  }
}

///|
/// Time `body` once per sample without any warm-up inside the loop, so the
/// distribution reflects genuine per-call latency rather than amortised cost.
fn collect_samples(body : () -> Unit raise) -> Array[Double] raise {
  let samples : Array[Double] = []
  for _ in 0..<SAMPLE_COUNT {
    let start = @mbench.monotonic_clock_start()
    body()
    samples.push(@mbench.monotonic_clock_end(start) / 1000.0)
  }
  samples
}
