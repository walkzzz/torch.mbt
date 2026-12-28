///|
/// S239: `format_latency` 此前**一条用例都没有**（`cmd/bench/metrics.mbt` 的
/// `:120` `:121` `:123` 三条 survivor）。
///
/// ```text
/// :120  if ms >= 1.0 { ((ms * 100.0).round() / 100.0).to_string() }
/// :123  else { ((ms * 10000.0).round() / 10000.0).to_string() }
/// ```
///
/// `*` 改成 `/` 之后两个分支都变成「除以位数」：`2.5` → `0.025` → `0.03`，
/// 而 `0.1234` → `0.00001234` → `0`。既有用例只覆盖 `percentile`/`summarize`/
/// `plan_iterations`，`format_latency` 一次都没被调用过，两个变异因此全活。
///
/// 判据是**量级**：格式化之后读回来的数必须还在原来的量级上，小数点后位数按分支定。

///|
test "latency formatting keeps the magnitude and the decimals of each branch" {
  // >= 1 ms 分支：两位小数。
  assert_eq(format_latency(2.5), "2.5")
  assert_eq(format_latency(12.5), "12.5")
  // < 1 ms 分支：四位小数，量级不能被除下去。
  assert_eq(format_latency(0.1234), "0.1234")
  assert_eq(format_latency(0.0001), "0.0001")
  // 恰好 1 ms 是两条分支的等值点：`(1.0*100).round()/100` 与
  // `(1.0*10000).round()/10000` 都精确等于 1.0，打印出来是同一个 "1"，
  // 所以 `:120` 的 `>=` -> `>` 在这一格上改不出可观察的差别（判等价，见 evidence）。
  assert_eq(format_latency(1.0), "1")
  // 0 落在 else 分支，仍然是 0。
  assert_eq(format_latency(0.0), "0")
}
