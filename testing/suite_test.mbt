///|
/// `moon test` 入口：把 mtest 注册表跑一遍，并把失败数映射成内建 `fail()`。
///
/// mtest 是自带 runner 的框架：用例失败只记进 `RunSummary`，不抛异常。
/// 不检查 `summary.failed` 的话，用例全红也会显示 `moon test` 通过 ——
/// 这是接入 mtest 时最容易踩的坑，必须显式映射。
test "torch mtest suite" {
  let registry = @mtest.TestRegistry::new()
  let fixtures = @mtest.FixtureRegistry::new()
  register_torch_suite(registry, fixtures)
  let summary = @mtest.run_registry(
    registry,
    fixtures,
    @mtest.RunOptions::new(),
  )
  println(
    "[mtest] total=\{summary.total} passed=\{summary.passed} failed=\{summary.failed}",
  )
  for result in summary.results {
    if result.is_failure() {
      println("[mtest] FAIL " + result.name + " :: " + result.message)
    }
  }
  assert_eq(summary.total, 28)
  assert_eq(summary.failed, 0)
}
