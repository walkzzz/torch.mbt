///|
/// S234: `Tolerance::allows` 的预算边界那一格从未被构造。
///
/// `core/tolerance.mbt:81`
///
/// ```text
/// diff <= self.atol + self.rtol * expected.abs()
/// ```
///
/// 这是一条**闭区间**承诺：漂移恰好等于预算时算「在容差内」。既有用例
/// （`core/tolerance_nonfinite_wbtest.mbt`）问的是无穷与 NaN 的两条先决判断，
/// 以及 `1e-9` 这种「远小于预算」的正常漂移；`diff == atol + rtol * |expected|`
/// 这一格没有人构造过，所以 `<=` 改成 `<` 之后照样通过 —— 与 S230/S232 的
/// 「边界不是越界，是那一格」是同一形状，只是这次的边界是**容差预算本身**。
///
/// 边界格雷区在对外行为上是看得见的：`rtol = 1e-3` 时，漂移恰好 `1e-3` 相对
/// 的浮点结果会因为 <= 与 < 而翻转「通过 / 不通过」。这里用二进制精确可表示的
/// 数字构造，避免用容差去测容差。
pub fn tolerance_new(rtol : Double, atol : Double) -> Tolerance {
  Tolerance::new(rtol, atol)
}

///|
test "a drift exactly equal to the budget is inside it" {
  // rtol=1, atol=0 → 预算 = |expected|。expected=1, actual=2 的漂移恰好是 1.0。
  let unit = tolerance_new(1.0, 0.0)
  assert_true(unit.allows(1.0, 2.0))
  assert_true(unit.allows(1.0, 0.0))
  // 同一侧再走一格：expected=4, actual=8 的漂移是 4.0，预算也是 4.0。
  assert_true(unit.allows(4.0, 8.0))
  // 负号两侧都要：预算取的是 expected.abs()，符号不能把它变成另一条式子。
  assert_true(unit.allows(-1.0, -2.0))
  assert_true(unit.allows(-4.0, -8.0))
  // 越过一格的邻居必须仍然被拒，否则上面几条只是在压「什么都允许」。
  assert_true(!unit.allows(1.0, 2.5))
  assert_true(!unit.allows(-1.0, -2.5))
}

///|
test "the budget is atol plus rtol times the expected magnitude, inclusive" {
  // 纯 atol：rtol=0, atol=2 → expected=0 时预算为 2.0。
  let absolute = tolerance_new(0.0, 2.0)
  assert_true(absolute.allows(0.0, 2.0))
  assert_true(absolute.allows(0.0, -2.0))
  assert_true(!absolute.allows(0.0, 2.5))
  // 两项相加：rtol=0.5, atol=1.0, expected=2 → 预算 1.0 + 1.0 = 2.0。
  let mixed = tolerance_new(0.5, 1.0)
  assert_true(mixed.allows(2.0, 4.0))
  assert_true(mixed.allows(-2.0, -4.0))
  assert_true(!mixed.allows(2.0, 4.5))
  // 预算按 expected 算，不按 actual 算：expected=0 时 rtol 再大也只剩 atol 这一项。
  assert_true(!tolerance_new(0.5, 1.0).allows(0.0, 1.5))
  assert_true(!tolerance_new(100.0, 0.0).allows(0.0, 0.5))
  assert_true(tolerance_new(100.0, 1.0).allows(0.0, 0.5))
}

///|
test "the non-finite decisions still come before the band" {
  // 边界改成闭区间之后，三条先决判断的顺序不能被顺手改坏：
  // 同一个无穷允许、不同无穷拒绝、NaN 连自己都不允许。
  let one : Double = 1.0
  let zero : Double = 0.0
  let inf = one / zero
  let nan = zero / zero
  let unit = tolerance_new(1.0, 0.0)
  assert_true(unit.allows(inf, inf))
  assert_true(unit.allows(-inf, -inf))
  assert_true(!unit.allows(inf, -inf))
  assert_true(!unit.allows(nan, nan))
  assert_true(!unit.allows(nan, 1.0))
}
