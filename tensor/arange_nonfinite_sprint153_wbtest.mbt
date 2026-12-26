///|
/// S153: `arange` 的 `step` 早就要求「正数」（S84 把 `step <= 0.0` 改成了
/// `!(step > 0.0)`，`NaN` 因此被拒），但 **`start` / `end` 从来没被要求有限**。
///
/// 三个退化输入都能「成功」返回一个空张量：
///
/// - `arange(NaN, 3.0)`：`(3 - NaN) / 1` 是 `NaN`，`ceil(NaN).to_int()` 是 `0`；
/// - `arange(0.0, NaN)`：同上；
/// - `arange(0.0, 3.0, step = +inf)`：`step > 0.0` 对 `+inf` 为真（所以 S84 的
///   那一道拦不住它），`(3 - 0) / inf` 是 `0`，`ceil(0).to_int()` 是 `0`。
///
/// 这三个结果的形状与「区间本来就空」一模一样。空区间是合法答案（`arange(0, 0)`），
/// 所以调用方拿到 `[0]` 时无法区分「你要的范围是空的」和「你的参数根本不是数」。
/// 一个只能被读成「没有元素」的失败，比抛错更难查。
///
/// 判据：`start` / `end` / `step` 三者都必须是有限值。`±inf` 不是「很长」，
/// 是「长度无法表示」；`NaN` 更不是长度。

///|
test "arange refuses a non-finite start instead of returning an empty range" {
  let got = []
  for start in [0.0 / 0.0, -1.0 / 0.0] {
    got.push(
      try {
        ignore(arange(start, 3.0))
        ""
      } catch {
        e => e.to_str()
      },
    )
  }
  assert_eq(got, [
    "InvalidArgument: arange start must be finite",
    "InvalidArgument: arange start must be finite",
  ])
}

///|
test "arange refuses a non-finite end instead of returning an empty range" {
  let got = []
  for end in [0.0 / 0.0, 1.0 / 0.0] {
    got.push(
      try {
        ignore(arange(0.0, end))
        ""
      } catch {
        e => e.to_str()
      },
    )
  }
  assert_eq(got, [
    "InvalidArgument: arange end must be finite",
    "InvalidArgument: arange end must be finite",
  ])
}

///|
test "arange refuses an infinite step, which the positive check lets through" {
  // `+inf > 0.0` 为真，所以「step 必须是正数」这条判据对它无效。
  let msg = try {
    ignore(arange(0.0, 3.0, step=1.0 / 0.0))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(msg, "InvalidArgument: arange step must be finite")
}

///|
test "finite bounds keep the behaviour they always had" {
  // 正常区间、空区间、负数起点都不受影响——这三个用例的存在是为了说明
  // 新判据只拦非有限值，没有顺手改掉别的语义。
  assert_eq(arange(0.0, 3.0).data, [0.0, 1.0, 2.0])
  assert_eq(arange(0.0, 0.0).shape, [0])
  assert_eq(arange(-2.0, 0.0).data, [-2.0, -1.0])
  // 空区间仍是合法答案：`end < start` 得到 0 个元素，不报错。
  assert_eq(arange(3.0, 0.0).shape, [0])
}
