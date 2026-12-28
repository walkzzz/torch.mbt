///|
/// S228: `l2_distance` 只在一边是零向量时被验过。
///
/// 全仓库唯一的值断言（`tensor/device_move_sprint36_wbtest.mbt:98`）是
/// `a = [0, 0]` 对 `b = [3, 4]`，期望 `5.0`。零向量的坐标差是 `0 - 3 = -3`，
/// 而 `0 + 3 = 3`，平方之后一模一样 —— 所以 `self.data[i] - other.data[i]`
/// 里那个减号改成加号，`5.0` 照样过。
///
/// 这一条把三件事一起钉住：
///
/// - **两边都非零**（坐标差与坐标和不同）；
/// - **自身距离是 0**（改成加号会变成 `2·||x||`）；
/// - **对称**（`a→b` 与 `b→a` 同值，把「只对一边取反」的写法也挡住）。

///|
test "l2_distance subtracts two non-zero tensors, is zero to itself, and is symmetric" {
  let a = Tensor::from_data([1.0, 2.0, 3.0], [3])
  let b = Tensor::from_data([3.0, 6.0, 3.0], [3])
  // 坐标差 (-2, -4, 0) -> sqrt(4 + 16) = sqrt(20)。
  let want = 20.0.sqrt()
  assert_true(
    (a.l2_distance(b) - want).abs() < 1.0e-12,
    msg="a.l2_distance(b) = \{a.l2_distance(b)}, want \{want}",
  )
  assert_true(
    (b.l2_distance(a) - want).abs() < 1.0e-12,
    msg="b.l2_distance(a) = \{b.l2_distance(a)}, want \{want}",
  )
  // 自身距离必须是 0：若差写成了和，这里会是 2·||a|| = 2·sqrt(14)。
  assert_true(
    a.l2_distance(a) == 0.0,
    msg="a.l2_distance(a) = \{a.l2_distance(a)}, want 0",
  )
  // 只差一个坐标时距离就是那个坐标的差，与方向无关。
  let shifted = Tensor::from_data([1.0, 2.0, 4.0], [3])
  assert_true(
    (a.l2_distance(shifted) - 1.0).abs() < 1.0e-12,
    msg="a.l2_distance(shifted) = \{a.l2_distance(shifted)}, want 1",
  )
  assert_true(
    (shifted.l2_distance(a) - 1.0).abs() < 1.0e-12,
    msg="shifted.l2_distance(a) = \{shifted.l2_distance(a)}, want 1",
  )
}
