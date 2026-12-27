///|
/// S212: `cat` 的反向切片长度是 `trailing * shape[0]`，而在此之前所有 cat 反向用例
/// 都只用单行块（`[1, 2]`）——`trailing * 1` 与 `trailing / 1` 是同一个数，于是
/// 把 `chunk * t.shape[0]` 改成 `/` 全套仍绿。变异测试找到的正是这一处
/// （`tensor/view.mbt` 第 277 行 `*`→`/` 存活）。
///
/// 这一版补的是行数不为 1 的块，且两块行数不同（2 行与 1 行）：前者在 `/` 下算出
/// `2 / 2 = 1` 个元素、后者算出 `2 / 1 = 2` 个——只有行数不为 1 的块能把两个算子分开。
/// 权重逐元素不同，切片顺序错、长度错、漏一块都会落到具体数字上。
test "cat 的反向按块的行数切片，而不是按尾宽" {
  let a = @tensor.Tensor::from_data(
    [1.0, 2.0, 3.0, 4.0],
    [2, 2],
    requires_grad=true,
  )
  let b = @tensor.Tensor::from_data([5.0, 6.0], [1, 2], requires_grad=true)
  let joined = @tensor.cat([a, b])
  assert_eq(joined.shape, [3, 2])
  let weights = @tensor.Tensor::from_data(
    [10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
    [3, 2],
  )
  sum(mul(joined, weights)).backward()
  match (a.grad_tensor(), b.grad_tensor()) {
    (Some(ga), Some(gb)) => {
      assert_eq(ga.shape, [2, 2])
      assert_eq(ga.get2(0, 0), 10.0)
      assert_eq(ga.get2(0, 1), 20.0)
      assert_eq(ga.get2(1, 0), 30.0)
      assert_eq(ga.get2(1, 1), 40.0)
      assert_eq(gb.shape, [1, 2])
      assert_eq(gb.get2(0, 0), 50.0)
      assert_eq(gb.get2(0, 1), 60.0)
    }
    _ => assert_true(false)
  }
}
