///|
/// Two tensors with the same flattening are the same bytes (float compare is
/// enough here: both sides came out of the same generator).
fn s198_same(
  a : @tensor.Tensor,
  b : @tensor.Tensor,
) -> Bool raise @core.TorchError {
  if a.numel() != b.numel() {
    return false
  }
  let fa = a.reshape([a.numel()])
  let fb = b.reshape([b.numel()])
  let mut i = 0
  while i < fa.numel() {
    if fa.get1(i) != fb.get1(i) {
      return false
    }
    i = i + 1
  }
  true
}

///|
/// S198 — 派生种子的边界：`seed + 1` 在 `Int32::max` 回绕成负数，bias 落进
/// 「不复现」哨兵，于是 `Linear(seed=Int32::max)` 的 bias 与任意默认 Linear 的 bias
/// 逐位相同（修前实测 `bias_same = true`、`weight_same = false`）。
test "S198 bias_seed_of keeps the derivation inside the range" {
  // 哨兵：任何负种子都不复现，派生也承这个约定。
  assert_eq(bias_seed_of(-1), -1)
  assert_eq(bias_seed_of(-5), -1)
  // 常规路径：相邻但不相同。
  assert_eq(bias_seed_of(0), 1)
  assert_eq(bias_seed_of(41), 42)
  // 顶端：不再回绕成负数，也不再等于哨兵。
  assert_eq(bias_seed_of(2147483646), 2147483647)
  assert_eq(bias_seed_of(2147483647), 0)
  // 派生结果对任何非负输入都不是负数——这条是上面那条缺陷的抽象形式。
  for s in [0, 1, 7, 100000000, 2147483646, 2147483647] {
    assert_true(bias_seed_of(s) >= 0)
  }
}

///|
/// S198 — 同一个缺陷在层次上的表现，以及「修好之后复现性没有丢」。
test "S198 Linear and Conv2d bias no longer alias the unseeded stream at Int32::max" {
  // Linear
  let top = Linear::new(2, 3, seed=2147483647)
  let dflt = Linear::new(2, 3)
  let top_b = match top.bias {
    Some(b) => b
    None => abort("S198: Linear(2, 3) must have a bias")
  }
  let dflt_b = match dflt.bias {
    Some(b) => b
    None => abort("S198: Linear(2, 3) must have a bias")
  }
  assert_false(s198_same(top_b, dflt_b))
  // weight 一直是对的，钉住它，免得把上面那条「过」误读成整体没问题。
  assert_false(s198_same(top.weight, dflt.weight))
  // 相邻种子不能给同一组 bias（派生撞车）。
  let prev = Linear::new(2, 3, seed=2147483646)
  let prev_b = match prev.bias {
    Some(b) => b
    None => abort("S198: Linear(2, 3) must have a bias")
  }
  assert_false(s198_same(top_b, prev_b))
  // 复现：同一 seed 两次构造逐位相同。
  let again = Linear::new(2, 3, seed=2147483647)
  let again_b = match again.bias {
    Some(b) => b
    None => abort("S198: Linear(2, 3) must have a bias")
  }
  assert_true(s198_same(top_b, again_b))
  assert_true(s198_same(top.weight, again.weight))

  // Conv2d 走的是同一段派生，同一条边界。
  let ctop = Conv2d::new(1, 2, 3, seed=2147483647)
  let cdflt = Conv2d::new(1, 2, 3)
  let ctop_b = match ctop.bias {
    Some(b) => b
    None => abort("S198: Conv2d(1, 2, 3) must have a bias")
  }
  let cdflt_b = match cdflt.bias {
    Some(b) => b
    None => abort("S198: Conv2d(1, 2, 3) must have a bias")
  }
  assert_false(s198_same(ctop_b, cdflt_b))
}
