///|
/// S248 / G11 后半：`repeat` / `expand` / `topk(dim)`，以及非连续输入的布局。
///
/// 三件事在清单（`mtorch-缺口总清单-0.1.397.md` G11）里各占一条，但它们的失败
/// 方式是同一类：
///
/// 1. `topk` 没有 `dim` 时的绕法是"转置 + topk + 转置"，而转置过的张量是**非连续**
///    的。`sort` 的第一版把结果按**输入**的 stride 写进输出，于是转置进来的数据
///    数值对、布局错 —— 这条在写 `repeat` 时被顺手发现，用例留在第 6 条；
/// 2. `repeat` 是平铺，每一份拷贝都要分到梯度；用 `expand` 的求和反向会丢掉
///    `repeats - 1` 份；
/// 3. `expand` 是拉伸，整条被拉宽的轴上所有梯度都要加回那一个元素。

///|
test "s248 repeat tiles along each axis" {
  let t = @tensor.Tensor::from_data([1.0, 2.0], [2])
  let r = repeat(t, [2, 3])
  assert_eq(r.shape, [2, 6])
  assert_eq(r.data, [1.0, 2.0, 1.0, 2.0, 1.0, 2.0, 1.0, 2.0, 1.0, 2.0, 1.0, 2.0])
}

///|
test "s248 repeat gives every copy its share of the gradient" {
  let t = @tensor.Tensor::from_data([1.0, 2.0], [2], requires_grad=true)
  let r = repeat(t, [3])
  r.backward_with(
    @tensor.Tensor::from_data([1.0, 10.0, 100.0, 2.0, 20.0, 200.0], [6]),
  )
  // Each source element is read three times, so all three shares add up.
  assert_eq(t.grad.unwrap(), [121.0, 212.0])
}

///|
test "s248 expand widens a size-1 axis without tiling" {
  let t = @tensor.Tensor::from_data([1.0, 2.0, 3.0], [1, 3], requires_grad=true)
  let e = expand(t, [4, 3])
  assert_eq(e.shape, [4, 3])
  assert_eq(e.data, [1.0, 2.0, 3.0, 1.0, 2.0, 3.0, 1.0, 2.0, 3.0, 1.0, 2.0, 3.0])
  e.backward_with(
    @tensor.Tensor::from_data(
      [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
      [4, 3],
    ),
  )
  // The whole widened axis sums back into the single row.
  assert_eq(t.grad.unwrap(), [4.0, 4.0, 4.0])
}

///|
test "s248 expand accepts -1 as keep-this-axis" {
  let t = @tensor.Tensor::from_data([1.0, 2.0], [1, 2])
  let e = expand(t, [-1, 2])
  assert_eq(e.shape, [1, 2])
  assert_eq(e.data, [1.0, 2.0])
}

///|
test "s248 expand refuses to widen an axis that is not 1" {
  let t = @tensor.Tensor::from_data([1.0, 2.0], [2])
  let err = try {
    ignore(expand(t, [3]))
    ""
  } catch {
    @core.InvalidArgument(m) => m
    other => "unexpected: \{other.to_string()}"
  }
  assert_true(err.contains("expand cannot widen axis 0 from 2 to 3"))
}

///|
test "s248 repeat refuses fewer counts than the rank" {
  let t = @tensor.Tensor::from_data([1.0, 2.0], [1, 2])
  let err = try {
    ignore(repeat(t, [2]))
    ""
  } catch {
    @core.InvalidArgument(m) => m
    other => "unexpected: \{other.to_string()}"
  }
  assert_true(err.contains("repeat needs at least 2 counts, got 1"))
}

///|
test "s248 sort returns a contiguous result for a materialised transpose" {
  // Measured 2026-12-29: `Tensor::transpose` **copies**, so the transposed tensor
  // has shape [3, 2] and contiguous strides [2, 1] -- the view is [[1, 5], [4, 3],
  // [2, 6]]. Non-contiguous tensors cannot be built in 0.1.x at all, which is why
  // the `out_strides` split inside `sort` is defensive rather than a live fix, and
  // why the mutation that merges the two offsets kills nothing (S248 evidence).
  // What this test can honestly hold is the invariant: whatever comes in, the
  // result is contiguous and sorted along `dim`.
  let base = @tensor.Tensor::from_data([1.0, 4.0, 2.0, 5.0, 3.0, 6.0], [2, 3])
  let tr = base.transpose(0, 1)
  assert_eq(tr.shape, [3, 2])
  assert_true(tr.is_contiguous())
  let r = sort(tr, dim=1)
  assert_true(r.values.is_contiguous())
  assert_eq(r.values.data, [1.0, 5.0, 3.0, 4.0, 2.0, 6.0])
  // Sorting along the other axis proves the axis arithmetic, not just the copy.
  let r2 = sort(tr, dim=0)
  // Columns are [1, 4, 2] and [5, 3, 6]; ascending gives [1, 2, 4] and [3, 5, 6].
  assert_eq(r2.values.data, [1.0, 3.0, 2.0, 5.0, 4.0, 6.0])
  assert_eq(r2.indices, [0, 1, 2, 0, 1, 2])
}

///|
test "s248 topk takes a dim instead of forcing a transpose" {
  // Columns are [9, 1] and [8, 2] and [7, 3]; top-1 along dim 0 is the first row.
  let t = @tensor.Tensor::from_data([9.0, 8.0, 7.0, 1.0, 2.0, 3.0], [2, 3])
  let r = topk(t, 1, dim=0)
  assert_eq(r.values.shape, [1, 3])
  assert_eq(r.values.data, [9.0, 8.0, 7.0])
  assert_eq(r.indices, [0, 0, 0])
  // Smallest along the same axis comes from the other end.
  let small = topk(t, 1, dim=0, largest=false)
  assert_eq(small.values.data, [1.0, 2.0, 3.0])
  assert_eq(small.indices, [1, 1, 1])
}

///|
test "s248 topk's gradient still lands on the selected positions with a dim" {
  let t = @tensor.Tensor::from_data(
    [9.0, 8.0, 7.0, 1.0, 2.0, 3.0],
    [2, 3],
    requires_grad=true,
  )
  let r = topk(t, 1, dim=0)
  r.values.backward_with(@tensor.Tensor::from_data([1.0, 1.0, 1.0], [1, 3]))
  let g = t.grad.unwrap()
  // Row 0 was selected for all three columns; row 1 receives nothing.
  assert_eq(g, [1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
}

///|
test "s248 topk refuses k larger than the axis" {
  // `k == size + 1` is the off-by-one that a range check written as `k > size + 1`
  // lets through: it then asks for one more element than the line has. Measured
  // 2026-12-29: before this case existed, that mutation survived (D7, 0 kills).
  let t = @tensor.Tensor::from_data([1.0, 2.0, 3.0], [3])
  let err = try {
    ignore(topk(t, 4))
    ""
  } catch {
    @core.InvalidArgument(m) => m
    other => "unexpected: \{other.to_string()}"
  }
  assert_true(err.contains("topk k=4 out of range for size 3"))
}
