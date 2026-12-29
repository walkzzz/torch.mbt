///|
/// S247 / G11 前半：`where_` / `*_like` / `masked_select` / `sort` / `argsort` /
/// `chunk` / `split`，以及"掩码可以是 BOOL"这条边界。
///
/// 清单（`mtorch-缺口总清单-0.1.397.md` G11）把它们列成"逼着写绕路代码"，
/// 绕路的那一步通常会把图断掉：掩码乘法、逐列 topk 的转置、手写的批次切片。
///
/// 用例按"坏了之后多难发现"排：
///
/// 1. `sort` 的反向必须落到**记录下来的位置**上（重排一次 buffer 可能已被改）；
/// 2. `where_` 的梯度只跟着条件走（条件不可导，未选中的那侧不该有梯度）；
/// 3. `masked_select` 的反向只回到选中的位置，其余恰为 0；
/// 4. `chunk` / `split` 的切分不丢尾巴（少切一段 = 最后一个 batch 永远不训练）；
/// 5. `*_like` 继承 dtype/device 但不继承历史；
/// 6. BOOL 掩码不再报 `f32 vs bool`。

///|
test "s247 sort orders each line and records the source positions" {
  let t = @tensor.Tensor::from_data([3.0, 1.0, 2.0, 9.0, 8.0, 7.0], [2, 3])
  let r = sort(t)
  assert_eq(r.values.data, [1.0, 2.0, 3.0, 7.0, 8.0, 9.0])
  assert_eq(r.indices, [1, 2, 0, 2, 1, 0])
  let d = sort(t, descending=true)
  assert_eq(d.values.data, [3.0, 2.0, 1.0, 9.0, 8.0, 7.0])
  assert_eq(d.indices, [0, 2, 1, 0, 1, 2])
}

///|
test "s247 sort honours a non-last dim" {
  // Columns: [3, 9] and [1, 8] and [2, 7]; sorting along dim 0 reorders the rows.
  let t = @tensor.Tensor::from_data([3.0, 1.0, 2.0, 9.0, 8.0, 7.0], [2, 3])
  let r = sort(t, dim=0)
  assert_eq(r.values.data, [3.0, 1.0, 2.0, 9.0, 8.0, 7.0])
  // Now make the second row smaller so the swap is visible.
  let u = @tensor.Tensor::from_data([9.0, 8.0, 7.0, 3.0, 1.0, 2.0], [2, 3])
  let ru = sort(u, dim=0)
  assert_eq(ru.values.data, [3.0, 1.0, 2.0, 9.0, 8.0, 7.0])
  assert_eq(ru.indices, [1, 1, 1, 0, 0, 0])
}

///|
test "s247 sort's gradient lands on the positions it recorded" {
  let t = @tensor.Tensor::from_data([3.0, 1.0, 2.0], [3], requires_grad=true)
  let r = sort(t)
  // Sorted to [1(i1), 2(i2), 3(i0)]; a seed of [10, 20, 30] must land reversed.
  r.values.backward_with(@tensor.Tensor::from_data([10.0, 20.0, 30.0], [3]))
  let g = t.grad.unwrap()
  assert_eq(g[0], 30.0)
  assert_eq(g[1], 10.0)
  assert_eq(g[2], 20.0)
}

///|
test "s247 sort treats NaN as the largest value, stably" {
  let t = @tensor.Tensor::from_data([1.0, 0.0 / 0.0, 2.0], [3])
  let up = sort(t)
  assert_true(up.values.data[2] != up.values.data[2])
  assert_eq(up.indices, [0, 2, 1])
  let down = sort(t, descending=true)
  assert_true(down.values.data[0] != down.values.data[0])
  assert_eq(down.indices, [1, 2, 0])
}

///|
test "s247 argsort returns integer positions with the same order" {
  let t = @tensor.Tensor::from_data([3.0, 1.0, 2.0], [3])
  let idx = argsort(t)
  assert_eq(idx.data, [1.0, 2.0, 0.0])
  assert_true(idx.dtype == @core.I32)
  // The indices must actually index: gather through them reproduces the sort.
  let sorted = @tensor.Tensor::from_data([1.0, 2.0, 3.0], [3])
  for j in 0..<3 {
    assert_eq(t.data[idx.data[j].to_int()], sorted.data[j])
  }
}

///|
test "s247 where_ picks per element and follows the condition in backward" {
  let cond = @tensor.Tensor::from_data([1.0, 0.0, 1.0], [3], dtype=@core.BOOL)
  let a = @tensor.Tensor::from_data([1.0, 2.0, 3.0], [3], requires_grad=true)
  let b = @tensor.Tensor::from_data([10.0, 20.0, 30.0], [3], requires_grad=true)
  let out = where_(cond, a, b)
  assert_eq(out.data, [1.0, 20.0, 3.0])
  out.backward_with(@tensor.Tensor::from_data([1.0, 1.0, 1.0], [3]))
  let ga = a.grad.unwrap()
  let gb = b.grad.unwrap()
  // Only the positions the condition took from each side carry a gradient.
  assert_eq(ga, [1.0, 0.0, 1.0])
  assert_eq(gb, [0.0, 1.0, 0.0])
}

///|
test "s247 where_ broadcasts and accepts a BOOL condition against f32 data" {
  let cond = @tensor.Tensor::from_data([1.0, 0.0], [2, 1], dtype=@core.BOOL)
  let a = @tensor.Tensor::from_data([1.0, 1.0, 1.0, 1.0], [2, 2])
  let b = @tensor.Tensor::from_data([0.0, 0.0, 0.0, 0.0], [2, 2])
  let out = where_(cond, a, b)
  assert_eq(out.shape, [2, 2])
  assert_eq(out.data, [1.0, 1.0, 0.0, 0.0])
}

///|
test "s247 masked_fill accepts a BOOL mask instead of demanding f32" {
  let scores = @tensor.Tensor::from_data(
    [1.0, 2.0, 3.0, 4.0],
    [2, 2],
    requires_grad=true,
  )
  let mask = @tensor.Tensor::from_data(
    [1.0, 0.0, 0.0, 0.0],
    [2, 2],
    dtype=@core.BOOL,
  )
  let out = masked_fill(scores, mask, value=-1.0)
  assert_eq(out.data, [-1.0, 2.0, 3.0, 4.0])
  out.backward_with(@tensor.Tensor::from_data([1.0, 1.0, 1.0, 1.0], [2, 2]))
  // The filled position is detached; the rest keeps its gradient.
  assert_eq(scores.grad.unwrap(), [0.0, 1.0, 1.0, 1.0])
}

///|
test "s247 masked_select returns the selected entries in row-major order" {
  let t = @tensor.Tensor::from_data(
    [1.0, 2.0, 3.0, 4.0],
    [2, 2],
    requires_grad=true,
  )
  let mask = @tensor.Tensor::from_data(
    [0.0, 1.0, 0.0, 1.0],
    [2, 2],
    dtype=@core.BOOL,
  )
  let picked = masked_select(t, mask)
  assert_eq(picked.shape, [2])
  assert_eq(picked.data, [2.0, 4.0])
  picked.backward_with(@tensor.Tensor::from_data([1.0, 1.0], [2]))
  // Only the picked positions receive gradient; the others are exactly 0.
  assert_eq(t.grad.unwrap(), [0.0, 1.0, 0.0, 1.0])
}

///|
test "s247 zeros_like and ones_like copy dtype and device but not history" {
  let t = @tensor.Tensor::from_data(
    [1.0, 2.0, 3.0],
    [3],
    dtype=@core.F64,
    requires_grad=true,
  )
  let z = zeros_like(t)
  let o = ones_like(t)
  assert_eq(z.data, [0.0, 0.0, 0.0])
  assert_eq(o.data, [1.0, 1.0, 1.0])
  assert_eq(z.shape, [3])
  assert_true(z.dtype == @core.F64)
  assert_true(!z.requires_grad)
  assert_true(!o.requires_grad)
  let f = full_like(t, fill_value=7.0)
  assert_eq(f.data, [7.0, 7.0, 7.0])
}

///|
test "s247 chunk keeps every element, including the odd tail" {
  let t = @tensor.Tensor::from_data(
    [0.0, 1.0, 2.0, 3.0, 4.0],
    [5],
    requires_grad=true,
  )
  let pieces = chunk(t, 2)
  assert_eq(pieces.length(), 2)
  assert_eq(pieces[0].shape, [3])
  assert_eq(pieces[1].shape, [2])
  // No element may be dropped: the concatenation of sizes equals the axis.
  assert_eq(pieces[0].shape[0] + pieces[1].shape[0], 5)
  assert_eq(pieces[0].data, [0.0, 1.0, 2.0])
  assert_eq(pieces[1].data, [3.0, 4.0])
  // Each piece routes its gradient to its own window.
  pieces[1].backward_with(@tensor.Tensor::from_data([1.0, 1.0], [2]))
  assert_eq(t.grad.unwrap(), [0.0, 0.0, 0.0, 1.0, 1.0])
}

///|
test "s247 split cuts exact sizes along a chosen axis" {
  let t = @tensor.Tensor::from_data(
    [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
    [2, 3],
    requires_grad=true,
  )
  let cols = split(t, [1, 2], dim=1)
  assert_eq(cols.length(), 2)
  assert_eq(cols[0].shape, [2, 1])
  assert_eq(cols[0].data, [1.0, 4.0])
  assert_eq(cols[1].data, [2.0, 3.0, 5.0, 6.0])
}

///|
test "s247 split refuses sizes that do not add up" {
  let t = @tensor.Tensor::from_data([1.0, 2.0, 3.0], [3])
  let err = try {
    ignore(split(t, [1, 1]))
    ""
  } catch {
    @core.InvalidArgument(m) => m
    other => "unexpected: \{other.to_string()}"
  }
  assert_true(err.contains("split sizes sum to 2 but the axis is 3"))
}

///|
test "s247 chunk refuses a non-positive count and an out-of-range dim" {
  let t = @tensor.Tensor::from_data([1.0, 2.0], [2])
  let e1 = try {
    ignore(chunk(t, 0))
    ""
  } catch {
    @core.InvalidArgument(m) => m
    other => "unexpected: \{other.to_string()}"
  }
  assert_true(e1.contains("chunk count 0 must be positive"))
  let e2 = try {
    ignore(sort(t, dim=5))
    ""
  } catch {
    @core.InvalidArgument(m) => m
    other => "unexpected: \{other.to_string()}"
  }
  assert_true(e2.contains("dimension 5 out of range"))
}
