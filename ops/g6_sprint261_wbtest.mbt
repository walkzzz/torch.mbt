///|
/// S261: `nonzero` / `argwhere` / `index_select` —— 下游清单 N-G6 的三个算子。
///
/// 下游的诉求不是「再给一个能数数的函数」，而是「把 MoE 路由里那圈手扫换掉」：
/// `[n, e]` 掩码 → 每个专家的行号 → 按行取子批。这条链要的是**坐标**（不是扁平
/// 偏移）和**按任意轴取片**（不是只取首轴），三个函数分别覆盖一段。
test "nonzero reports coordinates of the I32 kind, row-major" {
  // [2, 3] 掩码，非零在 (0,1) 与 (1,1)。
  let mask = @tensor.Tensor::from_data([0.0, 1.0, 0.0, 0.0, 1.0, 0.0], [2, 3])
  let coords = nonzero(mask)
  // 形状是 [count, rank]：多出来的那一列是它与 `nonzero_indices` 的分工所在。
  assert_eq(coords.shape, [2, 2])
  assert_true(coords.dtype == @core.I32)
  assert_eq(coords.data, [0.0, 1.0, 1.0, 1.0])
  // 全零掩码给出 [0, rank]，不是空张量也不是 `[0]`：形状本身要能继续参与运算。
  let empty = @tensor.Tensor::from_data([0.0, 0.0, 0.0, 0.0], [2, 2])
  let none = nonzero(empty)
  assert_eq(none.shape, [0, 2])
  assert_eq(none.numel(), 0)
  // 标量没有坐标可报 —— 拒，而不是回一个没人能用的空表。
  let msg = try {
    ignore(nonzero(@tensor.Tensor::from_data([1.0], [])))
    ""
  } catch {
    @core.InvalidArgument(e) => e
    _ => "unexpected"
  }
  assert_eq(msg, "nonzero needs at least one axis")
}

///|
test "nonzero counts NaN as non-zero and -0.0 as zero" {
  // `NaN != 0.0` 为真、`-0.0 == 0.0` 为真 —— 这正是 `torch.nonzero` 的判据，
  // 也是「非零」这个名字唯一能自洽的解释：问的是「是不是零」，不是「位是不是干净」。
  let t = @tensor.Tensor::from_data([0.0 / 0.0, -0.0, 1.0], [3])
  let coords = nonzero(t)
  assert_eq(coords.shape, [2, 1])
  assert_eq(coords.data, [0.0, 2.0])
}

///|
test "nonzero reads logical coordinates out of a permuted view" {
  // 本仓的 permute 走 strides，`t.data` 仍是底层顺序。若按扁平位置报告坐标，
  // 转置后的掩码会给出「行」和「列」互换的答案 —— 数对了，位置全错。
  let base = @tensor.Tensor::from_data([1.0, 0.0, 0.0, 1.0], [2, 2])
  let flipped = permute(base, [1, 0])
  let coords = nonzero(flipped)
  // 单位阵转置仍是单位阵：非零落在 (0,0) 与 (1,1)。
  assert_eq(coords.shape, [2, 2])
  assert_eq(coords.data, [0.0, 0.0, 1.0, 1.0])
}

///|
test "nonzero_indices returns the ascending positions a 1-D mask holds" {
  let mask = @tensor.Tensor::from_data([0.0, 1.0, 1.0, 0.0, 1.0], [5])
  assert_eq(nonzero_indices(mask), [1, 2, 4])
  assert_eq(nonzero_indices(@tensor.Tensor::from_data([0.0, 0.0], [2])), [])
  // 二维不给「顺手扁平化」的答案：报出来的 rank 是调用方传进去的那个。
  let msg = try {
    ignore(nonzero_indices(@tensor.Tensor::from_data([1.0, 0.0], [1, 2])))
    ""
  } catch {
    @core.InvalidArgument(e) => e
    _ => "unexpected"
  }
  assert_eq(
    msg, "nonzero_indices needs a 1-D tensor or a [n, 1] column, got rank 2 with last axis 2",
  )
  // `[n, 1]` 这一列是从 `[n, e]` 掩码里取一个专家列时 `narrow` 的真实形状，
  // 它的非零就是行号本身 —— 拒掉它就等于让调用方无路可走（本仓没有 squeeze）。
  let column = narrow(
    @tensor.Tensor::from_data([1.0, 0.0, 1.0, 1.0, 0.0, 1.0], [3, 2]),
    1,
    0,
    1,
  )
  assert_eq(column.shape, [3, 1])
  assert_eq(nonzero_indices(column), [0, 1])
}

///|
test "argwhere is nonzero under a second name, not a second rule" {
  let t = @tensor.Tensor::from_data([0.0, 2.0, 3.0, 0.0, 0.0, 4.0], [3, 2])
  let a = nonzero(t)
  let b = argwhere(t)
  assert_eq(a.shape, b.shape)
  assert_true(b.dtype == @core.I32)
  for i in 0..<a.numel() {
    assert_eq(a.data[i], b.data[i])
  }
  assert_eq(b.data, [0.0, 1.0, 1.0, 0.0, 2.0, 1.0])
}

///|
test "index_select takes slices on any axis and keeps the rest whole" {
  // [2, 3]：按列取 [2, 0]。
  let x = @tensor.Tensor::from_data([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3])
  let cols = index_select(x, 1, [2, 0])
  assert_eq(cols.shape, [2, 2])
  assert_eq(cols.data, [3.0, 1.0, 6.0, 4.0])
  // 首轴取行，这个方向 `take_rows` 也有；两条路必须给出同一份数据。
  assert_eq(index_select(x, 0, [1]).data, take_rows(x, [1]).data)
  // 负索引按轴长解析：-1 是最后一片，且与正写法逐位相同。
  let neg = index_select(x, 0, [-1, 0])
  assert_eq(neg.shape, [2, 3])
  assert_eq(neg.data, [4.0, 5.0, 6.0, 1.0, 2.0, 3.0])
  assert_eq(neg.data, index_select(x, 0, [1, 0]).data)
  // 空索引给出长度 0 的轴，而不是异常。
  assert_eq(index_select(x, 1, []).shape, [2, 0])
}

///|
test "index_select accumulates the gradient of a repeated slice" {
  let x = @tensor.Tensor::from_data(
    [1.0, 2.0, 3.0, 4.0],
    [2, 2],
    requires_grad=true,
  )
  // 同一行取两次：梯度必须累加两次，否则下游的「同一专家被多路选中」就少算一半。
  let y = index_select(x, 0, [0, 0])
  assert_eq(y.data, [1.0, 2.0, 1.0, 2.0])
  y.backward_with(@tensor.ones([2, 2]))
  match x.grad {
    Some(g) => assert_eq(g, [2.0, 2.0, 0.0, 0.0])
    None => assert_true(false)
  }
}

///|
test "index_select quotes the index the caller wrote, not the resolved one" {
  let x = @tensor.Tensor::from_data([1.0, 2.0], [1, 2])
  let msg = try {
    ignore(index_select(x, 1, [2]))
    ""
  } catch {
    @core.IndexOutOfBounds(e) => e
    _ => "unexpected"
  }
  assert_eq(msg, "index_select index 2 outside [0, 2) on axis 1")
  // -3 解析后落在 -1：报的是 -3。报 -1 会让人去找一个自己没写过的数。
  let msg2 = try {
    ignore(index_select(x, 1, [-3]))
    ""
  } catch {
    @core.IndexOutOfBounds(e) => e
    _ => "unexpected"
  }
  assert_eq(msg2, "index_select index -3 outside [0, 2) on axis 1")
  let msg3 = try {
    ignore(index_select(x, 3, [0]))
    ""
  } catch {
    @core.InvalidArgument(e) => e
    _ => "unexpected"
  }
  assert_eq(msg3, "dimension 3 out of range for rank 2")
}

///|
test "the downstream routing chain matches the hand scan it replaces" {
  // 清单 §3 的验收形态：[n, e] 掩码 → 每专家行号 → 按行取子批。
  // 这里用 4 行 3 专家，手扫结果写死成期望 —— 两边逐位相同才算「能替换」。
  let mask = @tensor.Tensor::from_data(
    [1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0],
    [4, 3],
  )
  let rows = @tensor.Tensor::from_data([10.0, 20.0, 30.0, 40.0], [4, 1])
  let expected : Array[Array[Int32]] = [[0, 2], [1, 2], [0, 2, 3]]
  for e in 0..<3 {
    let column = narrow(mask, 1, e, 1)
    let ids = nonzero_indices(column)
    assert_eq(ids, expected[e])
    // 取出来的子批逐位等于按手扫下标取值。
    let batch = index_select(rows, 0, ids)
    assert_eq(batch.shape, [ids.length(), 1])
    for k in 0..<ids.length() {
      assert_eq(batch.data[k], rows.data[ids[k]])
    }
  }
}
