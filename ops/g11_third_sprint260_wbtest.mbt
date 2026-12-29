///|
/// S260: G11 剩余四个算子 —— `maximum` / `minimum` / `cumsum` / `one_hot`。
///
/// 四条都来自外部复验清单 §5 的第 ② 项。它们共同的坑不在「算得对不对」，而在
/// **并列与边界怎么说**：最大值的梯度在 `a == b` 处归谁、`cumsum` 的反向是不是
/// 又一遍前缀和、`one_hot` 的浮点下标该不该截断。每条判据都钉在这些点上。
test "maximum broadcasts and splits a tie" {
  let a = @tensor.Tensor::from_data([1.0, 3.0], [2, 1], requires_grad=true)
  let b = @tensor.Tensor::from_data([1.0, 2.0, 3.0], [1, 3], requires_grad=true)
  let out = maximum(a, b)
  // [2,1] × [1,3] → [2,3]：广播规则本身就在这条里。
  assert_eq(out.shape, [2, 3])
  assert_eq(out.data, [1.0, 2.0, 3.0, 3.0, 3.0, 3.0])
  out.backward_with(@tensor.ones([2, 3]))
  // `a` 收到广播累加后的份额：第 0 行唯一那格是平局（0.5）；第 1 行 `a = 3` 对
  // `1` / `2` 各赢一次（1.0 + 1.0）、对 `3` 平一局（0.5），合计 2.5。
  match a.grad {
    Some(g) => assert_eq(g, [0.5, 2.5])
    None => assert_true(false)
  }
  match b.grad {
    Some(g) => assert_eq(g, [0.5, 1.0, 1.5])
    None => assert_true(false)
  }
  // 与算术同一条守卫：布尔掩码不是数，消息带调用名（`maximum` 而不是 `arithmetic`）。
  let bool_msg = try {
    ignore(
      maximum(
        @tensor.Tensor::from_data([1.0, 0.0], [2], dtype=@core.BOOL),
        @tensor.Tensor::from_data([1.0, 0.0], [2]),
      ),
    )
    "no error"
  } catch {
    @core.InvalidArgument(e) => e
    _ => "wrong error kind"
  }
  assert_eq(
    bool_msg, "maximum on a bool tensor is not defined: bool is a mask, not a number; convert it with to_dtype(f32) first",
  )
}

///|
test "minimum propagates NaN instead of dropping it" {
  let a = @tensor.Tensor::from_data([3.0, -1.0], [2])
  let b = @tensor.Tensor::from_data([1.0, 5.0], [2])
  assert_eq(minimum(a, b).data, [1.0, -1.0])
  // `NaN` 在四个方向上比较都为假。若实现写成「谁小取谁」而不特判，
  // `minimum(NaN, 2.0)` 会给出 `2.0`——一个有限答案盖住了 NaN。
  let left_nan = @tensor.Tensor::from_data([0.0 / 0.0, 1.0], [2])
  let right_nan = @tensor.Tensor::from_data([2.0, 0.0 / 0.0], [2])
  let out = minimum(left_nan, right_nan)
  assert_true(out.data[0] != out.data[0])
  assert_true(out.data[1] != out.data[1])
}

///|
test "cumsum runs along either axis and its gradient is a suffix sum" {
  let x = @tensor.Tensor::from_data(
    [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
    [2, 3],
    requires_grad=true,
  )
  let rows = cumsum(x)
  assert_eq(rows.data, [1.0, 3.0, 6.0, 4.0, 9.0, 15.0])
  assert_eq(cumsum(x, dim=0).data, [1.0, 2.0, 3.0, 5.0, 7.0, 9.0])
  // 反向是**后缀和**：位置 i 的输入进了所有 j >= i 的输出。写成再一遍前缀和
  // 会给出 [1,2,3] / [1,2,3] 这类对称错值，而它在等长行上恰好「看着合理」。
  rows.backward_with(@tensor.ones([2, 3]))
  match x.grad {
    Some(g) => assert_eq(g, [3.0, 2.0, 1.0, 3.0, 2.0, 1.0])
    None => assert_true(false)
  }
}

///|
test "cumsum refuses an axis that the rank does not have" {
  let x = @tensor.Tensor::from_data([1.0, 2.0], [2])
  let msg = try {
    ignore(cumsum(x, dim=2))
    "no error"
  } catch {
    @core.InvalidArgument(e) => e
    _ => "wrong error kind"
  }
  assert_eq(msg, "dimension 2 out of range for rank 1")
}

///|
test "one_hot lays classes on the last axis and refuses float indices" {
  let ids = @tensor.Tensor::from_data([0.0, 2.0], [2], dtype=@core.I32)
  let hot = one_hot(ids, num_classes=3)
  assert_eq(hot.shape, [2, 3])
  assert_eq(hot.data, [1.0, 0.0, 0.0, 0.0, 0.0, 1.0])
  assert_true(hot.dtype == @core.F32)
  // 偏移写错的唯一可观测点：`i * num_classes + cls` 与 `i + cls * n` 在
  // `num_classes == n` 或小下标上会撞出同一个位置（实测：`[0,2]/3` 与 `[1,0]/2`
  // 两组都撞，M10 因此先是活的）。这一组 `[2,1]/4` 两者给出不同的位置。
  let wide = one_hot(
    @tensor.Tensor::from_data([2.0, 1.0], [2], dtype=@core.I32),
    num_classes=4,
  )
  assert_eq(wide.shape, [2, 4])
  assert_eq(wide.data, [0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0])
  // rank-2 下标：类别轴追加在最后，前缀形状原样保留。
  let grid = @tensor.Tensor::from_data(
    [1.0, 0.0, 1.0, 1.0],
    [2, 2],
    dtype=@core.I64,
  )
  assert_eq(one_hot(grid, num_classes=2).shape, [2, 2, 2])
  // 小数下标只有浮点 dtype 这一条路：`from_data(..., dtype=I32)` 在构造期就截断
  // （`0.5` 落成 `0.0`），所以整性守卫写在 `one_hot` 里永远不亮——实测确认后删掉，
  // 改成这条断言：小数在下标张量里「已经是整数」，入口要拦的只有浮点 dtype。
  let truncated = one_hot(
    @tensor.Tensor::from_data([0.5], [1], dtype=@core.I32),
    num_classes=3,
  )
  assert_eq(truncated.data, [1.0, 0.0, 0.0])
  // 越界在转换之前判，`inf` 与 `-1` 都不会被 `to_int` 饱和掉。
  let outside = try {
    ignore(
      one_hot(
        @tensor.Tensor::from_data([3.0], [1], dtype=@core.I32),
        num_classes=3,
      ),
    )
    "no error"
  } catch {
    @core.IndexOutOfBounds(e) => e
    _ => "wrong error kind"
  }
  assert_eq(outside, "one_hot index 3 outside [0, 3)")
  // 浮点 dtype 的下标整张拒绝：读整数为类别正是 `gather` / `embedding` 已经拒过的事。
  let float_ids = try {
    ignore(one_hot(@tensor.Tensor::from_data([1.0], [1]), num_classes=3))
    "no error"
  } catch {
    @core.DTypeMismatch(e) => e
    _ => "wrong error kind"
  }
  assert_eq(float_ids, "one_hot needs an integer index tensor, got f32")
  // `num_classes` 为零会得到一条没有类别的类别轴，不如在入口拒。
  let empty = try {
    ignore(one_hot(ids, num_classes=0))
    "no error"
  } catch {
    @core.InvalidArgument(e) => e
    _ => "wrong error kind"
  }
  assert_eq(empty, "one_hot needs a positive num_classes, got 0")
}
