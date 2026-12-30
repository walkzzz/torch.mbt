///|
/// S266: G11 的最后两块 —— `ops.conv1d` 与 `ops.group_norm`。
///
/// 两条入口都是「组合」而不是新内核，所以这里钉的不是循环边界，而是组合的
/// **缝合处**，那正是组合实现唯一会错的地方：
/// ① `conv1d` 的补边必须只落在 `L` 轴上。`conv2d` 的 `padding` 对 `H`/`W` 同时生效，
///    直接把 `padding` 透传会把唯一的行也撑开（`out_h = 2p + 1`），输出长度翻倍
///    而不是变长 `2p`。`padding = 2` 那条用例的 `[6]` 就是这一点的证据；
/// ② `conv1d` 的反向是 `pad`（纯裁剪）叠 `conv2d`，所以被补出来的位置**没有**
///    梯度 —— 用手算的 `[1,1,0,-1,-1]` 钉住，而不是只断言「梯度非空」；
/// ③ `group_norm` 的 `gamma`/`beta` 要摊成 `[1, C, 1, ...]` 才能落在通道轴上。
///    只按 `[C]` 广播在 rank 3 上会因为尾轴对齐而报形状错，但在 rank 2 上**会
///    悄悄算对** —— 所以给了 rank-3 的三组手算值；
/// ④ `G = 1` 且 rank 2 时 `group_norm` 与 `layer_norm` 是同一个算式。这条不是
///    「顺便比一比」，它是两条入口唯一的交叉判据：谁改了其中一边的 eps 位置或
///    方差口径，这里立刻红。
test "conv1d matches hand-computed 1-D cross-correlation" {
  let x = @tensor.Tensor::from_data([1.0, 2.0, 3.0, 4.0, 5.0], [1, 1, 5])
  let w = @tensor.Tensor::from_data([1.0, 0.0, -1.0], [1, 1, 3])
  // out[i] = x[i] - x[i + 2]
  let y = conv1d(x, w, None)
  assert_eq(y.shape, [1, 1, 3])
  assert_eq(y.data, [-2.0, -2.0, -2.0])
  // padding = 1: 补出来的位置是 0，长度变成 5。末位是 4（= 4 - 0），不是 -2：
  // 右边界只有一侧被补齐，这也说明补边落在 L 而没有落在 H。
  let p1 = conv1d(x, w, None, padding=1)
  assert_eq(p1.shape, [1, 1, 5])
  assert_eq(p1.data, [-2.0, -2.0, -2.0, -2.0, 4.0])
  // padding = 2 时长度是 7。若把 padding 透传给 conv2d，H 轴会被撑到 5，
  // 输出就是 `[1, 1, 5, 3]` 的 15 个元素 —— 形状先红。首元素是 -1 而不是 -2，
  // 因为最左边的窗口压着两个 0：p0 - p2 = 0 - 1。
  let p2 = conv1d(x, w, None, padding=2)
  assert_eq(p2.shape, [1, 1, 7])
  assert_eq(p2.data, [-1.0, -2.0, -2.0, -2.0, -2.0, 4.0, 5.0])
  // stride = 2: 步长在 L 上生效，长度 (5 - 3) / 2 + 1 = 2。
  let s2 = conv1d(x, w, None, stride=2)
  assert_eq(s2.shape, [1, 1, 2])
  assert_eq(s2.data, [-2.0, -2.0])
}

///|
test "conv1d sums channels and adds bias" {
  let x = @tensor.Tensor::from_data(
    [1.0, 2.0, 3.0, 4.0, 10.0, 20.0, 30.0, 40.0],
    [1, 2, 4],
  )
  // o = 0：c0 的核是 [1, 1]，c1 的核是 [0, 1]。
  let w = @tensor.Tensor::from_data([1.0, 1.0, 0.0, 1.0], [1, 2, 2])
  let b = @tensor.Tensor::from_data([0.5], [1])
  let y = conv1d(x, w, Some(b))
  assert_eq(y.shape, [1, 1, 3])
  assert_eq(y.data, [23.5, 35.5, 47.5])
}

///|
test "conv1d carries gradients to the kernel, the bias and the padded input" {
  let x = @tensor.Tensor::from_data(
    [1.0, 2.0, 3.0, 4.0, 5.0],
    [1, 1, 5],
    dtype=@core.F64,
    requires_grad=true,
  )
  let w = @tensor.Tensor::from_data(
    [1.0, 0.0, -1.0],
    [1, 1, 3],
    dtype=@core.F64,
    requires_grad=true,
  )
  let b = @tensor.Tensor::from_data(
    [0.0],
    [1],
    dtype=@core.F64,
    requires_grad=true,
  )
  let y = conv1d(x, w, Some(b))
  assert_eq(y.shape, [1, 1, 3])
  y.backward_with(@tensor.ones([1, 1, 3]))
  // dW[k] = Σ_i x[i + k]，dB = 输出元素数 = 3。
  match w.grad {
    Some(g) => assert_eq(g, [6.0, 9.0, 12.0])
    None => assert_true(false)
  }
  match b.grad {
    Some(g) => assert_eq(g, [3.0])
    None => assert_true(false)
  }
  // dX[j] = Σ_k w[k]（该位置落在窗口内的次数）。x0 只被 i=0,k=0 取到（w=1），
  // x2 拿到 w[2] 的 -1 与 w[0] 的 +1 相消，x4 只拿到 -1。
  match x.grad {
    Some(g) => assert_eq(g, [1.0, 1.0, 0.0, -1.0, -1.0])
    None => assert_true(false)
  }
}

///|
test "conv1d gives no gradient to the positions its padding invented" {
  let x = @tensor.Tensor::from_data(
    [1.0, 2.0, 3.0, 4.0, 5.0],
    [1, 1, 5],
    dtype=@core.F64,
    requires_grad=true,
  )
  let w = @tensor.Tensor::from_data(
    [1.0, 0.0, -1.0],
    [1, 1, 3],
    dtype=@core.F64,
    requires_grad=true,
  )
  let y = conv1d(x, w, None, padding=1)
  assert_eq(y.shape, [1, 1, 5])
  y.backward_with(@tensor.ones([1, 1, 5]))
  // 补出来的两个 0 参与了前向，但它们不是 `x` 的元素，`pad` 的反向把落到它们
  // 身上的梯度丢掉。手算：dP[q] = Σ_{i+k=q} w[k]（P 是补过的串），dX[j] = dP[j+1]。
  // 于是 dX = [1, 0, 0, 0, -1] —— 中间三个位置因为窗口只覆盖到一次 +1 和一次 -1
  // 而相消。若把 padding 当成「卷积自己处理」，这里的中间值会变成非零。
  match x.grad {
    Some(g) => assert_eq(g, [1.0, 0.0, 0.0, 0.0, -1.0])
    None => assert_true(false)
  }
  // 有 padding 时 dW 仍按补过的串求和：10、15、14。
  match w.grad {
    Some(g) => assert_eq(g, [10.0, 15.0, 14.0])
    None => assert_true(false)
  }
}

///|
test "conv1d refuses bad ranks, strides, paddings and oversized kernels" {
  let x = @tensor.Tensor::from_data([1.0, 2.0], [1, 1, 2])
  let w = @tensor.Tensor::from_data([1.0, 0.0, -1.0], [1, 1, 3])
  let flat = @tensor.Tensor::from_data([1.0, 2.0, 3.0], [3])
  let rank_msg = try {
    ignore(conv1d(flat, w, None))
    ""
  } catch {
    @core.InvalidArgument(m) => m
    _ => "unexpected"
  }
  assert_eq(rank_msg, "conv1d expects 3-D input and weight")
  let stride_msg = try {
    ignore(conv1d(x, w, None, stride=0))
    ""
  } catch {
    @core.InvalidArgument(m) => m
    _ => "unexpected"
  }
  assert_eq(stride_msg, "conv1d stride must be positive")
  let pad_msg = try {
    ignore(conv1d(x, w, None, padding=-1))
    ""
  } catch {
    @core.InvalidArgument(m) => m
    _ => "unexpected"
  }
  assert_eq(pad_msg, "conv1d padding must not be negative")
  // 核比补过的输入长：用自己的措辞报，不把 `conv2d` 的名字漏给调用方。
  let big = @tensor.Tensor::from_data([1.0, 1.0, 1.0, 1.0, 1.0], [1, 1, 5])
  let k_msg = try {
    ignore(conv1d(x, big, None, padding=1))
    ""
  } catch {
    @core.InvalidArgument(m) => m
    _ => "unexpected"
  }
  assert_eq(k_msg, "conv1d kernel larger than padded input")
  // 通道不一致走 ShapeMismatch，与 conv2d 同一个错误类。
  let c2 = @tensor.Tensor::from_data([1.0, 2.0, 3.0], [1, 3, 1])
  let ch_msg = try {
    ignore(conv1d(x, c2, None))
    ""
  } catch {
    @core.ShapeMismatch(m) => m
    _ => "unexpected"
  }
  assert_eq(ch_msg, "conv1d channel mismatch: 1 vs 3")
}

///|
test "group_norm normalizes inside each group, not across channels" {
  // [1, 4, 2] 两组：{c0, c1} = {1, 3, 2, 2}、{c2, c3} = {0, 4, 6, 6}。
  let x = @tensor.Tensor::from_data(
    [1.0, 3.0, 2.0, 2.0, 0.0, 4.0, 6.0, 6.0],
    [1, 4, 2],
    dtype=@core.F64,
  )
  let y = group_norm(x, None, None, num_groups=2, eps=0.0)
  assert_eq(y.shape, [1, 4, 2])
  // 组 0：μ = 2，var = 0.5，σ = 0.7071067811865476
  // 组 1：μ = 4，var = 6，  σ = 2.449489742783178
  let want = [
    -1.4142135623730951, 1.4142135623730951, 0.0, 0.0, -1.632993161855452, 0.0, 0.816496580927726,
    0.816496580927726,
  ]
  for i in 0..<want.length() {
    assert_true(
      close(y.data[i], want[i], 1.0e-12),
      msg="pos \{i}: got \{y.data[i]} want \{want[i]}",
    )
  }
  // 分组的意义：跨组的统计量会给出不同的值。若把 C 全归一（G = 1），
  // μ = 3、var = 34/8 = 4.25，c0 的第一个元素是 (1 - 3) / sqrt(4.25) = -0.9701…，
  // 与 -1.4142 不同 —— 这条断言防的是「num_groups 被忽略」。
  let all = group_norm(x, None, None, num_groups=1, eps=0.0)
  assert_true(close(all.data[0], -0.9701425001453319, 1.0e-12))
}

///|
test "group_norm applies the affine per channel and keeps rank-2 as layer_norm" {
  let x = @tensor.Tensor::from_data(
    [1.0, 3.0, 2.0, 2.0, 0.0, 4.0, 6.0, 6.0],
    [1, 4, 2],
    dtype=@core.F64,
  )
  let g = @tensor.Tensor::from_data([1.0, 2.0, 3.0, 4.0], [4], dtype=@core.F64)
  let b = @tensor.Tensor::from_data([0.0, 1.0, 0.0, -1.0], [4], dtype=@core.F64)
  let y = group_norm(x, Some(g), Some(b), num_groups=2, eps=0.0)
  // c1 的第二个元素：normed = 0，2 * 0 + 1 = 1。
  assert_true(close(y.data[3], 1.0, 1.0e-12))
  // c2 的第一个元素：normed = -1.632993161855452，3 * 它 + 0。
  assert_true(close(y.data[4], -4.898979485566356, 1.0e-12))
  // c3 的第二个元素：normed = 0.816496580927726，4 * 它 - 1。
  assert_true(close(y.data[7], 2.265986323710904, 1.0e-12))
  // rank 2 + G = 1 与 layer_norm 是同一个算式（eps 位置也一样）。
  let flat = @tensor.Tensor::from_data(
    [1.0, 2.0, 3.0, 4.0, -1.0, 0.0, 1.0, 2.0],
    [2, 4],
    dtype=@core.F64,
  )
  let ones = @tensor.Tensor::from_data(
    [1.0, 1.0, 1.0, 1.0],
    [4],
    dtype=@core.F64,
  )
  let zeros = @tensor.Tensor::from_data(
    [0.0, 0.0, 0.0, 0.0],
    [4],
    dtype=@core.F64,
  )
  let a = group_norm(flat, Some(ones), Some(zeros), num_groups=1, eps=1.0e-5)
  let l = layer_norm(flat, ones, zeros, eps=1.0e-5)
  for i in 0..<a.numel() {
    assert_true(close(a.data[i], l.data[i], 1.0e-12), msg="pos \{i}")
  }
}

///|
test "group_norm gradients cancel inside a group and sum the affine ones" {
  let x = @tensor.Tensor::from_data(
    [1.0, 3.0, 2.0, 2.0, 0.0, 4.0, 6.0, 6.0],
    [1, 4, 2],
    dtype=@core.F64,
    requires_grad=true,
  )
  let g = @tensor.Tensor::from_data(
    [1.0, 2.0, 3.0, 4.0],
    [4],
    dtype=@core.F64,
    requires_grad=true,
  )
  let b = @tensor.Tensor::from_data(
    [0.0, 1.0, 0.0, -1.0],
    [4],
    dtype=@core.F64,
    requires_grad=true,
  )
  let y = group_norm(x, Some(g), Some(b), num_groups=2, eps=0.0)
  y.backward_with(@tensor.ones([1, 4, 2]))
  match x.grad {
    Some(gg) => {
      // 归一化把一组的和搬走，组内梯度之和必须是 0（数值上 ~0）。组 0 是
      // c0/c1 的四个元素，组 1 是 c2/c3 的四个。
      let mut s0 = 0.0
      let mut s1 = 0.0
      for i in 0..<4 {
        s0 = s0 + gg[i]
        s1 = s1 + gg[4 + i]
      }
      assert_true(close(s0, 0.0, 1.0e-12), msg="group 0 sum \{s0}")
      assert_true(close(s1, 0.0, 1.0e-12), msg="group 1 sum \{s1}")
    }
    None => assert_true(false)
  }
  match b.grad {
    // dB = 每个通道被归一化的元素个数。
    Some(gb) => assert_eq(gb, [2.0, 2.0, 2.0, 2.0])
    None => assert_true(false)
  }
  match g.grad {
    // dGamma = Σ normed（每个通道单独求和）。组内**总**和才是 0，单通道不是：
    // c2 的 normed 是 -1.632993161855452 与 0，和就是 -1.632993161855452；
    // c3 的是 0.816496580927726 两遍，和是 +1.632993161855452 —— 两个通道的
    // 贡献在组级别上相消。这条断言防的是把「组内和为零」错记成「每通道为零」。
    Some(gg) =>
      for i in 0..<2 {
        assert_true(close(gg[i], 0.0, 1.0e-12), msg="channel \{i}")
      }
    None => assert_true(false)
  }
  match g.grad {
    Some(gg) => {
      assert_true(close(gg[2], -1.632993161855452, 1.0e-9), msg="c2 \{gg[2]}")
      assert_true(close(gg[3], 1.632993161855452, 1.0e-9), msg="c3 \{gg[3]}")
    }
    None => assert_true(false)
  }
}

///|
test "group_norm refuses bad group counts, affine sizes, eps and empty sets" {
  let x = @tensor.Tensor::from_data([1.0, 2.0, 3.0, 4.0], [1, 4])
  let one = @tensor.Tensor::from_data([1.0], [1])
  assert_eq(
    gn_msg(one, None, None, 1, 1.0e-5),
    "group_norm expects at least a rank-2 tensor (batch, channels)",
  )
  assert_eq(
    gn_msg(x, None, None, 0, 1.0e-5),
    "group_norm num_groups must be positive, got 0",
  )
  assert_eq(
    gn_msg(x, None, None, 3, 1.0e-5),
    "group_norm num_groups must divide the channel count: 4 channels into 3 groups",
  )
  assert_eq(
    gn_msg(x, Some(one), None, 1, 1.0e-5),
    "group_norm affine parameters must match channels: 1 vs 4",
  )
  // eps 的口径与 layer_norm / batch_norm 一致：负数与 NaN 拒绝。
  assert_true(
    gn_msg(x, None, None, 1, -1.0e-5).has_prefix(
      "group_norm eps must be finite and non-negative",
    ),
  )
  assert_true(
    gn_msg(x, None, None, 1, 0.0 / 0.0).has_prefix(
      "group_norm eps must be finite and non-negative",
    ),
  )
  // 空集：C = 0 或尾轴有 0，归一化没有定义（均值是 0/0），拒绝而不是给 NaN。
  let no_channels = @tensor.Tensor::from_data([], [2, 0])
  assert_true(
    gn_msg(no_channels, None, None, 1, 1.0e-5).has_prefix(
      "group_norm normalizes over an empty set",
    ),
  )
  let no_spatial = @tensor.Tensor::from_data([], [1, 4, 0])
  assert_true(
    gn_msg(no_spatial, None, None, 1, 1.0e-5).has_prefix(
      "group_norm normalizes over an empty set",
    ),
  )
}

///|
/// 拒绝面的取消息助手：`group_norm` 的两类错误（参数越界 `InvalidArgument`、
/// 形状不合 `ShapeMismatch`）都在这里归一成字符串，测试只比对措辞。
fn gn_msg(
  x : @tensor.Tensor,
  g : @tensor.Tensor?,
  b : @tensor.Tensor?,
  groups : Int32,
  eps : Double,
) -> String {
  try {
    ignore(group_norm(x, g, b, num_groups=groups, eps~))
    ""
  } catch {
    @core.InvalidArgument(m) => m
    @core.ShapeMismatch(m) => m
    _ => "unexpected"
  }
}
