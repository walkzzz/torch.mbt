///|
/// `ops.rms_norm`: the fused (no-grad) path against the composition it replaces,
/// bit for bit, plus the guards the composition leaves to `mean_dim`.

///|
/// The exact composition `rms_norm` used before the op existed.  Kept here as
/// the oracle: the fused path has to reproduce its rounding points in order.
fn rms_norm_by_hand(
  input : @tensor.Tensor,
  weight : @tensor.Tensor,
  eps : Double,
) -> @tensor.Tensor raise @core.TorchError {
  let original = input.shape
  let d = original[original.length() - 1]
  let flat = input.reshape([-1, d])
  let mean_square = mean_dim(mul(flat, flat), 1, keepdim=true)
  let denom = sqrt(add_scalar(mean_square, eps))
  mul(div(flat, denom), weight).reshape(original)
}

///|
fn case_data(
  shape : Array[Int32],
) -> (Array[Double], Array[Double]) raise @core.TorchError {
  let n = @core.numel(shape)
  let d = shape[shape.length() - 1]
  let xs = Array::make(n, 0.0)
  // Signs and magnitudes mixed on purpose: an all-positive, same-scale input
  // hides a missing rounding step.
  for i in 0..<n {
    xs[i] = (i * 13 % 17).to_double() * 0.37 - 3.1
  }
  let ws = Array::make(d, 0.0)
  for i in 0..<d {
    ws[i] = (i * 5 % 7).to_double() * 0.21 + 0.4
  }
  (xs, ws)
}

///|
test "fused path is bit-identical to the op chain on four shapes" {
  for
    (shape, eps) in [
      ([2, 3, 8], 1.0e-6),
      ([1, 2, 4, 6], 1.0e-6),
      ([1, 1, 768], 1.0e-5),
      ([5, 7, 96], 1.0e-6),
      ([4, 1], 1.0e-6),
    ] {
    let (xs, ws) = case_data(shape)
    let d = shape[shape.length() - 1]
    let x = @tensor.Tensor::from_data(xs, shape)
    let w = @tensor.Tensor::from_data(ws, [d])
    let got = rms_norm(x, w, eps~)
    let want = rms_norm_by_hand(x, w, eps)
    let mut i = 0
    let mut worst = 0.0
    while i < got.numel() {
      let diff = (got.data[i] - want.data[i]).abs()
      if diff > worst {
        worst = diff
      }
      i = i + 1
    }
    assert_eq(worst, 0.0, msg="bit mismatch on a rank-\{shape.length()} shape")
  }
}

///|
test "weight of all ones keeps the two paths together too" {
  let x = @tensor.Tensor::from_data([1.0, -2.0, 3.0, 4.0, 0.5, -0.5], [3, 2])
  let ones = @tensor.Tensor::from_data([1.0, 1.0], [2])
  let got = rms_norm(x, ones, eps=1.0e-6)
  let want = rms_norm_by_hand(x, ones, 1.0e-6)
  let mut i = 0
  while i < got.numel() {
    assert_eq(got.data[i], want.data[i])
    i = i + 1
  }
}

///|
test "grad path builds a graph and lands both sides of the gradient" {
  let x = @tensor.Tensor::from_data(
    [1.0, -2.0, 3.0, 4.0, 0.5, -0.5],
    [2, 3],
    requires_grad=true,
  )
  let w = @tensor.Tensor::from_data([1.0, 2.0, 0.5], [3], requires_grad=true)
  let y = rms_norm(x, w, eps=1.0e-6)
  sum(y).backward()
  let gx = x.grad.unwrap()
  let gw = w.grad.unwrap()
  assert_eq(gx.length(), 6)
  assert_eq(gw.length(), 3)
  let mut x_moves = false
  for g in gx {
    if g != 0.0 {
      x_moves = true
    }
  }
  let mut w_moves = false
  for g in gw {
    if g != 0.0 {
      w_moves = true
    }
  }
  assert_true(x_moves, msg="x has no gradient")
  assert_true(w_moves, msg="weight has no gradient")
}

///|
test "rms_norm refuses bad eps, rank 0, a mismatched weight and an empty dim" {
  let x = @tensor.Tensor::from_data([1.0, 2.0, 3.0, 4.0], [2, 2])
  let w = @tensor.Tensor::from_data([1.0, 1.0], [2])
  let got = []
  for eps in [0.0 / 0.0, -1.0, 1.0 / 0.0] {
    got.push(
      try {
        ignore(rms_norm(x, w, eps~))
        ""
      } catch {
        e => e.to_str()
      },
    )
  }
  // One red run shows every eps still accepted.
  for msg in got {
    assert_true(msg.contains("eps must be finite and non-negative"), msg~)
  }
  let scalar = @tensor.Tensor::from_data([1.0], [])
  assert_true(
    try {
      ignore(rms_norm(scalar, w, eps=1.0e-6))
      false
    } catch {
      e => e.to_str().contains("at least a rank-1")
    },
    msg="rank-0 input must be refused",
  )
  let short = @tensor.Tensor::from_data([1.0], [1])
  assert_true(
    try {
      ignore(rms_norm(x, short, eps=1.0e-6))
      false
    } catch {
      e => e.to_str().contains("weight must be one row of")
    },
    msg="a weight of the wrong length must be refused",
  )
  // 长度对、形状不对的权重：`[d, 1]` 的 numel 也等于 d，但组合路径会把它广播到
  // **行**上，融合路径却是按行读 `wd[j]` —— 两条路给出不同的结果，而且都不报错。
  // 判据必须是形状而不是 numel（本版修正的就是这个口子）。`[1, d]` 则合法：
  // 它和 `[d]` 广播出来的东西完全一样。
  for
    bad in [
      @tensor.Tensor::from_data([1.0, 1.0], [2, 1]),
      @tensor.Tensor::from_data([1.0, 1.0], [1, 1, 2]),
    ] {
    let msg = try {
      ignore(rms_norm(x, bad, eps=1.0e-6))
      ""
    } catch {
      e => e.to_str()
    }
    assert_true(
      msg.contains("weight must be one row of"),
      msg="a same-length weight of the wrong shape must be refused, got \{msg}",
    )
  }
  let row = @tensor.Tensor::from_data([1.5, 0.5], [1, 2])
  let row_got = rms_norm(x, row, eps=1.0e-6)
  let row_want = rms_norm_by_hand(
    x,
    @tensor.Tensor::from_data([1.5, 0.5], [2]),
    1.0e-6,
  )
  for i in 0..<row_got.numel() {
    assert_eq(
      row_got.data[i],
      row_want.data[i],
      msg="a [1, d] weight must match a [d] weight",
    )
  }
  // 非浮点输入：组合路径会经 `mul` 报「bool 是掩码不是数」，融合路径若放行，
  // 同一个调用就会因为「要不要梯度」而成功或失败。守卫必须落在 op 自己的入口上。
  let flags = @tensor.Tensor::from_data(
    [1.0, 0.0, 1.0, 1.0],
    [2, 2],
    dtype=@core.BOOL,
  )
  let flag_msg = try {
    ignore(rms_norm(flags, w, eps=1.0e-6))
    ""
  } catch {
    e => e.to_str()
  }
  assert_true(
    flag_msg.contains("needs a float tensor"),
    msg="a bool input must be refused, got \{flag_msg}",
  )
  let ints = @tensor.Tensor::from_data(
    [1.0, 2.0, 3.0, 4.0],
    [2, 2],
    dtype=@core.I32,
  )
  let int_w = @tensor.Tensor::from_data([1.0, 1.0], [2], dtype=@core.I32)
  let int_msg = try {
    ignore(rms_norm(ints, int_w, eps=1.0e-6))
    ""
  } catch {
    e => e.to_str()
  }
  assert_true(
    int_msg.contains("needs a float tensor"),
    msg="an i32 input must be refused, got \{int_msg}",
  )
  // 权重 dtype 与输入不同：组合路径在 `mul` 处报 DTypeMismatch，融合路径会悄悄
  // 把乘积 cast 回输入 dtype —— 两条路的「合法输入集合」必须是一个。
  let w64 = @tensor.Tensor::from_data([1.0, 1.0], [2], dtype=@core.F64)
  let dtype_msg = try {
    ignore(rms_norm(x, w64, eps=1.0e-6))
    ""
  } catch {
    e => e.to_str()
  }
  assert_true(
    dtype_msg.contains("must share the input dtype"),
    msg="a weight of another dtype must be refused, got \{dtype_msg}",
  )
  let empty = @tensor.Tensor::from_data([], [2, 0])
  let empty_w = @tensor.Tensor::from_data([], [0])
  // Whatever the message is, an empty last dim must not come back as a tensor
  // full of `NaN`: the composition raises through `mean_dim`, and the fused
  // path has to hand the shape back to it instead of dividing by zero.
  let empty_msg = try {
    ignore(rms_norm(empty, empty_w, eps=1.0e-6))
    ""
  } catch {
    e => e.to_str()
  }
  assert_true(empty_msg != "", msg="an empty last dim must raise")
}

///|
test "a transposed input is normalized over its own last dim" {
  // The weight has to follow the *last* dim of the tensor actually passed in,
  // and a strided input must not be read as if it were the original layout.
  let x = @tensor.Tensor::from_data([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3])
  let w = @tensor.Tensor::from_data([1.0, 0.5], [2])
  let transposed = x.transpose(0, 1)
  let got = rms_norm(transposed, w, eps=1.0e-6)
  let want = rms_norm_by_hand(transposed, w, 1.0e-6)
  let mut i = 0
  while i < got.numel() {
    assert_eq(got.data[i], want.data[i])
    i = i + 1
  }
}
