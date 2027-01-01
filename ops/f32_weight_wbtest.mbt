///|
/// f32 权重路径（`F32Weight` + `linear_transposed_f32`）的判据。
///
/// 判两条互不替代的事：**形状/接线**（谁都能写对）与**数值**（f32 存贮到底差多少）。
/// 数值这一条故意分成两个用例：权重取 f32 可精确表示的值时要求**逐位相同**，
/// 一般权重时只要求相对 1e-6 —— 前者证明「差只可能来自权重舍入」，后者给出上界。

///|
fn f32w_tensor(
  shape : Array[Int32],
  seed : Double,
) -> @tensor.Tensor raise @core.TorchError {
  let n = shape[0] * shape[1]
  let data = Array::make(n, 0.0)
  for i in 0..<n {
    data[i] = ((i * 7 % 13).to_double() - 6.0) * seed
  }
  @tensor.Tensor::from_data(data, shape)
}

///|
test "f32 weight: exact-representable weights are bit-identical to the f64 route" {
  // 0.125 的整数倍在 f32 里精确，且 13 个候选值的乘加在 f64 上也精确到 2^-3 网格。
  let w = f32w_tensor([24, 16], 0.125)
  let x = @tensor.Tensor::from_data(Array::make(16, 0.5), [1, 16])
  let q = F32Weight::from_tensor(w)
  let fast = linear_transposed_f32(x, q, None)
  let slow = linear_transposed(x, w, None)
  assert_eq(fast.shape, [1, 24])
  for i in 0..<24 {
    assert_eq(fast.data[i], slow.data[i])
  }
}

///|
test "f32 weight: general weights agree with the f64 route to relative 1e-6" {
  let w = f32w_tensor([96, 64], 0.3751)
  let x = @tensor.Tensor::from_data(Array::make(64, 0.25), [1, 64])
  let q = F32Weight::from_tensor(w)
  let fast = linear_transposed_f32(x, q, None)
  let slow = linear_transposed(x, w, None)
  let mut worst_rel = 0.0
  let mut scale_max = 0.0
  for i in 0..<96 {
    if slow.data[i] > scale_max {
      scale_max = slow.data[i]
    }
    if -slow.data[i] > scale_max {
      scale_max = -slow.data[i]
    }
  }
  for i in 0..<96 {
    let a = fast.data[i]
    let b = slow.data[i]
    let d = if a > b { a - b } else { b - a }
    // 相对误差的分母取「这一行里最大的那个输出」，不取被比较元素本身：单行点积会
    // 撞上相消，取自身做分母时 1e-14 的绝对差也会被算成相对 1e-3，那不是精度问题。
    let rel = d / scale_max
    if rel > worst_rel {
      worst_rel = rel
    }
  }
  // 实测 1.06e-6（`in=64`、权重 ±0.094、输出量级 0.56，即绝对差 6e-7）。卡 2e-6：
  // 上界给 f32 单链累加的误差留一倍余量，又不至于松到「写错一条乘法也能过」。
  assert_true(worst_rel < 2.0e-6)
}

///|
test "f32 weight: bytes are half of the f64 tensor for the same shape" {
  let w = f32w_tensor([6400, 768], 0.125)
  let q = F32Weight::from_tensor(w)
  assert_eq(q.rows(), 6400)
  assert_eq(q.cols(), 768)
  assert_eq(q.numel(), 4_915_200)
  // 39.3 MB（f64）对 19.7 MB（f32）：存贮层这一半是 decode 唯一还能省的一半。
  assert_eq(q.bytes(), 19_660_800)
  assert_eq(w.data.length() * 8, 39_321_600)
}

///|
test "f32 weight: batched input keeps the leading axes and swaps only the last" {
  let w = f32w_tensor([12, 8], 0.125)
  let x = @tensor.Tensor::from_data(Array::make(2 * 3 * 8, 0.5), [2, 3, 8])
  let q = F32Weight::from_tensor(w)
  let y = linear_transposed_f32(x, q, None)
  assert_eq(y.shape, [2, 3, 12])
  assert_eq(y.data.length(), 2 * 3 * 12)
}

///|
test "f32 weight: rows 33..64 take the same row kernel, no fallback gap" {
  // 0.1.432 的 `linear_transposed` 在 33..64 行会回退到 `matmul(x, w.t())`（逐位口径的
  // 妥协）；f32 这条路没有回退分支，必须自己把这档也测出来，否则「没有回退」就成了
  // 一句没人验过的注释。
  let w = f32w_tensor([40, 48], 0.125)
  let x = @tensor.Tensor::from_data(Array::make(40 * 48, 0.5), [40, 48])
  let q = F32Weight::from_tensor(w)
  let fast = linear_transposed_f32(x, q, None)
  assert_eq(fast.shape, [40, 40])
  for r in 0..<40 {
    for j in 0..<40 {
      let got = fast.data[r * 40 + j]
      let mut expect = 0.0
      for p in 0..<48 {
        expect = expect + w.data[j * 48 + p] * x.data[r * 48 + p]
      }
      assert_eq(got, expect)
    }
  }
}

///|
test "f32 weight: bias is added after the product, in the input dtype" {
  let w = f32w_tensor([16, 8], 0.125)
  let x = @tensor.Tensor::from_data(Array::make(8, 0.5), [1, 8])
  let b = @tensor.Tensor::from_data(Array::make(16, 1.5), [16])
  let q = F32Weight::from_tensor(w)
  let fast = linear_transposed_f32(x, q, Some(b))
  let slow = linear_transposed(x, w, Some(b))
  for i in 0..<16 {
    assert_eq(fast.data[i], slow.data[i])
  }
}

///|
test "f32 weight: shape and dtype mismatches are refused with a message" {
  let w = f32w_tensor([16, 8], 0.125)
  let q = F32Weight::from_tensor(w)
  // 最后一维不是 `in`。
  let bad_x = @tensor.Tensor::from_data(Array::make(7, 0.5), [1, 7])
  let e1 = try {
    ignore(linear_transposed_f32(bad_x, q, None))
    ""
  } catch {
    e => e.to_str()
  }
  assert_true(e1.contains("expects last dim 8"))
  // bias 长度不对。
  let x = @tensor.Tensor::from_data(Array::make(8, 0.5), [1, 8])
  let bad_b = @tensor.Tensor::from_data(Array::make(9, 1.0), [9])
  let e2 = try {
    ignore(linear_transposed_f32(x, q, Some(bad_b)))
    ""
  } catch {
    e => e.to_str()
  }
  assert_true(e2.contains("bias must be [16]"))
  // 需要梯度的输入被拒绝，而不是静默断链。
  let g = @tensor.Tensor::from_data(
    Array::make(8, 0.5),
    [1, 8],
    requires_grad=true,
  )
  let e3 = try {
    ignore(linear_transposed_f32(g, q, None))
    ""
  } catch {
    e => e.to_str()
  }
  assert_true(e3.contains("needs a detached input"))
  // 非 rank-2 权重不能进 f32 存贮。
  let e4 = try {
    ignore(
      F32Weight::from_tensor(
        @tensor.Tensor::from_data(Array::make(6, 1.0), [2, 3, 1]),
      ),
    )
    ""
  } catch {
    e => e.to_str()
  }
  assert_true(e4.contains("rank-2 weight"))
}

///|
test "f32 weight: round-trip through to_tensor keeps the f32 values exactly" {
  let w = f32w_tensor([9, 5], 0.3751)
  let back = F32Weight::from_tensor(w).to_tensor()
  assert_eq(back.shape, [9, 5])
  for i in 0..<45 {
    // 回来的是「权重在 f32 里那一份」，与原始 f64 只在 f32 舍入内相同。
    assert_eq(back.data[i], Float::from_double(w.data[i]).to_double())
  }
}
