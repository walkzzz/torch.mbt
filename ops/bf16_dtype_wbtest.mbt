///|
/// BF16 keeps eight significant bits, and the ops that cannot represent their
/// result in the storage dtype refuse instead of truncating it away. The error
/// bounds below are the observed worst case, written as numbers rather than as
/// "approximately".
fn bf16_rel(got : Double, want : Double) -> Double {
  (got - want).abs() / want.abs()
}

///|
test "bf16 keeps eight significant bits, scaled to the exponent" {
  // e = -4 for 0.1, so the step is 2^(-4-7) = 2^-11.
  assert_eq(
    @tensor.Tensor::from_data([0.1], [1], dtype=@core.BF16).get1(0),
    0.10009765625,
  )
  assert_eq(
    @tensor.Tensor::from_data([0.2], [1], dtype=@core.BF16).get1(0),
    0.2001953125,
  )
  // 1/3 lands exactly on the bf16 grid: 171 / 512.
  assert_eq(
    @tensor.Tensor::from_data([1.0 / 3.0], [1], dtype=@core.BF16).get1(0),
    0.333984375,
  )
  // At e = 10 the step is 2^3 = 8, so 1234.5 snaps down to 1232.
  assert_eq(
    @tensor.Tensor::from_data([1.2345e3], [1], dtype=@core.BF16).get1(0),
    1232.0,
  )
  // The cast is symmetric about zero.
  assert_eq(
    @tensor.Tensor::from_data([-0.1], [1], dtype=@core.BF16).get1(0),
    -0.10009765625,
  )
}

///|
test "bf16 arithmetic rounds once and lands on the normalised grid" {
  let a = @tensor.Tensor::from_data([0.1], [1], dtype=@core.BF16)
  let b = @tensor.Tensor::from_data([0.2], [1], dtype=@core.BF16)
  let c = add(a, b)
  assert_true(c.dtype == @core.BF16)
  // Stored 0.10009765625 + 0.2001953125 = 0.30029296875; at e = -2 the step is
  // 2^-9, and the value rounds up to 0.30078125.
  assert_eq(c.get1(0), 0.30078125)
  assert_true(bf16_rel(c.get1(0), 0.3) < 2.7e-3)
  let d = sub(a, b)
  assert_true(d.dtype == @core.BF16)
  let e = div(a, b)
  assert_true(e.dtype == @core.BF16)
  assert_true((e.get1(0) - 0.5).abs() < 2.0e-3)
}

///|
test "bf16 matmul error is the sum of three half-ulps, not an epsilon" {
  let m1 = @tensor.Tensor::from_data(
    [1.0, 2.0, 3.0, 4.0],
    [2, 2],
    dtype=@core.BF16,
  )
  let m2 = @tensor.Tensor::from_data(
    [0.1, 0.2, 0.3, 0.4],
    [2, 2],
    dtype=@core.BF16,
  )
  let p = matmul(m1, m2)
  assert_true(p.dtype == @core.BF16)
  // Exactly representable cells stay exact.
  assert_eq(p.get2(0, 1), 1.0)
  assert_eq(p.get2(1, 0), 1.5)
  // Inexact cells: input quantisation (2 x ~1e-3) plus the result rounding.
  assert_eq(p.get2(0, 0), 0.703125)
  assert_eq(p.get2(1, 1), 2.203125)
  assert_true(bf16_rel(p.get2(0, 0), 0.7) < 5.0e-3)
  assert_true(bf16_rel(p.get2(1, 1), 2.2) < 5.0e-3)
}

///|
test "bf16 softmax keeps a probability distribution that sums to one" {
  let x = @tensor.Tensor::from_data([0.1, 0.2], [2], dtype=@core.BF16)
  let h = softmax(x)
  assert_true(h.dtype == @core.BF16)
  assert_eq(h.get1(0), 0.474609375)
  assert_eq(h.get1(1), 0.5234375)
  // BF16 cannot represent 1/2 + 1/2 exactly, so the sum is 0.998046875; the
  // deficit is bounded by one bf16 step at 1.0 (2^-8).
  assert_eq(h.get1(0) + h.get1(1), 0.998046875)
  assert_true((h.get1(0) + h.get1(1) - 1.0).abs() < 3.90625e-3)
}

///|
test "softmax refuses integer and boolean storage instead of flattening it" {
  let i = @tensor.Tensor::from_data([1.0, 2.0], [2], dtype=@core.I32)
  let bo = @tensor.Tensor::from_data([1.0, 0.0], [2], dtype=@core.BOOL)
  let text = fn(r : () -> Unit raise @core.TorchError) {
    try {
      r()
      ""
    } catch {
      e => e.to_str()
    }
  }
  // Writing probabilities into an I32 buffer truncates both to 0, which used to
  // be returned silently as a "distribution" summing to 0.
  assert_eq(
    text(() => {
      let _ = softmax(i)
    }),
    "InvalidArgument: softmax expects a float dtype, got i32",
  )
  assert_eq(
    text(() => {
      let _ = softmax(bo)
    }),
    "InvalidArgument: softmax expects a float dtype, got bool",
  )
  assert_eq(
    text(() => {
      let _ = log_softmax(i)
    }),
    "InvalidArgument: log_softmax expects a float dtype, got i32",
  )
  // The float dtypes keep working.
  let h = @tensor.Tensor::from_data([1.0, 2.0], [2], dtype=@core.F16)
  assert_true((softmax(h).get1(0) + softmax(h).get1(1) - 1.0).abs() < 1.0e-3)
}

///|
test "ops that do have an integer meaning keep their dtype" {
  let i = @tensor.Tensor::from_data([-1.0, 2.0], [2], dtype=@core.I32)
  let r = relu(i)
  assert_true(r.dtype == @core.I32)
  assert_eq(r.get1(0), 0.0)
  assert_eq(r.get1(1), 2.0)
  let s = sum(i)
  assert_eq(s.rank(), 0)
  assert_eq(s.sum_all(), 1.0)
  let m = mean(@tensor.Tensor::from_data([1.0, 2.0], [2], dtype=@core.I32))
  assert_true(m.dtype == @core.I32)
  // 1.5 has no I32 representation and truncates towards zero.
  assert_eq(m.sum_all(), 1.0)
}

///|
test "mixed dtype arithmetic names both dtypes for every entry point" {
  let f = @tensor.Tensor::from_data([1.0, 2.0], [2])
  let h = @tensor.Tensor::from_data([1.0, 2.0], [2], dtype=@core.F16)
  let b = @tensor.Tensor::from_data([1.0, 2.0], [2], dtype=@core.BF16)
  let i = @tensor.Tensor::from_data([1.0, 2.0], [2], dtype=@core.I32)
  let text = fn(r : () -> Unit raise @core.TorchError) {
    try {
      r()
      ""
    } catch {
      e => e.to_str()
    }
  }
  assert_eq(
    text(() => {
      let _ = div(b, h)
    }),
    "DTypeMismatch: operands have different dtypes: bf16 vs f16",
  )
  assert_eq(
    text(() => {
      let _ = sub(h, f)
    }),
    "DTypeMismatch: operands have different dtypes: f16 vs f32",
  )
  assert_eq(
    text(() => {
      let _ = add(i, f)
    }),
    "DTypeMismatch: operands have different dtypes: i32 vs f32",
  )
  let m1 = @tensor.Tensor::from_data(
    [1.0, 2.0, 3.0, 4.0],
    [2, 2],
    dtype=@core.BF16,
  )
  let m2 = @tensor.Tensor::from_data(
    [1.0, 2.0, 3.0, 4.0],
    [2, 2],
    dtype=@core.F16,
  )
  assert_eq(
    text(() => {
      let _ = matmul(m1, m2)
    }),
    "DTypeMismatch: operands have different dtypes: bf16 vs f16",
  )
  // Same dtype on both sides goes through.
  assert_eq(
    text(() => {
      let _ = matmul(m1, m1)
    }),
    "",
  )
}
