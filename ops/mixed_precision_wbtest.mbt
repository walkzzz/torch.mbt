///|
/// Mixed-precision semantics: where storage rounding happens, and how large the
/// error is allowed to get. Everything below is an observed value or a bound on
/// one, never an `approx`.
fn rel_err(got : Double, want : Double) -> Double {
  let d = (got - want).abs()
  if want == 0.0 {
    d
  } else {
    d / want.abs()
  }
}

///|
test "f16 storage rounds once and the rounding rule is pinned" {
  let a = @tensor.Tensor::from_data([0.1], [1], dtype=@core.F16)
  // 0.1 is not representable: the nearest f16 below it is 0.0999755859375.
  assert_eq(a.get1(0), 0.0999755859375)
  assert_true(a.dtype == @core.F16)
  // The op adds the stored values and rounds once at the write, half away from
  // zero: 0.0999755859375 + 0.199951171875 = 0.2999267578125, which lands on a
  // half-step and rounds up to 0.300048828125.
  let b = @tensor.Tensor::from_data([0.2], [1], dtype=@core.F16)
  assert_eq(b.get1(0), 0.199951171875)
  let c = add(a, b)
  assert_eq(c.get1(0), 0.300048828125)
  assert_true(c.dtype == @core.F16)
  // One rounding, not two: rounding the f64 sum 0.30000000000000004 gives the
  // same bits as rounding the stored-value sum, so the second round is a no-op.
  let f32_sum = @tensor.Tensor::from_data([0.1], [1], dtype=@core.F32)
  let f32_b = @tensor.Tensor::from_data([0.2], [1], dtype=@core.F32)
  assert_true((add(f32_sum, f32_b).get1(0) - c.get1(0)).abs() < 2.0e-4)
}

///|
test "f16 matmul error stays under half an ulp of the result" {
  let m1 = @tensor.Tensor::from_data(
    [1.0, 2.0, 3.0, 4.0],
    [2, 2],
    dtype=@core.F16,
  )
  let m2 = @tensor.Tensor::from_data(
    [0.1, 0.2, 0.3, 0.4],
    [2, 2],
    dtype=@core.F16,
  )
  let p = matmul(m1, m2)
  assert_true(p.dtype == @core.F16)
  // Exact cells: 1*0.2 + 2*0.4 = 1.0 and 3*0.1 + 4*0.3 = 1.5 are representable.
  assert_eq(p.get2(0, 1), 1.0)
  assert_eq(p.get2(1, 0), 1.5)
  // Inexact cells accumulate the input quantisation, then round once.
  assert_eq(p.get2(0, 0), 0.7001953125)
  assert_eq(p.get2(1, 1), 2.19921875)
  assert_true(rel_err(p.get2(0, 0), 0.7) < 4.8828125e-4)
  assert_true(rel_err(p.get2(1, 1), 2.2) < 4.8828125e-4)
}

///|
test "an f16 matmul differs from the f32 one by the input quantisation" {
  let h1 = @tensor.Tensor::from_data(
    [1.0, 2.0, 3.0, 4.0],
    [2, 2],
    dtype=@core.F16,
  )
  let h2 = @tensor.Tensor::from_data(
    [0.1, 0.2, 0.3, 0.4],
    [2, 2],
    dtype=@core.F16,
  )
  let f1 = @tensor.Tensor::from_data([1.0, 2.0, 3.0, 4.0], [2, 2])
  let f2 = @tensor.Tensor::from_data([0.1, 0.2, 0.3, 0.4], [2, 2])
  let half = matmul(h1, h2)
  let full = matmul(f1, f2)
  assert_eq(full.get2(0, 0), 0.7000000476837158)
  // Not the same bits, and the gap is bounded by the f16 step at this scale
  // (2^-12 = 2.44140625e-4), not by an arbitrary epsilon.
  assert_true(half.get2(0, 0) != full.get2(0, 0))
  assert_true((half.get2(0, 0) - full.get2(0, 0)).abs() < 2.44140625e-4)
  assert_true((half.get2(1, 1) - full.get2(1, 1)).abs() < 2.0e-3)
}

///|
test "integer storage truncates towards zero before the op runs" {
  let a = @tensor.Tensor::from_data([1.0, 2.0], [2], dtype=@core.I32)
  let b = @tensor.Tensor::from_data([3.0, 4.0], [2], dtype=@core.I32)
  let s = add(a, b)
  assert_true(s.dtype == @core.I32)
  assert_eq(s.get1(0), 4.0)
  assert_eq(s.get1(1), 6.0)
  // 0.5 cannot be stored in I32, so it becomes 0 before the multiply: the
  // product is 0, not a rounded 1.
  let half = @tensor.Tensor::from_data([0.5, 2.5], [2], dtype=@core.I32)
  assert_eq(half.get1(0), 0.0)
  assert_eq(half.get1(1), 2.0)
  let m = mul(a, half)
  assert_eq(m.get1(0), 0.0)
  assert_eq(m.get1(1), 4.0)
  // Truncation is towards zero in both directions.
  assert_eq(
    @tensor.Tensor::from_data([-1.9, -0.5], [2], dtype=@core.I32).get1(0),
    -1.0,
  )
  assert_eq(
    @tensor.Tensor::from_data([-1.9, -0.5], [2], dtype=@core.I32).get1(1),
    0.0,
  )
}

///|
test "bool storage collapses to a flag, and arithmetic on it is refused" {
  let b = @tensor.Tensor::from_data(
    [1.0, 0.0, 2.0, -3.0],
    [4],
    dtype=@core.BOOL,
  )
  assert_true(b.dtype == @core.BOOL)
  assert_eq(b.get1(2), 1.0)
  assert_eq(b.get1(3), 1.0)
  // S259 以前这一行断言的是 `add(b, b)` 等于 `[1, 0, …]`：bool 走算术路径，
  // 结果被输出 dtype 量化回 0/1，于是「1 + 1 = 1」没人报错。那条断言记录的是一个
  // 静默错值，这一版连同行为一起改掉——掩码不是数，要算就先 `to_dtype(f32)`。
  let refused = try {
    let _ = add(b, b)
    ""
  } catch {
    @core.InvalidArgument(m) => m
    _ => "unexpected"
  }
  assert_eq(
    refused, "add on a bool tensor is not defined: bool is a mask, not a number; convert it with to_dtype(f32) first",
  )
  // 转换之后照算，说明拒绝的是 bool 这个 dtype，不是「掩码值参与计算」这件事。
  let as_f32 = b.to_dtype(@core.F32)
  let c = add(as_f32, as_f32)
  assert_eq(c.get1(0), 2.0)
  assert_eq(c.get1(1), 0.0)
}

///|
test "softmax on f16 redistributes within half an ulp and keeps its dtype" {
  let x = @tensor.Tensor::from_data([0.1, 0.2], [2], dtype=@core.F16)
  let h = softmax(x)
  assert_true(h.dtype == @core.F16)
  assert_true((h.get1(0) + h.get1(1) - 1.0).abs() < 4.8828125e-4)
  assert_eq(h.get1(0), 0.47509765625)
  assert_eq(h.get1(1), 0.52490234375)
  // Reordering must not change the result at this scale.
  let y = @tensor.Tensor::from_data([0.2, 0.1], [2], dtype=@core.F16)
  let g = softmax(y)
  assert_eq(g.get1(0), 0.52490234375)
  assert_eq(g.get1(1), 0.47509765625)
}

///|
test "every dtype mismatch names both dtypes and refuses" {
  let f = @tensor.Tensor::from_data([1.0, 2.0], [2])
  let i = @tensor.Tensor::from_data([1.0, 2.0], [2], dtype=@core.I32)
  let h = @tensor.Tensor::from_data([1.0, 2.0], [2], dtype=@core.F16)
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
      let _ = add(f, i)
    }),
    "DTypeMismatch: operands have different dtypes: f32 vs i32",
  )
  assert_eq(
    text(() => {
      let _ = mul(h, f)
    }),
    "DTypeMismatch: operands have different dtypes: f16 vs f32",
  )
  let m1 = @tensor.Tensor::from_data(
    [1.0, 2.0, 3.0, 4.0],
    [2, 2],
    dtype=@core.F16,
  )
  let m2 = @tensor.Tensor::from_data([1.0, 2.0, 3.0, 4.0], [2, 2])
  assert_eq(
    text(() => {
      let _ = matmul(m1, m2)
    }),
    "DTypeMismatch: operands have different dtypes: f16 vs f32",
  )
}
