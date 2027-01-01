///|
/// S325 / 0.1.478: `tensor/autograd.mbt::tracked_output` no longer runs its
/// `dtype.cast_value` pass over `F64` buffers (`F64.cast_value` is the identity in
/// `core/dtype.mbt`, so the pass was a pure read-rewrite of the whole output buffer:
/// 2.5 ms per 12 MiB against a 6.4 ms blocked transpose kernel, `cmd/ltbench`).
/// Skipping it is observably neutral for F64 — nothing may change in an F64 payload —
/// while every other dtype must still come out rounded. These tests pin both halves:
/// if the `F64` arm were broadened to "skip for all dtypes", or moved to another dtype,
/// the non-F64 checks fail. If the skip were dropped altogether these tests still pass
/// (F64 cast is the identity) — that regression is a matter of time, guarded by
/// `cmd/ltbench`'s `cast 遍` arm, not by correctness.
fn s325_bits_equal(a : Double, b : Double) -> Bool {
  if a.is_nan() || b.is_nan() {
    a.is_nan() && b.is_nan()
  } else {
    a.reinterpret_as_uint64() == b.reinterpret_as_uint64()
  }
}

///|
fn s325_noop(_grad : Array[Double]) -> Unit {
  ()
}

///|
/// F64 payloads come out bit for bit: the whole `Double` space is already "cast", so
/// values a float32 cast would flatten (`1.0 + 1e-13` → `1.0`), signed zero, subnormals
/// and NaN must all survive untouched.
test "s325 tracked_output leaves F64 payload bits untouched" {
  let neg_zero = -0.0
  let subnormal = 1.0e-310
  let nan = 0.0 / 0.0
  let near_one = 1.0 + 1.0e-13
  let src : Array[Double] = [neg_zero, subnormal, nan, near_one, -2.5, 0.1]
  let out = tracked_output(
    src.copy(),
    [2, 3],
    @core.F64,
    @core.CPU,
    [],
    s325_noop,
  )
  assert_eq(out.numel(), 6)
  for i in 0..<6 {
    if !s325_bits_equal(out.data[i], src[i]) {
      fail("s325: F64 payload changed at \{i}")
    }
  }
  // The value a float32 cast would lose is still distinct from 1.0.
  assert_true(out.data[3] == near_one)
  assert_true(out.data[3] != 1.0)
}

///|
/// The public F64 route goes through the same `tracked_output`: a transpose / reshape of
/// an F64 tensor keeps `1.0 + 1e-13` distinct from `1.0` in every moved element.
test "s325 F64 transpose and reshape keep values a f32 cast would round" {
  let near_one = 1.0 + 1.0e-13
  let t = Tensor::from_data(
    [near_one, -near_one, 2.0, -2.0],
    [2, 2],
    dtype=@core.F64,
  )
  let y = t.transpose(0, 1)
  assert_eq(y.data[0], near_one)
  assert_eq(y.data[1], 2.0)
  assert_eq(y.data[2], -near_one)
  assert_eq(y.data[3], -2.0)
  assert_true(y.data[0] != 1.0)
  assert_true(y.data[2] != -1.0)
  let r = t.reshape([4])
  assert_eq(r.data[1], -near_one)
  assert_true(r.data[1] != -1.0)
}

///|
/// Non-F64 dtypes still take the cast pass: the skipped arm is `F64` only. Each check
/// compares against `DType::cast_value` itself, which is what the pass stores.
test "s325 tracked_output still rounds non-F64 buffers" {
  // F32: 0.1 and 1/3 are not representable; the stored value is the f32 rounding.
  let out32 = tracked_output(
    [0.1, 1.0 / 3.0],
    [2],
    @core.F32,
    @core.CPU,
    [],
    s325_noop,
  )
  assert_eq(out32.data[0], @core.F32.cast_value(0.1))
  assert_eq(out32.data[1], @core.F32.cast_value(1.0 / 3.0))
  assert_true(out32.data[0] != 0.1)
  // BOOL: every non-zero becomes 1.0, zero stays 0.0.
  let outb = tracked_output(
    [2.5, 0.0, -0.25],
    [3],
    @core.BOOL,
    @core.CPU,
    [],
    s325_noop,
  )
  assert_eq(outb.data[0], 1.0)
  assert_eq(outb.data[1], 0.0)
  assert_eq(outb.data[2], 1.0)
  // I32 / I64: truncation toward zero.
  let outi = tracked_output(
    [3.7, -3.7],
    [2],
    @core.I32,
    @core.CPU,
    [],
    s325_noop,
  )
  assert_eq(outi.data[0], 3.0)
  assert_eq(outi.data[1], -3.0)
  let outl = tracked_output(
    [3.7, -3.7],
    [2],
    @core.I64,
    @core.CPU,
    [],
    s325_noop,
  )
  assert_eq(outl.data[0], 3.0)
  assert_eq(outl.data[1], -3.0)
  // F16 / BF16: mantissa-width rounding is what the pass applies.
  let outh = tracked_output([0.1], [1], @core.F16, @core.CPU, [], s325_noop)
  assert_eq(outh.data[0], @core.F16.cast_value(0.1))
  assert_true(outh.data[0] != 0.1)
  let outbf = tracked_output([0.1], [1], @core.BF16, @core.CPU, [], s325_noop)
  assert_eq(outbf.data[0], @core.BF16.cast_value(0.1))
  assert_true(outbf.data[0] != 0.1)
}
