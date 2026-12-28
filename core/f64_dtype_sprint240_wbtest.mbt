///|
/// `F64` is the one float dtype whose `cast_value` is the identity: it exists so
/// a caller can opt out of the f32 round trip that caps every other float width
/// at ~6e-8 relative error. Each assertion below is the boundary that makes that
/// claim checkable rather than a doc sentence:
///
/// - `size_bytes` must answer 8 (storage is `Array[Double]`, so this is the one
///   float dtype that spends a full double per element);
/// - `is_float` must accept it, or `ops`' float-only guards would reject `f64`
///   tensors and the dtype would be unusable from every kernel;
/// - `cast_value` must be **the identity** -- the `1.0/3.0` probe is the same
///   value the gap list used to measure the f32 ceiling, and the comparison is
///   `==`, not `within`.
test "f64 is a float dtype whose cast_value is the identity" {
  assert_true(
    DType::F64.size_bytes() == 8,
    msg="f64 size_bytes() = \{DType::F64.size_bytes()}, expected 8",
  )
  assert_true(DType::F64.is_float(), msg="f64 was not accepted by is_float()")
  assert_true(
    DType::F64.to_str() == "f64",
    msg="f64 to_str() = \{DType::F64.to_str()}",
  )
  let third = 1.0 / 3.0
  assert_true(
    DType::F64.cast_value(third) == third,
    msg="f64 cast_value(1/3) = \{DType::F64.cast_value(third)}, expected \{third} bit for bit",
  )
  assert_true(
    DType::F32.cast_value(third) != third,
    msg="the f32 probe stopped rounding, so it no longer proves f64 is different",
  )
}
