///|
test "every dtype states its storage width" {
  // Widths are the ones an ABI cares about: f32/i32 four bytes, i64 eight,
  // the two narrow floats and bool one or two.
  assert_true(DType::F32.size_bytes() == 4)
  assert_true(DType::F16.size_bytes() == 2)
  assert_true(DType::BF16.size_bytes() == 2)
  assert_true(DType::I32.size_bytes() == 4)
  assert_true(DType::I64.size_bytes() == 8)
  assert_true(DType::BOOL.size_bytes() == 1)
  // Sum of the six widths: a table that silently drifted would change this.
  let total = [
      DType::F32,
      DType::F16,
      DType::BF16,
      DType::I32,
      DType::I64,
      DType::BOOL,
    ]
    .map(dt => dt.size_bytes())
    .fold(init=0, (acc, w) => acc + w)
  assert_true(total == 21)
}

///|
test "only the three float dtypes claim to be float" {
  for dt in [DType::F32, DType::F16, DType::BF16] {
    assert_true(dt.is_float())
  }
  // Integers and bool must not: callers branch on this before dividing.
  for dt in [DType::I32, DType::I64, DType::BOOL] {
    assert_true(!dt.is_float())
  }
}

///|
test "dtype names round trip to their suffixes" {
  assert_true(DType::F32.to_str() == "f32")
  assert_true(DType::F16.to_str() == "f16")
  assert_true(DType::BF16.to_str() == "bf16")
  assert_true(DType::I32.to_str() == "i32")
  assert_true(DType::I64.to_str() == "i64")
  assert_true(DType::BOOL.to_str() == "bool")
}

///|
test "f32 storage really rounds to single precision" {
  let v = DType::F32.cast_value(0.1)
  // 0.1 is not representable in binary; the stored value must have moved.
  assert_true(v != 0.1)
  assert_true(v > 0.1 && v < 0.100001)
  // Exactly representable values survive untouched.
  assert_true(DType::F32.cast_value(0.5) == 0.5)
  assert_true(DType::F32.cast_value(-8.25) == -8.25)
}

///|
test "f16 keeps eleven significant bits and bf16 keeps eight" {
  // 1 + 0.7 ulp at 10 mantissa bits rounds up to the next f16 step.
  let up = DType::F16.cast_value(1.0 + 0.7 / 1024.0)
  assert_true(up == 1.0009765625)
  // 1 + 0.3 ulp at 7 mantissa bits rounds back down to one.
  let down = DType::BF16.cast_value(1.0 + 0.3 / 128.0)
  assert_true(down == 1.0)
  // The sign is carried through the same path.
  let neg = DType::F16.cast_value(-1.0 - 0.7 / 1024.0)
  assert_true(neg == -1.0009765625)
  // Zero short circuits before any log2 is taken.
  assert_true(DType::F16.cast_value(0.0) == 0.0)
  assert_true(DType::BF16.cast_value(0.0) == 0.0)
}

///|
test "integer dtypes truncate towards zero" {
  assert_true(DType::I32.cast_value(3.9) == 3.0)
  assert_true(DType::I32.cast_value(-3.9) == -3.0)
  assert_true(DType::I64.cast_value(2.9) == 2.0)
  assert_true(DType::I64.cast_value(-2.9) == -2.0)
}

///|
test "bool storage collapses everything to a flag" {
  assert_true(DType::BOOL.cast_value(0.0) == 0.0)
  assert_true(DType::BOOL.cast_value(2.5) == 1.0)
  // Negative non zero is still true; the check is against zero, not sign.
  assert_true(DType::BOOL.cast_value(-0.5) == 1.0)
}
