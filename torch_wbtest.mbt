///|
/// The version assertions here are deliberately relative: `version()` must equal
/// `VERSION`, and `VERSION` must be a three-part string.  Hard-coding the number
/// is what let the constant drift to `0.1.0` while `moon.mod` moved past
/// `0.1.12x` — the test agreed with the bug.  The absolute comparison lives in
/// `scripts/check_release_ready.mjs`, which reads `moon.mod`.
test "version and tolerance metadata" {
  assert_true(version() == VERSION)
  let mut parts = 0
  let mut empty = 0
  for part in VERSION.split(".") {
    parts = parts + 1
    if part.length() == 0 {
      empty = empty + 1
    }
  }
  assert_eq(parts, 3)
  assert_eq(empty, 0)
  let f32_tol = tolerance_for("f32")
  assert_true(f32_tol[0] == 1.0e-4)
  assert_true(f32_tol[1] == 1.0e-5)
  let bf16_tol = tolerance_for("bf16")
  assert_true(bf16_tol[0] == 5.0e-2)
  assert_eq(operator_groups().length(), 8)
}

///|
/// An unknown dtype has to fall back rather than return an empty array: a caller
/// that indexes `[0]` would panic instead of comparing loosely.
test "the tolerance table answers for unknown dtypes" {
  let unknown = tolerance_for("float128")
  assert_eq(unknown.length(), 2)
  assert_true(unknown[0] > 0.0)
  let exact = tolerance_for("i32")
  assert_true(exact[0] == 0.0)
  assert_true(exact[1] == 0.0)
  assert_true(tolerance_for("f16")[0] > tolerance_for("f32")[0])
}

///|
test "the operator groups are the eight families the README advertises" {
  let groups = operator_groups()
  assert_eq(groups.length(), 8)
  assert_eq(
    groups.join("|"),
    "creation|elementwise|matmul|activation|reduction|conv|norm|loss",
  )
}
