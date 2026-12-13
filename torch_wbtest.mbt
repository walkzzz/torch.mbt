///|
test "version and tolerance metadata" {
  assert_eq(version(), "0.1.0")
  let f32_tol = tolerance_for("f32")
  assert_true(f32_tol[0] == 1.0e-4)
  assert_true(f32_tol[1] == 1.0e-5)
  let bf16_tol = tolerance_for("bf16")
  assert_true(bf16_tol[0] == 5.0e-2)
  assert_eq(operator_groups().length(), 8)
}
