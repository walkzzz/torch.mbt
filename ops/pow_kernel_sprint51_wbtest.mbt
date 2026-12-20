///|
/// S51: `pow_kernel`'s folded exponents and its target-dispatched general path.
///
/// `pow_kernel` folds `2`, `3`, `1`, `0` and `0.5` on every target because that
/// is exact and cheaper, then sends a general exponent with a negative base to
/// `@math.pow` and a non-negative base to `pow_kernel_nonneg`. The folded arms
/// had no direct test through `pow_scalar`; a wrong fold returns a plausible
/// number without throwing, so each exponent is pinned to its exact value and
/// the general path is checked on both signs. The two `#cfg(not(target="native"))`
/// forwarding bodies cannot be compiled on native and are recorded in
/// `docs/limits.md`; the wasm / wasm-gc / js test runs cover them.

///|
fn pow_close(a : Double, b : Double) -> Bool {
  (a - b).abs() < 1.0e-5
}

///|
test "constant exponents take the folded paths" {
  let x = @tensor.Tensor::from_data([-2.0, 0.0, 4.0], [3])
  let one = pow_scalar(x, 1.0)
  assert_true(pow_close(one.get1(0), -2.0))
  assert_true(pow_close(one.get1(1), 0.0))
  assert_true(pow_close(one.get1(2), 4.0))
  let zero = pow_scalar(x, 0.0)
  for i in 0..<3 {
    assert_true(pow_close(zero.get1(i), 1.0))
  }
  let square = pow_scalar(x, 2.0)
  assert_true(pow_close(square.get1(0), 4.0))
  assert_true(pow_close(square.get1(1), 0.0))
  assert_true(pow_close(square.get1(2), 16.0))
  let cube = pow_scalar(x, 3.0)
  assert_true(pow_close(cube.get1(0), -8.0))
  assert_true(pow_close(cube.get1(1), 0.0))
  assert_true(pow_close(cube.get1(2), 64.0))
  let positives = @tensor.Tensor::from_data([4.0, 9.0, 0.25], [3])
  let roots = pow_scalar(positives, 0.5)
  assert_true(pow_close(roots.get1(0), 2.0))
  assert_true(pow_close(roots.get1(1), 3.0))
  assert_true(pow_close(roots.get1(2), 0.5))
}

///|
test "general exponents use the platform kernel on both base signs" {
  let positive = @tensor.Tensor::from_data([4.0, 9.0], [2])
  let tuned = pow_scalar(positive, 1.5)
  assert_true(pow_close(tuned.get1(0), 8.0))
  assert_true(pow_close(tuned.get1(1), 27.0))
  let negative = @tensor.Tensor::from_data([-2.0, -4.0], [2])
  let inverse = pow_scalar(negative, -1.0)
  assert_true(pow_close(inverse.get1(0), -0.5))
  assert_true(pow_close(inverse.get1(1), -0.25))
}

///|
test "pow_scalar differentiates through the general kernel" {
  let x = @tensor.Tensor::from_data([4.0, 9.0], [2], requires_grad=true)
  let y = pow_scalar(x, 0.5)
  sum(y).backward()
  match x.grad {
    Some(g) => {
      assert_true(pow_close(g[0], 0.25))
      assert_true(pow_close(g[1], 1.0 / 6.0))
    }
    None => fail("pow_scalar produced no gradient")
  }
}
