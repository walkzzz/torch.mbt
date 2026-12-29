///|
/// S258: the comparison family — five predicates over one broadcast pass.
///
/// `equal_mask` was the only comparison in the library, so every downstream
/// threshold ("keep scores above p", "drop rows below eps") had to be written as
/// a caller-side loop, and a loop is where the broadcast gets lost. These tests
/// pin three things the four new kernels share: the predicate per element, the
/// broadcast shape, and the `NaN` answer.
test "less / greater / less_equal / greater_equal judge element by element" {
  let a = @tensor.Tensor::from_data([1.0, 5.0, 3.0], [3])
  let b = @tensor.Tensor::from_data([2.0, 5.0, 1.0], [3])
  assert_eq(less(a, b).data, [1.0, 0.0, 0.0])
  assert_eq(greater(a, b).data, [0.0, 0.0, 1.0])
  // `<=` and `>=` are not the negations of `>` and `<` at equality: this pair is
  // the reason they are kernels rather than caller-side `!`.
  assert_eq(less_equal(a, b).data, [1.0, 1.0, 0.0])
  assert_eq(greater_equal(a, b).data, [0.0, 1.0, 1.0])
  // A mask carries no gradient: it is a decision, and a differentiable decision
  // is the straight-through estimator, which nobody asked for here.
  let m = less(a, b)
  assert_true(!m.requires_grad)
  assert_true(m.grad_fn is None)
  assert_true(m.dtype == @core.F32)
}

///|
test "the comparison family broadcasts, and the shape is the broadcast one" {
  let col = @tensor.Tensor::from_data([1.0, 4.0], [2, 1])
  let row = @tensor.Tensor::from_data([2.0, 4.0, 6.0], [1, 3])
  let lt = less(col, row)
  assert_eq(lt.shape, [2, 3])
  assert_eq(lt.data, [1.0, 1.0, 1.0, 0.0, 0.0, 1.0])
  let ge = greater_equal(col, row)
  assert_eq(ge.shape, [2, 3])
  assert_eq(ge.data, [0.0, 0.0, 0.0, 1.0, 1.0, 0.0])
}

///|
test "NaN is false on every side, which is what separates less from !greater_equal" {
  let nan = 0.0 / 0.0
  let x = @tensor.Tensor::from_data([nan, 1.0], [2])
  let y = @tensor.Tensor::from_data([nan, 2.0], [2])
  // NaN < anything, NaN > anything, NaN <= anything, NaN >= anything: all 0.
  assert_eq(less(x, y).data, [0.0, 1.0])
  assert_eq(greater(x, y).data, [0.0, 0.0])
  assert_eq(less_equal(x, y).data, [0.0, 1.0])
  assert_eq(greater_equal(x, y).data, [0.0, 0.0])
  assert_eq(equal_mask(x, y).data, [0.0, 0.0])
  // The trap: `!greater_equal` is NOT `less` — at NaN the first is 1.0 and the
  // second is 0.0. Writing `<` as `!>=` is the mistake this assertion catches.
  let not_ge = if greater_equal(x, y).data[0] == 0.0 { 1.0 } else { 0.0 }
  assert_eq(not_ge, 1.0)
  assert_eq(less(x, y).data[0], 0.0)
  assert_true(not_ge != less(x, y).data[0])
}

///|
test "a mask is 0 or 1 only, for every predicate and every sign of zero" {
  let a = @tensor.Tensor::from_data([0.0, -0.0, 1.0, -1.0], [2, 2])
  let b = @tensor.Tensor::from_data([0.0, 0.0, 2.0, 0.0], [2, 2])
  for
    mask in [
      less(a, b),
      greater(a, b),
      less_equal(a, b),
      greater_equal(a, b),
      equal_mask(a, b),
    ] {
    for v in mask.data {
      assert_true(v == 0.0 || v == 1.0)
    }
  }
  // -0.0 == 0.0 is true in IEEE, so equality must say 1.0 rather than carry the
  // sign of zero into the answer.
  assert_eq(
    equal_mask(
      @tensor.Tensor::from_data([-0.0], [1]),
      @tensor.Tensor::from_data([0.0], [1]),
    ).data,
    [1.0],
  )
}
