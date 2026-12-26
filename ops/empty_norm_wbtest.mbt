///|
/// Normalising an empty slice is the shape a caller reaches by accident: a
/// collated batch whose feature or class axis collapsed, a padded tensor that
/// shrank to zero, a `softmax` applied after a mask removed every column.
///
/// Both kernels used to compute `numel / (dim_size * inner)` before looking at
/// the size, so a zero-width dimension divided by zero and the *process* died
/// with `0xc0000094` -- an integer trap, not a `TorchError`, so not even a
/// `try` around the call could catch it. The guard now comes before the
/// division and the contract is the elementwise one: empty in, empty out, same
/// shape, same dtype, and a gradient of the same (empty) length.
test "softmax keeps an empty dimension empty instead of dividing by zero" {
  let t : @tensor.Tensor = @tensor.zeros([3, 0])
  let out = softmax(t)
  assert_eq(out.shape, t.shape)
  assert_eq(out.numel(), 0)
  // Rank-1 empty and a middle empty axis go through the same guard.
  assert_eq(softmax(@tensor.zeros([0])).numel(), 0)
  let mid : @tensor.Tensor = @tensor.zeros([2, 0, 3])
  let mid_out = softmax(mid, dim=1)
  assert_eq(mid_out.shape, mid.shape)
  assert_eq(mid_out.numel(), 0)
}

///|
test "log_softmax keeps an empty dimension empty instead of dividing by zero" {
  let t : @tensor.Tensor = @tensor.zeros([2, 0])
  let out = log_softmax(t)
  assert_eq(out.shape, t.shape)
  assert_eq(out.numel(), 0)
  assert_eq(log_softmax(@tensor.zeros([0])).numel(), 0)
}

///|
test "an empty normalisation keeps the dtype it was given" {
  let t : @tensor.Tensor = @tensor.zeros([2, 0], dtype=@core.F16)
  assert_eq(softmax(t).dtype.to_str(), "f16")
  assert_eq(log_softmax(t).dtype.to_str(), "f16")
}

///|

///|
test "backward through an empty softmax accumulates an empty gradient" {
  let t : @tensor.Tensor = @tensor.zeros([3, 0], requires_grad=true)
  let loss = sum(softmax(t))
  assert_eq(loss.data[0], 0.0)
  loss.backward()
  match t.grad {
    Some(g) => assert_eq(g.length(), 0)
    None => fail("softmax left no gradient buffer at all")
  }
}

///|
/// The zero-width branch of `log_softmax` is the same early return as
/// `softmax`, but its backward closure had never been executed: the forward
/// tests stopped at shape/numel and the backward test above only covered
/// `softmax`. Running `backward` through the empty `log_softmax` pins the
/// zero-gradient contract for the second normalisation too.
test "backward through an empty log_softmax accumulates an empty gradient" {
  let t : @tensor.Tensor = @tensor.zeros([3, 0], requires_grad=true)
  let loss = sum(log_softmax(t))
  assert_eq(loss.data[0], 0.0)
  loss.backward()
  match t.grad {
    Some(g) => assert_eq(g.length(), 0)
    None => fail("log_softmax left no gradient buffer at all")
  }
}

///|
/// `log` floors at `-1e30` instead of returning `-inf`, a deliberate departure
/// from PyTorch that the public surface had never been pinned on: a `-inf` from
/// a dead class turns the very next subtraction into `NaN` and takes the whole
/// row with it, while a large finite floor keeps the arithmetic defined. The
/// cost is that the floor is a magic number a reader has to look up, so both
/// halves are asserted here.
test "log floors non-positive input at minus 1e30 instead of going infinite" {
  // The buffer is f32, so the stored floor is `-1.0000000150474662e30`; the
  // assertion is on the value being that finite floor, not on bit equality.
  let floor = fn(v : Double) -> Bool {
    v.is_finite() && (v + 1.0e30).abs() < 1.0e24
  }
  assert_true(floor(log(@tensor.zeros([1])).data[0]))
  assert_true(floor(log(@tensor.Tensor::from_data([-1.0], [1])).data[0]))
  // The floor is the only thing that changed: positive input still goes through
  // the fast logarithm.
  assert_true(
    (log(@tensor.Tensor::from_data([2.718281828459045], [1])).data[0] - 1.0).abs() <
    1.0e-6,
  )
}

///|
/// The flip side of the floor, stated next to it so the two are read together:
/// a saturated `Infinity` arriving at a normalisation makes every element in
/// that slice `NaN`, because `max` is `Infinity` and `Infinity - Infinity` is
/// not a number. There is no clamping here -- the input was already out of
/// range at the write.
test "softmax on a saturated row is NaN, not a clamped distribution" {
  let inf = @tensor.Tensor::from_data([1.0e39], [1])
  assert_true(softmax(inf).data[0].is_nan())
  let mixed = @tensor.Tensor::from_data([1.0e39, 0.0], [1, 2])
  let out = softmax(mixed, dim=1)
  assert_true(out.get2(0, 0).is_nan())
  assert_true(out.get2(0, 1).is_nan())
}
