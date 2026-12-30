///|
/// `copy` keeps `requires_grad` but did not record a `grad_fn`, so the result was
/// a leaf wearing the flag: `backward()` seeded it, wrote its own `grad`, and had
/// nowhere to hand that gradient on. The source tensor never saw a gradient and
/// nothing raised -- the exact failure a user cannot notice, because the copy
/// says it wants gradients.
///
/// The siblings disagreed: `to` links the tape, `copy` claimed grad and then
/// stopped; `contiguous` detached until 0.1.434 (issue #6), when it was made to
/// reuse `copy` and keep the tape as well.
test "copy links the tape instead of stopping at a leaf" {
  let x = Tensor::from_data([1.0, 2.0, 3.0], [3], requires_grad=true)
  let c = x.copy()
  assert_true(c.requires_grad)
  assert_true(c.graph_size() == 2)
  assert_true(x.graph_size() == 1)
}

///|
/// Inside `no_grad` the copy must not record: a tensor that says
/// `requires_grad=false` while still pointing at its source is a misleading pair
/// of fields (and retains the source for the life of the copy). `to` already
/// settles this the same way.
test "copy under no_grad is a plain copy" {
  let x = Tensor::from_data([1.0, 2.0], [2], requires_grad=true)
  let c = @core.no_grad(() => x.copy())
  assert_false(c.requires_grad)
  assert_true(c.graph_size() == 1)
}

///|
/// Linking the tape must not turn the copy into an alias: `copy` is the API for
/// "give me the same values that I can write to", and the source buffer has to
/// stay untouched.
test "copy keeps its own buffer" {
  let x = Tensor::from_data([1.0, 2.0], [2])
  let c = x.copy()
  c.set_at([0], 99.0)
  assert_eq(x.get1(0), 1.0)
  assert_eq(c.get1(0), 99.0)
}
