///|
/// S39: the parts of the tape that are not the tape -- leaf identity, the
/// gradient materialiser, the refusal path, and an inactive branch.
///
/// `backward()` gets the attention, but four smaller behaviours decide what a
/// caller can observe afterwards, and each returns a plausible value instead of
/// raising when it goes wrong:
///
///   `is_leaf` is the question an optimizer asks before touching a buffer. It is
///   `grad_fn is None`, so `copy()` is the awkward case: it carries
///   `requires_grad` across but attaches no closure, which makes the copy a new
///   starting point rather than a continuation. That is the intended semantics
///   and it is worth pinning, because the call reads like a value-preserving
///   move.
///
///   `grad_tensor()` returns `None` instead of raising when there is no gradient
///   -- that is the normal state before `backward()`. It also has to survive a
///   buffer that does not fit the shape, which is the only way `from_data` can
///   fail here and the reason its `catch` arm exists.
///
///   `backward()` on a constant names the call, not the tensor: with twenty
///   nodes in a graph, "tensor does not require grad" would not say which one.
///
///   An inactive branch -- a straight-through estimator, say, whose gradient is
///   zero by construction -- leaves its parent's gradient *unset*, not zero. The
///   walk must skip that node rather than treat "no gradient arrived" as a
///   crash, and the parent must stay `None` so a caller can tell the two apart.

///|
/// A masked activation: forwards positives, zero gradient where masked off.
fn mask_positive(x : Tensor) -> Tensor raise @core.TorchError {
  let n = x.numel()
  let data = Array::make(n, 0.0)
  for i in 0..<n {
    data[i] = if x.data[i] > 0.0 { x.data[i] } else { 0.0 }
  }
  tracked_output(data, x.shape, x.dtype, x.device, [x], fn(g) {
    let grad = Array::make(n, 0.0)
    for i in 0..<n {
      grad[i] = if x.data[i] > 0.0 { g[i] } else { 0.0 }
    }
    acc_grad(x, grad)
  })
}

///|
/// A plain scale by three, with the matching backward.
fn times_three(x : Tensor) -> Tensor raise @core.TorchError {
  let n = x.numel()
  let data = Array::make(n, 0.0)
  for i in 0..<n {
    data[i] = 3.0 * x.data[i]
  }
  tracked_output(data, x.shape, x.dtype, x.device, [x], fn(g) {
    let grad = Array::make(n, 0.0)
    for i in 0..<n {
      grad[i] = 3.0 * g[i]
    }
    acc_grad(x, grad)
  })
}

///|
/// A straight-through estimator: identity in value, zero gradient, and it does
/// not write anything into its parent at all.
fn straight_through(h : Tensor) -> Tensor raise @core.TorchError {
  tracked_output(h.data.copy(), h.shape, h.dtype, h.device, [h], fn(_g) {  })
}

///|
test "is_leaf separates created tensors from op outputs, and a copy keeps the tape" {
  let x = Tensor::from_data([1.0, 2.0], [2], requires_grad=true)
  assert_true(x.is_leaf())
  let activated = mask_positive(x)
  assert_false(activated.is_leaf())
  assert_true(activated.requires_grad)
  // 0.1.219 changed this: `copy` links the tape the way `to` does (see
  // docs/limits.md). It used to keep `requires_grad` and attach no closure, so
  // the copy was a leaf that collected the gradient and handed it to nobody --
  // `backward()` succeeded, the optimizer saw zeros, nothing raised.
  let copied = x.copy()
  assert_true(copied.requires_grad)
  assert_false(copied.is_leaf())
  let loss = times_three(copied)
  loss.backward_with(ones(loss.shape))
  assert_eq(x.grad.unwrap()[0], 3.0)
  assert_eq(copied.grad.unwrap()[0], 3.0)
}

///|
test "grad_tensor is None before backward, then a detached snapshot" {
  let x = Tensor::from_data([1.0, 2.0, 3.0], [3], requires_grad=true)
  // No gradient yet: absence, not a zero-filled tensor. An optimizer reads the
  // difference as "no step is defined".
  assert_true(x.grad_tensor() is None)
  let loss = times_three(x)
  loss.backward_with(ones(loss.shape))
  let snapshot = x.grad_tensor().unwrap()
  assert_eq(snapshot.shape[0], 3)
  for i in 0..<3 {
    assert_eq(snapshot.data[i], 3.0)
  }
  assert_false(snapshot.requires_grad)
  // Materialising copies: clearing the accumulator leaves the snapshot alone and
  // sends the accessor back to None.
  x.zero_grad()
  assert_true(x.grad_tensor() is None)
  assert_eq(snapshot.data[2], 3.0)
}

///|
test "a gradient buffer that does not fit the shape yields None, not a panic" {
  let x = Tensor::from_data([1.0, 2.0, 3.0], [3], requires_grad=true)
  // set_grad is an escape hatch, so it can be handed a buffer of the wrong size;
  // grad_tensor is where that has to degrade to None instead of aborting.
  x.set_grad([1.0, 2.0])
  assert_true(x.grad_tensor() is None)
  // A correct buffer through the same setter comes back, and the setter copies:
  // rewriting the caller's array afterwards must not reach the accumulator.
  let source = [7.0, 8.0, 9.0]
  x.set_grad(source)
  source[0] = -1.0
  assert_eq(x.grad_tensor().unwrap().data[0], 7.0)
}

///|
test "backward on a constant names the operation and mutates nothing" {
  let constant = Tensor::from_data([1.0, 2.0], [2])
  assert_false(constant.requires_grad)
  let message = try {
    constant.backward()
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(
    message, "InvalidArgument: backward() called on a tensor that does not require grad",
  )
  // The refusal precedes the graph walk, so no seed was written.
  assert_true(constant.grad is None)
}

///|
test "an inactive branch leaves its parent unset, and the walk skips it" {
  let x = Tensor::from_data([1.0, 2.0], [2], requires_grad=true)
  let hidden = times_three(x)
  // Straight-through: hidden is a parent with a grad_fn of its own, but nothing
  // ever writes into it. Its own closure is therefore never invoked, and x must
  // stay unset rather than collect a phantom zero.
  let out = straight_through(hidden)
  assert_true(out.requires_grad)
  assert_eq(out.graph_size(), 3)
  out.backward_with(ones(out.shape))
  assert_true(hidden.grad is None)
  assert_true(x.grad is None)
  // A live branch through the same node still works: the skip is local.
  let live = times_three(hidden)
  live.backward_with(ones(live.shape))
  assert_eq(hidden.grad.unwrap()[0], 3.0)
  assert_eq(x.grad.unwrap()[0], 9.0)
}

///|
test "zero_grads clears every parameter and the graph refills on a second pass" {
  let a = Tensor::from_data([1.0], [1], requires_grad=true)
  let b = Tensor::from_data([2.0], [1], requires_grad=true)
  let loss = tracked_output([3.0], [1], a.dtype, a.device, [a, b], fn(g) {
    acc_grad(a, g)
    acc_grad(b, g)
  })
  loss.backward()
  assert_true(a.grad is Some(_))
  assert_true(b.grad is Some(_))
  zero_grads([a, b])
  assert_true(a.grad is None)
  assert_true(b.grad is None)
  // The tape survives clearing: a second backward refills both buffers.
  loss.backward()
  assert_eq(a.grad.unwrap()[0], 1.0)
  assert_eq(b.grad.unwrap()[0], 1.0)
}
