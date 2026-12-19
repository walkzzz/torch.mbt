///|
/// S36: moving a tensor between devices, and letting go of the graph.
///
/// `to(device)` is what a user reaches for when they want "the same tensor over
/// there". Two of its properties are easy to get wrong and both are observable:
///
///   it is a *move*, so the values must survive and the buffers must not be
///   shared -- writing through the result cannot reach the source, otherwise a
///   device transfer would alias two devices onto one array.
///
///   it keeps the graph. A transfer in the middle of a model is part of the
///   forward pass, so gradients must flow back through it; the linkage is added
///   explicitly (`parents` + `grad_fn`) rather than inherited from `from_data`.
///
/// The exception is `no_grad`: inside it the transfer drops the link on purpose,
/// which is what makes inference cheap. That conjunction
/// (`requires_grad && is_grad_enabled()`) is a single boolean and a silent place
/// to lose it.

///|
test "a device move keeps the values, requires_grad and dtype, and copies the buffer" {
  let x = Tensor::from_data([1.0, -2.0, 3.0], [3], requires_grad=true)
  let moved = x.to(@core.Device::WASM)
  assert_eq(moved.device.to_str(), "wasm")
  assert_eq(x.device.to_str(), "cpu")
  assert_eq(moved.dtype.to_str(), "f32")
  assert_true(moved.requires_grad)
  for i in 0..<3 {
    assert_eq(moved.data[i], x.data[i])
  }
  // The buffer is a copy: a write through the moved tensor must not reach the
  // source, or two devices would end up aliasing one array.
  moved.data[0] = 99.0
  assert_eq(x.data[0], 1.0)
  assert_true(moved.id != x.id)
}

///|
test "gradients flow back through a device move" {
  let x = Tensor::from_data([1.0, -2.0, 3.0], [3], requires_grad=true)
  let y = x.to(@core.Device::WASM)
  assert_true(y.parents.length() == 1)
  assert_true(y.grad_fn is Some(_))
  // sum(y): the node's own derivative is one in every coordinate, and the
  // transfer's `grad_fn` has to carry it back to `x`.
  let total = y.data[0] + y.data[1] + y.data[2]
  let loss = tracked_output(
    [total],
    [1],
    @core.DType::F32,
    @core.Device::CPU,
    [y],
    fn(g) { acc_grad(y, [g[0], g[0], g[0]]) },
  )
  loss.backward()
  let grads = match x.grad {
    Some(g) => g
    None => []
  }
  // A move does not scale anything, so the gradient arrives unchanged.
  assert_eq(grads.length(), 3)
  for i in 0..<3 {
    assert_true((grads[i] - 1.0).abs() < 1.0e-9)
  }
}

///|
test "inside no_grad the move drops the link" {
  let x = Tensor::from_data([1.0, -2.0, 3.0], [3], requires_grad=true)
  let quiet = @core.no_grad(fn() raise @core.TorchError {
    x.to(@core.Device::WASM)
  })
  // The values and the device still travel; only the graph is dropped.
  assert_eq(quiet.data[0], 1.0)
  assert_eq(quiet.device.to_str(), "wasm")
  assert_true(!quiet.requires_grad)
  assert_true(quiet.grad_fn is None)
  assert_eq(quiet.parents.length(), 0)
}

///|
test "detach drops the graph but shares the buffer" {
  let x = Tensor::from_data([1.0, -2.0, 3.0], [3], requires_grad=true)
  let bare = x.detach()
  assert_true(!bare.requires_grad)
  assert_true(bare.grad_fn is None)
  assert_eq(bare.parents.length(), 0)
  assert_eq(bare.shape.length(), 1)
  assert_true(bare.id != x.id)
  // Sharing is the point of `detach`: it is a view for inference, not a copy.
  // Writing through it therefore *does* reach the source, unlike `to`.
  bare.data[0] = 42.0
  assert_eq(x.data[0], 42.0)
}

///|
test "l2_distance is the plain Euclidean norm, and refuses mismatched shapes" {
  let a = Tensor::from_data([0.0, 0.0], [2])
  let b = Tensor::from_data([3.0, 4.0], [2])
  assert_eq(a.l2_distance(b), 5.0)
  assert_eq(b.l2_distance(a), 5.0)
  let wider = Tensor::from_data([1.0, 2.0, 3.0], [3])
  let message = try {
    ignore(a.l2_distance(wider))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(message, "ShapeMismatch: l2_distance requires equal shapes")
}
