///|
/// Broadcasting an empty operand is how a collated batch reaches an elementwise
/// kernel: `[0, 3]` data against a `[3]` bias, `[2, 0]` against a scalar-ish
/// `[1]`. Both used to die with `PanicError` from an out-of-bounds read, because
/// `broadcast_shape` resolved `0` against `1` by taking the larger number and
/// so declared a *non-empty* output for an empty input.
///
/// The contract these tests pin is the one NumPy and PyTorch share: a zero
/// dimension survives broadcasting, the output is empty with the reconciled
/// shape, and the gradient of an empty output has the length of its operand.
fn empty_elem_text(f : () -> @tensor.Tensor raise @core.TorchError) -> String {
  try {
    let t = f()
    "ok shape=\{@core.shape_to_str(t.shape)} numel=\{t.numel()}"
  } catch {
    e => "err \{e.to_str()}"
  }
}

///|
test "an empty operand keeps the output empty when broadcast against a row" {
  let empty : @tensor.Tensor = @tensor.zeros([0, 3])
  let row : @tensor.Tensor = @tensor.ones([3])
  assert_eq(empty_elem_text(() => add(empty, row)), "ok shape=[0, 3] numel=0")
  assert_eq(empty_elem_text(() => mul(empty, row)), "ok shape=[0, 3] numel=0")
  assert_eq(empty_elem_text(() => sub(row, empty)), "ok shape=[0, 3] numel=0")
  assert_eq(empty_elem_text(() => div(empty, row)), "ok shape=[0, 3] numel=0")
  // A trailing zero axis against a `[1]` scalar: the shape must not widen to 1.
  let trailing : @tensor.Tensor = @tensor.zeros([2, 0])
  assert_eq(
    empty_elem_text(() => add(trailing, @tensor.ones([1]))),
    "ok shape=[2, 0] numel=0",
  )
  assert_eq(
    empty_elem_text(() => add(@tensor.ones([1]), trailing)),
    "ok shape=[2, 0] numel=0",
  )
}

///|
test "gradients of an empty broadcast stay empty on both sides" {
  let a : @tensor.Tensor = @tensor.zeros([0, 3], requires_grad=true)
  let b : @tensor.Tensor = @tensor.ones([3], requires_grad=true)
  let loss = sum(add(a, b))
  assert_eq(loss.data[0], 0.0)
  loss.backward()
  match a.grad {
    Some(g) => assert_eq(g.length(), 0)
    None => fail("empty operand received no gradient buffer")
  }
  // The row operand really was broadcast, so its gradient is the zero row.
  match b.grad {
    Some(g) => {
      assert_eq(g.length(), 3)
      assert_eq(g[0], 0.0)
    }
    None => fail("broadcast row received no gradient buffer")
  }
}

///|
/// `masked_fill`, `select` and `equal_mask` all reconcile shapes through the
/// same helper, so the empty case is asserted once per entry point.
test "shape-reconciling index kernels survive an empty operand" {
  let empty : @tensor.Tensor = @tensor.zeros([2, 0])
  assert_eq(
    empty_elem_text(() => masked_fill(empty, @tensor.zeros([2, 0]))),
    "ok shape=[2, 0] numel=0",
  )
  assert_eq(
    empty_elem_text(() => masked_fill(empty, @tensor.zeros([1]))),
    "ok shape=[2, 0] numel=0",
  )
  let z : @tensor.Tensor = @tensor.zeros([0])
  assert_eq(empty_elem_text(() => select(z, z, z)), "ok shape=[0] numel=0")
  assert_eq(empty_elem_text(() => equal_mask(z, z)), "ok shape=[0] numel=0")
}

///|
/// `layer_norm` centres the flattened input against a per-row mean, which is a
/// `[N, D]` minus `[N, 1]` broadcast. With `N = 0` that subtraction is exactly
/// the empty broadcast above, so the crash it used to hit had the same root and
/// the same fix: an empty batch normalises to an empty batch.
test "layer_norm on an empty batch returns an empty batch" {
  let empty : @tensor.Tensor = @tensor.zeros([0, 3])
  let gamma : @tensor.Tensor = @tensor.ones([3])
  let beta : @tensor.Tensor = @tensor.zeros([3])
  assert_eq(
    empty_elem_text(() => layer_norm(empty, gamma, beta)),
    "ok shape=[0, 3] numel=0",
  )
  // A zero-width last dimension has no mean to take, and it never did.
  assert_eq(
    empty_elem_text(() => {
      layer_norm(@tensor.zeros([2, 0]), @tensor.zeros([0]), @tensor.zeros([0]))
    }),
    "err ShapeMismatch: cannot infer shape [-1, 0]",
  )
}
