///|
/// The two containers in this package are the only modules whose contents change
/// after construction, and the composite blocks are the only ones that stack
/// other modules. Both surfaces had been left untested: `Sequential::push` and
/// `ModuleList::push` / `set_at` never ran, and the `Module` impls of
/// `MultiheadAttention` and `TransformerBlock` were never driven, so the
/// `forward` wrapper and the feed-forward width guard were dead code.
///
/// These tests drive that surface and, more importantly, check that mutation
/// actually reaches the parameters and the forward pass instead of only the
/// length counter.
fn container_error(f : () -> Unit raise @core.TorchError) -> String {
  try {
    f()
    "no error"
  } catch {
    @core.InvalidArgument(m) => m
    @core.ShapeMismatch(m) => m
    _ => "wrong error type"
  }
}

///|
fn container_gap(a : @tensor.Tensor, b : @tensor.Tensor) -> Double {
  let mut worst = 0.0
  for i in 0..<a.data.length() {
    let d = (a.data[i] - b.data[i]).abs()
    if d > worst {
      worst = d
    }
  }
  worst
}

///|
test "pushing into a stack changes what it runs" {
  let first = Linear::new(4, 4, seed=6100)
  let stack = Sequential::new([first])
  assert_eq(stack.length(), 1)
  assert_eq(stack.params().length(), 2)
  let x = @tensor.ones([2, 4])
  let before = stack.apply(x)
  assert_eq(before.shape[0], 2)
  assert_eq(before.shape[1], 4)
  // A layer with no parameters still joins the run.
  stack.push(ReLU::new())
  assert_eq(stack.length(), 2)
  assert_eq(stack.params().length(), 2)
  assert_true(stack.describe().find("(1):") is Some(_))
  // A layer with parameters extends the parameter list as well.
  let third = Linear::new(4, 2, seed=6150)
  stack.push(third)
  assert_eq(stack.length(), 3)
  assert_eq(stack.params().length(), 4)
  let after = stack.apply(x)
  assert_eq(after.shape[0], 2)
  assert_eq(after.shape[1], 2)
  // The pushed parameter tensors are the ones the optimiser would see.
  let third_module : &Module = third
  let seen = stack.params()
  let owned = third_module.parameters()
  assert_true(container_gap(seen[2], owned[0]) == 0.0)
  assert_true(container_gap(seen[3], owned[1]) == 0.0)
  // Re-running the grown stack is deterministic.
  assert_true(container_gap(after, stack.apply(x)) == 0.0)
}

///|
test "a module list runs one block at a time" {
  let a = Linear::new(3, 3, seed=6200)
  let b = Linear::new(3, 3, seed=6300)
  let list = ModuleList::new([a, b])
  assert_eq(list.length(), 2)
  let x = @tensor.ones([2, 3])
  let a_module : &Module = a
  let single = list.apply_at(0, x)
  assert_true(container_gap(single, a_module.forward(x)) == 0.0)
  // One block, not the whole stack.
  assert_true(container_gap(list.apply(x), single) > 0.0)
  assert_eq(
    container_error(() => ignore(list.apply_at(2, x))),
    "module list index 2 out of range for 2 modules",
  )
  let c = Linear::new(3, 3, seed=6400)
  let c_module : &Module = c
  list.push(c)
  assert_eq(list.length(), 3)
  assert_eq(list.params().length(), 6)
  assert_true(container_gap(list.apply_at(2, x), c_module.forward(x)) == 0.0)
  // Replacing a slot rewrites what that slot runs.
  list.set_at(0, c)
  assert_eq(list.get(0).name(), c_module.name())
  assert_eq(
    container_error(() => ignore(list.set_at(3, c))),
    "module list index 3 out of range for 3 modules",
  )
}

///|
test "attention forwards like it applies, and only the rank is refused" {
  let mha = MultiheadAttention::new(4, 2, seed=6500)
  let mha_module : &Module = mha
  let x = @tensor.ones([1, 3, 4])
  let via_forward = mha_module.forward(x)
  assert_eq(via_forward.shape[0], 1)
  assert_eq(via_forward.shape[1], 3)
  assert_eq(via_forward.shape[2], 4)
  assert_true(container_gap(via_forward, mha.apply(x)) == 0.0)
  // Four projections, two tensors each.
  assert_eq(mha_module.parameters().length(), 8)
  assert_eq(
    container_error(() => ignore(MultiheadAttention::new(4, 0))),
    "MultiheadAttention needs at least one head",
  )
  assert_eq(
    container_error(() => ignore(MultiheadAttention::new(6, 4))),
    "embed_dim 6 must be divisible by heads 4",
  )
  // 0.1.403 (G10): batch > 1 is no longer refused -- S? pinned it as a contract
  // and this test predicted the change. What stays refused is the *rank*: a
  // `[T, D]` input is ambiguous about whether `T` is the batch, so it must be
  // spelled as `[1, T, D]`.
  assert_eq(
    container_error(() => ignore(mha.apply(@tensor.ones([3, 4])))),
    "MultiheadAttention expects a [B, T, D] input, got [3, 4]",
  )
  // A legal batch is accepted and keeps its leading axis.
  assert_eq(mha.apply(@tensor.ones([2, 3, 4])).shape, [2, 3, 4])
}

///|
test "a transformer block refuses a negative feed-forward width" {
  assert_eq(
    container_error(() => ignore(TransformerBlock::new(4, 2, ffn_dim=-1))),
    "TransformerBlock needs a positive ffn width",
  )
  let block = TransformerBlock::new(4, 2, ffn_dim=6, seed=6600)
  let block_module : &Module = block
  let x = @tensor.ones([1, 2, 4])
  let via_forward = block_module.forward(x)
  assert_eq(via_forward.shape[0], 1)
  assert_eq(via_forward.shape[1], 2)
  assert_eq(via_forward.shape[2], 4)
  assert_true(container_gap(via_forward, block.apply(x)) == 0.0)
  // Two norms, four attention projections, two feed-forward layers.
  assert_eq(block_module.parameters().length(), 16)
  block_module.set_training(false)
  assert_true(container_gap(block_module.forward(x), via_forward) == 0.0)
  assert_eq(
    container_error(() => ignore(block.apply(@tensor.ones([1, 2, 3])))),
    "TransformerBlock expects [1, T, 4], got [1, 2, 3]",
  )
}
