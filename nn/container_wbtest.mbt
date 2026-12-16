///|
/// `Identity` has to be invisible: same values out, nothing to train, and no
/// change to the parameter total when it takes a slot in a stack.
test "identity passes values through and holds no parameters" {
  let id = Identity::new()
  let x = @tensor.Tensor::from_data([1.0, -2.0, 3.5, 0.0], [2, 2])
  let y = (id : &Module).forward(x)
  assert_true(y.shape == [2, 2])
  for i in 0..<x.numel() {
    assert_true(y.data[i] == x.data[i])
  }
  assert_eq((id : &Module).parameters().length(), 0)
  assert_eq(count_parameters(id), 0)
  assert_eq((id : &Module).name(), "Identity")
  // The training flag is accepted and stored, but cannot change the output.
  let layer : &Module = id
  layer.set_training(true)
  let trained = layer.forward(x)
  for i in 0..<x.numel() {
    assert_true(trained.data[i] == x.data[i])
  }
}

///|
/// A switched-off branch built from `Identity` and the real thing must be
/// interchangeable in everything a checkpoint or a summary can observe.
test "identity is a drop-in for a switched-off branch" {
  let hidden = 4
  let on : &Module = Linear::new(hidden, hidden, seed=7)
  let off : &Module = Identity::new()
  let a = Sequential::new([on, Identity::new()])
  let b = Sequential::new([Identity::new(), off])
  // Same depth and same description shape: only the parameter count differs.
  assert_eq(a.length(), b.length())
  assert_eq(count_parameters(b), 0)
  let x = @tensor.randn([3, hidden], seed=11)
  let out = (b : &Module).forward(x)
  for i in 0..<x.numel() {
    assert_true(out.data[i] == x.data[i])
  }
}

///|
/// The list is addressable, so a tensor can be routed to one block rather than
/// through all of them — the reason it is not just a `Sequential`.
test "module list reaches one block at a time" {
  let a = Linear::new(3, 3, seed=1)
  let b = Linear::new(3, 2, seed=2)
  let list = ModuleList::new([a, b])
  assert_eq(list.length(), 2)
  let x = @tensor.randn([2, 3], seed=5)
  let routed = list.apply_at(1, x)
  assert_true(routed.shape == [2, 2])
  let expected = (b : &Module).forward(x)
  for i in 0..<routed.numel() {
    assert_true(routed.data[i] == expected.data[i])
  }
  // Running the whole list stays sequential and remembers both biases.
  let whole = (list : &Module).forward(x)
  assert_true(whole.shape == [2, 2])
  // Parameter order follows the list: a, then b.
  assert_eq(list.params().length(), 4)
  assert_eq(count_parameters(list), 9 + 3 + 6 + 2)
}

///|
/// Out-of-range access has to fail loudly rather than wrap or return the last
/// block, because a silent wrap would route data through the wrong layer.
test "module list rejects a bad index" {
  let list = ModuleList::new([Linear::new(2, 2, seed=3)])
  let x = @tensor.randn([1, 2], seed=4)
  let negative = try {
    ignore(list.apply_at(-1, x))
    false
  } catch {
    @core.InvalidArgument(_) => true
    _ => false
  }
  assert_true(negative)
  let past_end = try {
    ignore(list.apply_at(1, x))
    false
  } catch {
    @core.InvalidArgument(_) => true
    _ => false
  }
  assert_true(past_end)
  let set_past_end = try {
    list.set_at(1, Linear::new(2, 2, seed=5))
    false
  } catch {
    @core.InvalidArgument(_) => true
    _ => false
  }
  assert_true(set_past_end)
}

///|
/// Replacing a block must change both the routing result and the parameter
/// total, otherwise `set_at` would be a no-op that looks like a mutation.
test "module list replacement takes effect" {
  let list = ModuleList::new([Linear::new(2, 4, seed=6)])
  assert_eq(count_parameters(list), 8 + 4)
  list.set_at(0, Linear::new(2, 3, seed=8))
  assert_eq(count_parameters(list), 6 + 3)
  let out = list.apply_at(0, @tensor.randn([2, 2], seed=9))
  assert_true(out.shape == [2, 3])
}

///|
/// Training mode is a property of the whole tree: a `Dropout` buried in a list
/// has to see the flag the list received, and freezing through a list has to
/// reach the inner weights.
test "training mode and freezing propagate through the list" {
  let drop = Dropout::new(0.5)
  let linear = Linear::new(4, 4, seed=10)
  let list = ModuleList::new([drop, linear])
  let x = @tensor.randn([8, 4], seed=12)
  let as_module : &Module = list
  as_module.set_training(true)
  let noisy = as_module.forward(x)
  as_module.set_training(false)
  let clean = as_module.forward(x)
  // Dropout in training mode zeroes some entries; eval mode returns the linear
  // output untouched, so the two runs differ.
  let mut differ = false
  for i in 0..<noisy.numel() {
    if noisy.data[i] != clean.data[i] {
      differ = true
    }
  }
  assert_true(differ)
  let before = count_trainable_parameters(list)
  assert_eq(before, 16 + 4)
  freeze(list)
  assert_eq(count_trainable_parameters(list), 0)
  unfreeze(list)
  assert_eq(count_trainable_parameters(list), before)
}

///|
/// The printed form is how a mismatch gets noticed in a failing test, so the
/// index and the child name both have to appear.
test "module list describes its children in order" {
  let list = ModuleList::new([
    Linear::new(2, 3, seed=13),
    ReLU::new(),
    Identity::new(),
  ])
  let text = list.describe()
  assert_true(text.contains("ModuleList("))
  assert_true(text.contains("(0): Linear"))
  assert_true(text.contains("(1): ReLU"))
  assert_true(text.contains("(2): Identity"))
  assert_eq((list : &Module).name(), "ModuleList")
}
