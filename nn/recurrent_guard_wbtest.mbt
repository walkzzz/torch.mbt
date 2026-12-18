///|
/// The recurrent cells and GroupNorm each expose two surfaces: the inherent
/// `apply` that takes an optional state (or nothing) and the `Module` impl whose
/// `forward` takes only the input. The `Module` surface had never been executed,
/// so a divergence between the two directions was invisible, and the size guards
/// in both cell constructors were only ever run on valid sizes.
///
/// These tests drive the `Module` path and pin the four refusals, so the two
/// surfaces are known to agree and the guards are known to fire.
fn recurrent_types(f : () -> Unit raise @core.TorchError) -> String {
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
test "both cell constructors refuse a non-positive size" {
  // The guard is one condition over two arguments, so it must fire from either
  // side, and it names no number: there is nothing to choose between them.
  assert_eq(
    recurrent_types(() => ignore(GRUCell::new(0, 4))),
    "GRUCell sizes must be positive",
  )
  assert_eq(
    recurrent_types(() => ignore(GRUCell::new(4, 0))),
    "GRUCell sizes must be positive",
  )
  assert_eq(
    recurrent_types(() => ignore(LSTMCell::new(0, 4))),
    "LSTMCell sizes must be positive",
  )
  assert_eq(
    recurrent_types(() => ignore(LSTMCell::new(4, -1))),
    "LSTMCell sizes must be positive",
  )
}

///|
test "the module surface of a recurrent cell returns what apply returns" {
  let x = @tensor.ones([2, 3])
  let gru = GRUCell::new(3, 5, seed=17)
  let cell : &Module = gru
  let via_forward = cell.forward(x)
  let via_apply = gru.apply(x)
  assert_eq(via_forward.shape, via_apply.shape)
  for i in 0..<via_forward.data.length() {
    assert_true((via_forward.data[i] - via_apply.data[i]).abs() < 1.0e-12)
  }
  // The hidden state is what `forward` returns; the cell state of an LSTM is
  // dropped, and its shape is the same [B, hidden].
  let lstm = LSTMCell::new(3, 4, seed=19)
  let lstm_module : &Module = lstm
  let h = lstm_module.forward(x)
  let (h_apply, _) = lstm.apply(x)
  assert_eq(h.shape, h_apply.shape)
  for i in 0..<h.data.length() {
    assert_true((h.data[i] - h_apply.data[i]).abs() < 1.0e-12)
  }
}

///|
test "a cell state of the wrong shape is refused with both sizes" {
  let x = @tensor.ones([2, 3])
  let gru = GRUCell::new(3, 5, seed=23)
  assert_eq(
    recurrent_types(() => ignore(gru.apply(x, state=Some(@tensor.ones([2, 4]))))),
    "GRUCell state must be [2, 5], got [2, 4]",
  )
  // A bad input is caught before the state is read.
  assert_eq(
    recurrent_types(() => ignore(gru.apply(@tensor.ones([3])))),
    "GRUCell expects [B, 3], got [3]",
  )
  let lstm = LSTMCell::new(3, 5, seed=29)
  let good_h = @tensor.ones([2, 5])
  // The check runs over both halves, so a bad cell state is refused even when
  // the hidden state is right, and vice versa.
  assert_eq(
    recurrent_types(() => {
      ignore(lstm.apply(x, state=Some((good_h, @tensor.ones([2, 1])))))
    }),
    "LSTMCell state must be [2, 5], got [2, 1]",
  )
  assert_eq(
    recurrent_types(() => {
      ignore(lstm.apply(x, state=Some((@tensor.ones([1, 5]), good_h))))
    }),
    "LSTMCell state must be [2, 5], got [1, 5]",
  )
}

///|
test "group norm refuses a zero group count before any division" {
  // Zero groups would divide by zero when the slab width is computed, so this
  // guard has to be the first one.
  assert_eq(
    recurrent_types(() => ignore(GroupNorm::new(0, 4))),
    "GroupNorm needs at least one group",
  )
  assert_eq(
    recurrent_types(() => ignore(GroupNorm::new(4, 6))),
    "GroupNorm needs channels 6 divisible by groups 4",
  )
}

///|
test "group norm forward equals apply and exposes gamma then beta" {
  let values : Array[Double] = []
  for i in 0..<8 {
    values.push(i.to_double() / 4.0 - 0.5)
  }
  let x = @tensor.Tensor::from_data(values, [1, 4, 1, 2])
  let gn = GroupNorm::new(2, 4)
  let gn_module : &Module = gn
  let via_forward = gn_module.forward(x)
  let via_apply = gn.apply(x)
  assert_eq(via_forward.shape, via_apply.shape)
  for i in 0..<via_forward.data.length() {
    assert_true((via_forward.data[i] - via_apply.data[i]).abs() < 1.0e-12)
  }
  // gamma first, beta second, in that order: that is the order an optimizer and
  // a checkpoint both depend on.
  let params = gn_module.parameters()
  assert_eq(params.length(), 2)
  for v in params[0].data {
    assert_true((v - 1.0).abs() < 1.0e-12)
  }
  for v in params[1].data {
    assert_true(v.abs() < 1.0e-12)
  }
  // GroupNorm has no running statistic, so the training flag must not move it.
  let before = gn_module.forward(x).data.copy()
  gn_module.set_training(false)
  let after = gn_module.forward(x).data.copy()
  for i in 0..<before.length() {
    assert_true((before[i] - after[i]).abs() < 1.0e-12)
  }
}
