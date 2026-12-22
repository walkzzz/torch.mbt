///|
/// S61: the parts of a module that only exist through the `Module` trait.
///
/// Every layer in this package has a concrete `apply` that the training code calls,
/// and a `Module` impl that a user who holds `&Module` gets instead. Those trait
/// methods -- `forward`, `set_training`, `name` -- were the last unreached lines in
/// `nn/`, which means nobody had ever confirmed that the dispatch actually works for
/// them: a `LayerNorm` used inside a `Sequential` goes through `forward`, not
/// `apply`, and a `Sequential` inside another `Sequential` is named through `name`.
///
/// `load_parameters` is here for its one remaining payload refusal: a document that
/// carries the right format tag but no tensor list.

///|
test "LayerNorm's trait forward is its apply" {
  let ln = LayerNorm::new(2)
  let x = @tensor.Tensor::from_data([1.0, 2.0, 3.0, 4.0], [2, 2])
  let via_apply = ln.apply(x)
  // `forward` is what a `Sequential` calls; it must be the same normalisation, not a
  // second implementation that could drift from `apply`. Reached through `&Module`,
  // because that is the only way a caller can hold the layer.
  let as_module : &Module = ln
  let via_trait = as_module.forward(x)
  for k in 0..<4 {
    assert_true((via_apply.data[k] - via_trait.data[k]).abs() < 1.0e-7)
  }
  // Each row is centred: [-1, 1] over a variance of a quarter, so the row sums to 0.
  assert_true((via_trait.data[0] + via_trait.data[1]).abs() < 1.0e-6)
  assert_true((via_trait.data[2] + via_trait.data[3]).abs() < 1.0e-6)
}

///|
test "Sequential names itself without touching its modules" {
  let seq = Sequential::new([Linear::new(2, 2, seed=71), ReLU::new()])
  // The name is a fixed label: a nested `Sequential` must not print its children,
  // or a deep stack would produce a name that grows with every layer added.
  let as_module : &Module = seq
  assert_eq(as_module.name(), "Sequential")
  assert_eq(seq.length(), 2)
}

///|
test "MultiheadAttention's set_training is a no-op it can survive" {
  let mha = MultiheadAttention::new(4, 2, seed=73)
  let x = @tensor.Tensor::from_data([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], [
    1, 2, 4,
  ])
  let eval_out = mha.apply(x)
  let as_module : &Module = mha
  as_module.set_training(false)
  // Attention has no dropout and no running statistics, so switching the flag
  // cannot move a number -- the test exists so the trait method is not dead code.
  let again = mha.apply(x)
  for k in 0..<8 {
    assert_eq(eval_out.data[k], again.data[k])
  }
  assert_eq(as_module.name(), "MultiheadAttention(h=2, d_head=2)")
}

///|
test "a checkpoint without a tensor list says so" {
  let model = Sequential::new([Linear::new(2, 1, seed=77)])
  let msg = try {
    ignore(
      load_parameters((model : &Module), "{\"format\":\"mtorch-checkpoint/1\"}"),
    )
    ""
  } catch {
    @core.IoError(m) => m
    _ => "wrong error type"
  }
  assert_eq(msg, "checkpoint has no tensor list")
}
