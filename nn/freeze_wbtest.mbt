///|
/// Freezing has to be observable in the weights, not just in a count: the tests
/// here train a two-layer model with its first layer frozen and check that the
/// frozen weights are bit-identical afterwards while the rest moved.
///
/// The update rule is written out by hand instead of using an optimizer, because
/// `nn` deliberately does not depend on `optim` (that is what keeps the package
/// graph acyclic); the property under test is the gradient flag, not the update
/// arithmetic.

///|
fn frozen_model() -> (Sequential, Linear, Linear) raise {
  let first = Linear::new(4, 3, seed=41)
  let second = Linear::new(3, 2, seed=42)
  (Sequential::new([first, ReLU::new(), second]), first, second)
}

///|
fn sgd_step(params : Array[@tensor.Tensor], lr : Double) -> Unit {
  for p in params {
    match p.grad {
      Some(g) =>
        for i in 0..<p.numel() {
          p.data[i] = p.data[i] - lr * g[i]
        }
      None => ()
    }
  }
}

///|
test "freezing a layer stops its weights from moving" {
  let (model, first, second) = frozen_model()
  let x = @tensor.randn([6, 4], seed=43)
  let y = @tensor.randn([6, 2], seed=44)
  freeze((first : &Module))
  let before_first = first.weight.data.copy()
  let before_second = second.weight.data.copy()
  for _ in 0..<5 {
    let loss = @ops.mse_loss(model.apply(x), y)
    zeros_grad((model : &Module))
    loss.backward()
    sgd_step(model.params(), 0.1)
  }
  // The frozen layer must be untouched to the bit, and the trained one must
  // have moved: asserting only the first half would pass on a model that never
  // trained at all.
  for i in 0..<before_first.length() {
    assert_eq(first.weight.data[i], before_first[i])
  }
  let mut moved = false
  for i in 0..<before_second.length() {
    if second.weight.data[i] != before_second[i] {
      moved = true
    }
  }
  assert_true(moved)
}

///|
test "trainable count follows freeze and unfreeze" {
  let (model, first, _) = frozen_model()
  let all = count_parameters((model : &Module))
  let trainable = count_trainable_parameters((model : &Module))
  assert_eq(all, trainable)
  freeze((first : &Module))
  let frozen = count_trainable_parameters((model : &Module))
  assert_true(frozen < all)
  // The first layer is a 4x3 weight plus a length-3 bias.
  assert_eq(all - frozen, 4 * 3 + 3)
  unfreeze((first : &Module))
  assert_eq(count_trainable_parameters((model : &Module)), all)
}

///|
test "a frozen operand receives no gradient while its neighbour does" {
  let live = @tensor.Tensor::from_data([1.0, 2.0, 3.0], [3], requires_grad=true)
  let frozen = @tensor.Tensor::from_data(
    [4.0, 5.0, 6.0],
    [3],
    requires_grad=true,
  )
  frozen.set_requires_grad(false)
  // Clearing the flag has to remove the operand from the tape, not merely zero
  // its gradient afterwards: the product still needs one live parent to be
  // tracked at all.
  let loss = @ops.sum(@ops.mul(live, frozen))
  loss.backward()
  assert_true(live.grad is Some(_))
  assert_true(frozen.grad is None)
}
