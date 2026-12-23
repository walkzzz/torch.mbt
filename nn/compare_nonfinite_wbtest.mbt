///|
/// S65: "is this the checkpoint I saved?" has to answer for a diverged model.
///
/// S64 made a tensor that holds `NaN` or `±inf` storable, and `same_parameters` is
/// what a caller uses to confirm a reload. It goes through `Tensor::allclose`,
/// which used to answer the *opposite* for the two infinities: two identical
/// infinities were "different", and `+inf` against `-inf` was "identical". A
/// checkpoint whose weight flipped sign to the other infinity was therefore
/// blessed as unchanged, while an honest round trip of the same value failed.

///|
fn compare_infinity() -> Double {
  let one : Double = 1.0
  let zero : Double = 0.0
  one / zero
}

///|
test "a diverged model round trips and compares equal to itself" {
  let model = Linear::new(2, 1, seed=5)
  model.weight().set_at([0, 0], compare_infinity())
  model.weight().set_at([0, 1], -compare_infinity())
  let net : &Module = model
  let payload = save_parameters(net)
  let restored = Linear::new(2, 1, seed=9)
  let target : &Module = restored
  ignore(load_parameters(target, payload))
  assert_true(same_parameters(net, target))
}

///|
test "a weight that flipped to the opposite infinity is not the same model" {
  let a = Linear::new(1, 1, seed=5)
  a.weight().set_at([0, 0], compare_infinity())
  let b = Linear::new(1, 1, seed=5)
  b.weight().set_at([0, 0], -compare_infinity())
  assert_true(!same_parameters(a, b))
}
