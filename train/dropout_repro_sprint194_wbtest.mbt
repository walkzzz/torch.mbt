///|
/// Sprint 194: `fit(seed = …)` seeds the shuffle, not the model. A model that
/// contains a `Dropout` built without a seed owns a stream derived from a global
/// counter, and that counter is not part of the seed contract -- so two runs of
/// "the same" seeded fit land on different masks and produce different weights.
///
/// Before S193 this happened to reproduce, because every `Dropout` shared one
/// fixed stream: the reproducibility was a side effect of the collision. Splitting
/// the streams made the real boundary visible.
///
/// The contract is: `fit(seed=)` reproduces the *data order*; reproducing the
/// *model* needs every stochastic layer to be seeded too (`Dropout::new(p, seed=)`,
/// same convention as `Linear::new`). Both halves are pinned below.
fn s194_model(seeded : Bool) -> @nn.Sequential raise @core.TorchError {
  let drop = if seeded {
    @nn.Dropout::new(0.5, seed=9)
  } else {
    @nn.Dropout::new(0.5)
  }
  @nn.Sequential::new([
    @nn.Linear::new(4, 4, seed=1),
    drop,
    @nn.Linear::new(4, 2, seed=2),
  ])
}

///|
fn s194_weights(seeded : Bool) -> Array[Double] raise @core.TorchError {
  let model = s194_model(seeded)
  let opt = @optim.SGD::new(model.params(), 0.1)
  let x = @tensor.ones([8, 4])
  let y = @tensor.Tensor::from_data([0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0], [
    8, 1,
  ])
  ignore(fit(model, opt, x, y, epochs=2, batch_size=4, seed=42))
  let out : Array[Double] = []
  let ps : Array[@tensor.Tensor] = model.params()
  for p in ps {
    for v in p.data {
      out.push(v)
    }
  }
  out
}

///|
fn s194_equal(a : Array[Double], b : Array[Double]) -> Bool {
  if a.length() != b.length() {
    return false
  }
  for i in 0..<a.length() {
    if a[i] != b[i] {
      return false
    }
  }
  true
}

///|
/// The boundary, stated as a fact rather than left to be rediscovered: an
/// unseeded stochastic layer makes `fit(seed=)` unreproducible.
test "an unseeded dropout breaks fit's reproducibility, and that is the contract" {
  let a = s194_weights(false)
  let b = s194_weights(false)
  assert_false(
    s194_equal(a, b),
    msg="unseeded Dropout reproduced -- the boundary this file documents is gone",
  )
}

///|
/// The other half: seed the layer and the whole run replays, weights included.
test "a seeded dropout makes the whole seeded fit replay" {
  let a = s194_weights(true)
  let b = s194_weights(true)
  assert_true(s194_equal(a, b), msg="seeded Dropout still diverged")
}
