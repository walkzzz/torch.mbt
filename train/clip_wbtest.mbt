///|
fn flat_values(params : Array[@tensor.Tensor]) -> Array[Double] {
  let out : Array[Double] = []
  for p in params {
    for v in p.data {
      out.push(v)
    }
  }
  out
}

///|
/// L2 distance between a saved copy of the parameters and their current values,
/// which is the size of the step a run took.
fn step_size(before : Array[Double], params : Array[@tensor.Tensor]) -> Double {
  let mut total = 0.0
  let mut at = 0
  for p in params {
    for v in p.data {
      let d = v - before[at]
      total = total + d * d
      at = at + 1
    }
  }
  total.sqrt()
}

///|
/// Clipping shortens the step to the clip length, and the reported norm is the one
/// measured before the clip -- otherwise a clipped run would report the limit it
/// imposed on itself instead of how big the gradient actually was.
test "clipping bounds the step and reports the raw norm" {
  let (inputs, targets) = val_dataset(48)
  let loose = val_model(900)
  let tight = val_model(900)
  let lm : &@nn.Module = loose
  let tm : &@nn.Module = tight
  let loose_params = lm.parameters()
  let tight_params = tm.parameters()
  let before = flat_values(loose_params)
  let loose_opt : &@optim.Optimizer = @optim.SGD::new(loose_params, 0.5)
  let tight_opt : &@optim.Optimizer = @optim.SGD::new(tight_params, 0.5)
  let raw = train_epoch(
    lm,
    loose_opt,
    inputs,
    targets,
    batch_size=48,
    seed=1,
    epoch=0,
  )
  let clipped = train_epoch(
    tm,
    tight_opt,
    inputs,
    targets,
    batch_size=48,
    seed=1,
    epoch=0,
    clip_norm=0.001,
  )
  // One batch each, so there is exactly one gradient and the reported norm is the
  // same number in both runs; only the step it was allowed to take differs.
  assert_true(raw.grad_norm() > 0.0)
  assert_true(raw.grad_norm() == clipped.grad_norm())
  assert_true(step_size(before, tight_params) < step_size(before, loose_params))
}

///|
/// The clip reaches `fit` as well, so a driven run does not need a hand-written loop
/// to bound its gradients.
test "fit forwards the clip" {
  let (inputs, targets) = val_dataset(32)
  let loose = val_model(902)
  let tight = val_model(902)
  let lm : &@nn.Module = loose
  let tm : &@nn.Module = tight
  let loose_params = lm.parameters()
  let tight_params = tm.parameters()
  let before = flat_values(loose_params)
  let loose_opt : &@optim.Optimizer = @optim.SGD::new(loose_params, 0.5)
  let tight_opt : &@optim.Optimizer = @optim.SGD::new(tight_params, 0.5)
  let raw = fit(lm, loose_opt, inputs, targets, epochs=1, batch_size=8, seed=1)
  let clipped = fit(
    tm,
    tight_opt,
    inputs,
    targets,
    epochs=1,
    batch_size=8,
    seed=1,
    clip_norm=0.001,
  )
  assert_eq(raw.length(), 1)
  assert_eq(clipped.length(), 1)
  assert_true(step_size(before, tight_params) < step_size(before, loose_params))
}

///|
/// A clip of zero is the default and means "do not clip", not "clip to zero".
test "a zero clip is no clip" {
  let (inputs, targets) = val_dataset(16)
  let a = val_model(904)
  let b = val_model(904)
  let am : &@nn.Module = a
  let bm : &@nn.Module = b
  let ap = am.parameters()
  let bp = bm.parameters()
  let before = flat_values(ap)
  let ao : &@optim.Optimizer = @optim.SGD::new(ap, 0.5)
  let bo : &@optim.Optimizer = @optim.SGD::new(bp, 0.5)
  let one = train_epoch(am, ao, inputs, targets, batch_size=4, seed=2, epoch=0)
  let two = train_epoch(
    bm,
    bo,
    inputs,
    targets,
    batch_size=4,
    seed=2,
    epoch=0,
    clip_norm=0.0,
  )
  assert_true(one.grad_norm() == two.grad_norm())
  assert_true(step_size(before, ap) == step_size(before, bp))
  assert_true(one.grad_norm() > 0.0)
}
