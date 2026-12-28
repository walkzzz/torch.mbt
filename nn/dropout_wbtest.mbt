///|
/// Dropout is the one layer whose *statistics* are part of its contract, so these
/// tests look at the mask rather than a single value: a mask that repeats across
/// calls regularises nothing, and a mask that is not exactly `0` or `1/(1-p)`
/// changes the expected activation.
///
/// The regression this file exists for: `apply` used to build
/// `Rand::chacha8()` fresh on every call. That constructor returns a *fixed*
/// stream, so every forward pass drew the identical mask and the layer silently
/// stopped being stochastic.
fn mask_of(d : Dropout, x : @tensor.Tensor) -> Array[Double] raise {
  let out = d.apply(x)
  out.data.copy()
}

///|
test "successive training passes draw different masks" {
  let d = Dropout::new(0.5)
  let x = @tensor.ones([512])
  let first = mask_of(d, x)
  let second = mask_of(d, x)
  let mut differing = 0
  for i in 0..<first.length() {
    if first[i] != second[i] {
      differing = differing + 1
    }
  }
  // With p = 0.5 and 512 units, two identical masks would mean the stream is
  // not advancing at all; expect roughly half the entries to flip.
  assert_true(differing > 100)
}

///|
test "eval mode and a zero rate both return the input untouched" {
  let x = @tensor.Tensor::from_data([1.5, -2.5, 3.0, 4.0], [4])
  let eval_drop = Dropout::new(0.5)
  eval_drop.train(false)
  let out = eval_drop.apply(x)
  assert_eq(out.data, [1.5, -2.5, 3.0, 4.0])
  // p = 0 has the same meaning in training mode: the guard returns before any
  // draw, so the stream is not consumed either.
  let zero = Dropout::new(0.0)
  assert_eq(zero.apply(x).data, [1.5, -2.5, 3.0, 4.0])
}

///|
test "the mask holds only zero and the inverse keep scale" {
  let d = Dropout::new(0.25)
  let x = @tensor.ones([1024])
  let mask = mask_of(d, x)
  let scale = 1.0 / (1.0 - 0.25)
  let mut kept = 0
  for v in mask {
    // The default dtype is f32, so the stored scale is the rounded 4/3.
    assert_true(v == 0.0 || (v - scale).abs() < 1.0e-6)
    if v != 0.0 {
      kept = kept + 1
    }
  }
  // Expected value is preserved: keep rate (1 - p) times the 1/(1-p) scale.
  let keep_rate = kept.to_double() / 1024.0
  assert_true((keep_rate - 0.75).abs() < 0.05)
  let mut total = 0.0
  for v in mask {
    total = total + v
  }
  assert_true((total / 1024.0 - 1.0).abs() < 0.05)
}

///|
test "a rate outside [0, 1) is refused with its message" {
  let neg = try {
    ignore(Dropout::new(-0.1))
    "no error"
  } catch {
    @core.InvalidArgument(m) => m
    _ => "wrong error type"
  }
  assert_eq(neg, "dropout probability must be in [0, 1)")
  // p = 1 would divide by zero in the keep scale; it is refused rather than
  // producing infinities.
  let one = try {
    ignore(Dropout::new(1.0))
    "no error"
  } catch {
    @core.InvalidArgument(m) => m
    _ => "wrong error type"
  }
  assert_eq(one, "dropout probability must be in [0, 1)")
  // The neighbours of the boundary are legal.
  ignore(Dropout::new(0.0))
  ignore(Dropout::new(0.999))
}

///|
test "gradients follow the mask and sum to the unscaled total" {
  let d = Dropout::new(0.5)
  let x = @tensor.ones([256], requires_grad=true)
  let out = d.apply(x)
  out.backward_with(@tensor.ones(out.shape))
  let grad : Array[Double] = match x.grad {
    Some(g) => g.copy()
    None => fail("dropout left no gradient")
  }
  let mut total = 0.0
  for i in 0..<grad.length() {
    // Dropped units get nothing; survivors pass 1/(1-p) = 2.
    if out.data[i] == 0.0 {
      assert_eq(grad[i], 0.0)
    } else {
      assert_eq(grad[i], 2.0)
    }
    total = total + grad[i]
  }
  // E[sum of grads] = numel: the 2x on survivors cancels the 0.5 keep rate.
  assert_true((total - 256.0).abs() < 30.0)
}

///|
test "the module name carries the rate the layer was built with" {
  let m : &Module = Dropout::new(0.25)
  assert_eq(m.name(), "Dropout(p=0.25)")
  // The trait's training switch is the same one `train` flips.
  let d = Dropout::new(0.5)
  let as_module : &Module = d
  as_module.set_training(false)
  let x = @tensor.ones([8])
  assert_eq(as_module.forward(x).data, [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
  assert_eq(m.parameters().length(), 0)
}
