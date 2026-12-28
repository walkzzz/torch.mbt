///|
/// `backward()` used to seed a non-scalar output with `ones` and say nothing, so
/// `square(x).backward()` answered `2x` -- the VJP of `sum(square(x))` -- while
/// looking like the gradient of `square(x)`. This file pins the three states that
/// replace that silence:
///
/// 1. no seed and not a scalar -> refuse, and name the shape that was refused;
/// 2. `backward_with(ones)` -> the old answer, now on purpose;
/// 3. `backward_with(zeros)` -> nothing arrives, which is the only way to prove
///    the seed is read rather than ignored;
/// 4. a seed of the wrong shape -> refuse, naming both shapes.
///
/// The `zeros` arm matters most: if `backward_with` silently fell back to `ones`,
/// arms 2 and 4 would still pass.

///|
/// `y = x * x` with the hand-written VJP `2x * g`, so this file needs no `ops`.
fn square(x : Tensor) -> Tensor raise @core.TorchError {
  let n = x.numel()
  let data = Array::make(n, 0.0)
  for i in 0..<n {
    data[i] = x.dtype.cast_value(x.data[i] * x.data[i])
  }
  tracked_output(data, x.shape, x.dtype, x.device, [x], fn(g) {
    let grad = Array::make(n, 0.0)
    for i in 0..<n {
      grad[i] = g[i] * 2.0 * x.data[i]
    }
    acc_grad(x, grad)
  })
}

///|
test "backward refuses a non-scalar output and names the shape" {
  let x = Tensor::from_data([1.0, 2.0], [2], requires_grad=true)
  let y = square(x)
  let message = try {
    y.backward()
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(
    message, "InvalidArgument: backward() needs a scalar output or an explicit seed: got shape [2], which would be seeded with ones",
  )
  // The refusal precedes the walk, so nothing was written into `x`.
  assert_true(x.grad is None)
}

///|
test "backward_with(ones) is the old answer, backward_with(zeros) is not" {
  let x = Tensor::from_data([1.0, 2.0], [2], requires_grad=true)
  square(x).backward_with(ones([2]))
  let seeded = x.grad.unwrap()
  assert_eq(seeded[0], 2.0)
  assert_eq(seeded[1], 4.0)
  let z = Tensor::from_data([1.0, 2.0], [2], requires_grad=true)
  square(z).backward_with(zeros([2]))
  let empty = z.grad.unwrap()
  assert_eq(empty[0], 0.0)
  assert_eq(empty[1], 0.0)
}

///|
test "a seed that does not fit the output is refused" {
  let x = Tensor::from_data([1.0, 2.0], [2], requires_grad=true)
  let y = square(x)
  let message = try {
    y.backward_with(ones([3]))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(
    message, "ShapeMismatch: backward seed of shape [3] does not fit output of shape [2]",
  )
  assert_true(x.grad is None)
}
