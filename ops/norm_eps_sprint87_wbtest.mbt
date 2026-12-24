///|
/// S87: the two `ops` entry points are the last door left open on the `eps`
/// range.  `LayerNorm` / `GroupNorm` / `BatchNorm2d` were closed in 0.1.234 and
/// 0.1.235, but `ops.layer_norm` and `ops.batch_norm` take `eps~` directly and
/// do no checking at all -- calling them skips every layer-level guard.
///
/// The probe behind this file (deleted after reading) pushed `[[1,2,3],[4,5,6]]`
/// through `layer_norm` and saw: `eps = +inf` -> six zeros, `eps = -1` and
/// `eps = NaN` -> six `NaN`, `eps = 0.0` -> `-1.2247, 0, 1.2247` twice.
/// `batch_norm` on `[1,2,2,2]`: `+inf` -> eight zeros, `NaN` -> eight `NaN`,
/// `0.0` -> `-1, -1, 1, 1` twice.
///
/// So both entry points get the same bound the layers already use: finite and
/// non-negative.

///|
test "both ops entry points refuse NaN, negative and infinite eps" {
  let x = @tensor.Tensor::from_data([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3])
  let g = @tensor.Tensor::from_data([1.0, 1.0, 1.0], [3])
  let b = @tensor.Tensor::from_data([0.0, 0.0, 0.0], [3])
  let x4 = @tensor.Tensor::from_data([1.0, 1.0, 2.0, 2.0, 1.0, 1.0, 2.0, 2.0], [
    1, 2, 2, 2,
  ])
  let g4 = @tensor.Tensor::from_data([1.0, 1.0], [2])
  let b4 = @tensor.Tensor::from_data([0.0, 0.0], [2])
  // Collect before asserting: one red run shows every value still accepted.
  let got = []
  for eps in [0.0 / 0.0, -1.0, 1.0 / 0.0] {
    got.push(
      try {
        ignore(layer_norm(x, g, b, eps~))
        ""
      } catch {
        e => e.to_str()
      },
    )
  }
  for eps in [0.0 / 0.0, -1.0, 1.0 / 0.0] {
    got.push(
      try {
        ignore(batch_norm(x4, g4, b4, eps~))
        ""
      } catch {
        e => e.to_str()
      },
    )
  }
  assert_eq(got, [
    "InvalidArgument: layer_norm eps must be finite and non-negative, got NaN", "InvalidArgument: layer_norm eps must be finite and non-negative, got -1",
    "InvalidArgument: layer_norm eps must be finite and non-negative, got Infinity",
    "InvalidArgument: batch_norm eps must be finite and non-negative, got NaN", "InvalidArgument: batch_norm eps must be finite and non-negative, got -1",
    "InvalidArgument: batch_norm eps must be finite and non-negative, got Infinity",
  ])
}

///|
test "zero and small finite epsilons still normalise through the ops door" {
  // `eps = 0.0` is the tool 0.1.230/0.1.231 pin exact arithmetic with, and the
  // default `1e-5` must stay untouched.
  let x = @tensor.Tensor::from_data([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3])
  let g = @tensor.Tensor::from_data([1.0, 1.0, 1.0], [3])
  let b = @tensor.Tensor::from_data([0.0, 0.0, 0.0], [3])
  let exact = layer_norm(x, g, b, eps=0.0)
  assert_true(exact.data[0] < 0.0)
  assert_eq(exact.data[1], 0.0)
  assert_true(exact.data[2] > 0.0)

  let x4 = @tensor.Tensor::from_data([1.0, 1.0, 2.0, 2.0, 1.0, 1.0, 2.0, 2.0], [
    1, 2, 2, 2,
  ])
  let g4 = @tensor.Tensor::from_data([1.0, 1.0], [2])
  let b4 = @tensor.Tensor::from_data([0.0, 0.0], [2])
  let bn = batch_norm(x4, g4, b4, eps=0.0)
  assert_eq(bn.data[0], -1.0)
  assert_eq(bn.data[2], 1.0)
  // The default epsilon still produces a normalised batch.
  let dflt = batch_norm(x4, g4, b4)
  assert_true(dflt.data[0] < 0.0)
  assert_true(dflt.data[2] > 0.0)
}
