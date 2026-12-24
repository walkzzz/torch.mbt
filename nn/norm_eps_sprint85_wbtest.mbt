///|
/// S85: `BatchNorm2d` got an `eps` range in 0.1.231 and a `NaN` guard in
/// 0.1.232; `LayerNorm` and `GroupNorm` got neither.  `eps` flows into
/// `sqrt(variance + eps)`, so:
///
/// - `eps = NaN` turns every output element into NaN without an error;
/// - `eps = -1` does the same for any row whose variance is below 1 (which is
///   most rows of a normalised layer);
/// - `eps = +inf` returns all zeros -- a finite, healthy-looking output, which
///   is the quietest of the three.
///
/// The probe behind this file (deleted after reading) printed, for
/// `LayerNorm::new(3, eps = 0.0 / 0.0)` on `[[1,2,3],[4,5,6]]`, six NaNs; for
/// `eps = 1.0 / 0.0`, six zeros.  `eps = 0.0` still divides by zero on a
/// constant row, and that stays legal on purpose: 0.1.230/0.1.231 lean on
/// `eps = 0` to pin exact arithmetic.
///
/// Each case collects every message before asserting, so one red run shows all
/// holes instead of only the first.

///|
test "LayerNorm refuses a NaN or negative epsilon" {
  let got = []
  for eps in [0.0 / 0.0, -1.0] {
    let msg = try {
      ignore(LayerNorm::new(3, eps~))
      ""
    } catch {
      e => e.to_str()
    }
    got.push(msg)
  }
  assert_eq(got, [
    "InvalidArgument: LayerNorm epsilon must be finite and non-negative, got NaN",
    "InvalidArgument: LayerNorm epsilon must be finite and non-negative, got -1",
  ])
}

///|
test "LayerNorm refuses a non-positive normalized_shape" {
  let got = []
  for n in [0, -1] {
    let msg = try {
      ignore(LayerNorm::new(n))
      ""
    } catch {
      e => e.to_str()
    }
    got.push(msg)
  }
  assert_eq(got, [
    "InvalidArgument: LayerNorm needs a positive normalized_shape, got 0", "InvalidArgument: LayerNorm needs a positive normalized_shape, got -1",
  ])
}

///|
test "GroupNorm refuses a NaN or negative epsilon" {
  let got = []
  for eps in [0.0 / 0.0, -1.0] {
    let msg = try {
      ignore(GroupNorm::new(1, 2, eps~))
      ""
    } catch {
      e => e.to_str()
    }
    got.push(msg)
  }
  assert_eq(got, [
    "InvalidArgument: GroupNorm epsilon must be finite and non-negative, got NaN",
    "InvalidArgument: GroupNorm epsilon must be finite and non-negative, got -1",
  ])
}

///|
test "zero and the default epsilon still normalise as before" {
  // eps = 0.0 stays legal, and the values the probe measured do not move.
  let ln = LayerNorm::new(3, eps=0.0)
  let y = ln.apply(
    @tensor.Tensor::from_data([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3]),
  )
  assert_eq(y.data[0], -1.2247447967529297)
  assert_eq(y.data[1], 0.0)
  let gn = GroupNorm::new(1, 2, eps=0.0)
  let g = gn.apply(
    @tensor.Tensor::from_data([1.0, 1.0, 2.0, 2.0, 1.0, 1.0, 2.0, 2.0], [
      1, 2, 2, 2,
    ]),
  )
  assert_eq(g.data[0], -1.0)
  assert_eq(g.data[2], 1.0)
  // The default 1e-5 still builds and shifts the value by its own epsilon; the
  // number below is what the probe measured, not a re-derivation.
  let g_default = GroupNorm::new(1, 2).apply(
    @tensor.Tensor::from_data([1.0, 1.0, 2.0, 2.0, 1.0, 1.0, 2.0, 2.0], [
      1, 2, 2, 2,
    ]),
  )
  assert_eq(g_default.data[0], -0.9999799728393555)
}
