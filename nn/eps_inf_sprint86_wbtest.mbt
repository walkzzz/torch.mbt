///|
/// S86: `eps = +inf` is the quietest of the `eps` failures.  `!(eps >= 0.0)`
/// rejects `NaN` and negatives but lets `+inf` through, and then
/// `sqrt(variance + inf) = inf` makes the layer divide every activation by
/// infinity.
///
/// The probe behind this file (deleted after reading) built
/// `BatchNorm2d::new(2, eps = 1.0 / 0.0)` and pushed `[1,2,2,2]` through it:
/// the training output was eight zeros, the **running statistics were still
/// correct** (`running_mean = 0.15`, `running_var = 0.9333`), and `eval` was
/// eight zeros too.  That is the worst shape of this bug: nothing is polluted,
/// no `NaN` appears, the buffers look right -- only the layer stops passing
/// information.  `LayerNorm` / `GroupNorm` showed the same all-zero output in
/// 0.1.234's probe.
///
/// So the bound becomes "finite and non-negative": `!(eps >= 0.0 && eps < 1.0 /
/// 0.0)`.  `eps = 0.0` stays legal (0.1.230/0.1.231 pin exact arithmetic with
/// it), and every finite non-negative value stays legal too.

///|
test "all four batch/normalisation layers refuse an infinite eps" {
  // Collect every message before asserting, so one red run shows which of the
  // four still accept `+inf` instead of only the first.
  let got = []
  got.push(
    try {
      ignore(BatchNorm2d::new(2, eps=1.0 / 0.0))
      ""
    } catch {
      e => e.to_str()
    },
  )
  got.push(
    try {
      ignore(BatchNorm1d::new(2, eps=1.0 / 0.0))
      ""
    } catch {
      e => e.to_str()
    },
  )
  got.push(
    try {
      ignore(LayerNorm::new(3, eps=1.0 / 0.0))
      ""
    } catch {
      e => e.to_str()
    },
  )
  got.push(
    try {
      ignore(GroupNorm::new(1, 2, eps=1.0 / 0.0))
      ""
    } catch {
      e => e.to_str()
    },
  )
  assert_eq(got, [
    "InvalidArgument: BatchNorm2d eps must be finite and non-negative, got Infinity",
    // BatchNorm1d delegates to BatchNorm2d, so it reports the inner message.
     "InvalidArgument: BatchNorm2d eps must be finite and non-negative, got Infinity",
    "InvalidArgument: LayerNorm epsilon must be finite and non-negative, got Infinity",
    "InvalidArgument: GroupNorm epsilon must be finite and non-negative, got Infinity",
  ])
}

///|
test "zero and small finite epsilons still build and still normalise" {
  // The whole finite half of the old range stays open: only the single value
  // `+inf` is closed.
  ignore(LayerNorm::new(3, eps=0.0))
  ignore(LayerNorm::new(3, eps=1.0e-12))
  ignore(GroupNorm::new(1, 2, eps=0.0))
  ignore(BatchNorm2d::new(2, eps=0.0))
  ignore(BatchNorm2d::new(2, eps=1.0e-3))
  // And a batch through `eps = 0.0` is not flattened: the values are the same
  // ones 0.1.230 pinned.
  let bn = BatchNorm2d::new(2, eps=0.0, momentum=0.0)
  let y = bn.apply(
    @tensor.Tensor::from_data([1.0, 1.0, 2.0, 2.0, 1.0, 1.0, 2.0, 2.0], [
      1, 2, 2, 2,
    ]),
  )
  assert_eq(y.data[0], -1.0)
  assert_eq(y.data[2], 1.0)
}
