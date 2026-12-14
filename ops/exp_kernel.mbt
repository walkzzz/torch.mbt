///|
/// Exponential used by the elementwise and reduction operators.
///
/// This lives in `ops` rather than being called straight through to
/// `numerics`: on native a cross-package call is not inlined, and in a
/// 262k-element softmax that extra call costs more than the kernel saves. Kept
/// in-package, the wrapper disappears and only the chosen kernel remains.
///
/// - native: the platform `libm` `exp` (~7 ns, more accurate than the
///   polynomial needs to be);
/// - wasm/js: `@numerics.approx_exp` (~15 ns versus ~22 ns for the pure-MoonBit
///   `@math.exp`), relative error ~1.2e-7, two decades inside the `1e-4`
///   tolerance the `f32` dtype contract allows.
#cfg(target="native")
fn exp_kernel(x : Double) -> Double {
  @math.exp(x)
}

///|
/// `exp` for targets without a fast platform implementation; see
/// `exp_kernel`.
#cfg(not(target="native"))
fn exp_kernel(x : Double) -> Double {
  @numerics.approx_exp(x)
}
