///|
/// `tanh` and `pow` for the elementwise and activation operators.
///
/// Same reason as `exp_kernel`: these live in `ops` so the wrapper inlines into
/// the inner loop. Which kernel wins is target-dependent and was measured, not
/// assumed:
///
/// - `tanh`: native `libm` is a hardware-adjacent intrinsic (~15 ns per call,
///   measured 7.4 ms vs 11.3 ms for the polynomial over 262k elements), so the
///   native build keeps it; on wasm/js `@math.tanh` is pure MoonBit and the
///   polynomial is ~1.5x faster;
/// - `pow`: the constant exponents are folded on every target because that is
///   exact and strictly cheaper; the general case keeps `libm` on native, where
///   it is the same speed as the `exp(y ln x)` composition but more accurate,
///   and uses `fast_pow` on wasm/js where `@math.pow` is pure MoonBit.
#cfg(target="native")
fn tanh_kernel(x : Double) -> Double {
  @math.tanh(x)
}

///|
/// `tanh` for targets without a fast platform implementation; see
/// `tanh_kernel`.
#cfg(not(target="native"))
fn tanh_kernel(x : Double) -> Double {
  @numerics.fast_tanh(x)
}

///|
/// `pow` with constant-exponent fast paths, then a target-dispatched fallback.
fn pow_kernel(x : Double, p : Double) -> Double {
  if p == 2.0 {
    x * x
  } else if p == 3.0 {
    x * x * x
  } else if p == 1.0 {
    x
  } else if p == 0.0 {
    1.0
  } else if p == 0.5 {
    // Exact and single-instruction on every target.
    x.sqrt()
  } else if x < 0.0 {
    // A negative base takes its sign from the exponent's parity; the reference
    // `pow` is the only implementation that gets that right, and this also
    // keeps the `math` import in use on targets where the cfg'd branches are
    // compiled out.
    @math.pow(x, p)
  } else {
    pow_kernel_nonneg(x, p)
  }
}

///|
/// `pow` for a non-negative base on native: the platform `libm`.
#cfg(target="native")
fn pow_kernel_nonneg(x : Double, p : Double) -> Double {
  @math.pow(x, p)
}

///|
/// `pow` for a non-negative base on targets without a fast platform
/// implementation.
#cfg(not(target="native"))
fn pow_kernel_nonneg(x : Double, p : Double) -> Double {
  @numerics.fast_pow(x, p)
}
