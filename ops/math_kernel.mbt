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

///|
/// `sin` for targets with a fast platform implementation: `libm`. Same reasoning
/// as `tanh` -- the platform call is the reference the numerics tests compare
/// against, and on native it is a hardware-adjacent intrinsic.
#cfg(target="native")
fn sin_kernel(x : Double) -> Double {
  @math.sin(x)
}

///|
/// `sin` for targets without a fast platform implementation; the `numerics`
/// kernels count in turns (`1.0` = one revolution), so radians are divided by
/// `2π` first. The literal is spelled at both call sites instead of in a shared
/// `let`: on native this whole branch is compiled out, and a top-level constant
/// used only here is an `unused_value` under `--deny-warn`.
#cfg(not(target="native"))
fn sin_kernel(x : Double) -> Double {
  @numerics.fast_sin_turns(x / (2.0 * @math.PI))
}

///|
/// `cos`, same dispatch as `sin_kernel`.
#cfg(target="native")
fn cos_kernel(x : Double) -> Double {
  @math.cos(x)
}

///|
/// `cos` for targets without a fast platform implementation.
#cfg(not(target="native"))
fn cos_kernel(x : Double) -> Double {
  @numerics.fast_cos_turns(x / (2.0 * @math.PI))
}

///|
/// `erf` lives in this package rather than behind `@math`, so native and wasm
/// answer with the same numbers: one implementation, one error bound, no
/// "whichever libm this target links".
///
/// Abramowitz & Stegun 7.1.26 with `p = 0.3275911` and the five `a` constants --
/// `t = 1 / (1 + p|x|)`, `erf(x) = sign(x) * (1 - P(t) * exp(-x^2))`. The stated
/// absolute error is `1.5e-7`, i.e. below the `F32` storage precision of the
/// output buffer; the bound is written into `docs/limits.md` so it is not read as
/// exact, and `erfc`-scale values (which need relative accuracy near 1e-8 and a
/// different algorithm) are out of scope here.
fn erf_kernel(x : Double) -> Double {
  // NaN test written this way so the compiler does not fold it.
  if x != x {
    return x
  }
  // `erf(0)` is exactly 0 and the polynomial below only gets within 1e-9 of it
  // (the coefficients are fitted, not derived), so the point is taken literally
  // rather than left to the fit. `-0.0` rides through and stays `-0.0`.
  if x == 0.0 {
    return x
  }
  let neg = x < 0.0
  let ax = if neg { -x } else { x }
  if ax == 1.0 / 0.0 {
    return if neg { -1.0 } else { 1.0 }
  }
  let t = 1.0 / (1.0 + 0.3275911 * ax)
  // Horner over `a5..a1`: `P(t) = (…((a5 t + a4) t + a3) t + a2) t + a1) * t`.
  let q = ((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736
  let p = (q * t + 0.254829592) * t
  let e = 1.0 - p * exp_kernel(-ax * ax)
  if neg {
    -e
  } else {
    e
  }
}
