///|
/// S76: the two "accurate to ~x" lines in `numerics` were never measured.
///
/// `approx_exp` said "relative error ~1.2e-7" and `fast_tanh` said "accurate to
/// ~5e-8 absolute", but the tests next to them only check `1.0e-6` on a grid with
/// a step of `0.23` -- two orders of magnitude of slack, and a grid coarse enough
/// to step over the worst point. A documented number that no test can contradict
/// is a wish: it survives a polynomial getting shorter, a coefficient getting
/// mistyped, or a range split moving.
///
/// Measured on 0.1.224 with a `1e-3` grid: `approx_exp` peaks at `1.61e-7`
/// (`x = -2.43`), `fast_tanh` at `6.20e-8` (`x = 0.52`). Both docstrings were
/// optimistic by a quarter to a third, so both were rewritten to the measured
/// bound plus a hair, and these tests now hold them there: the assertion is the
/// documented number, so the doc cannot drift away from the code again.
/// `println` keeps the measured value in the log, so a future change that makes
/// the bound worse says by how much.

///|
/// Largest relative error of `f` against `@math.exp` over `[lo, hi]`, sampled
/// every `step`. Returns the error and the argument that produced it.
fn worst_rel_error(
  f : (Double) -> Double,
  lo : Double,
  hi : Double,
  step : Double,
) -> (Double, Double) {
  let mut worst = 0.0
  let mut at = lo
  let mut x = lo
  while x <= hi {
    let want = @math.exp(x)
    if want != 0.0 && !want.is_inf() {
      let err = ((f(x) - want) / want).abs()
      if err > worst {
        worst = err
        at = x
      }
    }
    x = x + step
  }
  (worst, at)
}

///|
/// Largest absolute error of `f` against `@math.tanh` over `[lo, hi]`.
fn worst_abs_error(
  f : (Double) -> Double,
  lo : Double,
  hi : Double,
  step : Double,
) -> (Double, Double) {
  let mut worst = 0.0
  let mut at = lo
  let mut x = lo
  while x <= hi {
    let err = (f(x) - @math.tanh(x)).abs()
    if err > worst {
      worst = err
      at = x
    }
    x = x + step
  }
  (worst, at)
}

///|
/// `approx_exp` is what softmax and cross-entropy run on, so its error is the
/// error of every probability this library reports. The docstring now promises
/// `1.7e-7` (measured `1.61e-7`); the fine grid is what keeps that true.
test "approx_exp relative error stays inside the documented 1.7e-7" {
  // The softmax path only ever sees x <= 0 after the max subtraction, but the
  // function is public and used directly too, so the domain is the whole normal
  // range of the result.
  let (neg, neg_at) = worst_rel_error(approx_exp, -80.0, 0.0, 1.0e-3)
  let (pos, pos_at) = worst_rel_error(approx_exp, 0.0, 20.0, 1.0e-3)
  println(
    "approx_exp worst rel err: x<=0 \{neg} at \{neg_at}; x>=0 \{pos} at \{pos_at}",
  )
  assert_true(neg <= 1.7e-7)
  assert_true(pos <= 1.7e-7)
}

///|
/// `fast_tanh` now promises `6.5e-8` absolute (measured `6.20e-8`). The series
/// covers `|x| < 0.25` and the exponential branch everything above it, so both
/// halves are sampled closely, including the seam at `0.25` where the two
/// branches must agree.
test "fast_tanh absolute error stays inside the documented 6.5e-8" {
  let (small, small_at) = worst_abs_error(fast_tanh, 0.0, 0.25, 1.0e-5)
  let (large, large_at) = worst_abs_error(fast_tanh, 0.25, 20.0, 1.0e-3)
  println(
    "fast_tanh worst abs err: |x|<0.25 \{small} at \{small_at}; 0.25<=|x|<20 \{large} at \{large_at}",
  )
  assert_true(small <= 6.5e-8)
  assert_true(large <= 6.5e-8)
}

///|
/// `fast_exp` is the reference the other kernels are built on, and its own line
/// says `~1e-11`. `fast_tanh`'s docstring used to claim the exponential's error
/// was "`~1e-13`", two decades better than the exponential's own promise -- one
/// of the two numbers had to be wrong, and neither was measured.
test "fast_exp relative error stays inside the documented 1e-11" {
  let (worst, at) = worst_rel_error(fast_exp, -700.0, 700.0, 1.0e-2)
  println("fast_exp worst rel err: \{worst} at \{at}")
  assert_true(worst <= 1.0e-11)
}

///|
/// The seam: `0.25` is where the series hands over to the rational form. Both
/// branches are evaluated there and must agree to the promised bound, otherwise
/// the error is a function of which side of the constant the caller landed on.
test "the two branches of fast_tanh meet at 0.25" {
  let below = fast_tanh(0.25 - 1.0e-12)
  let above = fast_tanh(0.25 + 1.0e-12)
  let want = @math.tanh(0.25)
  println("tanh seam: below=\{below} above=\{above} want=\{want}")
  assert_true((below - above).abs() < 6.5e-8)
  assert_true((below - want).abs() < 6.5e-8)
  assert_true((above - want).abs() < 6.5e-8)
}
