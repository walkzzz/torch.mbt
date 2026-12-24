///|
/// The floor of three schedules is checked with an out-of-range test
/// (`min_lr < 0.0 || min_lr >= base`), and every comparison against a `NaN` is
/// false, so a `NaN` floor was accepted by all three. The floor is not a bound
/// that only matters at the end of training: `CosineAnnealingLR` and
/// `WarmupCosineLR` put it into every rate they hand out —
/// `min_lr + (base - min_lr) * (...)` is `NaN` for every epoch after zero — so
/// one `NaN` here turns the whole run's updates into `NaN`.
///
/// The three ranges are unchanged (`[0, base]` for the cosine, `[0, base)` for
/// the two that stop short of the base), and so are the three messages. Only
/// the form of the test changes: written positively, a `NaN` fails it.

///|
fn s91_error(f : () -> Unit raise @core.TorchError) -> String {
  try {
    f()
    "no error"
  } catch {
    @core.InvalidArgument(m) => "InvalidArgument: " + m
    @core.ShapeMismatch(m) => "ShapeMismatch: " + m
    @core.IoError(m) => "IoError: " + m
    _ => "other"
  }
}

///|
test "three schedules refuse a NaN floor" {
  let nan = 0.0 / 0.0
  let seen : Array[String] = []
  seen.push(
    s91_error(() => ignore(CosineAnnealingLR::new(1.0, t_max=10, min_lr=nan))),
  )
  seen.push(
    s91_error(() => {
      ignore(WarmupCosineLR::new(1.0, warmup=2, t_max=10, min_lr=nan))
    }),
  )
  seen.push(s91_error(() => ignore(ReduceLROnPlateau::new(1.0, min_lr=nan))))
  assert_eq(seen, [
    "InvalidArgument: CosineAnnealingLR min_lr must be in [0, base]", "InvalidArgument: WarmupCosineLR min_lr must be in [0, base)",
    "InvalidArgument: plateau min_lr must be in [0, base), got NaN",
  ])
}

///|
test "the two cosine floors still take their own endpoints" {
  // `CosineAnnealingLR` is closed at the base: `min_lr == base` collapses the
  // schedule to a constant rate, and that is a legal configuration.
  let flat = CosineAnnealingLR::new(1.0, t_max=10, min_lr=1.0)
  assert_eq(flat.lr(7), 1.0)
  // `WarmupCosineLR` and the plateau are half-open: the same value is out,
  // because a floor equal to the base leaves no decay phase.
  assert_eq(
    s91_error(() => {
      ignore(WarmupCosineLR::new(1.0, warmup=2, t_max=10, min_lr=1.0))
    }),
    "InvalidArgument: WarmupCosineLR min_lr must be in [0, base)",
  )
  assert_eq(
    s91_error(() => ignore(ReduceLROnPlateau::new(1.0, min_lr=1.0))),
    "InvalidArgument: plateau min_lr must be in [0, base), got 1",
  )
  // The legal floors still produce the numbers they always did.
  let decaying = CosineAnnealingLR::new(1.0, t_max=10, min_lr=0.1)
  assert_true((decaying.lr(10) - 0.1).abs() < 1.0e-12)
  let warm = WarmupCosineLR::new(1.0, warmup=2, t_max=10, min_lr=0.1)
  assert_true((warm.lr(10) - 0.1).abs() < 1.0e-12)
  ignore(ReduceLROnPlateau::new(1.0, min_lr=0.0))
}
