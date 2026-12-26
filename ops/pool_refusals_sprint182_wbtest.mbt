///|
/// S182: `max_pool2d` is the third of the three pooling/conv families, and it was
/// the one whose refusals no test reached. `moon coverage analyze` (2026-12-26)
/// reported `max_pool2d kernel larger than input` uncovered while `conv2d`'s and
/// `avg_pool2d`'s equivalents were already pinned by S181 — the same chain, one
/// member left out.
///
/// All four cases were measured before being written down, so this pins behaviour
/// rather than proposing it.
fn s182_err(f : () -> Unit raise @core.TorchError) -> String {
  try {
    f()
    "no error"
  } catch {
    @core.InvalidArgument(m) => "InvalidArgument: " + m
    _ => "other error"
  }
}

///|
test "max_pool2d refuses a kernel larger than its input" {
  let tiny = @tensor.zeros([1, 1, 2, 2])
  assert_true(
    s182_err(() => ignore(max_pool2d(tiny, 3))) ==
    "InvalidArgument: max_pool2d kernel larger than input",
  )
}

///|
test "max_pool2d refuses a zero kernel, a negative stride and a low rank" {
  let x = @tensor.zeros([1, 1, 4, 4])
  assert_true(
    s182_err(() => ignore(max_pool2d(x, 0))) ==
    "InvalidArgument: max_pool2d kernel must be positive",
  )
  assert_true(
    s182_err(() => ignore(max_pool2d(x, 2, stride=-1))) ==
    "InvalidArgument: max_pool2d stride must be positive",
  )
  assert_true(
    s182_err(() => ignore(max_pool2d(@tensor.zeros([1, 4, 4]), 2))) ==
    "InvalidArgument: max_pool2d expects a 4-D tensor",
  )
  // The legal shape still runs, so the four refusals are about the arguments and
  // not about the layer being broken.
  assert_true(s182_err(() => ignore(max_pool2d(x, 2))) == "no error")
}
