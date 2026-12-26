///|
/// S181: `ops/conv.mbt` and `ops/pool.mbt` declare nine refusals and no test ever
/// reached any of them — `moon coverage analyze` reported each as uncovered
/// (2026-12-26). Having the sentence is not the same as having the check: a
/// later edit that flips a comparison would keep every test green.
///
/// Each case below was measured against the current code before being written
/// down, so this file pins behaviour rather than proposing it. One is *not* here
/// and it is dead on purpose: `broadcast_index_map`'s `out_strides[od] == 0` arm
/// cannot be reached because a zero axis makes the loop count zero.
///
/// (`avg_pool2d`'s `out_h <= 0` used to be listed here too, as an unreachable arm.
/// S182 deleted it — it was a second copy of the same sentence — and S185 found the
/// same copy in `ir/shape_infer.mbt` for max and average pooling. "Unreachable, so
/// warn the next reader" turned out to be the wrong treatment twice.)
///
/// S189: the `out_strides == 0` arm above got the same treatment and was wrong a
/// third time. S181 found it in `ops/util.mbt` and wrote a note; `core/shape.mbt`'s
/// `reduce_grad_to_shape` carries the same arm with the loop variable named
/// `out_dim` instead of `od`, so a grep for the sentence S181 wrote down does not
/// reach it. Both are deleted now. **The search after deleting a guard has to be
/// for the arithmetic, not for the line as written** — `contiguous_strides(...)`
/// feeding an `== 0` test is the thing to look for; the identifiers around it are
/// free to differ, and in this pair both of them did.
fn s181_err(f : () -> Unit raise @core.TorchError) -> String {
  try {
    f()
    "no error"
  } catch {
    @core.InvalidArgument(m) => "InvalidArgument: " + m
    @core.ShapeMismatch(m) => "ShapeMismatch: " + m
    _ => "other error"
  }
}

///|
test "conv2d refuses a bad stride, padding and rank" {
  let x = @tensor.zeros([1, 1, 4, 4])
  let w = @tensor.zeros([1, 1, 3, 3])
  assert_true(
    s181_err(() => ignore(conv2d(x, w, None, stride=0))) ==
    "InvalidArgument: conv2d stride must be positive",
  )
  assert_true(
    s181_err(() => ignore(conv2d(x, w, None, stride=-3))) ==
    "InvalidArgument: conv2d stride must be positive",
  )
  assert_true(
    s181_err(() => ignore(conv2d(x, w, None, padding=-1))) ==
    "InvalidArgument: conv2d padding must not be negative",
  )
  let flat = @tensor.zeros([1, 1, 4])
  assert_true(
    s181_err(() => ignore(conv2d(flat, w, None))) ==
    "InvalidArgument: conv2d expects 4-D input and weight",
  )
}

///|
test "conv2d refuses a mismatched channel and an oversized kernel" {
  let x = @tensor.zeros([1, 1, 4, 4])
  let wide = @tensor.zeros([1, 2, 3, 3])
  assert_true(
    s181_err(() => ignore(conv2d(x, wide, None))) ==
    "ShapeMismatch: conv2d channel mismatch: 1 vs 2",
  )
  let tiny = @tensor.zeros([1, 1, 2, 2])
  let k3 = @tensor.zeros([1, 1, 3, 3])
  assert_true(
    s181_err(() => ignore(conv2d(tiny, k3, None))) ==
    "InvalidArgument: conv2d kernel larger than padded input",
  )
}

///|
test "avg_pool2d refuses a bad kernel, stride, rank and an oversized kernel" {
  let x = @tensor.zeros([1, 1, 4, 4])
  assert_true(
    s181_err(() => ignore(avg_pool2d(x, 0))) ==
    "InvalidArgument: avg_pool2d kernel must be positive",
  )
  assert_true(
    s181_err(() => ignore(avg_pool2d(x, 2, stride=-1))) ==
    "InvalidArgument: avg_pool2d stride must be positive",
  )
  let flat = @tensor.zeros([1, 1, 4])
  assert_true(
    s181_err(() => ignore(avg_pool2d(flat, 2))) ==
    "InvalidArgument: avg_pool2d expects a 4-D tensor",
  )
  let tiny = @tensor.zeros([1, 1, 2, 2])
  assert_true(
    s181_err(() => ignore(avg_pool2d(tiny, 3))) ==
    "InvalidArgument: avg_pool2d kernel larger than input",
  )
}
