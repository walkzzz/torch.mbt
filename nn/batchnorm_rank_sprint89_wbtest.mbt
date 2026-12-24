///|
/// S89: `BatchNorm2d` has two doors that read `shape[1]` .. `shape[3]` without
/// asking how many axes the tensor actually has.
///
/// * `update_running` is `pub` and goes straight to `x.shape[1]`; a rank-1
///   tensor traps the whole test executable (`RuntimeError: unreachable` inside
///   `BatchNorm2d::update_running`), and `update_running` is exactly what
///   `apply` calls in training mode -- the only reason `apply` survives a bad
///   rank today is that `ops.batch_norm` checks the rank first.
/// * the `eval` branch of `apply` reshapes the running buffers to
///   `[1, c, 1, 1]` and lets broadcasting do the rest; a rank-2 `[2, 2]` input
///   is broadcast against `[1, 2, 1, 1]` into an **eight-element** output.  The
///   probe behind this file fed `[1,3,2,4]` as `[2,2]` and got
///   `[0.9999, 2.9999, 1.9999, 3.9999, 0.9999, 2.9999, 1.9999, 3.9999]` --
///   twice the elements, no error, nothing to notice.
///
/// So both doors require rank 4, with the layer's own name in the message
/// (`ops.batch_norm` keeps its own wording for its own door).

///|
test "eval applies only to a rank-4 batch" {
  let bn = BatchNorm2d::new(2, momentum=0.0)
  Module::set_training(bn, false)
  // Both shapes broadcast against `[1, 2, 1, 1]`, so before the guard they came
  // back as `[1, 2, rows, 2]` -- more elements than went in, no error.
  let got = []
  for rows in [2, 4] {
    let x = @tensor.Tensor::from_data(
      Array::makei(rows * 2, fn(i) { i.to_double() }),
      [rows, 2],
    )
    got.push(
      try {
        ignore(bn.apply(x))
        ""
      } catch {
        e => e.to_str()
      },
    )
  }
  let want = "InvalidArgument: BatchNorm2d expects a 4-D tensor"
  assert_eq(got, [want, want])
}

///|
test "a rank-4 batch still folds and still normalises" {
  let x = @tensor.Tensor::from_data([1.0, 1.0, 2.0, 2.0, 1.0, 1.0, 2.0, 2.0], [
    1, 2, 2, 2,
  ])
  let bn = BatchNorm2d::new(2, eps=0.0, momentum=1.0)
  let y = bn.apply(x)
  assert_eq(y.data[0], -1.0)
  assert_eq(y.data[2], 1.0)
  assert_eq(bn.running_mean.data[0], 1.5)
  // The same batch in eval mode keeps the shape and the sign of the values.
  Module::set_training(bn, false)
  let z = bn.apply(x)
  assert_eq(z.shape, [1, 2, 2, 2])
  assert_true(z.data[0] < 0.0)
  assert_true(z.data[2] > 0.0)
}

///|
test "update_running refuses a rank below four" {
  // Each of these used to read `shape[3]` on a shorter shape array; the first
  // one traps the executable, so they are asserted one by one.
  let bn = BatchNorm2d::new(2, momentum=0.0)
  let r1 = try {
    bn.update_running(@tensor.Tensor::from_data([1.0], [1]))
    ""
  } catch {
    e => e.to_str()
  }
  let r2 = try {
    bn.update_running(@tensor.Tensor::from_data([1.0, 3.0], [2]))
    ""
  } catch {
    e => e.to_str()
  }
  let r3 = try {
    bn.update_running(@tensor.Tensor::from_data([1.0, 3.0, 2.0, 4.0], [2, 2]))
    ""
  } catch {
    e => e.to_str()
  }
  let r4 = try {
    bn.update_running(
      @tensor.Tensor::from_data([1.0, 3.0, 2.0, 4.0], [1, 2, 2]),
    )
    ""
  } catch {
    e => e.to_str()
  }
  let want = "InvalidArgument: BatchNorm2d running statistics need a 4-D tensor"
  assert_eq([r1, r2, r3, r4], [want, want, want, want])
  // Nothing was written by the refused calls.
  assert_eq(bn.running_mean.data[0], 0.0)
}
