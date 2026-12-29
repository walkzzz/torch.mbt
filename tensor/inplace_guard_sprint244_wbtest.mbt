///|
/// S244 / G02: a graph that was built against values a write has since replaced
/// must be refused, not differentiated.
///
/// Before this guard `from_data([1,2], requires_grad=true)`, `y = sum(x*x)`,
/// `x.set_at([0], 10)`, `y.backward()` answered `grad[0] = 20` -- the derivative
/// of the *new* buffer, reported as if it belonged to the values the forward
/// pass read. Nothing raised, so an optimizer downstream applied that gradient
/// to weights the loss never saw. PyTorch refuses the same call ("one of the
/// variables needed for gradient computation has been modified by an inplace
/// operation").
///
/// The counter is per tensor and only moves through writes the library owns
/// (`set_at`, optimizer steps, `mark_modified`); `data[i] = v` is a mutable
/// array and cannot be observed, which is why the escape hatch exists.

///|
/// `x*x -> sum` graph over a leaf, the shape the defect was reported in.
fn square_sum(x : Tensor) -> Tensor raise @core.TorchError {
  let n = x.numel()
  let sq = Array::make(n, 0.0)
  for i in 0..<n {
    sq[i] = x.data[i] * x.data[i]
  }
  tracked_output(sq, x.shape, x.dtype, x.device, [x], fn(g) {
    let grad = Array::make(n, 0.0)
    for i in 0..<n {
      grad[i] = 2.0 * x.data[i] * g[i]
    }
    acc_grad(x, grad)
  })
}

///|
fn sum_all_1(x : Tensor) -> Tensor raise @core.TorchError {
  let mut acc = 0.0
  for v in x.data {
    acc = acc + v
  }
  tracked_output([acc], [1], x.dtype, x.device, [x], fn(g) {
    acc_grad(x, [g[0], g[0]])
  })
}

///|
test "s244 a write after the graph is built is refused" {
  let x = Tensor::from_data([1.0, 2.0], [2], requires_grad=true)
  let y = square_sum(x)
  let loss = sum_all_1(y)
  x.set_at([0], 10.0)
  let err = try {
    loss.backward()
    ""
  } catch {
    @core.InvalidArgument(m) => m
    other => "unexpected: \{other.to_string()}"
  }
  assert_true(err.contains("modified in place"))
  // The message names the tensor and both counter values, so a caller with a
  // dozen parameters does not have to guess which one moved.
  assert_true(err.contains("tensor #"))
  assert_true(err.contains("version 0 -> 1"))
}

///|
test "s244 the refused call leaves the accumulated gradients untouched" {
  let x = Tensor::from_data([1.0, 2.0], [2], requires_grad=true)
  let y = square_sum(x)
  let loss = sum_all_1(y)
  x.set_at([1], 5.0)
  for _ in 0..<1 {
    loss.backward() catch {
      _ => ()
    }
  }
  // A refused call must not half-fill `x.grad`: a caller that catches the error
  // and skips the step should find the parameter exactly as it left it.
  assert_true(x.grad is None)
}

///|
test "s244 a write before the graph is built is not a stale graph" {
  let x = Tensor::from_data([1.0, 2.0], [2], requires_grad=true)
  x.set_at([0], 3.0)
  let y = square_sum(x)
  let loss = sum_all_1(y)
  loss.backward()
  // d(sum(x*x))/dx at x = [3, 2] is 2x.
  assert_eq(x.grad.unwrap()[0], 6.0)
  assert_eq(x.grad.unwrap()[1], 4.0)
}

///|
test "s244 reads and formatting do not count as writes" {
  let x = Tensor::from_data([2.0, 2.0], [2], requires_grad=true)
  let y = square_sum(x)
  let _ = x.at([0])
  let _ = x.sum_all()
  let _ = x.describe()
  let _ = y.describe()
  assert_eq(x.version_count(), 0)
  sum_all_1(y).backward()
  assert_eq(x.grad.unwrap()[0], 4.0)
}

///|
test "s244 mark_modified moves the counter for raw data writes" {
  let x = Tensor::from_data([1.0, 2.0], [2], requires_grad=true)
  let y = square_sum(x)
  let loss = sum_all_1(y)
  // `x.data[0] = 7.0` cannot be observed, so the caller announces it.
  x.data[0] = 7.0
  x.mark_modified()
  assert_eq(x.version_count(), 1)
  let err = try {
    loss.backward()
    ""
  } catch {
    @core.InvalidArgument(m) => m
    other => "unexpected: \{other.to_string()}"
  }
  assert_true(err.contains("modified in place"))
}

///|
test "s244 rebuilding the graph after a write is accepted" {
  let x = Tensor::from_data([1.0, 2.0], [2], requires_grad=true)
  let first = sum_all_1(square_sum(x))
  x.set_at([0], 10.0)
  // Rebuild: the second graph snapshots version 1, so it is current.
  let second = sum_all_1(square_sum(x))
  second.backward()
  // d(sum(x*x))/dx at x = [10, 2] is 20, i.e. the values the second graph read.
  assert_eq(x.grad.unwrap()[0], 20.0)
  // The first graph is still stale and still refused.
  assert_true(
    try {
      first.backward()
      false
    } catch {
      @core.InvalidArgument(_) => true
      _ => false
    },
  )
}
