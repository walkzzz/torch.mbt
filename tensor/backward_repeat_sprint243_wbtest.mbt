///|
/// Repeating `backward()` on one and the same graph used to multiply the leaf
/// gradient by the number of passes: `y = sum(x*x)` at `x = 2` answered
/// 4 -> 12 -> 24 -> 40, while rebuilding the graph between passes answered
/// 4 -> 8 -> 12 -> 16. The cause was `acc_grad` adding into the *intermediate*
/// node buffers left over from the previous pass, so every non-leaf pushed its
/// old gradient to the parents a second time. `zero_grad()` clears leaves only,
/// which is why clearing between passes did not help either.
///
/// The contract pinned here: one pass on a graph contributes exactly as much as a
/// pass on a freshly rebuilt copy of it, and leaves still accumulate across
/// passes (that part is deliberate, `optim` relies on it).

///|
/// `y = x * x` with the hand-written VJP `2x * g`, so this file needs no `ops`.
fn square2(x : Tensor) -> Tensor raise @core.TorchError {
  let n = x.numel()
  let data = Array::make(n, 0.0)
  for i in 0..<n {
    data[i] = x.dtype.cast_value(x.data[i] * x.data[i])
  }
  tracked_output(data, x.shape, x.dtype, x.device, [x], fn(g) {
    let grad = Array::make(n, 0.0)
    for i in 0..<n {
      grad[i] = g[i] * 2.0 * x.data[i]
    }
    acc_grad(x, grad)
  })
}

///|
test "repeated backward on one graph advances like rebuilding it" {
  // Two tape nodes, not one: with a single node the output buffer is overwritten
  // by the seed anyway, so the bug only shows once there is an intermediate node
  // holding a stale gradient (4 -> 12 -> 24 -> 40 on the reported repro).
  let x = Tensor::from_data([2.0], [1], requires_grad=true)
  let y = square2(square2(x))
  let seen : Array[Double] = []
  for _ in 0..<4 {
    y.backward()
    seen.push(x.grad.unwrap()[0])
  }
  assert_eq(seen, [32.0, 64.0, 96.0, 128.0])
}

///|
test "rebuilding the graph and reusing it agree pass by pass" {
  let reused = Tensor::from_data([2.0], [1], requires_grad=true)
  let graph = square2(reused)
  let from_reuse : Array[Double] = []
  for _ in 0..<3 {
    graph.backward()
    from_reuse.push(reused.grad.unwrap()[0])
  }
  let rebuilt = Tensor::from_data([2.0], [1], requires_grad=true)
  let from_rebuild : Array[Double] = []
  for _ in 0..<3 {
    square2(rebuilt).backward()
    from_rebuild.push(rebuilt.grad.unwrap()[0])
  }
  assert_eq(from_reuse, from_rebuild)
}

///|
test "deep graph: a second pass adds one copy of the true gradient" {
  // z = (x*x)*(x*x) at x = 2 -> dz/dx = 4x^3 = 32.
  let x = Tensor::from_data([2.0], [1], requires_grad=true)
  let inner = square2(x)
  let outer = square2(inner)
  outer.backward()
  assert_eq(x.grad.unwrap()[0], 32.0)
  // The intermediate node keeps the single-pass value (dz/dinner = 2*inner = 8),
  // it does not accumulate across passes.
  assert_eq(inner.grad.unwrap()[0], 8.0)
  outer.backward()
  assert_eq(x.grad.unwrap()[0], 64.0)
  assert_eq(inner.grad.unwrap()[0], 8.0)
}

///|
test "zero_grad then backward on the same graph restarts from one gradient" {
  let x = Tensor::from_data([2.0], [1], requires_grad=true)
  let y = square2(x)
  y.backward()
  y.backward()
  assert_eq(x.grad.unwrap()[0], 8.0)
  x.zero_grad()
  y.backward()
  assert_eq(x.grad.unwrap()[0], 4.0)
}

///|
test "an untracked parent contributes nothing across passes" {
  // `acc_grad` skips tensors that do not require grad; repeated passes must not
  // start writing into them either.
  let frozen = Tensor::from_data([3.0], [1], requires_grad=false)
  let live = Tensor::from_data([2.0], [1], requires_grad=true)
  let y = square2(live)
  let z = tracked_output(
    [y.data[0] * frozen.data[0]],
    [1],
    y.dtype,
    y.device,
    [y, frozen],
    fn(g) {
      acc_grad(y, [g[0] * frozen.data[0]])
      acc_grad(frozen, [g[0] * y.data[0]])
    },
  )
  z.backward()
  z.backward()
  assert_true(frozen.grad is None)
  assert_eq(live.grad.unwrap()[0], 24.0)
}
