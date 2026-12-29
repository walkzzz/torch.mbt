///|
/// S244 / G02, optimizer side: a step writes the parameter buffer, so a graph
/// built before the step must be refused, and the ordinary
/// forward -> backward -> step -> forward -> backward loop must keep working.
///
/// The loop is the half that can regress: bumping the counter on every step is
/// only safe because the next forward snapshots the new value. If a step also
/// invalidated the graph it was applied from, every training run in the examples
/// directory would raise on its second iteration.

///|
fn loss_of(p : @tensor.Tensor) -> @tensor.Tensor raise @core.TorchError {
  @ops.sum(@ops.mul(p, p))
}

///|
test "s244 an optimizer step invalidates a graph built before it" {
  let p = @tensor.Tensor::from_data([1.0, 2.0], [2], requires_grad=true)
  let loss = loss_of(p)
  loss.backward()
  let opt = SGD::new([p], 0.1)
  opt.step()
  // `p` moved from version 0 to 1 while `loss` still holds version 0.
  let err = try {
    loss.backward()
    ""
  } catch {
    @core.InvalidArgument(m) => m
    other => "unexpected: \{other.to_string()}"
  }
  assert_true(err.contains("modified in place"))
  assert_true(err.contains("version 0 -> 1"))
}

///|
test "s244 the training loop keeps working across steps" {
  let p = @tensor.Tensor::from_data([1.0, 2.0], [2], requires_grad=true)
  let opt = SGD::new([p], 0.3)
  let losses = []
  for _ in 0..<3 {
    opt.zero_grad()
    let loss = loss_of(p)
    losses.push(loss.data[0])
    loss.backward()
    opt.step()
  }
  // x <- x - 0.3 * 2x = 0.4 x, so sum(x*x) shrinks by 0.16 every step:
  // 5 -> 0.8 -> 0.128. Strictly decreasing, and not yet at zero, so the second
  // comparison is a real one rather than 0 > 0.
  assert_true(losses[0] > losses[1])
  assert_true(losses[1] > losses[2])
  assert_true(losses[2] > 1.0e-6)
  assert_eq(p.version_count(), 3)
}

///|
test "s244 adam bumps the counter only for parameters that moved" {
  let a = @tensor.Tensor::from_data([1.0], [1], requires_grad=true)
  let b = @tensor.Tensor::from_data([1.0], [1], requires_grad=false)
  let opt = Adam::new([a, b], lr=0.1)
  let loss = loss_of(a)
  loss.backward()
  opt.step()
  // `b` never received a gradient, so its buffer was not written.
  assert_eq(a.version_count(), 1)
  assert_eq(b.version_count(), 0)
}
