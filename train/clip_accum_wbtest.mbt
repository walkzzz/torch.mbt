///|
/// Clipping is a decision about the batch, and under accumulation the batch is spread
/// over several backward passes. The driver clips once, after the last slice, on the
/// gradient the optimizer is about to apply — which is the same gradient a single
/// forward over the logical batch would have produced. So a clipped step has to land
/// where the whole-batch clipped step lands.
///
/// The test also builds the alternative: clip after every slice. Because each clip
/// rescales the running gradient to the threshold, doing it k times spends the budget
/// k times, and the step lands somewhere else entirely. That difference is what makes
/// "once per logical batch" a claim worth asserting rather than a line of code.
fn clip_dataset() -> (@tensor.Tensor, @tensor.Tensor) raise @core.TorchError {
  let xs : Array[Double] = []
  let ys : Array[Double] = []
  for i in 0..<4 {
    let a = (i % 2).to_double() - 0.5
    let b = (i / 2).to_double() - 0.5
    xs.push(a)
    xs.push(b)
    ys.push(if i % 2 == 0 { 0.0 } else { 1.0 })
  }
  let inputs = @tensor.Tensor::from_data(xs, [4, 2])
  let targets = @tensor.Tensor::from_data(ys, [4], dtype=@core.DType::I32)
  (inputs, targets)
}

///|
/// One step on the four rows, clipping after every slice instead of at the end.
fn step_clipping_per_slice(
  model : @nn.Sequential,
  inputs : @tensor.Tensor,
  targets : @tensor.Tensor,
  threshold : Double,
) -> Unit raise @core.TorchError {
  let net : &@nn.Module = model
  let params = net.parameters()
  @tensor.zero_grads(params)
  let slices : Array[Array[Int32]] = [[0, 1], [2, 3]]
  for sub in slices {
    let xs = @ops.take_rows(inputs, sub)
    let ys = @ops.take_rows(targets, sub)
    let logits = net.forward(xs)
    let loss = @ops.cross_entropy(logits, ys)
    // Same weighting the driver uses: half a batch of four, twice.
    @ops.mul_scalar(loss, 0.5).backward()
    ignore(@optim.clip_grad_norm(params, threshold))
  }
  let optimizer : &@optim.Optimizer = @optim.SGD::new(params, 0.1)
  optimizer.step()
}

///|
fn clip_gap(a : Array[@tensor.Tensor], b : Array[@tensor.Tensor]) -> Double {
  let mut gap = 0.0
  for i, p in a {
    for j, v in p.data {
      let d = (v - b[i].data[j]).abs()
      if d > gap {
        gap = d
      }
    }
  }
  gap
}

///|
/// A threshold one tenth of the batch gradient: low enough that clipping engages, so
/// the comparison is about *where* the clip happens rather than whether it happened.
test "the clip is applied once to the whole batch" {
  let (inputs, targets) = clip_dataset()
  // What the gradient looks like before any clipping, read from the driver itself.
  let probe_model = accum_model(41)
  let probe : &@nn.Module = probe_model
  let probe_opt : &@optim.Optimizer = @optim.SGD::new(probe.parameters(), 0.1)
  let plain = train_epoch_accum(
    probe,
    probe_opt,
    inputs,
    targets,
    batch_size=4,
    micro_batch=4,
    seed=5,
  )
  let threshold = plain.grad_norm() * 0.1
  assert_true(threshold > 0.0)

  let whole_model = accum_model(41)
  let sliced_model = accum_model(41)
  let per_slice_model = accum_model(41)
  let whole : &@nn.Module = whole_model
  let sliced : &@nn.Module = sliced_model
  let opt_whole : &@optim.Optimizer = @optim.SGD::new(whole.parameters(), 0.1)
  let opt_sliced : &@optim.Optimizer = @optim.SGD::new(sliced.parameters(), 0.1)
  let once = train_epoch(
    whole,
    opt_whole,
    inputs,
    targets,
    batch_size=4,
    seed=5,
    clip_norm=threshold,
  )
  let split = train_epoch_accum(
    sliced,
    opt_sliced,
    inputs,
    targets,
    batch_size=4,
    micro_batch=2,
    seed=5,
    clip_norm=threshold,
  )
  // The clip engaged: the reported norm is the pre-clip one and it is above the bound.
  assert_true(once.grad_norm() > threshold)
  assert_true(split.grad_norm() > threshold)
  // Clipping once at the end lands exactly where the whole-batch step lands.
  assert_true(clip_gap(whole.parameters(), sliced.parameters()) < 1.0e-9)

  // Clipping after every slice is a different algorithm, and visibly so.
  step_clipping_per_slice(per_slice_model, inputs, targets, threshold)
  let per_slice : &@nn.Module = per_slice_model
  let per_slice_gap = clip_gap(whole.parameters(), per_slice.parameters())
  // 4.4e-4 here at lr 0.1 against a threshold of 0.046: the two algorithms spend the
  // budget differently, so the steps separate by more than the exactness bound above.
  assert_true(per_slice_gap > 1.0e-4)
}

///|
/// The norm the report exposes is measured once per logical batch on the accumulated
/// gradient, so slicing cannot change it: it is the same number the whole-batch driver
/// reports, and it is weighted by samples like the loss is.
test "the reported norm is the batch norm, not a slice norm" {
  let (inputs, targets) = clip_dataset()
  let whole_model = accum_model(42)
  let sliced_model = accum_model(42)
  let whole : &@nn.Module = whole_model
  let sliced : &@nn.Module = sliced_model
  let opt_whole : &@optim.Optimizer = @optim.SGD::new(whole.parameters(), 0.1)
  let opt_sliced : &@optim.Optimizer = @optim.SGD::new(sliced.parameters(), 0.1)
  let once = train_epoch(
    whole,
    opt_whole,
    inputs,
    targets,
    batch_size=4,
    seed=6,
  )
  let split = train_epoch_accum(
    sliced,
    opt_sliced,
    inputs,
    targets,
    batch_size=4,
    micro_batch=2,
    seed=6,
  )
  assert_true((once.grad_norm() - split.grad_norm()).abs() < 1.0e-9)
  // No threshold means no clipping, and the norm is still reported.
  assert_true(split.grad_norm() > 0.0)
}
