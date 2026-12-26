///|
/// S182: `train_epoch_mse_accum` repeats the argument order that
/// `train_epoch_accum` established — the batch size answers for itself before
/// `micro_batch` is compared against it — but only the classification variant had
/// a test on those lines. `moon coverage analyze` (2026-12-26) showed
/// `accum.mbt:449` uncovered while the same sentence in `train_epoch_accum` was
/// already exercised by `accum_batch_size_sprint169_wbtest.mbt`.
///
/// The order is the part worth pinning: `batch_size=0, micro_batch=0` must blame
/// the batch size, not the micro batch, or the message points at the wrong knob.
fn s182_mse_err(f : () -> Unit raise @core.TorchError) -> String {
  try {
    f()
    "no error"
  } catch {
    @core.InvalidArgument(m) => "InvalidArgument: " + m
    _ => "other error"
  }
}

///|
test "train_epoch_mse_accum refuses a non-positive batch size" {
  let (inputs, targets) = accum_dataset()
  let model = accum_model(7)
  let opt : &@optim.Optimizer = @optim.SGD::new(
    @nn.Module::parameters(model),
    0.1,
  )
  let run = fn(bs : Int32, mb : Int32) -> String {
    s182_mse_err(() => {
      ignore(
        train_epoch_mse_accum(
          model,
          opt,
          inputs,
          targets,
          batch_size=bs,
          micro_batch=mb,
        ),
      )
    })
  }
  assert_true(
    run(0, 8) == "InvalidArgument: batch_size must be positive, got 0",
  )
  assert_true(
    run(-5, 8) == "InvalidArgument: batch_size must be positive, got -5",
  )
  // Ordering: the batch size answers first, even when both are zero.
  assert_true(
    run(0, 0) == "InvalidArgument: batch_size must be positive, got 0",
  )
}

///|
test "train_epoch_mse_accum refuses a micro batch the batch cannot hold" {
  let (inputs, targets) = accum_dataset()
  let model = accum_model(7)
  let opt : &@optim.Optimizer = @optim.SGD::new(
    @nn.Module::parameters(model),
    0.1,
  )
  let run = fn(bs : Int32, mb : Int32) -> String {
    s182_mse_err(() => {
      ignore(
        train_epoch_mse_accum(
          model,
          opt,
          inputs,
          targets,
          batch_size=bs,
          micro_batch=mb,
        ),
      )
    })
  }
  assert_true(
    run(4, 0) == "InvalidArgument: micro_batch must be positive, got 0",
  )
  assert_true(
    run(4, 9) == "InvalidArgument: micro_batch 9 exceeds batch_size 4",
  )
}

///|
test "train_epoch_mse_accum refuses a flat input" {
  let (_, targets) = accum_dataset()
  let model = accum_model(7)
  let opt : &@optim.Optimizer = @optim.SGD::new(
    @nn.Module::parameters(model),
    0.1,
  )
  assert_true(
    s182_mse_err(() => {
      ignore(train_epoch_mse_accum(model, opt, @tensor.ones([8]), targets))
    }) ==
    "InvalidArgument: train_epoch_mse_accum expects [samples, ...] inputs",
  )
}
