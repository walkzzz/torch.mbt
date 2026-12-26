///|
/// S190: `fit_validated_accum` declares eight refusals. S45 pinned five of them
/// (flat input, `every <= 1`, negative epochs, a target count that disagrees with
/// the rows, a split with no training rows) and left the three about the slicing
/// size — `batch_size <= 0`, `micro_batch <= 0`, `micro_batch > batch_size` —
/// uncovered.
///
/// They are the third copy of that family: S169 pinned `train_epoch_accum`'s,
/// S182 pinned `train_epoch_mse_accum`'s, and this one is the wrapper that takes
/// the same two knobs plus three more. A copy being "obviously the same" is how
/// the first two stayed uncovered, so the order is asserted too: `batch_size` is
/// judged alone and first (`train/accum.mbt` carries the long note on why), which
/// means `batch_size=0, micro_batch=0` must blame the batch, not the slice.
fn s190_err(batch_size : Int32, micro_batch : Int32) -> String {
  try {
    let (inputs, targets) = accum_val_data()
    let model = accum_val_model(9001)
    let m : &@nn.Module = model
    let opt : &@optim.Optimizer = @optim.SGD::new(m.parameters(), 0.5)
    ignore(
      fit_validated_accum(
        m,
        opt,
        inputs,
        targets,
        epochs=1,
        every=4,
        batch_size~,
        micro_batch~,
      ),
    )
    "no error"
  } catch {
    e => e.to_str()
  }
}

///|
test "validated accumulation judges batch_size on its own, and first" {
  assert_eq(
    s190_err(0, 1),
    "InvalidArgument: batch_size must be positive, got 0",
  )
  assert_eq(
    s190_err(-3, 1),
    "InvalidArgument: batch_size must be positive, got -3",
  )
  // Both are zero: the batch is to blame, because it is judged before the slice.
  assert_eq(
    s190_err(0, 0),
    "InvalidArgument: batch_size must be positive, got 0",
  )
}

///|
test "validated accumulation judges micro_batch after batch_size" {
  assert_eq(
    s190_err(2, 0),
    "InvalidArgument: micro_batch must be positive, got 0",
  )
  assert_eq(
    s190_err(2, 3),
    "InvalidArgument: micro_batch 3 exceeds batch_size 2",
  )
  // A slice that fits is accepted and the call runs one epoch, so the three
  // refusals above are about the knobs and not about the driver being broken.
  assert_eq(s190_err(4, 2), "no error")
}

///|
test "validated accumulation accepts micro_batch == batch_size" {
  // The boundary the `>` comparison leaves open: equal sizes mean no slicing, and
  // `accum_validated_wbtest.mbt` pins that this reduces to the unsliced driver.
  assert_eq(s190_err(3, 3), "no error")
}
