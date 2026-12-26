///|
/// S169: the batch size answers for itself before `micro_batch` is compared
/// against it. Pinned here for `train_epoch_accum`; S182 pinned the same ordering
/// for `train_epoch_mse_accum` in `mse_accum_refusals_sprint182_wbtest.mbt`.
test "train_epoch_accum orders its batch-size refusal first" {
  let (inputs, targets) = accum_dataset()
  let model = accum_model(7)
  let opt : &@optim.Optimizer = @optim.SGD::new(
    @nn.Module::parameters(model),
    0.1,
  )
  let probe = fn(bs : Int32, mb : Int32) -> String {
    try {
      ignore(
        train_epoch_accum(
          model,
          opt,
          inputs,
          targets,
          batch_size=bs,
          micro_batch=mb,
        ),
      )
      "<accepted>"
    } catch {
      e => e.to_str()
    }
  }
  assert_true(
    probe(0, 8) == "InvalidArgument: batch_size must be positive, got 0",
  )
  assert_true(
    probe(-5, 8) == "InvalidArgument: batch_size must be positive, got -5",
  )
  // Both zero: the batch size is blamed, which is the ordering rule.
  assert_true(
    probe(0, 0) == "InvalidArgument: batch_size must be positive, got 0",
  )
  assert_true(
    probe(4, 8) == "InvalidArgument: micro_batch 8 exceeds batch_size 4",
  )
  assert_true(probe(4, 2) == "<accepted>")
}
