///|
test "the sequence normaliser is the image one to the last bit" {
  let run = probe_sequence_norm_accumulation()
  // Both layers normalise each channel over N * L values. Since BatchNorm1d is
  // BatchNorm2d on a [N, C, 1, L] view, the two runs execute the same kernel in
  // the same order, so the slice penalties must agree exactly -- not merely to
  // the same order of magnitude. Anything else means one path is deriving its
  // own statistics.
  assert_true(run.one_d_gap() == run.two_d_gap())
  assert_true(run.one_d_loss_gap() == run.two_d_loss_gap())
  // And the penalty must be real, not two zeros agreeing with each other.
  assert_true(run.one_d_gap() > 1.0e-4)
  assert_true(run.one_d_loss_gap() > 1.0e-4)
}

///|
test "freezing the statistics makes a sequence layer exact too" {
  let run = probe_sequence_norm_accumulation()
  // Eval mode reads stored statistics, so the layer becomes a fixed affine map
  // and slicing is exact again -- the same conclusion the image experiment
  // reached, now measured on the 1-D path.
  assert_true(run.one_d_frozen_gap() == 0.0)
  assert_true(run.two_d_frozen_gap() == 0.0)
  assert_true(run.one_d_gap() > 1.0e-3)
}

///|
test "the sequence probe repeats" {
  let a = probe_sequence_norm_accumulation()
  let b = probe_sequence_norm_accumulation()
  assert_true(a.one_d_gap() == b.one_d_gap())
  assert_true(a.one_d_loss_gap() == b.one_d_loss_gap())
  assert_true(a.two_d_gap() == b.two_d_gap())
  assert_true(a.one_d_frozen_gap() == b.one_d_frozen_gap())
  assert_true(a.micro_batch() == a.images() / 2)
  assert_true(a.length() == 4)
}
