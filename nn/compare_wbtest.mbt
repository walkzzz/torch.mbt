///|
test "a save and load round trip compares equal" {
  let source = Linear::new(3, 2, seed=800)
  let payload = save_parameters((source : &Module))
  let target = Linear::new(3, 2, seed=801)
  assert_false(same_parameters((source : &Module), (target : &Module)))
  ignore(load_parameters((target : &Module), payload))
  assert_true(same_parameters((source : &Module), (target : &Module)))
}

///|
/// A different architecture is a no, not an error: the caller asked whether these
/// are the same model.
test "a different shape is simply not equal" {
  let narrow = Linear::new(3, 2, seed=802)
  let wide = Linear::new(3, 4, seed=803)
  assert_false(same_parameters((narrow : &Module), (wide : &Module)))
  let with_bias = Linear::new(3, 2, bias=false, seed=804)
  assert_false(same_parameters((narrow : &Module), (with_bias : &Module)))
}

///|
/// The tolerance is what the caller controls: a step's worth of drift should fail
/// the default comparison and pass a loose one.
test "tolerance decides how much drift still counts as equal" {
  let model = Linear::new(2, 2, seed=805)
  let before = save_parameters((model : &Module))
  let reference = Linear::new(2, 2, seed=805)
  ignore(load_parameters((reference : &Module), before))
  assert_true(same_parameters((model : &Module), (reference : &Module)))
  for p in (model : &Module).parameters() {
    for i in 0..<p.numel() {
      p.data[i] = p.data[i] + 0.01
    }
  }
  assert_false(same_parameters((model : &Module), (reference : &Module)))
  assert_true(
    same_parameters((model : &Module), (reference : &Module), atol=0.1),
  )
}
