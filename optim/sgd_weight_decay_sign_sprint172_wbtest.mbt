///|
/// S172: `SGD::new` did not judge `weight_decay` — the fourth knob, and the one
/// that points the wrong way when the sign is wrong.
///
/// `Adam`, `AdamW` and `RMSprop` have refused a negative (or `NaN`) decay for
/// several versions. `SGD` accepted both and computed `grad + weight_decay * p`,
/// which for a negative coefficient pulls *away* from zero. Measured on a
/// parameter of 1.0 with an explicit zero gradient: one step at `lr = 1.0` and
/// `weight_decay = -0.5` ended at 1.5 — the "regulariser" grew the weight by
/// 50%. `NaN` passes the same `!= 0.0` test and writes `NaN` into every
/// parameter on the first step.
///
/// The mirror case is what the test pins: with the same setup and `+0.5`, the
/// parameter halves. Same arithmetic, opposite direction, which is exactly why
/// the sign has to be judged rather than documented.
test "SGD refuses a negative or NaN weight decay" {
  let negative = optim_error(() => {
    ignore(
      SGD::new([@tensor.ones([1], requires_grad=true)], 0.1, weight_decay=-0.5),
    )
  })
  assert_true(negative == "SGD weight decay must not be negative")
  let nan = optim_error(() => {
    ignore(
      SGD::new(
        [@tensor.ones([1], requires_grad=true)],
        0.1,
        weight_decay=0.0 / 0.0,
      ),
    )
  })
  assert_true(nan == "SGD weight decay must not be negative")
  // Zero and positive decays still build; the judgement is about the sign.
  ignore(SGD::new([@tensor.ones([1], requires_grad=true)], 0.1))
  ignore(
    SGD::new([@tensor.ones([1], requires_grad=true)], 0.1, weight_decay=0.5),
  )
}

///|
test "a positive decay shrinks the weight it regularises" {
  let p = @tensor.ones([1], requires_grad=true)
  let opt = SGD::new([p], 1.0, weight_decay=0.5)
  // A gradient that is present and zero: `zero_grad` would drop the buffer and
  // the step would skip the parameter entirely, leaving nothing for the decay.
  p.set_grad([0.0])
  opt.step()
  assert_true(p.data[0] == 0.5)
}
