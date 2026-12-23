///|
/// S78: a snapshot is checked by element count, not by shape, and it is written
/// back without the dtype's cast.
///
/// `BestWeights` and `ParameterAnchor` both say in their own doc comments that
/// restoring "checks the parameter shapes first, because a snapshot from a
/// differently shaped model would otherwise be written into whatever memory
/// happens to line up". The code checks `numel`, which does not catch `[2, 3]`
/// and `[3, 2]`: both hold six values, so a transposed model passes the check and
/// has its parameters overwritten in the wrong order -- silently, since the
/// result has the right size, the right dtype and the wrong meaning.
///
/// The second half is the write itself. The snapshot holds `Double`s copied out
/// of some parameter, and the restore assigns them straight into
/// `data[j]` with no `DType::cast_value`. Restoring an `f32` snapshot into an
/// `f16` parameter (same shapes, a mixed-precision handoff) therefore leaves the
/// `f16` tensor holding `0.1`, a value that dtype cannot represent; the next
/// save/load round trip changes it, which is the same invariant `load_parameters`
/// was given in S71 ("what a dtype cannot hold must not reach its buffer").

///|
test "a snapshot refuses a parameter with the same count but another shape" {
  let w = @tensor.Tensor::from_data([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3])
  let params : Array[@tensor.Tensor] = [w]
  let best = BestWeights::new()
  assert_true(best.update(0.5, params))
  let target = @tensor.Tensor::from_data([0.0, 0.0, 0.0, 0.0, 0.0, 0.0], [3, 2])
  let msg = try {
    ignore(best.restore([target]))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(
    msg, "InvalidArgument: best snapshot tensor 0 is [2, 3] but the parameter is [3, 2]",
  )
  // The refusal has to come before the scatter: an untouched target still reads
  // all zeros.
  for i in 0..<6 {
    assert_eq(target.data[i], 0.0)
  }
}

///|
test "an anchor refuses a transposed model and says so through matches" {
  let w = @tensor.Tensor::from_data([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3])
  let params : Array[@tensor.Tensor] = [w]
  let start = anchor(params)
  assert_true(start.matches(params))
  let transposed = @tensor.Tensor::from_data([0.0, 0.0, 0.0, 0.0, 0.0, 0.0], [
    3, 2,
  ])
  // `matches` is the sweep's own "can I put this back" question, and it used to
  // answer yes for a model whose only difference was the layout.
  assert_true(!start.matches([transposed]))
  let msg = try {
    ignore(start.restore([transposed]))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(
    msg, "InvalidArgument: anchor tensor 0 is [2, 3] but the model is [3, 2]",
  )
  for i in 0..<6 {
    assert_eq(transposed.data[i], 0.0)
  }
}

///|
test "restoring casts into the target dtype instead of storing what it cannot hold" {
  let source = @tensor.Tensor::from_data([0.1], [1])
  let target = @tensor.Tensor::from_data([0.0], [1], dtype=@core.DType::F16)
  assert_eq(target.data[0], 0.0)
  let best = BestWeights::new()
  assert_true(best.update(0.25, [source]))
  ignore(best.restore([target]))
  // 0.1 is not an f16 value; the nearest one is 0.0999755859375.
  assert_eq(target.data[0], 0.0999755859375)
  let back = @tensor.Tensor::from_data([0.5], [1], dtype=@core.DType::F16)
  let start = anchor([source])
  ignore(start.restore([back]))
  assert_eq(back.data[0], 0.0999755859375)
}

///|
test "a snapshot of the same shape restores bit for bit" {
  // The three values are read back off the source, not written as literals: a
  // literal `0.1` is an f64 and `from_data` stores the f32 neighbour of it, so
  // comparing against `0.1` would test the literal instead of the restore.
  let source = @tensor.Tensor::from_data([0.1, -2.5, 1.0e-30], [3])
  let target = @tensor.Tensor::from_data([0.0, 0.0, 0.0], [3])
  let best = BestWeights::new()
  assert_true(best.update(0.25, [source]))
  ignore(best.restore([target]))
  for i in 0..<3 {
    assert_true(target.data[i] == source.data[i])
  }
}
