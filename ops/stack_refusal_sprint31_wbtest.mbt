///|
/// S31: the ways `stack` can be handed inputs that do not stack.
///
/// `stack` joins tensors along a **new** axis, which makes it stricter than
/// `concat`: not only must the shapes be equal, they must be *identical* -- there
/// is no axis that absorbs a difference. That gives separate refusals, and each
/// names a different thing for the caller to fix:
///
///   no tensors   an empty list has no shape to extend
///   ranks        a `[2,3]` and a `[2,3,1]` cannot share a new leading axis
///   shapes       same rank, different extent -- the message carries both
///                shapes, because "input 1 has shape [2, 4], expected [2, 3]"
///                is a diff, while "stack failed" is a bisection
///   dtypes       stacking f32 and i32 would have to choose a result type
///
/// The axis `dim` is resolved against `rank + 1`, the rank of the *result*: a
/// tensor of rank 2 can be stacked at dim 0, 1 or 2, and at -1 or -2.

///|
test "stack with no tensors names the empty list, not a shape" {
  let err = try {
    ignore(stack([], dim=0))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(err, "InvalidArgument: stack expects at least one tensor")
}

///|
test "stack refuses a rank difference before it looks at extents" {
  let a = @tensor.ones([2, 3])
  let b = @tensor.ones([2, 3, 1])
  let err = try {
    ignore(stack([a, b], dim=0))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(err, "ShapeMismatch: stack requires equal ranks")
}

///|
test "stack reports both shapes when the extents differ" {
  let a = @tensor.ones([2, 3])
  let b = @tensor.ones([2, 4])
  let two = try {
    ignore(stack([a, b], dim=0))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(
    two, "ShapeMismatch: stack input 1 has shape [2, 4], expected [2, 3]",
  )
  // The index in the message is the position in the list, so a third operand is
  // named as 2 rather than as "another input".
  let c = @tensor.ones([2, 3])
  let three = try {
    ignore(stack([a, c, b], dim=0))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(
    three, "ShapeMismatch: stack input 2 has shape [2, 4], expected [2, 3]",
  )
}

///|
test "stack and concat both refuse to mix types" {
  let f = @tensor.ones([2, 3])
  let i = @tensor.Tensor::from_data(
    [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
    [2, 3],
    dtype=@core.DType::I32,
  )
  let stacked = try {
    ignore(stack([f, i], dim=0))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(stacked, "DTypeMismatch: stack requires equal dtypes")
  let joined = try {
    ignore(concat(f, i, dim=0))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(joined, "DTypeMismatch: concat requires equal dtypes")
}

///|
test "stack resolves its axis against the rank of the result" {
  let a = @tensor.ones([2, 3])
  let b = @tensor.ones([2, 3])
  assert_eq(stack([a, b], dim=0).shape, [2, 2, 3])
  assert_eq(stack([a, b], dim=1).shape, [2, 2, 3])
  // dim = rank appends a trailing axis; -1 is the same axis spelled from the end.
  assert_eq(stack([a, b], dim=2).shape, [2, 3, 2])
  assert_eq(stack([a, b], dim=-1).shape, [2, 3, 2])
  // Past the result rank the sentence reports the rank the caller must fit into,
  // which is 3 here -- one more than the operands' rank.
  let err = try {
    ignore(stack([a, b], dim=3))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(err, "InvalidArgument: dimension 3 out of range for rank 3")
}

///|
test "a stacked tensor sends each slice's gradient back to its own source" {
  let a = @tensor.Tensor::from_data([1.0, 2.0], [2], requires_grad=true)
  let c = @tensor.Tensor::from_data([10.0, 20.0], [2], requires_grad=true)
  let out = stack([a, c], dim=0)
  assert_eq(out.shape, [2, 2])
  assert_eq(out.data, [1.0, 2.0, 10.0, 20.0])
  // Weight the two rows differently so a mixed-up gradient is visible: the total
  // gradient of a stack is per-slice, not a shared scalar.
  let weights = @tensor.Tensor::from_data([1.0, 2.0, 3.0, 4.0], [2, 2])
  let weighted = mul(out, weights)
  sum(weighted).backward()
  assert_eq(a.grad.unwrap(), [1.0, 2.0])
  assert_eq(c.grad.unwrap(), [3.0, 4.0])
}
