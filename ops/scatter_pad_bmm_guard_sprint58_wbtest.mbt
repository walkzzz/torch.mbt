///|
/// S58: the refusals of `scatter_add` and `bmm`, and `pad` on a rank whose axes
/// are only *partly* named.
///
/// `pad` takes its amounts from the last axis backwards, and every existing test
/// named every axis, so the unpadded branch of the coordinate walk had never run.
/// It is the branch where an axis keeps its own stride instead of subtracting a
/// left offset -- get it wrong and only the named axes look right, which is exactly
/// what a single-axis pad in a CNN sees.
///
/// `scatter_add` and `bmm` are here for their degenerate ends: a rank-0 target has
/// no last axis to scatter along, a batch of zero has nothing to multiply, and both
/// would otherwise index into an empty shape.

///|
test "scatter_add refuses a rank-0 target and a dtype mismatch" {
  let scalar = @tensor.Tensor::from_data([1.0], [])
  let rank = try {
    ignore(scatter_add(scalar, [0], scalar))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(rank, "InvalidArgument: scatter_add needs at least one axis")
  // Same shape, same index count, different dtype: mixing f32 and i32 here would
  // silently truncate the sources on the way into the target.
  let target = @tensor.Tensor::from_data([1.0, 2.0], [2])
  let integer = @tensor.Tensor::from_data(
    [1.0, 2.0],
    [2],
    dtype=@core.DType::I32,
  )
  let dtypes = try {
    ignore(scatter_add(target, [0, 1], integer))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(dtypes, "DTypeMismatch: scatter_add requires equal dtypes")
  // The healthy path still accumulates rather than overwrites.
  let src = @tensor.Tensor::from_data([10.0, 20.0], [2])
  let out = scatter_add(target, [1, 1], src)
  assert_eq(out.data[0], 1.0)
  assert_eq(out.data[1], 32.0)
}

///|
test "pad walks the axes it was not given, in both directions" {
  // A [2, 2] input padded only along the last axis: the first axis is not named,
  // so it keeps its own stride and no left offset.
  let x = @tensor.Tensor::from_data(
    [1.0, 2.0, 3.0, 4.0],
    [2, 2],
    requires_grad=true,
  )
  let out = pad(x, [1, 1], value=9.0)
  assert_eq(out.shape[0], 2)
  assert_eq(out.shape[1], 4)
  assert_eq(out.data[0], 9.0)
  assert_eq(out.data[1], 1.0)
  assert_eq(out.data[2], 2.0)
  assert_eq(out.data[3], 9.0)
  assert_eq(out.data[4], 9.0)
  assert_eq(out.data[5], 3.0)
  assert_eq(out.data[6], 4.0)
  assert_eq(out.data[7], 9.0)
  // The backward pass is a crop: every input element appears once, so the gradient
  // is all ones -- including on the axis that was never padded.
  sum(out).backward()
  let grad = x.grad.unwrap()
  assert_eq(grad[0], 1.0)
  assert_eq(grad[3], 1.0)
}

///|
test "bmm refuses an empty batch" {
  let a = @tensor.zeros([0, 2, 3])
  let b = @tensor.zeros([0, 3, 4])
  let empty = try {
    ignore(bmm(a, b))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(empty, "InvalidArgument: bmm needs at least one batch entry")
  // One batch entry is enough, and the result is the per-batch product.
  let one_a = @tensor.Tensor::from_data([1.0, 2.0, 3.0, 4.0], [1, 2, 2])
  let one_b = @tensor.Tensor::from_data([1.0, 0.0, 0.0, 1.0], [1, 2, 2])
  let ok = bmm(one_a, one_b)
  assert_eq(ok.shape[0], 1)
  assert_eq(ok.data[0], 1.0)
  assert_eq(ok.data[3], 4.0)
}
