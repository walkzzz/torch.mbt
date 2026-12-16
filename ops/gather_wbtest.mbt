///|
/// `gather` along the leading axis: the classic table lookup, spelled with a
/// matrix index so the shape rule is visible in the expected values.
test "gather reads rows by index" {
  let t = @tensor.Tensor::from_data([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3])
  let idx = @tensor.Tensor::from_data([0.0, 1.0, 0.0, 1.0, 0.0, 1.0], [2, 3])
  let y = gather(t, 0, idx)
  assert_eq(y.shape[0], 2)
  assert_eq(y.shape[1], 3)
  // out[0] = [t[0,0], t[1,1], t[0,2]] = [1, 5, 3]
  assert_true(y.get2(0, 0) == 1.0)
  assert_true(y.get2(0, 1) == 5.0)
  assert_true(y.get2(0, 2) == 3.0)
  // out[1] = [t[1,0], t[0,1], t[1,2]] = [4, 2, 6]
  assert_true(y.get2(1, 0) == 4.0)
  assert_true(y.get2(1, 1) == 2.0)
  assert_true(y.get2(1, 2) == 6.0)
}

///|
/// The same operator on the last axis, with a negative `dim` and a narrower
/// index, which is the shape a top-k or beam-search selection takes.
test "gather along the last axis accepts a negative dim" {
  let t = @tensor.Tensor::from_data([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3])
  let idx = @tensor.Tensor::from_data([2.0, 0.0, 1.0, 1.0], [2, 2])
  let y = gather(t, -1, idx)
  assert_eq(y.shape[1], 2)
  assert_true(y.get2(0, 0) == 3.0)
  assert_true(y.get2(0, 1) == 1.0)
  assert_true(y.get2(1, 0) == 5.0)
  assert_true(y.get2(1, 1) == 5.0)
}

///|
/// Repeats accumulate: the row addressed twice receives twice the gradient and
/// the untouched column receives exactly zero, which is what makes a shared
/// lookup trainable.
test "gather backward accumulates repeats and leaves other positions at zero" {
  let t = @tensor.Tensor::from_data(
    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    [2, 3],
    requires_grad=true,
  )
  let idx = @tensor.Tensor::from_data([0.0, 0.0, 1.0, 2.0, 2.0, 0.0], [2, 3])
  let loss = sum(gather(t, 1, idx))
  loss.backward()
  let g = match t.grad {
    Some(v) => v
    None => abort("gather did not produce a gradient")
  }
  assert_true(g[0] == 2.0)
  assert_true(g[1] == 1.0)
  assert_true(g[2] == 0.0)
  assert_true(g[3] == 1.0)
  assert_true(g[4] == 0.0)
  assert_true(g[5] == 2.0)
}

///|
/// Rank, width and index-range violations are refused before any buffer is
/// allocated, so a bad index names the axis it broke instead of reading past the
/// end of the data.
test "gather rejects malformed indices" {
  let t = @tensor.Tensor::from_data([1.0, 2.0, 3.0, 4.0], [2, 2])
  let wrong_rank = try {
    ignore(gather(t, 0, @tensor.Tensor::from_data([0.0, 1.0], [2])))
    false
  } catch {
    @core.InvalidArgument(_) => true
    _ => false
  }
  assert_true(wrong_rank)
  let out_of_range = try {
    ignore(gather(t, 0, @tensor.Tensor::from_data([0.0, 2.0], [1, 2])))
    false
  } catch {
    @core.IndexOutOfBounds(_) => true
    _ => false
  }
  assert_true(out_of_range)
  let too_wide = try {
    ignore(
      gather(
        t,
        1,
        @tensor.Tensor::from_data([0.0, 1.0, 0.0, 1.0, 0.0, 1.0], [3, 2]),
      ),
    )
    false
  } catch {
    @core.ShapeMismatch(_) => true
    _ => false
  }
  assert_true(too_wide)
  let fractional = try {
    ignore(gather(t, 0, @tensor.Tensor::from_data([0.5, 1.0], [1, 2])))
    false
  } catch {
    @core.InvalidArgument(_) => true
    _ => false
  }
  assert_true(fractional)
}
