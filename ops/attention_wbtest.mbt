///|
test "attention averages the values when every score is equal" {
  // Equal keys give a uniform softmax, so both query rows return the mean of
  // the two value rows: (1 + 3) / 2 = 2.
  let q = @tensor.Tensor::from_data([1.0, 2.0], [1, 2, 1])
  let k = @tensor.Tensor::from_data([0.0, 0.0], [1, 2, 1])
  let v = @tensor.Tensor::from_data([1.0, 3.0], [1, 2, 1])
  let out = scaled_dot_product_attention(q, k, v)
  assert_true(out.shape[0] == 1)
  assert_true(out.shape[1] == 2)
  assert_true(out.shape[2] == 1)
  assert_true((out.data[0] - 2.0).abs() < 1.0e-9)
  assert_true((out.data[1] - 2.0).abs() < 1.0e-9)
}

///|
test "attention picks the closest key when scores are well separated" {
  // With D = 1 the scale is 1, so scores are q * k: query 10 against keys 0 and
  // 10 makes the second position dominate and the output converges to v[1].
  let q = @tensor.Tensor::from_data([10.0], [1, 1, 1])
  let k = @tensor.Tensor::from_data([0.0, 10.0], [1, 2, 1])
  let v = @tensor.Tensor::from_data([1.0, 3.0], [1, 2, 1])
  let out = scaled_dot_product_attention(q, k, v)
  assert_true((out.data[0] - 3.0).abs() < 1.0e-6)
}

///|
test "attention gradients reach the query through the composition" {
  let q = @tensor.Tensor::from_data([1.0, 0.5, -1.0, 2.0], [1, 2, 2])
  let k = @tensor.Tensor::from_data([0.5, -0.5, 1.0, 1.0], [1, 2, 2])
  let v = @tensor.Tensor::from_data([1.0, 2.0, 3.0, 4.0], [1, 2, 2])
  let w = @tensor.Tensor::from_data([1.0, -1.0, 0.5, 2.0], [1, 2, 2])
  check_grad(
    x => sum(mul(scaled_dot_product_attention(x, k, v), w)),
    @tensor.Tensor::from_data(
      [1.0, 0.5, -1.0, 2.0],
      [1, 2, 2],
      requires_grad=true,
    ),
  )
  let qg = @tensor.Tensor::from_data(
    [1.0, 0.5, -1.0, 2.0],
    [1, 2, 2],
    requires_grad=true,
  )
  let loss = sum(mul(scaled_dot_product_attention(qg, k, v), w))
  loss.backward()
  let g = match qg.grad {
    Some(v) => v
    None => abort("attention did not produce a query gradient")
  }
  assert_true(g.length() == 4)
}

///|
test "attention rejects inconsistent shapes" {
  let q = @tensor.ones([1, 2, 3])
  let k = @tensor.ones([1, 2, 4])
  let v = @tensor.ones([1, 2, 3])
  let bad_width = try {
    ignore(scaled_dot_product_attention(q, k, v))
    false
  } catch {
    @core.ShapeMismatch(_) => true
    _ => false
  }
  assert_true(bad_width)
  let q2 = @tensor.ones([2, 2])
  let bad_rank = try {
    ignore(scaled_dot_product_attention(q2, q2, q2))
    false
  } catch {
    @core.InvalidArgument(_) => true
    _ => false
  }
  assert_true(bad_rank)
}
