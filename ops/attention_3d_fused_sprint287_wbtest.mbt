///|
/// Force the composed 3-D path by making Q require grad, then compare it bit
/// for bit with the no-grad 3-D fused fast path.
fn s287_compare(
  qd : Array[Double],
  kd : Array[Double],
  vd : Array[Double],
  qshape : Array[Int32],
  kshape : Array[Int32],
  vshape : Array[Int32],
  dtype : @core.DType,
) -> Unit raise {
  let slow_q = @tensor.Tensor::from_data(qd, qshape, dtype~, requires_grad=true)
  let k = @tensor.Tensor::from_data(kd, kshape, dtype~)
  let v = @tensor.Tensor::from_data(vd, vshape, dtype~)
  let slow = scaled_dot_product_attention(slow_q, k, v)
  let fast = @core.no_grad(fn() raise @core.TorchError {
    scaled_dot_product_attention(
      @tensor.Tensor::from_data(qd, qshape, dtype~),
      @tensor.Tensor::from_data(kd, kshape, dtype~),
      @tensor.Tensor::from_data(vd, vshape, dtype~),
    )
  })
  assert_eq(fast.shape, slow.shape)
  assert_false(fast.requires_grad)
  assert_eq(fast.graph_size(), 1)
  for i in 0..<slow.numel() {
    assert_eq(fast.data[i], slow.data[i])
  }
}

///|
test "s287 3-D fast path matches batched row kernel bit for bit" {
  let b = 2
  let t = 3
  let s = 5
  let d = 4
  let qd = Array::makei(b * t * d, i => ((i * 7 % 13).to_double() - 6.0) * 0.25)
  let kd = Array::makei(b * s * d, i => ((i * 5 % 17).to_double() - 8.0) * 0.2)
  let vd = Array::makei(b * s * d, i => ((i * 3 % 11).to_double() - 5.0) * 0.3)
  s287_compare(qd, kd, vd, [b, t, d], [b, s, d], [b, s, d], @core.F64)
}

///|
test "s287 3-D fast path matches F32 rounding at a non-trivial width" {
  let b = 3
  let t = 2
  let s = 6
  let d = 7
  let qd = Array::makei(b * t * d, i => {
    ((i * 11 % 19).to_double() - 9.0) * 0.125
  })
  let kd = Array::makei(b * s * d, i => ((i * 7 % 23).to_double() - 11.0) * 0.2)
  let vd = Array::makei(b * s * d, i => ((i * 3 % 13).to_double() - 6.0) * 0.4)
  s287_compare(qd, kd, vd, [b, t, d], [b, s, d], [b, s, d], @core.F32)
}

///|
test "s287 3-D fast path matches tiled kernel above 64 query rows" {
  let b = 2
  let t = 66
  let s = 68
  let d = 3
  let qd = Array::makei(b * t * d, i => {
    ((i * 13 % 29).to_double() - 14.0) * 0.125
  })
  let kd = Array::makei(b * s * d, i => ((i * 7 % 31).to_double() - 15.0) * 0.1)
  let vd = Array::makei(b * s * d, i => ((i * 5 % 17).to_double() - 8.0) * 0.2)
  s287_compare(qd, kd, vd, [b, t, d], [b, s, d], [b, s, d], @core.F64)
}

///|
test "s287 3-D fast path matches the single query and single key case" {
  let b = 2
  let qd = [1.0, -2.0]
  let kd = [0.5, 1.5]
  let vd = [3.25, -7.5]
  s287_compare(qd, kd, vd, [b, 1, 1], [b, 1, 1], [b, 1, 1], @core.F64)
  let out = @core.no_grad(fn() raise @core.TorchError {
    scaled_dot_product_attention(
      @tensor.Tensor::from_data(qd, [b, 1, 1]),
      @tensor.Tensor::from_data(kd, [b, 1, 1]),
      @tensor.Tensor::from_data(vd, [b, 1, 1]),
    )
  })
  assert_eq(out.data[0], 3.25)
  assert_eq(out.data[1], -7.5)
  assert_false(out.requires_grad)
  assert_eq(out.graph_size(), 1)
}

///|
test "s287 3-D empty key and empty query shapes keep the composed result" {
  let q0 = @core.no_grad(fn() raise @core.TorchError {
    scaled_dot_product_attention(
      @tensor.zeros([2, 3, 4]),
      @tensor.zeros([2, 0, 4]),
      @tensor.zeros([2, 0, 4]),
    )
  })
  assert_eq(q0.shape, [2, 3, 4])
  for i in 0..<q0.numel() {
    assert_eq(q0.data[i], 0.0)
  }
  let k0 = @core.no_grad(fn() raise @core.TorchError {
    scaled_dot_product_attention(
      @tensor.zeros([2, 0, 4]),
      @tensor.zeros([2, 5, 4]),
      @tensor.zeros([2, 5, 4]),
    )
  })
  assert_eq(k0.shape, [2, 0, 4])
  assert_eq(k0.numel(), 0)
}

///|
test "s287 3-D non-float and mismatched dtypes keep their refusals" {
  let bad_dtype = try {
    ignore(
      @core.no_grad(fn() raise @core.TorchError {
        scaled_dot_product_attention(
          @tensor.zeros([1, 2, 3], dtype=@core.I32),
          @tensor.zeros([1, 2, 3], dtype=@core.I32),
          @tensor.zeros([1, 2, 3], dtype=@core.I32),
        )
      }),
    )
    "no error"
  } catch {
    e => e.to_str()
  }
  assert_eq(
    bad_dtype, "InvalidArgument: softmax expects a float dtype, got i32",
  )
  let mismatch = try {
    ignore(
      @core.no_grad(fn() raise @core.TorchError {
        scaled_dot_product_attention(
          @tensor.zeros([1, 2, 3], dtype=@core.F32),
          @tensor.zeros([1, 2, 3], dtype=@core.F64),
          @tensor.zeros([1, 2, 3], dtype=@core.F32),
        )
      }),
    )
    "no error"
  } catch {
    e => e.to_str()
  }
  assert_eq(
    mismatch, "DTypeMismatch: operands have different dtypes: f32 vs f64",
  )
  let value_mismatch = try {
    ignore(
      @core.no_grad(fn() raise @core.TorchError {
        scaled_dot_product_attention(
          @tensor.zeros([1, 2, 3], dtype=@core.F32),
          @tensor.zeros([1, 2, 3], dtype=@core.F32),
          @tensor.zeros([1, 2, 3], dtype=@core.F64),
        )
      }),
    )
    "no error"
  } catch {
    e => e.to_str()
  }
  assert_eq(
    value_mismatch, "DTypeMismatch: operands have different dtypes: f32 vs f64",
  )
}

///|
test "s287 3-D path stays composed when gradients are required" {
  let q = @tensor.Tensor::from_data(
    [0.5, -0.25, 1.0, 0.75, 0.2, 0.4],
    [1, 2, 3],
    dtype=@core.F32,
    requires_grad=true,
  )
  let k = @tensor.Tensor::from_data(
    [0.25, 0.5, -0.5, 1.0, 0.3, -0.2],
    [1, 2, 3],
    dtype=@core.F32,
  )
  let v = @tensor.Tensor::from_data(
    [1.0, 2.0, 3.0, -1.0, 0.5, 2.5],
    [1, 2, 3],
    dtype=@core.F32,
  )
  let out = scaled_dot_product_attention(q, k, v)
  assert_true(out.requires_grad)
  assert_true(out.graph_size() > 1)
  out.backward_with(@tensor.ones([1, 2, 3], dtype=@core.F32))
  match q.grad {
    Some(g) => {
      assert_eq(g.length(), 6)
      let mut non_zero = 0
      for i in 0..<g.length() {
        if g[i].abs() > 1.0e-8 {
          non_zero = non_zero + 1
        }
      }
      assert_true(non_zero > 0)
    }
    None => fail("query did not receive a gradient")
  }
}
