///|
/// Reference for an additive attention bias: `scores = q @ kᵀ * scale + bias`,
/// then causal block overwrites where `j > i`, then softmax and `probs @ v`.
fn s284_ref_additive_slice(
  q : Array[Double],
  k : Array[Double],
  v : Array[Double],
  t : Int32,
  s : Int32,
  dh : Int32,
  dv : Int32,
  causal : Bool,
  bias : Array[Double],
) -> Array[Double] raise @core.TorchError {
  let scale = 1.0 / dh.to_double().sqrt()
  let scores = Array::make(t * s, 0.0)
  for i in 0..<t {
    for j in 0..<s {
      let mut acc = 0.0
      for d in 0..<dh {
        acc = acc + q[i * dh + d] * k[j * dh + d]
      }
      let mut score = acc * scale + bias[i * s + j]
      if causal && j > i {
        score = -1.0e30
      }
      scores[i * s + j] = score
    }
  }
  let probs = softmax(
    @tensor.Tensor::from_data(scores, [t, s], dtype=@core.F64),
    dim=-1,
  )
  let out = Array::make(t * dv, 0.0)
  for i in 0..<t {
    for d in 0..<dv {
      let mut acc = 0.0
      for j in 0..<s {
        acc = acc + probs.data[i * s + j] * v[j * dv + d]
      }
      out[i * dv + d] = acc
    }
  }
  out
}

///|
test "s284 rank-2 additive float mask adds instead of acting as a BOOL keep mask" {
  let qd = [1.0, 0.0, 0.5, 1.0]
  let kd = [1.0, 0.0, 0.0, 1.0, 0.5, -0.5]
  let vd = [10.0, 1.0, 20.0, 2.0, 30.0, 3.0]
  let bias = [0.0, 1.5, -2.0, 0.5, 0.0, 2.0]
  let q = @tensor.Tensor::from_data(qd, [1, 1, 2, 2], dtype=@core.F64)
  let k = @tensor.Tensor::from_data(kd, [1, 1, 3, 2], dtype=@core.F64)
  let v = @tensor.Tensor::from_data(vd, [1, 1, 3, 2], dtype=@core.F64)
  let mask = @tensor.Tensor::from_data(bias, [2, 3], dtype=@core.F64)
  let out = scaled_dot_product_attention_4d(q, k, v, mask~)
  let want = s284_ref_additive_slice(qd, kd, vd, 2, 3, 2, 2, false, bias)
  for i in 0..<4 {
    assert_true(
      (out.data[i] - want[i]).abs() < 1.0e-9,
      msg="rank-2 additive mask mismatch at \{i}: \{out.data[i]} vs \{want[i]}",
    )
  }
}

///|
test "s284 rank-2 additive mask composes with causal after the bias add" {
  let qd = [1.0, 0.0, 0.5, 1.0]
  let kd = [1.0, 0.0, 0.0, 1.0, 0.5, -0.5]
  let vd = [10.0, 1.0, 20.0, 2.0, 30.0, 3.0]
  // Row 0 gives a zero bias to key 0 and +100 to the two future keys. Treating
  // zero as "blocked" and non-zero as "kept" would empty row 0 under causal;
  // the additive path must add first and let causal overwrite the future keys.
  let bias = [0.0, 100.0, 100.0, 0.25, 0.0, 100.0]
  let q = @tensor.Tensor::from_data(qd, [1, 1, 2, 2], dtype=@core.F64)
  let k = @tensor.Tensor::from_data(kd, [1, 1, 3, 2], dtype=@core.F64)
  let v = @tensor.Tensor::from_data(vd, [1, 1, 3, 2], dtype=@core.F64)
  let mask = @tensor.Tensor::from_data(bias, [2, 3], dtype=@core.F64)
  let out = scaled_dot_product_attention_4d(q, k, v, mask~, causal=true)
  let want = s284_ref_additive_slice(qd, kd, vd, 2, 3, 2, 2, true, bias)
  for i in 0..<4 {
    assert_true(
      (out.data[i] - want[i]).abs() < 1.0e-9,
      msg="rank-2 additive+causal mismatch at \{i}: \{out.data[i]} vs \{want[i]}",
    )
  }
}

///|
test "s284 rank-4 additive mask applies per head and still obeys causal" {
  let q0 = [1.0, 0.0, 0.5, 1.0]
  let q1 = [0.0, 1.0, 1.0, 0.25]
  let k0 = [1.0, 0.0, 0.0, 1.0]
  let k1 = [0.5, 1.0, 1.0, -0.5]
  let v0 = [10.0, 20.0]
  let v1 = [30.0, 40.0]
  let b0 = [0.0, 5.0, 0.25, 0.0]
  let b1 = [0.5, -3.0, 0.0, 0.0]
  let q = @tensor.Tensor::from_data(q0 + q1, [1, 2, 2, 2], dtype=@core.F64)
  let k = @tensor.Tensor::from_data(k0 + k1, [1, 2, 2, 2], dtype=@core.F64)
  let v = @tensor.Tensor::from_data(v0 + v1, [1, 2, 2, 1], dtype=@core.F64)
  let mask = @tensor.Tensor::from_data(b0 + b1, [1, 2, 2, 2], dtype=@core.F64)
  let out = scaled_dot_product_attention_4d(q, k, v, mask~, causal=true)
  let want0 = s284_ref_additive_slice(q0, k0, v0, 2, 2, 2, 1, true, b0)
  let want1 = s284_ref_additive_slice(q1, k1, v1, 2, 2, 2, 1, true, b1)
  for i in 0..<2 {
    assert_true(
      (out.data[i] - want0[i]).abs() < 1.0e-9,
      msg="head 0 additive+causal mismatch at \{i}: \{out.data[i]} vs \{want0[i]}",
    )
    assert_true(
      (out.data[2 + i] - want1[i]).abs() < 1.0e-9,
      msg="head 1 additive+causal mismatch at \{i}: \{out.data[2 + i]} vs \{want1[i]}",
    )
  }
}

///|
test "s284 rank-4 additive mask without causal matches a broadcast rank-2 mask" {
  let qd = [1.0, 0.0, 0.5, 1.0, 0.0, 1.0, 1.0, 0.25]
  let kd = [1.0, 0.0, 0.0, 1.0, 0.5, 1.0, 1.0, -0.5]
  let vd = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0]
  let shared_bias = [0.0, 1.25, -0.5, 0.0]
  let per_head_bias = shared_bias + shared_bias
  let q = @tensor.Tensor::from_data(qd, [1, 2, 2, 2], dtype=@core.F64)
  let k = @tensor.Tensor::from_data(kd, [1, 2, 2, 2], dtype=@core.F64)
  let v = @tensor.Tensor::from_data(vd, [1, 2, 2, 2], dtype=@core.F64)
  let shared = @tensor.Tensor::from_data(shared_bias, [2, 2], dtype=@core.F64)
  let per_head = @tensor.Tensor::from_data(
    per_head_bias,
    [1, 2, 2, 2],
    dtype=@core.F64,
  )
  let a = scaled_dot_product_attention_4d(q, k, v, mask=shared)
  let b = scaled_dot_product_attention_4d(q, k, v, mask=per_head)
  for i in 0..<8 {
    assert_true(
      (a.data[i] - b.data[i]).abs() < 1.0e-12,
      msg="shared and per-head additive masks differ at \{i}: \{a.data[i]} vs \{b.data[i]}",
    )
  }
}
