///|
/// S281 / 0.1.436：`scaled_dot_product_attention_4d` 支持 GQA / MQA
///
/// 下游 MiniMind-3 的注意力是 `q=[b, nh=8, t, hd]`、`k/v=[b, n_kv=4, s, hd]`，
/// 但 0.1.435 的 4-D 入口要求 key/value 的头数与 query 完全相等，遇到 GQA 直接
/// `ShapeMismatch`。本版允许 `H % H_kv == 0`：每个 KV 头按连续分组服务 `H / H_kv`
/// 个 query 头（第 `qh` 个 query 头用第 `qh / n_rep` 个 KV 头，与 PyTorch
/// `enable_gqa` 的分组一致）。
///
/// 判据：
/// - 与「把 K/V 按组显式复制成 H 头」的旧入口逐位相同（含 causal + per-head mask）；
/// - 共享 KV 头时反向梯度按组累加，与显式展开后的梯度之和一致；
/// - `H_kv` 不整除 `H`、key/value 头数不一致时保持拒绝；空批返回空张量。

///|
fn s281_expand_kv(
  src : Array[Double],
  b : Int32,
  heads : Int32,
  kv_heads : Int32,
  s : Int32,
  dim : Int32,
) -> Array[Double] {
  let n_rep = heads / kv_heads
  let out = Array::make(b * heads * s * dim, 0.0)
  for bi in 0..<b {
    for h in 0..<heads {
      let kh = h / n_rep
      for si in 0..<s {
        for d in 0..<dim {
          let src_idx = ((bi * kv_heads + kh) * s + si) * dim + d
          let dst_idx = ((bi * heads + h) * s + si) * dim + d
          out[dst_idx] = src[src_idx]
        }
      }
    }
  }
  out
}

///|
fn s281_tensor(
  data : Array[Double],
  shape : Array[Int32],
  rg : Bool,
) -> @tensor.Tensor raise {
  @tensor.Tensor::from_data(data, shape, dtype=@core.F64, requires_grad=rg)
}

///|
test "s281 GQA matches explicit KV-head expansion bit for bit with causal and per-head mask" {
  let b : Int32 = 2
  let heads : Int32 = 4
  let kv_heads : Int32 = 2
  let t : Int32 = 3
  let s : Int32 = 3
  let dh : Int32 = 2
  let dv : Int32 = 2
  let qd = Array::makei(b * heads * t * dh, i => {
    (i * 5 % 11).to_double() * 0.25 - 1.1
  })
  let kd = Array::makei(b * kv_heads * s * dh, i => {
    (i * 7 % 13).to_double() * 0.2 - 1.4
  })
  let vd = Array::makei(b * kv_heads * s * dv, i => {
    (i * 3 % 17).to_double() * 0.3 - 2.0
  })
  // Block key column 2 in query row 0 for every head; every row still keeps a key.
  let maskd = Array::makei(b * heads * t * s, i => {
    if i % (t * s) == 2 {
      0.0
    } else {
      1.0
    }
  })
  let q = s281_tensor(qd, [b, heads, t, dh], false)
  let k = s281_tensor(kd, [b, kv_heads, s, dh], false)
  let v = s281_tensor(vd, [b, kv_heads, s, dv], false)
  let mask = @tensor.Tensor::from_data(
    maskd,
    [b, heads, t, s],
    dtype=@core.BOOL,
  )
  let gqa = scaled_dot_product_attention_4d(q, k, v, mask~, causal=true)
  let ke = s281_tensor(
    s281_expand_kv(kd, b, heads, kv_heads, s, dh),
    [b, heads, s, dh],
    false,
  )
  let ve = s281_tensor(
    s281_expand_kv(vd, b, heads, kv_heads, s, dv),
    [b, heads, s, dv],
    false,
  )
  let expanded = scaled_dot_product_attention_4d(q, ke, ve, mask~, causal=true)
  assert_eq(gqa.shape, [b, heads, t, dv])
  for i in 0..<(b * heads * t * dv) {
    assert_eq(
      gqa.data[i],
      expanded.data[i],
      msg="GQA output differs from explicit expansion at \{i}",
    )
  }
}

///|
test "s281 GQA shared KV heads accumulate gradients from every query head in the group" {
  let b : Int32 = 1
  let heads : Int32 = 4
  let kv_heads : Int32 = 2
  let t : Int32 = 2
  let s : Int32 = 3
  let dh : Int32 = 2
  let dv : Int32 = 2
  let qd = Array::makei(b * heads * t * dh, i => {
    (i * 5 % 9).to_double() * 0.2 - 0.8
  })
  let kd = Array::makei(b * kv_heads * s * dh, i => {
    (i * 7 % 11).to_double() * 0.2 - 1.0
  })
  let vd = Array::makei(b * kv_heads * s * dv, i => {
    (i * 3 % 13).to_double() * 0.3 - 1.5
  })
  let wd = Array::makei(b * heads * t * dv, i => {
    (i * 11 % 7).to_double() * 0.5 - 1.2
  })
  let q = s281_tensor(qd, [b, heads, t, dh], true)
  let k = s281_tensor(kd, [b, kv_heads, s, dh], true)
  let v = s281_tensor(vd, [b, kv_heads, s, dv], true)
  let w = s281_tensor(wd, [b, heads, t, dv], false)
  let loss = sum(mul(scaled_dot_product_attention_4d(q, k, v), w))
  loss.backward()
  let ke_data = s281_expand_kv(kd, b, heads, kv_heads, s, dh)
  let ve_data = s281_expand_kv(vd, b, heads, kv_heads, s, dv)
  let q2 = s281_tensor(qd, [b, heads, t, dh], true)
  let ke = s281_tensor(ke_data, [b, heads, s, dh], true)
  let ve = s281_tensor(ve_data, [b, heads, s, dv], true)
  let loss2 = sum(mul(scaled_dot_product_attention_4d(q2, ke, ve), w))
  loss2.backward()
  let gq = match q.grad {
    Some(g) => g
    None => abort("GQA query did not produce a gradient")
  }
  let gk = match k.grad {
    Some(g) => g
    None => abort("GQA key did not produce a gradient")
  }
  let gv = match v.grad {
    Some(g) => g
    None => abort("GQA value did not produce a gradient")
  }
  let gq2 = match q2.grad {
    Some(g) => g
    None => abort("expanded query did not produce a gradient")
  }
  let gke = match ke.grad {
    Some(g) => g
    None => abort("expanded key did not produce a gradient")
  }
  let gve = match ve.grad {
    Some(g) => g
    None => abort("expanded value did not produce a gradient")
  }
  for i in 0..<(b * heads * t * dh) {
    assert_true(
      (gq[i] - gq2[i]).abs() < 1.0e-12,
      msg="query gradient differs at \{i}",
    )
  }
  let n_rep = heads / kv_heads
  for bi in 0..<b {
    for kh in 0..<kv_heads {
      for si in 0..<s {
        for d in 0..<dh {
          let mut want = 0.0
          for r in 0..<n_rep {
            let h = kh * n_rep + r
            want = want + gke[((bi * heads + h) * s + si) * dh + d]
          }
          let got = gk[((bi * kv_heads + kh) * s + si) * dh + d]
          assert_true(
            (got - want).abs() < 1.0e-12,
            msg="key gradient at b=\{bi} kv=\{kh} s=\{si} d=\{d}: \{got} vs \{want}",
          )
        }
        for d in 0..<dv {
          let mut want = 0.0
          for r in 0..<n_rep {
            let h = kh * n_rep + r
            want = want + gve[((bi * heads + h) * s + si) * dv + d]
          }
          let got = gv[((bi * kv_heads + kh) * s + si) * dv + d]
          assert_true(
            (got - want).abs() < 1.0e-12,
            msg="value gradient at b=\{bi} kv=\{kh} s=\{si} d=\{d}: \{got} vs \{want}",
          )
        }
      }
    }
  }
}

///|
test "s281 GQA rejects non-divisor heads and accepts empty batch" {
  let q = s281_tensor(Array::make(4 * 2 * 2, 0.0), [1, 4, 2, 2], false)
  let k3 = s281_tensor(Array::make(3 * 2 * 2, 0.0), [1, 3, 2, 2], false)
  let v2 = s281_tensor(Array::make(2 * 2 * 2, 0.0), [1, 2, 2, 2], false)
  let bad_heads = try {
    ignore(scaled_dot_product_attention_4d(q, k3, k3))
    "no error"
  } catch {
    @core.ShapeMismatch(msg) => msg
    _ => "wrong error type"
  }
  assert_eq(
    bad_heads, "attention query heads 4 must be a multiple of key heads 3",
  )
  let v3 = s281_tensor(Array::make(3 * 2 * 2, 0.0), [1, 3, 2, 2], false)
  let bad_value = try {
    ignore(scaled_dot_product_attention_4d(q, v2, v3))
    "no error"
  } catch {
    @core.ShapeMismatch(msg) => msg
    _ => "wrong error type"
  }
  assert_eq(
    bad_value, "attention value shape [1, 3, 2, 2] must be [1, 2, 2, Dv]",
  )
  let empty_q = s281_tensor(Array::make(0, 0.0), [0, 4, 3, 2], false)
  let empty_k = s281_tensor(Array::make(0, 0.0), [0, 2, 5, 2], false)
  let empty_v = s281_tensor(Array::make(0, 0.0), [0, 2, 5, 3], false)
  let empty = scaled_dot_product_attention_4d(empty_q, empty_k, empty_v)
  assert_eq(empty.shape, [0, 4, 3, 3])
  assert_eq(empty.data.length(), 0)
}
