///|
/// S295: `MultiheadAttention::apply` and `apply_cached` no longer expand
/// `kv_heads` to `heads` through `repeat` for inference calls. The 4-D attention
/// entry maps each query head to its KV head itself, so the unexpanded
/// `[B, kv_heads, T, Dh]` layout is handed straight through; every element must
/// stay bit for bit what the explicit-expand path produced, the cache must keep
/// its narrow `kv_heads` rows, and calls that build a gradient graph must still
/// take the old explicit-expansion route with identical gradients.

///|
fn s295_ref_apply(
  m : MultiheadAttention,
  x : @tensor.Tensor,
  mask : @tensor.Tensor?,
  causal : Bool,
) -> @tensor.Tensor raise @core.TorchError {
  let b = x.shape[0]
  let t_len = x.shape[1]
  let d = x.shape[2]
  let flat = x.reshape([b * t_len, d])
  let q = to_heads(
    m.q_proj.apply(flat).reshape([b, t_len, d]),
    m.heads,
    m.head_dim,
  )
  let kv_width = m.kv_heads * m.head_dim
  let k = expand_kv_heads(
    to_heads(
      m.k_proj.apply(flat).reshape([b, t_len, kv_width]),
      m.kv_heads,
      m.head_dim,
    ),
    m.heads,
    m.kv_heads,
  )
  let v = expand_kv_heads(
    to_heads(
      m.v_proj.apply(flat).reshape([b, t_len, kv_width]),
      m.kv_heads,
      m.head_dim,
    ),
    m.heads,
    m.kv_heads,
  )
  let ctx = @ops.scaled_dot_product_attention_4d(q, k, v, mask?, causal~)
  let joined = from_heads(ctx, m.heads, m.head_dim)
  m.out_proj.apply(joined.reshape([b * t_len, d])).reshape([b, t_len, d])
}

///|
fn s295_ref_cached(
  m : MultiheadAttention,
  x : @tensor.Tensor,
  cache : KVCache,
  keep : @tensor.Tensor?,
) -> @tensor.Tensor raise @core.TorchError {
  let b = x.shape[0]
  let t_len = x.shape[1]
  let d = x.shape[2]
  let past = cache.len()
  let flat = x.reshape([b * t_len, d])
  let q = to_heads(
    m.q_proj.apply(flat).reshape([b, t_len, d]),
    m.heads,
    m.head_dim,
  )
  let kv_width = m.kv_heads * m.head_dim
  let k_new = to_heads(
    m.k_proj.apply(flat).reshape([b, t_len, kv_width]),
    m.kv_heads,
    m.head_dim,
  )
  let v_new = to_heads(
    m.v_proj.apply(flat).reshape([b, t_len, kv_width]),
    m.kv_heads,
    m.head_dim,
  )
  cache.append(k_new, v_new)
  let total = past + t_len
  let align = alignment_mask(t_len, past, total, keep)
  let ctx = @ops.scaled_dot_product_attention_4d(
    q,
    expand_kv_heads(cache.keys(), m.heads, m.kv_heads),
    expand_kv_heads(cache.values(), m.heads, m.kv_heads),
    mask=align,
    causal=false,
  )
  let joined = from_heads(ctx, m.heads, m.head_dim)
  m.out_proj.apply(joined.reshape([b * t_len, d])).reshape([b, t_len, d])
}

///|
fn s295_cmp(
  got : @tensor.Tensor,
  want : @tensor.Tensor,
  what : String,
) -> Unit raise {
  assert_eq(got.shape, want.shape)
  assert_eq(got.data.length(), want.data.length())
  for i in 0..<want.numel() {
    assert_true(
      got.data[i] == want.data[i],
      msg="\{what} slot \{i}: got \{got.data[i]}, want \{want.data[i]}",
    )
  }
}

///|
test "s295 gqa apply inference skips expansion and matches bit for bit" {
  let m = MultiheadAttention::new_grouped(8, 4, 2, seed=2950)
  let x = @tensor.Tensor::from_data(
    Array::makei(2 * 4 * 8, i => ((i * 7 % 13).to_double() - 6.0) * 0.0625),
    [2, 4, 8],
  )
  let bool_mask = @tensor.Tensor::from_data(
    Array::makei(16, i => if i == 4 || i == 8 { 0.0 } else { 1.0 }),
    [4, 4],
    dtype=@core.BOOL,
  )
  let float_mask = @tensor.Tensor::from_data(
    Array::makei(16, i => ((i * 3 % 7).to_double() - 3.0) * 0.125),
    [4, 4],
  )
  let got_plain = @core.no_grad(fn() raise @core.TorchError { m.apply(x) })
  let want_plain = @core.no_grad(fn() raise @core.TorchError {
    s295_ref_apply(m, x, None, false)
  })
  s295_cmp(got_plain, want_plain, "plain")
  let got_causal = @core.no_grad(fn() raise @core.TorchError {
    m.apply(x, causal=true)
  })
  let want_causal = @core.no_grad(fn() raise @core.TorchError {
    s295_ref_apply(m, x, None, true)
  })
  s295_cmp(got_causal, want_causal, "causal")
  let got_bool = @core.no_grad(fn() raise @core.TorchError {
    m.apply(x, mask=Some(bool_mask), causal=true)
  })
  let want_bool = @core.no_grad(fn() raise @core.TorchError {
    s295_ref_apply(m, x, Some(bool_mask), true)
  })
  s295_cmp(got_bool, want_bool, "bool mask")
  let got_float = @core.no_grad(fn() raise @core.TorchError {
    m.apply(x, mask=Some(float_mask), causal=true)
  })
  let want_float = @core.no_grad(fn() raise @core.TorchError {
    s295_ref_apply(m, x, Some(float_mask), true)
  })
  s295_cmp(got_float, want_float, "float mask")
}

///|
test "s295 gqa apply_cached inference matches explicit expansion over steps" {
  let m_new = MultiheadAttention::new_grouped(6, 3, 1, seed=2951)
  let m_old = MultiheadAttention::new_grouped(6, 3, 1, seed=2951)
  let data = Array::makei(1 * 5 * 6, i => {
    ((i * 11 % 17).to_double() - 8.0) * 0.0625
  })
  let all = @tensor.Tensor::from_data(data, [1, 5, 6])
  let prefill_data = Array::makei(18, i => {
    ((i * 11 % 17).to_double() - 8.0) * 0.0625
  })
  let prefill = @tensor.Tensor::from_data(prefill_data, [1, 3, 6])
  let cache_new = KVCache::new(1, 2)
  let cache_old = KVCache::new(1, 2)
  let got_pre = @core.no_grad(fn() raise @core.TorchError {
    m_new.apply_cached(prefill, cache_new)
  })
  let want_pre = @core.no_grad(fn() raise @core.TorchError {
    s295_ref_cached(m_old, prefill, cache_old, None)
  })
  s295_cmp(got_pre, want_pre, "prefill")
  assert_eq(cache_new.keys().shape, [1, 1, 3, 2])
  for i in 0..<cache_old.keys().numel() {
    assert_eq(cache_new.keys().data[i], cache_old.keys().data[i])
  }
  let mut step = 0
  while step < 2 {
    let token = @ops.narrow(all, 1, 3 + step, 1)
    let got = @core.no_grad(fn() raise @core.TorchError {
      m_new.apply_cached(token, cache_new)
    })
    let want = @core.no_grad(fn() raise @core.TorchError {
      s295_ref_cached(m_old, token, cache_old, None)
    })
    s295_cmp(got, want, "step")
    step = step + 1
  }
  assert_eq(cache_new.keys().shape, [1, 1, 5, 2])
}

///|
test "s295 gqa apply_cached keeps padding mask bit for bit" {
  let m_new = MultiheadAttention::new_grouped(8, 4, 2, seed=2952)
  let m_old = MultiheadAttention::new_grouped(8, 4, 2, seed=2952)
  let x = @tensor.Tensor::from_data(
    Array::makei(1 * 4 * 8, i => (i * 5 % 11).to_double() * 0.125),
    [1, 4, 8],
  )
  let keep = @tensor.Tensor::from_data(
    [1.0, 0.0, 1.0, 1.0],
    [4],
    dtype=@core.BOOL,
  )
  let cache_new = KVCache::new(2, 2)
  let cache_old = KVCache::new(2, 2)
  let prefill = @ops.narrow(x, 1, 0, 2)
  let pre_keep = @ops.narrow(keep, 0, 0, 2)
  let got_pre = @core.no_grad(fn() raise @core.TorchError {
    m_new.apply_cached(prefill, cache_new, keep=Some(pre_keep))
  })
  let want_pre = @core.no_grad(fn() raise @core.TorchError {
    s295_ref_cached(m_old, prefill, cache_old, Some(pre_keep))
  })
  s295_cmp(got_pre, want_pre, "masked prefill")
  let token = @ops.narrow(x, 1, 2, 1)
  let step_keep = @ops.narrow(keep, 0, 0, 3)
  let got = @core.no_grad(fn() raise @core.TorchError {
    m_new.apply_cached(token, cache_new, keep=Some(step_keep))
  })
  let want = @core.no_grad(fn() raise @core.TorchError {
    s295_ref_cached(m_old, token, cache_old, Some(step_keep))
  })
  s295_cmp(got, want, "masked step")
}

///|
test "s295 gqa gradient path still builds the explicit-expansion graph identically" {
  let m_new = MultiheadAttention::new_grouped(8, 4, 2, seed=2953)
  let m_old = MultiheadAttention::new_grouped(8, 4, 2, seed=2953)
  let x_data = Array::makei(2 * 3 * 8, i => {
    ((i * 9 % 19).to_double() - 9.0) * 0.0625
  })
  let x_new = @tensor.Tensor::from_data(x_data, [2, 3, 8], requires_grad=true)
  let x_old = @tensor.Tensor::from_data(x_data, [2, 3, 8], requires_grad=true)
  let out_new = m_new.apply(x_new, causal=true)
  let out_old = s295_ref_apply(m_old, x_old, None, true)
  assert_true(out_new.requires_grad)
  assert_true(out_new.graph_size() > 1)
  s295_cmp(out_new, out_old, "grad forward")
  let loss_new = @ops.sum(@ops.mul(out_new, out_new))
  loss_new.backward()
  let loss_old = @ops.sum(@ops.mul(out_old, out_old))
  loss_old.backward()
  match (x_new.grad, x_old.grad) {
    (Some(gn), Some(go)) =>
      for i in 0..<go.length() {
        assert_eq(gn[i], go[i])
      }
    _ => fail("gradient missing on gqa path")
  }
  let p_new = (m_new : &Module).parameters()
  let p_old = (m_old : &Module).parameters()
  for j in 0..<p_new.length() {
    match (p_new[j].grad, p_old[j].grad) {
      (Some(gn), Some(go)) =>
        for i in 0..<go.length() {
          assert_eq(gn[i], go[i])
        }
      _ => fail("parameter gradient missing on gqa path")
    }
  }
  let leaf = @core.no_grad(fn() raise @core.TorchError {
    m_new.apply(@tensor.Tensor::from_data(x_data, [2, 3, 8]))
  })
  assert_false(leaf.requires_grad)
  assert_eq(leaf.graph_size(), 1)
}

///|
test "s295 gqa apply_cached gradient path matches explicit expansion" {
  let m_new = MultiheadAttention::new_grouped(8, 4, 2, seed=2954)
  let m_old = MultiheadAttention::new_grouped(8, 4, 2, seed=2954)
  let x_data = Array::makei(1 * 2 * 8, i => {
    ((i * 7 % 15).to_double() - 7.0) * 0.0625
  })
  let x_new = @tensor.Tensor::from_data(x_data, [1, 2, 8], requires_grad=true)
  let x_old = @tensor.Tensor::from_data(x_data, [1, 2, 8], requires_grad=true)
  let cache_new = KVCache::new(2, 2)
  let cache_old = KVCache::new(2, 2)
  let out_new = m_new.apply_cached(x_new, cache_new)
  let out_old = s295_ref_cached(m_old, x_old, cache_old, None)
  assert_true(out_new.requires_grad)
  assert_true(out_new.graph_size() > 1)
  s295_cmp(out_new, out_old, "cached grad forward")
  let loss_new = @ops.sum(@ops.mul(out_new, out_new))
  loss_new.backward()
  let loss_old = @ops.sum(@ops.mul(out_old, out_old))
  loss_old.backward()
  match (x_new.grad, x_old.grad) {
    (Some(gn), Some(go)) =>
      for i in 0..<go.length() {
        assert_eq(gn[i], go[i])
      }
    _ => fail("cached gradient missing on gqa path")
  }
  let p_new = (m_new : &Module).parameters()
  let p_old = (m_old : &Module).parameters()
  for j in 0..<p_new.length() {
    match (p_new[j].grad, p_old[j].grad) {
      (Some(gn), Some(go)) =>
        for i in 0..<go.length() {
          assert_eq(gn[i], go[i])
        }
      _ => fail("cached parameter gradient missing on gqa path")
    }
  }
}
