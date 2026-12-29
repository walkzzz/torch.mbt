///|
/// S250 / 0.1.404：KV cache
///
/// 缺它的后果不是「慢」，是「解码要手写」：每来一个 token 重算整个前缀，或者自己
/// 在项目侧维护一份不断拼接的 k/v。缺口清单里这条和 GQA 一起记在 G10 后半。
///
/// 缓存只有一种错误值得先写用例：**位置对齐差一格**。少一格、多一格、把 `past`
/// 当成 `past + row`、忘了 append、每步 reset —— 五种错法的形状全都合法，答案全都
/// 是「一个可读的数」。所以判据不是「缓存能跑」，而是下面这条恒等式：
///
///   `逐 token 走缓存` == `整段一次性 causal 前向`
///
/// 这条一旦成立，「append 少一次」「对齐多一格」这类错误就无法通过。

///|
test "s250 decoding token by token through the cache equals one causal pass" {
  let mha = MultiheadAttention::new(4, 2, seed=250)
  let x = @tensor.Tensor::from_data(
    [
      0.10, -0.20, 0.30, 0.40, 0.50, 0.60, -0.70, 0.80, 0.90, -1.00, 1.10, 0.20,
      -0.30, 0.40, 0.50, -0.60,
    ],
    [1, 4, 4],
  )
  let whole = mha.apply(x, causal=true)
  let cache = KVCache::new(2, 2)
  let mut step = 0
  while step < 4 {
    let piece = @ops.narrow(x, 1, step, 1)
    let out = mha.apply_cached(piece, cache)
    assert_eq(out.shape, [1, 1, 4])
    // Position `t` of a causal pass sees exactly what the cache holds after `t+1`
    // appends, so the two must agree slot for slot.
    for d in 0..<4 {
      let want = whole.data[step * 4 + d]
      let got = out.data[d]
      assert_true(
        (got - want).abs() < 1.0e-5,
        msg="step \{step} slot \{d}: got \{got}, want \{want}",
      )
    }
    assert_eq(cache.len(), step + 1)
    step = step + 1
  }
}

///|
test "s250 a cached prefill of two tokens then two decode steps still matches" {
  // Prefill is the case a naive loop gets wrong: the first call carries T = 2, so
  // row 1 must already see two keys while row 0 sees one.
  let mha = MultiheadAttention::new(4, 1, seed=251)
  let x = @tensor.Tensor::from_data(
    [
      0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5,
      1.6,
    ],
    [1, 4, 4],
  )
  let whole = mha.apply(x, causal=true)
  let cache = KVCache::new(1, 4)
  let prefill = mha.apply_cached(@ops.narrow(x, 1, 0, 2), cache)
  assert_eq(prefill.shape, [1, 2, 4])
  for d in 0..<8 {
    assert_true((prefill.data[d] - whole.data[d]).abs() < 1.0e-5)
  }
  assert_eq(cache.len(), 2)
  for step in 2..<4 {
    let out = mha.apply_cached(@ops.narrow(x, 1, step, 1), cache)
    for d in 0..<4 {
      assert_true((out.data[d] - whole.data[step * 4 + d]).abs() < 1.0e-5)
    }
  }
  assert_eq(cache.len(), 4)
}

///|
test "s250 the cache refuses a different shape and reads nothing while empty" {
  let mha = MultiheadAttention::new(4, 2, seed=252)
  let cache = KVCache::new(2, 2)
  let empty_keys = try {
    ignore(cache.keys())
    ""
  } catch {
    @core.InvalidArgument(m) => m
    _ => "unexpected"
  }
  assert_eq(empty_keys, "KVCache is empty, nothing to read")
  assert_eq(cache.len(), 0)
  let x = @tensor.Tensor::from_data([0.1, 0.2, 0.3, 0.4], [1, 1, 4])
  ignore(mha.apply_cached(x, cache))
  // Two samples now live in the cache; a batch of one afterwards must be refused
  // rather than silently attending across samples.
  let doubled = @ops.concat(x, x, dim=0)
  let batch_clash = try {
    ignore(mha.apply_cached(doubled, cache))
    ""
  } catch {
    @core.ShapeMismatch(m) => m
    _ => "unexpected"
  }
  assert_true(batch_clash.contains("KVCache batch 1 cannot take a batch of 2"))
  // A cache built for another layer has the wrong head geometry.
  let other = KVCache::new(4, 1)
  let head_clash = try {
    ignore(mha.apply_cached(x, other))
    ""
  } catch {
    @core.InvalidArgument(m) => m
    _ => "unexpected"
  }
  assert_true(head_clash.contains("for a cache of 4 heads × 1"))
  // `reset` forgets positions but not the geometry.
  cache.reset()
  assert_eq(cache.len(), 0)
  assert_eq(mha.apply_cached(x, cache).shape, [1, 1, 4])
}

///|
test "s250 a keep mask spans the whole key axis, and a blocked-out row is refused" {
  let mha = MultiheadAttention::new(4, 1, seed=253)
  let x = @tensor.Tensor::from_data(
    [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2],
    [1, 3, 4],
  )
  let cache = KVCache::new(1, 4)
  ignore(mha.apply_cached(@ops.narrow(x, 1, 0, 1), cache))
  ignore(mha.apply_cached(@ops.narrow(x, 1, 1, 1), cache))
  // Third step: the mask covers all three keys, not just the new one.
  let keep = @tensor.Tensor::from_data([1.0, 0.0, 1.0], [3], dtype=@core.BOOL)
  let masked = mha.apply_cached(@ops.narrow(x, 1, 2, 1), cache, keep=Some(keep))
  assert_eq(masked.shape, [1, 1, 4])
  // The mask is sized by past + T, so a [1, 3] matrix from the non-cached path
  // is the wrong shape here -- and the message says which length it wanted.
  let cache3 = KVCache::new(1, 4)
  ignore(mha.apply_cached(@ops.narrow(x, 1, 0, 1), cache3))
  ignore(mha.apply_cached(@ops.narrow(x, 1, 1, 1), cache3))
  let wrong_rank = try {
    ignore(
      mha.apply_cached(
        @ops.narrow(x, 1, 2, 1),
        cache3,
        keep=Some(
          @tensor.Tensor::from_data(
            [1.0, 0.0, 1.0, 1.0, 0.0, 1.0],
            [2, 3],
            dtype=@core.BOOL,
          ),
        ),
      ),
    )
    ""
  } catch {
    @core.InvalidArgument(m) => m
    _ => "unexpected"
  }
  assert_eq(
    wrong_rank, "cached attention mask must be [3] over all keys, got [2, 3]",
  )
  // Masking the only reachable key leaves row 0 with nothing to attend to.
  let cache2 = KVCache::new(1, 4)
  let empty_keep = @tensor.Tensor::from_data([0.0], [1], dtype=@core.BOOL)
  let refused = try {
    ignore(
      mha.apply_cached(@ops.narrow(x, 1, 0, 1), cache2, keep=Some(empty_keep)),
    )
    ""
  } catch {
    @core.InvalidArgument(m) => m
    _ => "unexpected"
  }
  assert_eq(refused, "cached attention leaves query row 0 with no key")
}

///|
test "s250 the gradient reaches every token, including the cached prefix" {
  // A cache that stores detached copies still decodes correctly and only breaks
  // when trained. Backward through a cached pass must leave a non-zero gradient on
  // every input slot, including the earliest ones whose keys are the oldest entries.
  let mha = MultiheadAttention::new(4, 1, seed=254)
  let seq = @tensor.Tensor::from_data(
    [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2],
    [1, 3, 4],
    requires_grad=true,
  )
  let cache = KVCache::new(1, 4)
  let cached = mha.apply_cached(seq, cache)
  let plain = mha.apply(seq, causal=true)
  // Same numbers first: the gradient check below is about the cache, so a forward
  // mismatch would make it read as a gradient bug.
  for d in 0..<12 {
    assert_true((cached.data[d] - plain.data[d]).abs() < 1.0e-5)
  }
  @ops.sum(cached).backward()
  let g = seq.grad.unwrap()
  for d in 0..<12 {
    assert_true(g[d].abs() > 1.0e-9, msg="token slot \{d} got no gradient")
  }
}
