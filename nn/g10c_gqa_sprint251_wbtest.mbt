///|
/// S251 / 0.1.405：分组查询注意力（GQA）
///
/// 缺口清单 G10 记的第三条是「无 GQA」：`q` 有 `heads` 个头、`k`/`v` 只有 `kv_heads`
/// 个，`heads / kv_heads` 个 query 共享一组 key。0.1.403 把 `MultiheadAttention` 的
/// batch 与掩码补齐，0.1.404 补了缓存，但两者都按 `kv_heads == heads` 写死；Llama-2
/// 之后的公开权重基本都是 `kv_heads < heads`，不补这一条，缓存省下的那部分正好白做。
///
/// 这里有两个判据，各管一类错法：
///
///   1. **`kv_heads == heads` 必须与旧路径逐位相同**。加了 `repeat` 之后，`group = 1`
///      也要真的走「不展开」的分支，否则每一个既有模型都会被动过一遍；
///   2. **分组映射必须是连续的，不是平铺的**。`repeat` 给出 `[k0, k0, k1, k1]`，
///      平铺给出 `[k0, k1, k0, k1]`——同形状、同参数量、同样能跑，只有把每个 query
///      头对应的那组 key 单独拿出来对拍才分得开。

///|
/// Builds the expanded `[B, H, T, Dh]` keys a query-head order implies, without
/// `repeat`：split each kv head and `concat` it `group` times. A different route
/// through the same layout, so the comparison below is not the implementation
/// checked against itself.
fn s251_interleave(
  kv : @tensor.Tensor,
  heads : Int32,
  kv_heads : Int32,
) -> @tensor.Tensor raise @core.TorchError {
  let group = heads / kv_heads
  let mut acc = @ops.narrow(kv, 1, 0, 1)
  let mut k = 1
  while k < group {
    acc = @ops.concat(acc, @ops.narrow(kv, 1, 0, 1), dim=1)
    k = k + 1
  }
  let mut i = 1
  while i < kv_heads {
    let mut k2 = 0
    while k2 < group {
      acc = @ops.concat(acc, @ops.narrow(kv, 1, i, 1), dim=1)
      k2 = k2 + 1
    }
    i = i + 1
  }
  acc
}

///|
test "s251 kv_heads == heads is bit-identical to the plain constructor" {
  let plain = MultiheadAttention::new(4, 2, seed=2510)
  let grouped = MultiheadAttention::new_grouped(4, 2, 2, seed=2510)
  assert_eq(grouped.kv_heads, 2)
  let x = @tensor.Tensor::from_data(
    [0.1, -0.2, 0.3, 0.4, 0.5, 0.6, -0.7, 0.8],
    [1, 2, 4],
  )
  let a = plain.apply(x, causal=true)
  let b = grouped.apply(x, causal=true)
  for i in 0..<8 {
    assert_eq(a.data[i], b.data[i])
  }
}

///|
test "s251 grouped attention gives each query head its own contiguous key head" {
  // heads = 4, kv_heads = 2, group = 2: query heads {0,1} read key head 0 and
  // {2,3} read key head 1. A tiled layout would give {0,2} and {1,3} instead --
  // every number would still look plausible.
  let mha = MultiheadAttention::new_grouped(4, 4, 2, seed=2511)
  let x = @tensor.Tensor::from_data(
    [0.2, 0.4, -0.6, 0.8, 1.0, -1.2, 1.4, 0.6],
    [1, 2, 4],
  )
  let flat = x.reshape([2, 4])
  let q = @ops.permute(mha.q_proj.apply(flat).reshape([1, 2, 4, 1]), [
    0, 2, 1, 3,
  ])
  let k = @ops.permute(mha.k_proj.apply(flat).reshape([1, 2, 2, 1]), [
    0, 2, 1, 3,
  ])
  let v = @ops.permute(mha.v_proj.apply(flat).reshape([1, 2, 2, 1]), [
    0, 2, 1, 3,
  ])
  // Reference: expand with explicit slices, then one plain attention call.
  let expanded = s251_interleave(k, 4, 2)
  let expanded_v = s251_interleave(v, 4, 2)
  let reference = @ops.scaled_dot_product_attention_4d(
    q,
    expanded,
    expanded_v,
    causal=true,
  )
  let want = mha.out_proj.apply(
    @ops.permute(reference, [0, 2, 1, 3]).reshape([2, 4]),
  )
  let got = mha.apply(x, causal=true)
  for i in 0..<8 {
    assert_true(
      (got.data[i] - want.data[i]).abs() < 1.0e-5,
      msg="slot \{i}: got \{got.data[i]}, want \{want.data[i]}",
    )
  }
}

///|
test "s251 grouped attention's k/v projections are narrower by the group size" {
  let mha = MultiheadAttention::new_grouped(8, 4, 1, seed=2512)
  // head_dim = 2, so k/v go 8 -> 1 * 2 = 2 while q stays 8 -> 8.
  let params = (mha : &Module).parameters()
  assert_eq(params.length(), 8)
  assert_eq(mha.q_proj.weight.shape, [8, 8])
  assert_eq(mha.k_proj.weight.shape, [2, 8])
  assert_eq(mha.v_proj.weight.shape, [2, 8])
  assert_true(mha.heads == 4 && mha.kv_heads == 1)
}

///|
test "s251 a grouped layer decodes through a kv_heads cache like the full pass" {
  // The S250 identity has to survive GQA: the cache now holds kv_heads rows per
  // position, and expanding at the wrong moment shifts every head by one.
  let mha = MultiheadAttention::new_grouped(6, 3, 1, seed=2513)
  let x = @tensor.Tensor::from_data(
    [
      0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, -0.1, -0.2, -0.3,
      -0.4, -0.5, -0.6,
    ],
    [1, 3, 6],
  )
  let whole = mha.apply(x, causal=true)
  let cache = KVCache::new(1, 2)
  let mut step = 0
  while step < 3 {
    let out = mha.apply_cached(@ops.narrow(x, 1, step, 1), cache)
    for d in 0..<6 {
      assert_true(
        (out.data[d] - whole.data[step * 6 + d]).abs() < 1.0e-5,
        msg="step \{step} slot \{d}",
      )
    }
    step = step + 1
  }
  // The cache holds kv_heads rows, not heads: that is the whole saving.
  assert_eq(cache.keys().shape[1], 1)
}

///|
test "s251 grouped constructor refuses a group that does not divide" {
  let bad = try {
    ignore(MultiheadAttention::new_grouped(8, 6, 4))
    ""
  } catch {
    @core.InvalidArgument(m) => m
    _ => "unexpected"
  }
  assert_eq(bad, "heads 6 must be divisible by kv_heads 4")
  let zero = try {
    ignore(MultiheadAttention::new_grouped(8, 4, 0))
    ""
  } catch {
    @core.InvalidArgument(m) => m
    _ => "unexpected"
  }
  assert_eq(zero, "MultiheadAttention kv_heads must be positive, got 0")
  // embed_dim must still divide by heads, independently of kv_heads.
  let width = try {
    ignore(MultiheadAttention::new_grouped(7, 2, 1))
    ""
  } catch {
    @core.InvalidArgument(m) => m
    _ => "unexpected"
  }
  assert_eq(width, "embed_dim 7 must be divisible by heads 2")
}

///|
test "s251 a cache shaped for the query heads is refused by a grouped layer" {
  let mha = MultiheadAttention::new_grouped(4, 4, 1, seed=2514)
  let wrong = KVCache::new(4, 1)
  let x = @tensor.Tensor::from_data([0.1, 0.2, 0.3, 0.4], [1, 1, 4])
  let refused = try {
    ignore(mha.apply_cached(x, wrong))
    ""
  } catch {
    @core.InvalidArgument(m) => m
    _ => "unexpected"
  }
  assert_true(refused.contains("for a cache of 4 heads × 1"))
}
