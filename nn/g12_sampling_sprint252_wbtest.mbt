///|
/// S252 / 0.1.406：采样（温度 / top-k / top-p）
///
/// 缺口清单 G10 最后一条是「采样做不了」：`softmax` 有了、`topk(dim)` 有了，但没有
/// `multinomial`，也没有 `cumsum`——按累积概率抽一次的写法在本库是 O(V²)。
///
/// 这里用 **Gumbel-max**（`argmax(logits_i/T + g_i)`，`g` 是 Gumbel 噪声），
/// 它与「softmax 后按累积概率抽一次」分布等价，但只依赖逐元素运算和 argmax。
///
/// 用例分成两组，因为两类错法的证据不同：
///
///   - **掩码是确定的**：`top_k_mask` / `top_p_mask` 各自比一行数值。它们错的时候
///     抽样看起来仍然「随机且合理」，只有确定量才分得开；
///   - **抽样只能验契约**：支撑集 / 同种子可复现 / 频率粗查。把这两个混在一条
///     用例里，红的时候看不出是哪一半坏了。

///|
test "s252 top_k_mask keeps exactly k when there are no ties" {
  let logits = @tensor.Tensor::from_data(
    [0.1, 0.9, 0.3, -0.5],
    [4],
    dtype=@core.F64,
  )
  let masked = top_k_mask(logits, 2)
  assert_eq(masked.shape, [4])
  assert_eq(masked.data[1], 0.9)
  assert_eq(masked.data[2], 0.3)
  // The masked slots are negative infinity, not a large finite number: a finite
  // sentinel can be outranked by a legitimately huge logit.
  assert_true(masked.data[0] == masked_logit())
  assert_true(masked.data[3] == masked_logit())
  // The input is untouched.
  assert_eq(logits.data[0], 0.1)
}

///|
test "s252 top_k_mask keeps ties at the cut" {
  // `[1, 1, 1]` with k = 1: three values sit at the cut, so three survive. A
  // position-based cut (`torch.topk`) would keep one — a "first one wins" bias
  // that sampling does not need.
  let logits = @tensor.Tensor::from_data([1.0, 1.0, 1.0], [3], dtype=@core.F64)
  let masked = top_k_mask(logits, 1)
  for i in 0..<3 {
    assert_eq(masked.data[i], 1.0)
  }
  // With a strictly larger head, the tie group is cut away entirely.
  let logits2 = @tensor.Tensor::from_data([2.0, 1.0, 1.0], [3], dtype=@core.F64)
  let masked2 = top_k_mask(logits2, 1)
  assert_eq(masked2.data[0], 2.0)
  assert_true(masked2.data[1] == masked_logit())
  assert_true(masked2.data[2] == masked_logit())
}

///|
test "s252 top_k_mask works per row on a 2-D batch" {
  let logits = @tensor.Tensor::from_data(
    [5.0, 1.0, 4.0, 0.0, 0.5, 0.4],
    [2, 3],
    dtype=@core.F64,
  )
  let masked = top_k_mask(logits, 1)
  assert_eq(masked.shape, [2, 3])
  assert_eq(masked.data[0], 5.0)
  assert_true(masked.data[1] == masked_logit())
  assert_true(masked.data[2] == masked_logit())
  assert_true(masked.data[3] == masked_logit())
  assert_eq(masked.data[4], 0.5)
  assert_true(masked.data[5] == masked_logit())
  // dim = 0 keeps the column max instead.
  let by_column = top_k_mask(logits, 1, dim=0)
  assert_eq(by_column.data[0], 5.0)
  assert_true(by_column.data[3] == masked_logit())
}

///|
test "s252 top_p_mask keeps the token that crosses p and drops the tail" {
  // Probabilities 0.5 / 0.3 / 0.19 / 0.01, written as logits.
  let logits = @tensor.Tensor::from_data(
    [@math.ln(0.5), @math.ln(0.3), @math.ln(0.19), @math.ln(0.01)],
    [4],
    dtype=@core.F64,
  )
  let masked = top_p_mask(logits, 0.9)
  // 0.5 + 0.3 = 0.8 <= 0.9, the third token takes it to 0.99 > 0.9 and stays.
  assert_true(masked.data[0] == logits.data[0])
  assert_true(masked.data[1] == logits.data[1])
  assert_true(masked.data[2] == logits.data[2])
  assert_true(masked.data[3] == masked_logit())
  // p = 0.55: 0.5 alone does not fill it, so two tokens stay.
  let tighter = top_p_mask(logits, 0.55)
  assert_true(tighter.data[0] == logits.data[0])
  assert_true(tighter.data[1] == logits.data[1])
  assert_true(tighter.data[2] == masked_logit())
}

///|
test "s252 top_p_mask keeps at least one token" {
  // p smaller than the top probability must still leave the argmax: an empty
  // row has no legal sample, and downstream that shows up as "empty output".
  let logits = @tensor.Tensor::from_data(
    [0.0, -1.0, -2.0],
    [3],
    dtype=@core.F64,
  )
  let masked = top_p_mask(logits, 1.0e-9)
  assert_eq(masked.data[0], 0.0)
  assert_true(masked.data[1] == masked_logit())
  assert_true(masked.data[2] == masked_logit())
  // p = 1 keeps everything.
  let all = top_p_mask(logits, 1.0)
  for i in 0..<3 {
    assert_eq(all.data[i], logits.data[i])
  }
}

///|
test "s252 sampling guards name the parameter that is wrong" {
  let logits = @tensor.Tensor::from_data([0.0, 1.0, 2.0], [3], dtype=@core.F64)
  let bad_k = try {
    ignore(top_k_mask(logits, 0))
    ""
  } catch {
    @core.InvalidArgument(m) => m
    _ => "unexpected"
  }
  assert_eq(bad_k, "top_k must be in [1, 3], got 0")
  let big_k = try {
    ignore(top_k_mask(logits, 4))
    ""
  } catch {
    @core.InvalidArgument(m) => m
    _ => "unexpected"
  }
  assert_eq(big_k, "top_k must be in [1, 3], got 4")
  let bad_p = try {
    ignore(top_p_mask(logits, 0.0))
    ""
  } catch {
    @core.InvalidArgument(m) => m
    _ => "unexpected"
  }
  assert_eq(bad_p, "top_p must be a probability in (0, 1], got 0")
  let bad_t = try {
    ignore(sample_ids(logits, temperature=0.0, seed=3))
    ""
  } catch {
    @core.InvalidArgument(m) => m
    _ => "unexpected"
  }
  assert_eq(bad_t, "temperature must be finite and positive, got 0")
  let nan_logits = @tensor.Tensor::from_data(
    [0.0, 0.0, 0.0],
    [3],
    dtype=@core.F64,
  )
  nan_logits.data[1] = 0.0 / 0.0
  let bad_nan = try {
    ignore(sample_ids(nan_logits, seed=3))
    ""
  } catch {
    @core.InvalidArgument(m) => m
    _ => "unexpected"
  }
  assert_true(bad_nan.contains("must not contain NaN"))
}

///|
test "s252 greedy takes the first maximum" {
  let logits = @tensor.Tensor::from_data(
    [0.1, 0.9, 0.9, -1.0, -2.0, -3.0],
    [2, 3],
    dtype=@core.F64,
  )
  let ids = sample_greedy(logits)
  assert_eq(ids.length(), 2)
  assert_eq(ids[0], 1)
  assert_eq(ids[1], 0)
}

///|
test "s252 top_k = 1 makes the draw deterministic" {
  // With one token left in the row there is nothing to be random about, and that
  // is the strongest check the sampler admits: the answer must not depend on the
  // noise at all.
  let logits = @tensor.Tensor::from_data(
    [0.2, 3.0, 1.0, -0.4],
    [1, 4],
    dtype=@core.F64,
  )
  for s in 0..<20 {
    let ids = sample_ids(logits, top_k=1, seed=s)
    assert_eq(ids[0], 1)
  }
}

///|
test "s252 the same explicit seed gives the same ids, another seed does not" {
  let logits = @tensor.Tensor::from_data(
    [0.0, 1.0, 2.0, 3.0, 4.0],
    [1, 5],
    dtype=@core.F64,
  )
  let a = sample_ids(logits, temperature=2.0, seed=7)
  let b = sample_ids(logits, temperature=2.0, seed=7)
  for i in 0..<a.length() {
    assert_eq(a[i], b[i])
  }
  // A different seed draws something else across 32 independent rows: with 5
  // tokens the chance of a full 32-row collision is 5^-32.
  let wide = @tensor.Tensor::from_data(
    Array::make(160, 0.0),
    [32, 5],
    dtype=@core.F64,
  )
  let c = sample_ids(wide, seed=11)
  let d = sample_ids(wide, seed=12)
  let mut differs = false
  for i in 0..<c.length() {
    if c[i] != d[i] {
      differs = true
    }
  }
  assert_true(differs)
}

///|
test "s252 the sampled ids stay inside the mask" {
  // 6 tokens, top_k = 2 leaves ids 4 and 1 (values 9.0 and 5.0). Across 500
  // draws nothing else may come back -- this is a support check, not a frequency
  // one, so it holds for every seed rather than for a lucky one.
  let logits = @tensor.Tensor::from_data(
    [0.0, 5.0, 1.0, 2.0, 9.0, 3.0],
    [1, 6],
    dtype=@core.F64,
  )
  for s in 0..<10 {
    for j in 0..<50 {
      let ids = sample_ids(logits, top_k=2, seed=s * 50 + j)
      assert_true(ids[0] == 4 || ids[0] == 1)
    }
  }
}

///|
test "s252 temperature below 1 concentrates on the argmax" {
  let logits = @tensor.Tensor::from_data(
    [@math.ln(0.4), @math.ln(0.3), @math.ln(0.2), @math.ln(0.1)],
    [1, 4],
    dtype=@core.F64,
  )
  let mut hits = 0
  for s in 0..<200 {
    let ids = sample_ids(logits, temperature=0.01, seed=s)
    if ids[0] == 0 {
      hits = hits + 1
    }
  }
  // p(0) is 0.4 at T = 1; at T = 0.01 the ratio is 0.4^100 over the sum, i.e.
  // every draw.
  assert_eq(hits, 200)
}

///|
test "s252 the frequencies are roughly the probabilities" {
  // 0.8 / 0.2 over 2000 draws: the tolerance is wide enough that a correct
  // sampler misses it with probability far below 1e-9, and narrow enough that a
  // uniform sampler (0.5) or a greedy one (1.0) fails it.
  let logits = @tensor.Tensor::from_data(
    [@math.ln(0.8), @math.ln(0.2)],
    [1, 2],
    dtype=@core.F64,
  )
  let mut hits = 0
  let mut draws = 0
  for s in 0..<2000 {
    let ids = sample_ids(logits, seed=s)
    draws = draws + 1
    if ids[0] == 0 {
      hits = hits + 1
    }
  }
  let ratio = hits.to_double() / draws.to_double()
  assert_true(ratio > 0.75 && ratio < 0.85, msg="ratio \{ratio}")
}

///|
test "s252 a row with everything masked is refused" {
  let logits = @tensor.Tensor::from_data([0.0, 1.0], [1, 2], dtype=@core.F64)
  let masked = top_k_mask(logits, 2)
  // Kill both slots by hand: the sampler must not fall back to id 0.
  masked.data[0] = masked_logit()
  masked.data[1] = masked_logit()
  let refused = try {
    ignore(sample_ids(masked, seed=3))
    ""
  } catch {
    @core.InvalidArgument(m) => m
    _ => "unexpected"
  }
  assert_true(refused.contains("row 0 has none"))
}

///|
test "s252 batch rows sample independently" {
  let logits = @tensor.Tensor::from_data(
    [10.0, 0.0, 0.0, 10.0, 10.0, 0.0],
    [3, 2],
    dtype=@core.F64,
  )
  let ids = sample_ids(logits, temperature=0.01, seed=5)
  assert_eq(ids.length(), 3)
  assert_eq(ids[0], 0)
  assert_eq(ids[1], 1)
  assert_eq(ids[2], 0)
}
