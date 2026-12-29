///|
/// 采样：从 `[..., V]` 的 logits 里按行抽一个下标。
///
/// 为什么在 `nn` 而不在 `ops`：抽样对 logits 不可导，`sample_ids` 不该有
/// `grad_fn`，也不该在 `OpKind` 里占一个表示——它不是能进计算图的原语。放进 `ops`
/// 会让「可微算子」这个包级契约变模糊，而 `nn` 的读者默认这里的函数是推理侧的。
///
/// 三条判据，各管一类错法：
///
///   1. **掩码是确定的，所以要单独测掩码**。`top_k_mask` / `top_p_mask` 的正确性
///      不需要统计——比一行数值就够。抽样本身只能验「支撑集 + 可复现 + 频率粗查」，
///      把这两件事混在一条用例里，红的时候看不出是哪一半坏了；
///   2. **`top_p` 必须至少留一个 token**。`p = 0` 的语义是「只留 argmax」，不是
///      「全屏蔽」；后者会让一整行没有可采样项，而错误在下游表现成「生成空白」；
///   3. **同种子必须同结果，且必须经过全局种子流**。第二次调用用同一个
///      `manual_seed` 能复现，这是训练脚本做 A/B 的前提。

///|
/// The value a masked-out position is set to: negative infinity.
///
/// A large finite sentinel (say `-1.0e30`) reads as safe but is beatable — a
/// legitimately huge logit can outrank it, and then a token the caller masked
/// gets sampled. `exp(-inf)` is 0 in every dtype too, so masks compose with
/// `softmax` without a special case.
fn masked_logit() -> Double {
  let zero : Double = 0.0
  -1.0 / zero
}

///|
/// `[.., axis, ..]` 的每一行在 `data` 里的起始偏移。行之间只差其它轴的坐标，
/// 用里程表（odometer）走一遍其它轴，不假设尾部轴连续——这样即便将来出现
/// 非连续视图，偏移也是对的。
fn row_bases(t : @tensor.Tensor, axis : Int32) -> Array[Int32] {
  let rank = t.rank()
  let others : Array[Int32] = []
  for d in 0..<rank {
    if d != axis {
      others.push(d)
    }
  }
  let n = others.length()
  let mut count = 1
  for k in 0..<n {
    count = count * t.shape[others[k]]
  }
  let bases = Array::make(count, 0)
  let cursor = Array::make(n, 0)
  let mut base = 0
  for idx in 0..<count {
    bases[idx] = base
    let mut k = n - 1
    let mut carried = true
    while k >= 0 && carried {
      let d = others[k]
      let next = cursor[k] + 1
      if next < t.shape[d] {
        cursor[k] = next
        base = base + t.strides[d]
        carried = false
      } else {
        base = base - cursor[k] * t.strides[d]
        cursor[k] = 0
        k = k - 1
      }
    }
    if carried {
      break
    }
  }
  bases
}

///|
/// `a` 排 `b` 之前？按值降序，值相等时按下标升序——这样排序是**全序**，
/// 结果与排序算法的稳定性无关（`sort` 的稳定性只在相等元素之间存在时才谈得上，
/// 而采样要的是「同一个种子给同一个顺序」）。
///
/// `NaN` 按最大值处理，和 `ops.sort` / `topk` / `max` 的判决一致：这里若让它
/// 答「假」给所有比较，它会漂到一个谁也预测不了的位置。
fn s252_before(
  vals : Array[Double],
  order : Array[Int32],
  i : Int32,
  j : Int32,
) -> Bool {
  let a = vals[i]
  let b = vals[j]
  let a_nan = a != a
  let b_nan = b != b
  if a_nan {
    return if b_nan { order[i] < order[j] } else { true }
  }
  if b_nan {
    return false
  }
  if a == b {
    return order[i] < order[j]
  }
  a > b
}

///|
/// 堆排序：`vals` / `order` 就地排成值降序。堆排序选它是因为它不递归、
/// 不看输入分布——一条按 logits 长度 3 万跑的路径不该有最坏情况。
fn s252_sift_down(
  vals : Array[Double],
  order : Array[Int32],
  root : Int32,
  end : Int32,
) -> Unit {
  let mut r = root
  let mut done = false
  while !done {
    let left = r * 2 + 1
    if left >= end {
      done = true
    } else {
      let mut child = left
      let right = left + 1
      if right < end && s252_before(vals, order, right, left) {
        child = right
      }
      if s252_before(vals, order, child, r) {
        let tv = vals[r]
        vals[r] = vals[child]
        vals[child] = tv
        let ti = order[r]
        order[r] = order[child]
        order[child] = ti
        r = child
      } else {
        done = true
      }
    }
  }
}

///|
fn s252_sort_row_desc(
  data : Array[Double],
  base : Int32,
  step : Int32,
  size : Int32,
  vals : Array[Double],
  order : Array[Int32],
) -> Unit {
  for j in 0..<size {
    vals[j] = data[base + j * step]
    order[j] = j
  }
  let mut start = size / 2 - 1
  while start >= 0 {
    s252_sift_down(vals, order, start, size)
    start = start - 1
  }
  let mut end = size - 1
  while end > 0 {
    let tv = vals[0]
    vals[0] = vals[end]
    vals[end] = tv
    let ti = order[0]
    order[0] = order[end]
    order[end] = ti
    s252_sift_down(vals, order, 0, end)
    end = end - 1
  }
  // Heap extraction puts the largest at the root and swaps it to the tail, so
  // the buffer comes out **ascending** and has to be reversed. Without this the
  // `k`-th value read below is the `k`-th smallest, and every cut is the wrong
  // end of the row -- masks still look plausible, nothing is excluded.
  let mut lo = 0
  let mut hi = size - 1
  while lo < hi {
    let tv = vals[lo]
    vals[lo] = vals[hi]
    vals[hi] = tv
    let ti = order[lo]
    order[lo] = order[hi]
    order[hi] = ti
    lo = lo + 1
    hi = hi - 1
  }
}

///|
/// `top_k_mask(logits, k, dim=-1)`：每行只留最大的 `k` 个位置，其余置
/// `-inf`。返回新张量，`logits` 不变。
///
/// 并列值按「`>=` 第 k 大」保留，所以一行的存活数可能**多于** `k`
/// （`[1, 1, 1]`、`k = 1` 时三个都留）。这与 `torch.topk` 不同——后者按位置
/// 恰好留 `k` 个——但采样上两者都对：多留并列项不会让概率质量跑到被排除的
/// token 上，而按位置砍会引入一个「谁先出现谁赢」的偏好。
pub fn top_k_mask(
  logits : @tensor.Tensor,
  k : Int32,
  dim~ : Int32 = -1,
) -> @tensor.Tensor raise @core.TorchError {
  let rank = logits.rank()
  if rank == 0 {
    raise @core.InvalidArgument("sampling logits need at least one axis")
  }
  let axis = @ops.resolve_dim(dim, rank)
  let size = logits.shape[axis]
  if k < 1 || k > size {
    raise @core.InvalidArgument("top_k must be in [1, \{size}], got \{k}")
  }
  let bases = row_bases(logits, axis)
  let step = logits.strides[axis]
  let vals = Array::make(size, 0.0)
  let order = Array::make(size, 0)
  let out = logits.data.copy()
  for r in 0..<bases.length() {
    let base = bases[r]
    s252_sort_row_desc(logits.data, base, step, size, vals, order)
    let cut = vals[k - 1]
    for j in k..<size {
      // Strictly below the cut is out; a tie at the cut stays in.
      if vals[j] < cut {
        out[base + order[j] * step] = masked_logit()
      }
    }
  }
  @tensor.Tensor::from_owned(
    out,
    logits.shape.copy(),
    dtype=logits.dtype,
    device=logits.device,
  )
}

///|
/// `top_p_mask(logits, p, dim=-1)`：核采样（nucleus）。按概率降序累加，
/// 累计超过 `p` 的那个 token **保留**（它跨过了阈值，砍掉它就凑不满 `p`），
/// 其后的全部置 `-inf`。
///
/// `p = 0` 与 `p` 极小都退化成「只留 argmax」，而不是「全屏蔽」：后者会让一整行
/// 没有可采样项，错误在下游会表现成「生成空白」，离原因很远。
pub fn top_p_mask(
  logits : @tensor.Tensor,
  p : Double,
  dim~ : Int32 = -1,
) -> @tensor.Tensor raise @core.TorchError {
  if p.is_nan() || p.is_inf() || p <= 0.0 || p > 1.0 {
    raise @core.InvalidArgument(
      "top_p must be a probability in (0, 1], got \{p}",
    )
  }
  let rank = logits.rank()
  if rank == 0 {
    raise @core.InvalidArgument("sampling logits need at least one axis")
  }
  let axis = @ops.resolve_dim(dim, rank)
  let size = logits.shape[axis]
  let bases = row_bases(logits, axis)
  let step = logits.strides[axis]
  let vals = Array::make(size, 0.0)
  let order = Array::make(size, 0)
  let probs = Array::make(size, 0.0)
  let out = logits.data.copy()
  for r in 0..<bases.length() {
    let base = bases[r]
    s252_sort_row_desc(logits.data, base, step, size, vals, order)
    // exp relative to the row max: `exp(-inf - -inf)` is NaN, so an all-masked
    // row is caught by the `total` test below rather than leaking a NaN id.
    let top = vals[0]
    let mut total = 0.0
    for j in 0..<size {
      let e = @math.exp(vals[j] - top)
      probs[j] = e
      total = total + e
    }
    let mut keep = 1
    if total == total && total > 0.0 {
      let mut cum = 0.0
      let mut j = 0
      let mut stopped = false
      while j < size && !stopped {
        cum = cum + probs[j] / total
        keep = j + 1
        if cum > p {
          stopped = true
        } else {
          j = j + 1
        }
      }
    }
    for j in keep..<size {
      out[base + order[j] * step] = masked_logit()
    }
  }
  @tensor.Tensor::from_owned(
    out,
    logits.shape.copy(),
    dtype=logits.dtype,
    device=logits.device,
  )
}

///|
/// 每行 argmax 的下标。并列取最先出现的位置——与 `torch.argmax` 一致，也是
/// 贪心解码最不意外的那个答案。
pub fn sample_greedy(
  logits : @tensor.Tensor,
  dim~ : Int32 = -1,
) -> Array[Int32] raise @core.TorchError {
  let rank = logits.rank()
  if rank == 0 {
    raise @core.InvalidArgument("sampling logits need at least one axis")
  }
  let axis = @ops.resolve_dim(dim, rank)
  let bases = row_bases(logits, axis)
  let step = logits.strides[axis]
  let size = logits.shape[axis]
  let ids = Array::make(bases.length(), 0)
  for r in 0..<bases.length() {
    let base = bases[r]
    let mut best = logits.data[base]
    let mut best_j = 0
    for j in 1..<size {
      let v = logits.data[base + j * step]
      // `NaN` never wins here: the id of a NaN logit is not a token, and
      // `sample_ids` refuses NaN rows outright.
      if v > best {
        best = v
        best_j = j
      }
    }
    ids[r] = best_j
  }
  ids
}

///|
/// `sample_ids(logits, temperature=1.0, top_k?, top_p?)`：按行抽一个下标，
/// 返回长度 = 其它轴元素个数（`[B, V]` 的 logits 得到 `B` 个 id）。
///
/// 抽样用 **Gumbel-max**：`argmax(logits_i / T + g_i)`，`g_i = -log(-log(u_i))`，
/// `u_i ~ U(0,1)`。它与「softmax 之后按累积概率抽一次」在分布上等价，但不需要
/// 累积和——本库没有 `cumsum`，而按 `[B, 32k]` 用 `narrow` 拼前缀和是 O(V²)。
/// 顺序也不影响：`argmax` 只依赖每行自己的值。
///
/// 掩码（`top_k` / `top_p`）在加噪声**之前**施加，被屏蔽的位置是 `-inf`，
/// 加任何有限噪声仍是 `-inf`，所以永远不会被选中——不需要额外的「不许选」分支。
///
/// `temperature` 必须是有限正数：`1/T` 让 `T = 0` 变成 `inf`，那不是一个能算的
/// 极限（贪心请用 `sample_greedy`，它是另一条路径，不是 `T = 0` 的特例）。
pub fn sample_ids(
  logits : @tensor.Tensor,
  temperature~ : Double = 1.0,
  top_k? : Int32,
  top_p? : Double,
  seed~ : Int32 = -1,
) -> Array[Int32] raise @core.TorchError {
  if temperature.is_nan() || temperature.is_inf() || temperature <= 0.0 {
    raise @core.InvalidArgument(
      "temperature must be finite and positive, got \{temperature}",
    )
  }
  for i in 0..<logits.numel() {
    if logits.data[i] != logits.data[i] {
      raise @core.InvalidArgument(
        "sampling logits must not contain NaN, found one at flat index \{i}",
      )
    }
  }
  let scaled = if temperature == 1.0 {
    logits
  } else {
    @ops.div_scalar(logits, temperature)
  }
  let mut masked = scaled
  match top_k {
    Some(k) => masked = top_k_mask(masked, k)
    None => ()
  }
  match top_p {
    Some(pp) => masked = top_p_mask(masked, pp)
    None => ()
  }
  let rank = masked.rank()
  if rank == 0 {
    raise @core.InvalidArgument("sampling logits need at least one axis")
  }
  let axis = rank - 1
  let bases = row_bases(masked, axis)
  let step = masked.strides[axis]
  let size = masked.shape[axis]
  // `uniform` draws from the global stream (`seed=-1`), so `manual_seed` /
  // `set_seed_state` govern the same stream everything else in the library uses.
  let noise = @tensor.uniform(masked.shape.copy(), 0.0, 1.0, seed~)
  let ids = Array::make(bases.length(), 0)
  for r in 0..<bases.length() {
    let base = bases[r]
    let mut best = masked_logit()
    let mut best_j = -1
    for j in 0..<size {
      let at = base + j * step
      let logit = masked.data[at]
      if logit == masked_logit() {
        continue
      }
      let mut u = noise.data[at]
      if u < 1.0e-12 {
        u = 1.0e-12
      } else if u > 1.0 {
        u = 1.0
      }
      let g = -@math.ln(-@math.ln(u))
      let z = logit + g
      if z > best {
        best = z
        best_j = j
      }
    }
    if best_j < 0 {
      raise @core.InvalidArgument(
        "sample_ids needs one unmasked logit per row, row \{r} has none",
      )
    }
    ids[r] = best_j
  }
  ids
}
