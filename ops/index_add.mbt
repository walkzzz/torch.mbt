///|
/// `index_add(t, dim, index, src)`：把 `src` 的第 `k` 块沿 `dim` 加到 `t` 的第
/// `index[k]` 行上——`torch.Tensor.index_add_` 的无副作用版本。
///
/// 为什么需要它（缺口清单 `moonmind-开发进展与上游缺口-0.1.405.md` 第 ① 条）：
/// 已有的 `scatter_add` 下标是**逐元素的末轴下标**，且要求 `src` 与 `t` 同形状，
/// 表达不出「按行累加」：
///
/// ```text
/// scatter_add([2,3], idx=[0,1], src=[2,3]) -> ShapeMismatch: needs 6 indices, got 2
/// ```
///
/// MoE 的真稀疏正需要这一段：按专家 gather 本专家的 token 行 → 算 FFN →
/// 散射加回。没有它只能「E 个专家全算 + 权重置零」——数值等价，代价是 E 倍。
///
/// 三个约定：
///
///   - `src.shape` 只在 `dim` 上可与 `t` 不同，其余轴必须相等；`src.shape[dim]`
///     是块数，`index` 的长度必须等于它；
///   - 允许重复下标，重复的块按出现顺序逐一累加（这正是 MoE 要的：同一专家收了
///     多个 token）；
///   - 负下标按 Python 习惯解析（`-1` 是最后一行），越界在**解析之后**判。
///
/// 反向：`d_t = grad`，`d_src[k]` = `grad` 在 `index[k]` 处的行。两条都走同一份
/// 偏移表，与 `gather` 一样——偏移算两遍是上、下两半漂移的开始。
pub fn index_add(
  t : @tensor.Tensor,
  dim : Int32,
  index : Array[Int32],
  src : @tensor.Tensor,
) -> @tensor.Tensor raise @core.TorchError {
  let rank = t.rank()
  if rank == 0 {
    raise @core.InvalidArgument("index_add needs at least one axis")
  }
  if src.rank() != rank {
    raise @core.InvalidArgument(
      "index_add expects src to have rank \{rank}, got \{src.rank()}",
    )
  }
  if t.dtype != src.dtype {
    raise @core.InvalidArgument("index_add requires equal dtypes")
  }
  if t.device != src.device {
    raise @core.InvalidArgument("index_add requires equal devices")
  }
  let axis = resolve_dim(dim, rank)
  let size = t.shape[axis]
  let blocks = index.length()
  if src.shape[axis] != blocks {
    raise @core.ShapeMismatch(
      "index_add needs \{blocks} source blocks on axis \{axis}, got \{src.shape[axis]}",
    )
  }
  for k in 0..<rank {
    if k != axis && src.shape[k] != t.shape[k] {
      raise @core.ShapeMismatch(
        "index_add expects src axis \{k} to be \{t.shape[k]}, got \{src.shape[k]} (only axis \{axis} may differ)",
      )
    }
  }
  // Resolve every destination row once, and judge the range here rather than at
  // the add site: a bad index that only shows up as an out-of-bounds write is a
  // buffer overrun, not an error message.
  let rows = Array::make(blocks, 0)
  for k in 0..<blocks {
    let mut r = index[k]
    if r < 0 {
      r = r + size
    }
    if r < 0 || r >= size {
      raise @core.InvalidArgument(
        "index_add index \{index[k]} is out of range for axis \{axis} of size \{size}",
      )
    }
    rows[k] = r
  }
  let mut inner = 1
  for k in (axis + 1)..<rank {
    inner = inner * t.shape[k]
  }
  let mut outer = 1
  for k in 0..<axis {
    outer = outer * t.shape[k]
  }
  let out = t.data.copy()
  let sdata = src.data
  for o in 0..<outer {
    for k in 0..<blocks {
      let dst = (o * size + rows[k]) * inner
      let at = (o * blocks + k) * inner
      for i in 0..<inner {
        out[dst + i] = out[dst + i] + sdata[at + i]
      }
    }
  }
  @tensor.tracked_output(out, t.shape.copy(), t.dtype, t.device, [t, src], fn(
    g,
  ) {
    // `d_t` is the incoming gradient unchanged: every destination row gets it
    // exactly once, whatever the index repeats.
    @tensor.acc_grad(t, g.copy())
    let gs = Array::make(src.numel(), 0.0)
    for o in 0..<outer {
      for k in 0..<blocks {
        let dst = (o * size + rows[k]) * inner
        let at = (o * blocks + k) * inner
        for i in 0..<inner {
          gs[at + i] = gs[at + i] + g[dst + i]
        }
      }
    }
    @tensor.acc_grad(src, gs)
  })
}

///|
/// `tril_mask(t, diagonal=0)`：`[.., R, C]` 的最后两维上取 `c - r <= diagonal`
/// 的布尔掩码。
///
/// 返回 `BOOL` 而不是「把 `t` 的下三角置零」的张量：本库的掩码消费方
/// （`masked_fill` / `select` / `sdpa_4d`）一律吃布尔掩码，直接给布尔省掉一次
/// `t * mask` 的乘法和一次精度损失。值的版本是 `ops.tril`，它就是在这里取的
/// 掩码（`select(mask, t, zeros_like(t))`），不是另写一遍判据。
///
/// 0.1.463 修两处：**末轴为 0 时除以零**（旧写法用 `numel / (rows * cols)` 算批数，
/// `[2, 0]` 直接除零 panic）与**平面尺寸的 `Int32` 乘积**（`rows * cols` 在
/// `[65536, 65536]` 上回绕成 0）。现在按扁平下标算 `(r, c)`，平面尺寸与
/// `c - r` 的比较都在 `Int64` 里，空平面直接返回空掩码。
pub fn tril_mask(
  t : @tensor.Tensor,
  diagonal~ : Int32 = 0,
) -> @tensor.Tensor raise @core.TorchError {
  let rank = t.rank()
  if rank < 2 {
    raise @core.InvalidArgument("tril_mask needs at least two axes")
  }
  let rows = t.shape[rank - 2].to_int64()
  let cols = t.shape[rank - 1].to_int64()
  // A zero last axis (or zero rows) makes `plane == 0` and `n == 0`: the loop
  // below never runs, so there is no modulo by zero to guard. The old nested form
  // could not say that — it computed the batch count as `numel / (rows * cols)`
  // *before* the loop, which is where `[2, 0]` divided by zero.
  let plane = rows * cols
  let n = @core.numel(t.shape)
  let data = Array::make(n, 0.0)
  for k in 0..<n {
    let in_plane = k.to_int64() % plane
    let r = in_plane / cols
    let c = in_plane % cols
    let keep = c - r <= diagonal.to_int64()
    data[k] = if keep { 1.0 } else { 0.0 }
  }
  @tensor.Tensor::from_owned(
    data,
    t.shape.copy(),
    dtype=@core.BOOL,
    device=t.device,
  )
}

///|
/// `causal_mask(t_len, s_len, offset=0)`：`[T, S]` 的布尔掩码，
/// `mask[i][j] = j <= i + offset`（`1` = 可见）。
///
/// 与 `tril_mask` 的区别是「从零造」而不是「从一张张量取形状」：解码时 `T`（query
/// 行）与 `S`（key 列）本来就不等，而手上没有一张现成的 `[T, S]` 张量可依。
/// `offset = S - T` 就是「整段 key 都在左侧」的因果形状——增量解码要的那一个。
///
/// 长度为 0 是**合法形状**，不是错误：空批（`T == 0`）或还没进过 key 的前缀
///（`S == 0`）都真实存在，这时返回的是同形状的空掩码（`data` 长度为 0），交给
/// `masked_fill` / `sdpa_4d` 是「什么也不用填」，而不是「每个 key 都被遮蔽」。
/// 负长度仍然是调用方 bug，照旧拒掉。
pub fn causal_mask(
  t_len : Int32,
  s_len : Int32,
  offset~ : Int32 = 0,
) -> @tensor.Tensor raise @core.TorchError {
  if t_len < 0 || s_len < 0 {
    raise @core.InvalidArgument(
      "causal_mask needs non-negative lengths, got \{t_len} and \{s_len}",
    )
  }
  let data = Array::make(t_len * s_len, 0.0)
  for i in 0..<t_len {
    for j in 0..<s_len {
      let keep = j.to_int64() <= i.to_int64() + offset.to_int64()
      data[i * s_len + j] = if keep { 1.0 } else { 0.0 }
    }
  }
  @tensor.Tensor::from_owned(
    data,
    [t_len, s_len],
    dtype=@core.BOOL,
    device=@core.CPU,
  )
}

///|
/// `causal_forbid_mask(t_len, s_len, offset=0)`：`causal_mask` 的**极性互补**版本，
/// `mask[i][j] = j > i + offset`（`1` = 屏蔽）。
///
/// 为什么需要第二个函数而不是「`1 - causal_mask`」：`masked_fill` 填的是
/// **`mask != 0` 的位置**，而 `causal_mask` 的 `1` 是**可见**——直接把它喂给
/// `masked_fill` 等于把可见位置填成 `-1e9`，正好反了。想取反又做不到：
/// `BOOL` 张量的算术现在被拒绝（S259 起报 `InvalidArgument`，此前是静默钳在 0/1，
/// 于是「全 1 掩码」这种错值没人发现）。所以极性必须由造掩码的一方给出。
///
/// 判据是逐格的 `cm[i][j] + fm[i][j] == 1`，而**不是**「两条实现各写一遍上三角」。
///
/// 长度规则与 `causal_mask` 一致：`0` 给出同形状的空掩码，负长度才拒。
pub fn causal_forbid_mask(
  t_len : Int32,
  s_len : Int32,
  offset~ : Int32 = 0,
) -> @tensor.Tensor raise @core.TorchError {
  if t_len < 0 || s_len < 0 {
    raise @core.InvalidArgument(
      "causal_forbid_mask needs non-negative lengths, got \{t_len} and \{s_len}",
    )
  }
  let data = Array::make(t_len * s_len, 0.0)
  for i in 0..<t_len {
    for j in 0..<s_len {
      let forbid = j.to_int64() > i.to_int64() + offset.to_int64()
      data[i * s_len + j] = if forbid { 1.0 } else { 0.0 }
    }
  }
  @tensor.Tensor::from_owned(
    data,
    [t_len, s_len],
    dtype=@core.BOOL,
    device=@core.CPU,
  )
}
