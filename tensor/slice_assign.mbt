///|
/// Product of `shape[from..to)` as an `Int32`; `1` for an empty range.
///
/// Local instead of `@core.numel`: that one raises on a bad shape, and the
/// ranges here are slices of an already validated shape.
fn slice_assign_extent(shape : Array[Int32], from : Int32, to : Int32) -> Int32 {
  let mut n = 1
  let mut i = from
  while i < to {
    n = n * shape[i]
    i = i + 1
  }
  n
}

///|
/// In-place write of `src` into one slice of `self`:
/// `self[..., offset : offset + src.shape[dim], ...] = src`, returning `self`.
///
/// Why (issue `walkzzz/torch.mbt#8` / gap `N-G14`): an incremental KV cache wants
/// "preallocate `[B, n_kv, max_seq, hd]`, keep a length cursor, write the new
/// `[B, n_kv, T_new, hd]` rows each step". Nothing in 0.1.432 can do that:
/// `concat` allocates and copies the whole history on every step (moonmind
/// measured 14.3 ms/token, 10~14% of decode, while the data actually written is
/// 2 KB per layer), `narrow` hands back a freshly materialised tensor,
/// `masked_fill` writes one constant, `scatter_add` indexes instead of slicing.
/// The only remaining option was to keep a bare `Array[Double]` beside the
/// tensor, i.e. give up autograd and every operator.
///
/// Contract:
/// - Same rank on both sides; every dimension except `dim` must match, and
///   `src.shape[dim] <= self.shape[dim]`.
/// - `dim` may be negative (counted from the end, `-1` = last).
/// - The written region must fit: `0 <= offset` and
///   `offset + src.shape[dim] <= self.shape[dim]`.
/// - **No autograd edge is built, and none is allowed to die silently.** This
///   entry is for inference-side buffers. If either side requires grad it raises
///   instead of quietly cutting the graph -- that silent cut is precisely what
///   `N-G12` was about. Callers that need gradients keep using `concat`.
/// - The write bumps `self`'s version counter, so a `backward` that already read
///   this buffer refuses the now-stale graph (same guard as `set_at`).
/// - `src` is read in its own contiguous layout; dtype rounding of `self` is
///   applied to every written element, so an f32 buffer stays f32.
pub fn Tensor::slice_assign(
  self : Tensor,
  src : Tensor,
  dim : Int32,
  offset : Int32,
) -> Tensor raise @core.TorchError {
  if self.requires_grad || src.requires_grad {
    raise @core.InvalidArgument(
      "slice_assign writes in place and builds no autograd edge, so it refuses tensors that require grad (dst id \{self.id}, src id \{src.id}); use concat on the training path",
    )
  }
  let rank = self.rank()
  if src.rank() != rank {
    raise @core.ShapeMismatch(
      "slice_assign: dst rank \{rank} vs src rank \{src.rank()} (dst \{@core.shape_to_str(self.shape)} vs src \{@core.shape_to_str(src.shape)})",
    )
  }
  let d = if dim < 0 { dim + rank } else { dim }
  if d < 0 || d >= rank {
    raise @core.IndexOutOfBounds(
      "slice_assign: dim \{dim} out of range for rank \{rank}",
    )
  }
  let mut i = 0
  while i < rank {
    if i != d && src.shape[i] != self.shape[i] {
      raise @core.ShapeMismatch(
        "slice_assign: dim \{i} is \{src.shape[i]} on src but \{self.shape[i]} on dst, and only dim \{d} may differ",
      )
    }
    i = i + 1
  }
  let len = src.shape[d]
  if len > self.shape[d] {
    raise @core.ShapeMismatch(
      "slice_assign: src writes \{len} rows on dim \{d}, dst only holds \{self.shape[d]}",
    )
  }
  // 界内判定用 Int64 算 `offset + len`：`offset` 是 `Int32`，`2^31 - 1 + 3` 在 `Int32`
  // 里回绕成负数，`offset + len > self.shape[d]` 于是为假，越界写就走了进去。这个入口是
  // 就地写，判定比错误消息重要得多。
  if offset < 0 || offset.to_int64() + len.to_int64() > self.shape[d].to_int64() {
    raise @core.IndexOutOfBounds(
      "slice_assign: offset \{offset} plus \{len} exceeds dim \{d} of size \{self.shape[d]}",
    )
  }
  // 外层块 = dim 之前各维之积；每块内要拷的长度 = 新行数 × dim 之后各维之积。
  // 两侧都是连续布局，所以每个外层块就是一段线性拷贝，不必按多维坐标取址。
  let outer = slice_assign_extent(self.shape, 0, d.to_int())
  let inner = slice_assign_extent(self.shape, d.to_int() + 1, rank.to_int())
  let dst_dim = self.shape[d]
  let src_block = len * inner
  // 同 dtype 时源里的值已经是这个缓冲的取值精度，直接搬字节；只有 dtype 不同才逐元素
  // 走 `cast_value`。KV cache 两侧都是 f32，所以热路径就是这条纯拷贝分支。
  let same_dtype = self.dtype == src.dtype
  let mut o = 0
  while o < outer {
    let dst_base = (o * dst_dim + offset) * inner
    let src_base = o * src_block
    let mut k = 0
    if same_dtype {
      while k < src_block {
        self.data[dst_base + k] = src.data[src_base + k]
        k = k + 1
      }
    } else {
      while k < src_block {
        self.data[dst_base + k] = self.dtype.cast_value(src.data[src_base + k])
        k = k + 1
      }
    }
    o = o + 1
  }
  self.mark_modified()
  self
}
