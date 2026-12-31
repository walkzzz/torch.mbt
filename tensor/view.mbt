///|
/// 「这个形状一共多少元素」——判据只有 `@core.numel` 一处，这里只是本包的短名字。
///
/// 0.1.320 之前是 `n = n * d` 的 Int32 累乘：`[65536, 65536]` 回绕成 0，
/// `reshape` 拿它和 `self.numel()` 比，空张量 reshape 到这个形状会通过校验。
/// 0.1.321 起直接委托——手写的那份不但会漏上限，还**不拒负轴**（`@core.numel` 拒）。
fn numel_of(shape : Array[Int32]) -> Int32 raise @core.TorchError {
  @core.numel(shape)
}

///|
/// Resolve an axis against `rank` the way the rest of the library does: `-1` is
/// the last axis, `-rank` the first. No range check here -- each caller keeps its
/// own refusal text, because "transpose dimension out of range" and "flatten
/// start out of range" tell the caller different things.
///
/// This mirrors `dim_of` in `ir/shape_infer.mbt`. The graph already accepted
/// negative axes, so leaving the eager side strict meant a serialized graph could
/// infer fine and then raise at execution.
fn resolve_axis(axis : Int32, rank : Int32) -> Int32 {
  if axis < 0 {
    axis + rank
  } else {
    axis
  }
}

///|
/// Reshape with PyTorch `-1` inference. The result shares the input buffer and
/// stays linked to the autograd graph.
pub fn Tensor::reshape(
  self : Tensor,
  shape : Array[Int32],
) -> Tensor raise @core.TorchError {
  let target = shape.copy()
  let mut infer_at = -1
  let mut known = 1
  for i, d in target {
    if d == -1 {
      if infer_at >= 0 {
        raise @core.InvalidArgument("only one dimension can be inferred")
      }
      infer_at = i
    } else {
      known = known * d
    }
  }
  if infer_at >= 0 {
    if known == 0 || self.numel() % known != 0 {
      raise @core.ShapeMismatch(
        "cannot infer shape \{@core.shape_to_str(shape)}",
      )
    }
    target[infer_at] = self.numel() / known
  }
  if numel_of(target) != self.numel() {
    raise @core.ShapeMismatch(
      "cannot reshape \{@core.shape_to_str(self.shape)} into \{@core.shape_to_str(target)}",
    )
  }
  tracked_output(self.data, target, self.dtype, self.device, [self], fn(g) {
    acc_grad(self, g)
  })
}

///|
/// Flatten all dimensions into a single one.
pub fn Tensor::flatten(self : Tensor) -> Tensor raise @core.TorchError {
  self.reshape([self.numel()])
}

///|
/// Flatten starting at `start`, keeping the leading dimensions.
pub fn Tensor::flatten_from(
  self : Tensor,
  start : Int32,
) -> Tensor raise @core.TorchError {
  let s = resolve_axis(start, self.rank())
  if s < 0 || s >= self.rank() {
    raise @core.InvalidArgument("flatten start out of range")
  }
  let target = Array::make(s + 1, 0)
  for i in 0..<s {
    target[i] = self.shape[i]
  }
  let mut tail = 1
  for i in s..<self.rank() {
    tail = tail * self.shape[i]
  }
  target[s] = tail
  self.reshape(target)
}

///|
fn permute_data(
  data : Array[Double],
  shape : Array[Int32],
  d0 : Int32,
  d1 : Int32,
) -> Array[Double] {
  let rank = shape.length()
  let out_shape = shape.copy()
  out_shape[d0] = shape[d1]
  out_shape[d1] = shape[d0]
  let in_strides = @core.contiguous_strides(shape)
  // 交换两轴不改变元素个数，所以答案就是 data 的长度——不必再算一遍形状乘积，
  // 而多算一遍本身就是 bug 的来源（形状乘积在 Int32 里会回绕）。
  let n = data.length()
  let out = Array::make(n, 0.0)
  // 秩 2 的换轴就是矩阵转置，走分块而不是逐元素的 div/mod：`nn.Linear` 的前向每调
  // 一次 `.t()` 就要转置一整张 `[out, in]` 权重，768x768 上朴素版 12.3 ms、去掉
  // div/mod 后 3.62 ms、分块后 1.77 ms（0.1.431 实测，见 `ops/matmul.mbt` 的
  // `transpose2d_into` 同一组数字）。分块版必须与逐元素版逐位相同——转置只搬元素。
  // 这里不能复用 `ops` 那一份：`ops` 依赖 `tensor`，反向调用会成环。
  if rank == 2 && d0 != d1 {
    let rows = shape[0]
    let cols = shape[1]
    let block : Int32 = 16
    let mut r0 = 0
    while r0 < rows {
      let r_end = if r0 + block < rows { r0 + block } else { rows }
      let mut c0 = 0
      while c0 < cols {
        let c_end = if c0 + block < cols { c0 + block } else { cols }
        let mut r = r0
        while r < r_end {
          let base = r * cols
          let mut c = c0
          // Bounds: `r < r_end <= rows`、`c < c_end <= cols` 把读锁在 `rows x cols`
          // 里；写下标是同一对坐标换位，落在 `cols x rows` 的目标块内。
          while c < c_end {
            out.unsafe_set(c * rows + r, data.unsafe_get(base + c))
            c = c + 1
          }
          r = r + 1
        }
        c0 = c_end
      }
      r0 = r_end
    }
    return out
  }
  // 0.1.460: the non-rank-2 fallback used to compute
  // `flat / out_strides[d] % out_shape[d]` for every axis of every element.
  // Here the swapped view's per-axis strides are `in_strides[swap(d)]`, and
  // the output is walked as a coordinate odometer: an inner step adds that
  // stride, a wrap rolls back `(dim - 1) * stride`.
  if n > 0 {
    if rank == 0 {
      for flat in 0..<n {
        out[flat] = data[0]
      }
    } else {
      let view_strides = Array::make(rank, 0)
      for d in 0..<rank {
        let dim = if d == d0 { d1 } else if d == d1 { d0 } else { d }
        view_strides[d] = in_strides[dim]
      }
      let coords = Array::make(rank, 0)
      let mut src = 0
      let mut flat = 0
      while flat < n {
        out[flat] = data[src]
        flat = flat + 1
        if flat < n {
          let mut d = rank - 1
          while d >= 0 {
            let dim = out_shape[d]
            let next = coords[d] + 1
            if next == dim {
              coords[d] = 0
              src = src - (dim - 1) * view_strides[d]
              d = d - 1
            } else {
              coords[d] = next
              src = src + view_strides[d]
              break
            }
          }
        }
      }
    }
  }
  out
}

///|
/// Swap two dimensions, materialising the permutation.
pub fn Tensor::transpose(
  self : Tensor,
  d0 : Int32,
  d1 : Int32,
) -> Tensor raise @core.TorchError {
  let a0 = resolve_axis(d0, self.rank())
  let a1 = resolve_axis(d1, self.rank())
  if a0 < 0 || a0 >= self.rank() || a1 < 0 || a1 >= self.rank() {
    raise @core.InvalidArgument("transpose dimension out of range")
  }
  let out_shape = self.shape.copy()
  out_shape[a0] = self.shape[a1]
  out_shape[a1] = self.shape[a0]
  let out = tracked_output(
    permute_data(self.data, self.shape, a0, a1),
    out_shape,
    self.dtype,
    self.device,
    [self],
    fn(g) { acc_grad(self, permute_data(g, out_shape, a0, a1)) },
  )
  out
}

///|
/// Matrix transpose for rank-2 tensors.
pub fn Tensor::t(self : Tensor) -> Tensor raise @core.TorchError {
  if self.rank() != 2 {
    raise @core.InvalidArgument("t() expects a rank-2 tensor")
  }
  self.transpose(0, 1)
}

///|
/// Insert a size-1 dimension at `dim`.
pub fn Tensor::unsqueeze(
  self : Tensor,
  dim : Int32,
) -> Tensor raise @core.TorchError {
  // The result has one more axis than the input, so the legal window is
  // `[-rank-1, rank]`: `-rank-1` and `0` both prepend.
  let d = resolve_axis(dim, self.rank() + 1)
  if d < 0 || d > self.rank() {
    raise @core.InvalidArgument("unsqueeze dimension out of range")
  }
  let out_shape = Array::make(self.rank() + 1, 1)
  for i in 0..<self.rank() {
    let src = if i < d { i } else { i + 1 }
    out_shape[src] = self.shape[i]
  }
  self.reshape(out_shape)
}

///|
/// Remove all size-1 dimensions.
pub fn Tensor::squeeze(self : Tensor) -> Tensor raise @core.TorchError {
  let dims = []
  for d in self.shape {
    if d != 1 {
      dims.push(d)
    }
  }
  self.reshape(dims)
}

///|
/// Concatenate tensors along dimension 0.
///
/// Every input must agree on dtype and device: the result takes both from the
/// first tensor, and copying an `f32` chunk into an `i32` result truncates it
/// silently (3.7 becomes 3) while still looking like a deliberate `i32` join.
///
/// The result is a new buffer on the autograd tape. Each chunk is a contiguous
/// run of rows, so the backward pass slices the incoming gradient at the same
/// offsets the forward pass wrote the data to.
pub fn cat(tensors : Array[Tensor]) -> Tensor raise @core.TorchError {
  if tensors.length() == 0 {
    raise @core.InvalidArgument("cat expects at least one tensor")
  }
  let first = tensors[0]
  let rank = first.rank()
  if rank == 0 {
    // A scalar has no axis to join along. Indexing `shape[0]` before this check
    // reads past the end of an empty shape array, which panics.
    raise @core.InvalidArgument("cat needs at least one axis")
  }
  // One chunk's rows are contiguous, so the offset of chunk `k` is
  // `trailing * (leading sizes before it)`. The trailing product is taken from
  // the shape rather than from `numel / shape[0]`: that division needs a
  // special case when `shape[0]` is 0, and the natural-looking `numel / 1`
  // gives 0, which collapses every later offset to 0 -- later chunks then
  // overwrite their predecessors and the tail stays zero.
  let mut trailing : Int64 = 1
  for d in 1..<rank {
    trailing = trailing * first.shape[d].to_int64()
  }
  let mut total : Int64 = 0
  for t in tensors {
    if t.rank() != rank {
      raise @core.ShapeMismatch("cat requires equal ranks")
    }
    if t.dtype != first.dtype {
      raise @core.DTypeMismatch("cat requires equal dtypes")
    }
    if t.device != first.device {
      raise @core.InvalidArgument("cat requires equal devices")
    }
    // Only dimension 0 may differ. Checking the rank alone is not enough: the
    // copy below walks each tensor's whole buffer, so a differing trailing
    // dimension would either run off the end of the destination or leave a
    // column of zeros behind while still returning a well-shaped tensor.
    let mut d = 1
    while d < rank {
      if t.shape[d] != first.shape[d] {
        raise @core.ShapeMismatch("cat requires equal trailing dimensions")
      }
      d = d + 1
    }
    total = total + t.shape[0].to_int64()
  }
  // S155: `total` was an `Int32` sum, so the joined first axis could wrap. Four
  // `[2^30, 0]` blocks (each `numel` 0, so nothing is actually allocated) sum to
  // `2^32`, which wraps to `0`: `numel_of([0, 0])` is 0 too, so the buffer size
  // agreed with the wrapped shape and `cat` returned an empty `[0, 0]` tensor
  // instead of refusing. `@core.numel` already refuses such a shape, but it is
  // only consulted on `out_shape` -- after the wrap has happened.
  if total > @core.numel_cap() {
    raise @core.InvalidArgument(
      "cat result needs \{total} rows in the first axis, above the \{@core.numel_cap()} limit",
    )
  }
  let out_shape = first.shape.copy()
  out_shape[0] = total.to_int()
  let chunk = trailing.to_int()
  let data = Array::make(numel_of(out_shape), 0.0)
  let offsets = Array::make(tensors.length(), 0)
  let mut offset = 0
  for i, t in tensors {
    offsets[i] = offset
    let mut j = 0
    while j < t.data.length() {
      data[offset + j] = t.data[j]
      j = j + 1
    }
    offset = offset + chunk * t.shape[0]
  }
  tracked_output(data, out_shape, first.dtype, first.device, tensors, fn(g) {
    for i, t in tensors {
      let len = chunk * t.shape[0]
      let slice = Array::make(len, 0.0)
      let mut j = 0
      while j < len {
        slice[j] = g[offsets[i] + j]
        j = j + 1
      }
      acc_grad(t, slice)
    }
  })
}
