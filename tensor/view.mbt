///|
fn numel_of(shape : Array[Int32]) -> Int32 {
  let mut n = 1
  for d in shape {
    n = n * d
  }
  n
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
  let out_strides = @core.contiguous_strides(out_shape)
  let in_strides = @core.contiguous_strides(shape)
  let n = numel_of(shape)
  let out = Array::make(n, 0.0)
  let mut flat = 0
  while flat < n {
    let mut src = 0
    let mut d = 0
    while d < rank {
      let dim = if d == d0 { d1 } else if d == d1 { d0 } else { d }
      let coord = flat / out_strides[d] % out_shape[d]
      src = src + coord * in_strides[dim]
      d = d + 1
    }
    out[flat] = data[src]
    flat = flat + 1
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
pub fn cat(tensors : Array[Tensor]) -> Tensor raise @core.TorchError {
  if tensors.length() == 0 {
    raise @core.InvalidArgument("cat expects at least one tensor")
  }
  let first = tensors[0]
  let mut total = 0
  for t in tensors {
    if t.rank() != first.rank() {
      raise @core.ShapeMismatch("cat requires equal ranks")
    }
    // Only dimension 0 may differ. Checking the rank alone is not enough: the
    // copy below walks each tensor's whole buffer, so a differing trailing
    // dimension would either run off the end of the destination or leave a
    // column of zeros behind while still returning a well-shaped tensor.
    let mut d = 1
    while d < first.rank() {
      if t.shape[d] != first.shape[d] {
        raise @core.ShapeMismatch("cat requires equal trailing dimensions")
      }
      d = d + 1
    }
    total = total + t.shape[0]
  }
  let out_shape = first.shape.copy()
  out_shape[0] = total
  let mut offset = 0
  let chunk = first.numel() /
    (if first.shape[0] == 0 { 1 } else { first.shape[0] })
  let data = Array::make(numel_of(out_shape), 0.0)
  for t in tensors {
    let mut i = 0
    while i < t.data.length() {
      data[offset + i] = t.data[i]
      i = i + 1
    }
    offset = offset + chunk * t.shape[0]
  }
  Tensor::from_data(data, out_shape, dtype=first.dtype, device=first.device)
}
