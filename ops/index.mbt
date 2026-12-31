///|
/// Elementwise clamp into `[min, max]`, following `torch.clamp` with scalar
/// bounds. Values outside the range saturate, and the backward pass zeroes the
/// gradient there because the output no longer depends on the input.
pub fn clamp(
  t : @tensor.Tensor,
  min~ : Double,
  max~ : Double,
) -> @tensor.Tensor raise @core.TorchError {
  if min > max {
    raise @core.InvalidArgument("clamp requires min <= max")
  }
  unary_op(t, fn(x) { if x < min { min } else if x > max { max } else { x } }, fn(
    x,
    _,
  ) {
    if x > min && x < max {
      1.0
    } else {
      0.0
    }
  })
}

///|
/// Permute dimensions (`torch.permute`). `dims` must name every axis exactly
/// once and may use negative indices.
///
/// The result is materialised: `strides` stays metadata, so the caller never
/// has to worry about a non-contiguous buffer reaching a kernel.
pub fn permute(
  t : @tensor.Tensor,
  dims : Array[Int32],
) -> @tensor.Tensor raise @core.TorchError {
  let rank = t.rank()
  if dims.length() != rank {
    raise @core.InvalidArgument(
      "permute expects \{rank} indices, got \{dims.length()}",
    )
  }
  let order = Array::make(rank, 0)
  let seen = Array::make(rank, false)
  for i, d in dims {
    let r = resolve_dim(d, rank)
    if seen[r] {
      raise @core.InvalidArgument("permute indices must be unique")
    }
    seen[r] = true
    order[i] = r
  }
  let out_shape = Array::make(rank, 0)
  for i in 0..<rank {
    out_shape[i] = t.shape[order[i]]
  }
  let in_strides = t.strides
  let n = t.numel()
  let xdata = t.data
  // 0.1.457: one odometer offset table (`strided_offsets`) replaces the
  // `flat / out_stride % out_dim` coordinate loop that both the forward copy
  // and the backward scatter ran per element and per axis.
  let view_strides = Array::make(rank, 0)
  for d in 0..<rank {
    view_strides[d] = in_strides[order[d]]
  }
  let offsets = strided_offsets(out_shape, view_strides)
  let data = Array::make(n, 0.0)
  for flat in 0..<n {
    data[flat] = xdata[offsets[flat]]
  }
  @tensor.tracked_output(data, out_shape, t.dtype, t.device, [t], fn(g) {
    let gt = Array::make(n, 0.0)
    for flat in 0..<n {
      // A permutation is a bijection, so plain assignment cannot drop a value.
      gt[offsets[flat]] = g[flat]
    }
    @tensor.acc_grad(t, gt)
  })
}

///|
/// Contiguous slice of `length` elements along `dim`, starting at `start`
/// (`torch.narrow`). The gradient is the upstream slice scattered back into a
/// zero tensor, so untouched positions receive exactly 0.
pub fn narrow(
  t : @tensor.Tensor,
  dim : Int32,
  start : Int32,
  length : Int32,
) -> @tensor.Tensor raise @core.TorchError {
  let d = resolve_dim(dim, t.rank())
  let dim_size = t.shape[d]
  if length < 0 {
    raise @core.InvalidArgument("narrow length must be non-negative")
  }
  // S209: 上界原本是 `start + length` 的 `Int32` 加法。`start = 2^31 - 1`、`length = 1`
  // 时它是 `2^31`，回绕成 `-2^31`，`> dim_size` 为假，判据通过；随后 `xdata[src + start * dim_stride]`
  // 是越界读，`PanicError` 打死进程——调用方的 `try` 救不了，因为那不是 `TorchError`。
  // 形状推断那侧抄的是同一句，两边一起放行，所以这里修完必须同步 `ir/shape_infer.mbt`。
  let end = start.to_int64() + length.to_int64()
  if start < 0 || end > dim_size.to_int64() {
    raise @core.InvalidArgument(
      "narrow [\{start}, \{end}) out of range for size \{dim_size}",
    )
  }
  let out_shape = t.shape.copy()
  out_shape[d] = length
  let n = numel_of(out_shape)
  let in_strides = t.strides
  let dim_stride = in_strides[d]
  let base = start * dim_stride
  let xdata = t.data
  // 0.1.457: the crop is a pure strided copy — the odometer offset table
  // (`strided_offsets`) plus the constant `start` base replaces the per-element
  // and per-axis `flat / out_stride % out_dim` loop in both directions.
  let offsets = strided_offsets(out_shape, in_strides)
  let data = Array::make(n, 0.0)
  for flat in 0..<n {
    data[flat] = xdata[offsets[flat] + base]
  }
  @tensor.tracked_output(data, out_shape, t.dtype, t.device, [t], fn(g) {
    let gt = Array::make(t.numel(), 0.0)
    for flat in 0..<n {
      gt[offsets[flat] + base] = g[flat]
    }
    @tensor.acc_grad(t, gt)
  })
}

///|
/// Join equally shaped tensors along a new axis `dim` (`torch.stack`).
pub fn stack(
  tensors : Array[@tensor.Tensor],
  dim~ : Int32 = 0,
) -> @tensor.Tensor raise @core.TorchError {
  let count = tensors.length()
  if count == 0 {
    raise @core.InvalidArgument("stack expects at least one tensor")
  }
  let first = tensors[0]
  let rank = first.rank()
  let d = resolve_dim(dim, rank + 1)
  for i, t in tensors {
    if t.rank() != rank {
      raise @core.ShapeMismatch("stack requires equal ranks")
    }
    if t.shape != first.shape {
      raise @core.ShapeMismatch(
        "stack input \{i} has shape \{@core.shape_to_str(t.shape)}, expected \{@core.shape_to_str(first.shape)}",
      )
    }
    if t.dtype != first.dtype {
      raise @core.DTypeMismatch("stack requires equal dtypes")
    }
  }
  let out_shape = Array::make(rank + 1, 0)
  let mut pos = 0
  for k in 0..<(rank + 1) {
    if k == d {
      out_shape[k] = count
    } else {
      out_shape[k] = first.shape[pos]
      pos = pos + 1
    }
  }
  let n = numel_of(out_shape)
  let inner_strides = first.strides
  // 0.1.460: `stack` used to call `stack_index` per output element in both the
  // forward copy and every one of the `count` backward passes, each call
  // running `flat / out_strides[k] % out_shape[k]` per axis (divisions, and
  // `count` full scans of `g` in the backward pass). The output is now walked
  // as one coordinate odometer: the axis at `d` contributes 0 to the source
  // offset and only selects the input tensor, every other axis steps the inner
  // offset by its input stride; the backward pass scatters into one gradient
  // buffer per input in a single pass.
  let axis_stride = Array::make(rank + 1, 0)
  let mut sp = 0
  for k in 0..<(rank + 1) {
    if k == d {
      axis_stride[k] = 0
    } else {
      axis_stride[k] = inner_strides[sp]
      sp = sp + 1
    }
  }
  let data = Array::make(n, 0.0)
  if n > 0 {
    let coords = Array::make(rank + 1, 0)
    let mut inner = 0
    let mut flat = 0
    while flat < n {
      data[flat] = tensors[coords[d]].data[inner]
      flat = flat + 1
      if flat < n {
        let mut k = rank
        while k >= 0 {
          let dim = out_shape[k]
          let next = coords[k] + 1
          if next == dim {
            coords[k] = 0
            inner = inner - (dim - 1) * axis_stride[k]
            k = k - 1
          } else {
            coords[k] = next
            inner = inner + axis_stride[k]
            break
          }
        }
      }
    }
  }
  @tensor.tracked_output(data, out_shape, first.dtype, first.device, tensors, fn(
    g,
  ) {
    let grads = Array::makei(count, _ => Array::make(first.numel(), 0.0))
    if n > 0 {
      let coords = Array::make(rank + 1, 0)
      let mut inner = 0
      let mut flat = 0
      while flat < n {
        grads[coords[d]][inner] = g[flat]
        flat = flat + 1
        if flat < n {
          let mut k = rank
          while k >= 0 {
            let dim = out_shape[k]
            let next = coords[k] + 1
            if next == dim {
              coords[k] = 0
              inner = inner - (dim - 1) * axis_stride[k]
              k = k - 1
            } else {
              coords[k] = next
              inner = inner + axis_stride[k]
              break
            }
          }
        }
      }
    }
    for idx in 0..<count {
      @tensor.acc_grad(tensors[idx], grads[idx])
    }
  })
}

///|
/// Copies `count` contiguous doubles from `src[src_off..]` into `dst[dst_off..]`.
/// The caller guarantees both ranges lie inside the arrays; this is the inner
/// loop of `concat`'s block copy.
fn concat_copy_block(
  src : Array[Double],
  src_off : Int32,
  dst : Array[Double],
  dst_off : Int32,
  count : Int32,
) -> Unit {
  let mut i = 0
  while i + 4 <= count {
    dst.unsafe_set(dst_off + i, src.unsafe_get(src_off + i))
    dst.unsafe_set(dst_off + i + 1, src.unsafe_get(src_off + i + 1))
    dst.unsafe_set(dst_off + i + 2, src.unsafe_get(src_off + i + 2))
    dst.unsafe_set(dst_off + i + 3, src.unsafe_get(src_off + i + 3))
    i = i + 4
  }
  while i < count {
    dst.unsafe_set(dst_off + i, src.unsafe_get(src_off + i))
    i = i + 1
  }
}

///|
/// Concatenate two tensors along an existing axis (`torch.cat`). Every other
/// axis must match; the backward pass slices the upstream gradient back into the
/// two input shapes.
pub fn concat(
  a : @tensor.Tensor,
  b : @tensor.Tensor,
  dim~ : Int32 = 0,
) -> @tensor.Tensor raise @core.TorchError {
  let rank = a.rank()
  if b.rank() != rank {
    raise @core.ShapeMismatch(
      "concat requires equal ranks, got \{rank} and \{b.rank()}",
    )
  }
  let d = resolve_dim(dim, rank)
  for k in 0..<rank {
    if k != d && a.shape[k] != b.shape[k] {
      raise @core.ShapeMismatch(
        "concat axis \{k} differs: \{a.shape[k]} vs \{b.shape[k]}",
      )
    }
  }
  if a.dtype != b.dtype {
    raise @core.DTypeMismatch("concat requires equal dtypes")
  }
  let out_shape = a.shape.copy()
  // S157: 这一行原来是 `a.shape[d] + b.shape[d]`，`Int32` 加法。两块各 `2^30` 行的
  // 空张量（`numel` 为 0，不占内存）拼起来是 `2^31`，回绕成 `-2^31`，下游
  // `@core.numel` 报的是 `negative dimension in shape` —— 用户看到的是「负维度」，
  // 真相是「首轴装不下」，排查直接被带到错的方向。`cat` 在 0.1.311 修的是同一族，
  // 但那是 `view.mbt` 的另一份实现，这条没跟着改。
  let grown = a.shape[d].to_int64() + b.shape[d].to_int64()
  if grown > @core.numel_cap() {
    raise @core.InvalidArgument(
      "concat result needs \{grown} elements on axis \{d}, above the \{@core.numel_cap()} limit",
    )
  }
  out_shape[d] = grown.to_int()
  let n = numel_of(out_shape)
  let cut = a.shape[d]
  let tail = b.shape[d]
  let outer = numel_of(a.shape[0:d].to_owned())
  let inner = numel_of(a.shape[d + 1:rank].to_owned())
  let a_block = cut * inner
  let b_block = tail * inner
  let out_block = a_block + b_block
  let a_data = a.data
  let b_data = b.data
  let data = Array::make(n, 0.0)
  for o in 0..<outer {
    let dst = o * out_block
    concat_copy_block(a_data, o * a_block, data, dst, a_block)
    concat_copy_block(b_data, o * b_block, data, dst + a_block, b_block)
  }
  @tensor.tracked_output(data, out_shape, a.dtype, a.device, [a, b], fn(g) {
    let ga = Array::make(a.numel(), 0.0)
    let gb = Array::make(b.numel(), 0.0)
    for o in 0..<outer {
      let src = o * out_block
      concat_copy_block(g, src, ga, o * a_block, a_block)
      concat_copy_block(g, src + a_block, gb, o * b_block, b_block)
    }
    @tensor.acc_grad(a, ga)
    @tensor.acc_grad(b, gb)
  })
}
