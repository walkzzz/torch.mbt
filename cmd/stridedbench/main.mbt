///|
/// Recorded strided-offset benchmark (S302): the pre-0.1.457 route — every
/// source offset recomputed as `flat / out_stride % out_dim` for each axis of
/// each element, in the forward copy and again in the backward scatter — kept
/// in this process as reference against 0.1.457's odometer table
/// (`ops/util.mbt::strided_offsets`) in `permute`, `narrow`, `gather` and
/// `take_rows`.

///|
const ROUNDS : Int32 = 5

///|
const ITERS : Int32 = 20

///|
fn old_permute(
  t : @tensor.Tensor,
  dims : Array[Int32],
) -> @tensor.Tensor raise @core.TorchError {
  let rank = t.rank()
  let order = Array::make(rank, 0)
  for i, d in dims {
    order[i] = if d < 0 { d + rank } else { d }
  }
  let out_shape = Array::make(rank, 0)
  for i in 0..<rank {
    out_shape[i] = t.shape[order[i]]
  }
  let n = t.numel()
  let out_strides = @core.contiguous_strides(out_shape)
  let in_strides = t.strides
  let data = Array::make(n, 0.0)
  for flat in 0..<n {
    let mut src = 0
    for d in 0..<rank {
      let coord = flat / out_strides[d] % out_shape[d]
      src = src + coord * in_strides[order[d]]
    }
    data[flat] = t.data[src]
  }
  @tensor.tracked_output(data, out_shape, t.dtype, t.device, [t], fn(g) {
    let gt = Array::make(n, 0.0)
    for flat in 0..<n {
      let mut src = 0
      for d in 0..<rank {
        let coord = flat / out_strides[d] % out_shape[d]
        src = src + coord * in_strides[order[d]]
      }
      gt[src] = g[flat]
    }
    @tensor.acc_grad(t, gt)
  })
}

///|
fn old_narrow(
  t : @tensor.Tensor,
  dim : Int32,
  start : Int32,
  length : Int32,
) -> @tensor.Tensor raise @core.TorchError {
  let rank = t.rank()
  let d = if dim < 0 { dim + rank } else { dim }
  let out_shape = t.shape.copy()
  out_shape[d] = length
  let n = @core.numel(out_shape)
  let in_strides = t.strides
  let out_strides = @core.contiguous_strides(out_shape)
  let dim_stride = in_strides[d]
  let data = Array::make(n, 0.0)
  for flat in 0..<n {
    let mut src = 0
    for k in 0..<rank {
      let coord = flat / out_strides[k] % out_shape[k]
      src = src + coord * in_strides[k]
    }
    data[flat] = t.data[src + start * dim_stride]
  }
  @tensor.tracked_output(data, out_shape, t.dtype, t.device, [t], fn(g) {
    let gt = Array::make(t.numel(), 0.0)
    for flat in 0..<n {
      let mut src = 0
      for k in 0..<rank {
        let coord = flat / out_strides[k] % out_shape[k]
        src = src + coord * in_strides[k]
      }
      gt[src + start * dim_stride] = g[flat]
    }
    @tensor.acc_grad(t, gt)
  })
}

///|
fn old_gather(
  t : @tensor.Tensor,
  dim : Int32,
  indices : @tensor.Tensor,
) -> @tensor.Tensor raise @core.TorchError {
  let rank = t.rank()
  let d = if dim < 0 { dim + rank } else { dim }
  let out_shape = indices.shape.copy()
  let n = @core.numel(out_shape)
  let out_strides = @core.contiguous_strides(out_shape)
  let in_strides = t.strides
  let selector = indices.data
  let limit = t.shape[d]
  let offsets = Array::make(n, 0)
  let data = Array::make(n, 0.0)
  // Same per-element validation the pre-0.1.457 `gather` ran inline, so the A/B
  // compares the coordinate arithmetic and not a check-free straw man.
  for flat in 0..<n {
    let mut src = 0
    let mut picked = 0
    for k in 0..<rank {
      let coord = flat / out_strides[k] % out_shape[k]
      if k == d {
        let raw = selector[flat]
        if raw != raw.floor() {
          raise @core.InvalidArgument("gather index \{raw} is not an integer")
        }
        if raw < 0.0 || raw >= limit.to_double() {
          raise @core.IndexOutOfBounds(
            "gather index \{raw} outside [0, \{limit}) on axis \{d}",
          )
        }
        picked = raw.to_int()
      } else {
        src = src + coord * in_strides[k]
      }
    }
    offsets[flat] = src + picked * in_strides[d]
    data[flat] = t.data[offsets[flat]]
  }
  @tensor.tracked_output(data, out_shape, t.dtype, t.device, [t], fn(g) {
    let gt = Array::make(t.numel(), 0.0)
    for flat in 0..<n {
      gt[offsets[flat]] = gt[offsets[flat]] + g[flat]
    }
    @tensor.acc_grad(t, gt)
  })
}

///|
fn old_take_rows(
  t : @tensor.Tensor,
  indices : Array[Int32],
) -> @tensor.Tensor raise @core.TorchError {
  let rank = t.rank()
  let rows = t.shape[0]
  let out_shape : Array[Int32] = [indices.length()]
  for k in 1..<rank {
    out_shape.push(t.shape[k])
  }
  let row_size = if rows == 0 { 0 } else { t.numel() / rows }
  let tail_strides = @core.contiguous_strides(out_shape)
  let in_strides = t.strides
  let n = indices.length() * row_size
  let offsets = Array::make(n, 0)
  let data = Array::make(n, 0.0)
  for r in 0..<indices.length() {
    let row = indices[r]
    for j in 0..<row_size {
      let mut src = row * in_strides[0]
      let mut rest = j
      for k in 1..<rank {
        let stride = tail_strides[k]
        let coord = rest / stride
        rest = rest % stride
        src = src + coord * in_strides[k]
      }
      offsets[r * row_size + j] = src
      data[r * row_size + j] = t.data[src]
    }
  }
  @tensor.tracked_output(data, out_shape, t.dtype, t.device, [t], fn(g) {
    let gt = Array::make(t.numel(), 0.0)
    for flat in 0..<n {
      gt[offsets[flat]] = gt[offsets[flat]] + g[flat]
    }
    @tensor.acc_grad(t, gt)
  })
}

///|
fn best_ms(
  body : () -> Unit raise @core.TorchError,
  rounds : Int32,
  iters : Int32,
) -> Double raise @core.TorchError {
  for _ in 0..<2 {
    body()
  }
  let mut best = 1.0e300
  for _ in 0..<rounds {
    let start = @mbench.monotonic_clock_start()
    for _ in 0..<iters {
      body()
    }
    let ms = @mbench.monotonic_clock_end(start) / 1000.0 / iters.to_double()
    if ms < best {
      best = ms
    }
  }
  best
}

///|
fn data_vals(
  shape : Array[Int32],
  seed : Int32,
) -> Array[Double] raise @core.TorchError {
  let n = @core.numel(shape)
  Array::makei(n, i => ((i * seed % 31).to_double() - 15.0) * 0.0625)
}

///|
fn index_tensor(
  shape : Array[Int32],
  limit : Int32,
  seed : Int32,
) -> @tensor.Tensor raise @core.TorchError {
  let n = @core.numel(shape)
  @tensor.Tensor::from_data(
    Array::makei(n, i => ((i * seed + 3) % limit).to_double()),
    shape,
  )
}

///|
fn measure(
  label : String,
  old_fn : () -> @tensor.Tensor raise @core.TorchError,
  new_fn : () -> @tensor.Tensor raise @core.TorchError,
) -> Unit raise @core.TorchError {
  let old_out = old_fn()
  let new_out = new_fn()
  let mut mismatches = 0
  if old_out.numel() != new_out.numel() {
    mismatches = 1
  } else {
    for i in 0..<old_out.numel() {
      if old_out.data[i] != new_out.data[i] {
        mismatches = mismatches + 1
      }
    }
  }
  let old_ms = best_ms(
    fn() raise @core.TorchError { ignore(old_fn()) },
    ROUNDS,
    ITERS,
  )
  let new_ms = best_ms(
    fn() raise @core.TorchError { ignore(new_fn()) },
    ROUNDS,
    ITERS,
  )
  println(
    "\{label}: old=\{old_ms} ms new=\{new_ms} ms speedup=\{old_ms / new_ms}x mismatches=\{mismatches}",
  )
}

///|
fn run() -> Unit raise @core.TorchError {
  println(
    "recorded strided-offset A/B (native release, best of \{ROUNDS}, \{ITERS} iterations per round)",
  )
  // permute: 2-D transpose and a rank-3 axis reorder
  let x2 = @tensor.Tensor::from_data(data_vals([512, 768], 7), [512, 768])
  measure(
    "permute [512,768] swap",
    fn() raise @core.TorchError { old_permute(x2, [1, 0]) },
    fn() raise @core.TorchError { @ops.permute(x2, [1, 0]) },
  )
  let x3 = @tensor.Tensor::from_data(data_vals([64, 128, 96], 5), [64, 128, 96])
  measure(
    "permute [64,128,96] (2,0,1)",
    fn() raise @core.TorchError { old_permute(x3, [2, 0, 1]) },
    fn() raise @core.TorchError { @ops.permute(x3, [2, 0, 1]) },
  )
  // narrow: a column band of a matrix and a middle band of a rank-3 tensor
  measure(
    "narrow [512,768] dim1 start=64 len=512",
    fn() raise @core.TorchError { old_narrow(x2, 1, 64, 512) },
    fn() raise @core.TorchError { @ops.narrow(x2, 1, 64, 512) },
  )
  measure(
    "narrow [64,128,96] dim1 start=16 len=80",
    fn() raise @core.TorchError { old_narrow(x3, 1, 16, 80) },
    fn() raise @core.TorchError { @ops.narrow(x3, 1, 16, 80) },
  )
  // gather: along the row axis and along the column axis, same-shape indices
  let gi_row = index_tensor([512, 768], 768, 5)
  measure(
    "gather [512,768] dim1",
    fn() raise @core.TorchError { old_gather(x2, 1, gi_row) },
    fn() raise @core.TorchError { @ops.gather(x2, 1, gi_row) },
  )
  let gi_col = index_tensor([512, 768], 512, 7)
  measure(
    "gather [512,768] dim0",
    fn() raise @core.TorchError { old_gather(x2, 0, gi_col) },
    fn() raise @core.TorchError { @ops.gather(x2, 0, gi_col) },
  )
  let gi3 = index_tensor([64, 128, 96], 96, 11)
  measure(
    "gather [64,128,96] dim2",
    fn() raise @core.TorchError { old_gather(x3, 2, gi3) },
    fn() raise @core.TorchError { @ops.gather(x3, 2, gi3) },
  )
  // take_rows: a mini-batch of 512 rows out of 2048, and 32 rows of a rank-3 table
  let xt = @tensor.Tensor::from_data(data_vals([2048, 256], 7), [2048, 256])
  let rows : Array[Int32] = Array::makei(512, i => (i * 37 + 11) % 2048)
  measure(
    "take_rows [2048,256] rows=512",
    fn() raise @core.TorchError { old_take_rows(xt, rows) },
    fn() raise @core.TorchError { @ops.take_rows(xt, rows) },
  )
  let rows3 : Array[Int32] = Array::makei(32, i => (i * 13 + 5) % 64)
  measure(
    "take_rows [64,128,96] rows=32",
    fn() raise @core.TorchError { old_take_rows(x3, rows3) },
    fn() raise @core.TorchError { @ops.take_rows(x3, rows3) },
  )
}

///|
fn main {
  run() catch {
    e => println("stridedbench failed: \{e.to_str()}")
  }
}
