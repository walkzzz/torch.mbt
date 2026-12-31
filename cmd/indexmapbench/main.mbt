///|
/// Recorded index-map benchmark (S305): the pre-0.1.460 routes of `stack`
/// (per-element `flat / out_stride % out_dim` forward and per-input backward
/// scans), `index_select` (per-axis divisions in the forward copy), `topk`'s
/// index gather (per-axis divisions) and rank != 2 `Tensor::transpose`
/// (division fallback) kept in this process as reference against 0.1.460's
/// coordinate-odometer walks.

///|
const ROUNDS : Int32 = 5

///|
const ITERS : Int32 = 20

///|
fn old_stack_index(
  flat : Int32,
  out_shape : Array[Int32],
  out_strides : Array[Int32],
  axis : Int32,
  inner_strides : Array[Int32],
) -> (Int32, Int32) {
  let mut slice = 0
  let mut inner = 0
  let mut pos = 0
  for k in 0..<out_shape.length() {
    let coord = flat / out_strides[k] % out_shape[k]
    if k == axis {
      slice = coord
    } else {
      inner = inner + coord * inner_strides[pos]
      pos = pos + 1
    }
  }
  (slice, inner)
}

///|
fn old_stack(
  tensors : Array[@tensor.Tensor],
  dim : Int32,
) -> @tensor.Tensor raise @core.TorchError {
  let count = tensors.length()
  let first = tensors[0]
  let rank = first.rank()
  let d = dim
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
  let n = @core.numel(out_shape)
  let out_strides = @core.contiguous_strides(out_shape)
  let inner_strides = first.strides
  let data = Array::make(n, 0.0)
  for flat in 0..<n {
    let (slice, inner) = old_stack_index(
      flat, out_shape, out_strides, d, inner_strides,
    )
    data[flat] = tensors[slice].data[inner]
  }
  @tensor.tracked_output(data, out_shape, first.dtype, first.device, tensors, fn(
    g,
  ) {
    for idx in 0..<count {
      let gt = Array::make(first.numel(), 0.0)
      for flat in 0..<n {
        let (slice, inner) = old_stack_index(
          flat, out_shape, out_strides, d, inner_strides,
        )
        if slice == idx {
          gt[inner] = g[flat]
        }
      }
      @tensor.acc_grad(tensors[idx], gt)
    }
  })
}

///|
fn old_index_select(
  t : @tensor.Tensor,
  dim : Int32,
  indices : Array[Int32],
) -> @tensor.Tensor raise @core.TorchError {
  let rank = t.rank()
  let m = indices.length()
  let out_shape = t.shape.copy()
  out_shape[dim] = m
  let n = @core.numel(out_shape)
  let out_strides = @core.contiguous_strides(out_shape)
  let in_strides = t.strides
  let data = Array::make(n, 0.0)
  let offsets = Array::make(n, 0)
  for flat in 0..<n {
    let mut src = 0
    for k in 0..<rank {
      let coord = flat / out_strides[k] % out_shape[k]
      if k == dim {
        let idx = indices[coord]
        src = src + idx * in_strides[k]
      } else {
        src = src + coord * in_strides[k]
      }
    }
    offsets[flat] = src
    data[flat] = t.data[src]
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
fn old_topk(
  t : @tensor.Tensor,
  k : Int32,
  dim : Int32,
  largest : Bool,
) -> Array[Int32] raise @core.TorchError {
  let rank = t.rank()
  let axis = dim
  let sorted = @ops.sort(t, dim=axis, descending=largest)
  ignore(@ops.narrow(sorted.values, axis, 0, k))
  let out_shape = t.shape.copy()
  out_shape[axis] = k
  let n = @core.numel(out_shape)
  let out_strides = @core.contiguous_strides(out_shape)
  let src_strides = @core.contiguous_strides(t.shape)
  let indices = Array::make(n, 0)
  for flat in 0..<n {
    let mut src_flat = 0
    for d in 0..<rank {
      let coord = flat / out_strides[d] % out_shape[d]
      src_flat = src_flat + coord * src_strides[d]
    }
    indices[flat] = sorted.indices[src_flat]
  }
  indices
}

///|
fn old_permute_data(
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
  let n = data.length()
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
fn old_transpose(
  t : @tensor.Tensor,
  d0 : Int32,
  d1 : Int32,
) -> @tensor.Tensor raise @core.TorchError {
  let out_shape = t.shape.copy()
  out_shape[d0] = t.shape[d1]
  out_shape[d1] = t.shape[d0]
  @tensor.tracked_output(
    old_permute_data(t.data, t.shape, d0, d1),
    out_shape,
    t.dtype,
    t.device,
    [t],
    fn(g) { @tensor.acc_grad(t, old_permute_data(g, out_shape, d0, d1)) },
  )
}

///|
fn best_ms(
  body : () -> Unit raise @core.TorchError,
) -> Double raise @core.TorchError {
  for _ in 0..<2 {
    body()
  }
  let mut best = 1.0e300
  for _ in 0..<ROUNDS {
    let start = @mbench.monotonic_clock_start()
    for _ in 0..<ITERS {
      body()
    }
    let ms = @mbench.monotonic_clock_end(start) / 1000.0 / ITERS.to_double()
    if ms < best {
      best = ms
    }
  }
  best
}

///|
fn data_tensor(
  shape : Array[Int32],
  seed : Int32,
) -> @tensor.Tensor raise @core.TorchError {
  let n = @core.numel(shape)
  @tensor.Tensor::from_data(
    Array::makei(n, i => (((i * seed + 13) % 37).to_double() - 18.0) * 0.0625),
    shape,
  )
}

///|
fn count_equal(old_data : Array[Double], new_data : Array[Double]) -> Int32 {
  if old_data.length() != new_data.length() {
    return 1
  }
  let mut mismatches = 0
  for i in 0..<old_data.length() {
    if old_data[i] != new_data[i] {
      mismatches = mismatches + 1
    }
  }
  mismatches
}

///|
fn measure_stack(
  name : String,
  values : Array[Array[Double]],
  shape : Array[Int32],
  dim : Int32,
) -> Unit raise @core.TorchError {
  let old_tensors : Array[@tensor.Tensor] = []
  let new_tensors : Array[@tensor.Tensor] = []
  for i in 0..<values.length() {
    old_tensors.push(@tensor.Tensor::from_data(values[i], shape))
    new_tensors.push(@tensor.Tensor::from_data(values[i], shape))
  }
  let old_out = old_stack(old_tensors, dim)
  let new_out = @ops.stack(new_tensors, dim~)
  let mismatches = count_equal(old_out.data, new_out.data)
  let old_ms = best_ms(fn() raise @core.TorchError {
    ignore(old_stack(old_tensors, dim))
  })
  let new_ms = best_ms(fn() raise @core.TorchError {
    ignore(@ops.stack(new_tensors, dim~))
  })
  println(
    "\{name}: old=\{old_ms} ms new=\{new_ms} ms speedup=\{old_ms / new_ms}x mismatches=\{mismatches}",
  )
}

///|
fn measure_stack_backward(
  name : String,
  values : Array[Array[Double]],
  shape : Array[Int32],
  dim : Int32,
) -> Unit raise @core.TorchError {
  let old_leaves : Array[@tensor.Tensor] = []
  let new_leaves : Array[@tensor.Tensor] = []
  for i in 0..<values.length() {
    old_leaves.push(
      @tensor.Tensor::from_data(values[i], shape, requires_grad=true),
    )
    new_leaves.push(
      @tensor.Tensor::from_data(values[i], shape, requires_grad=true),
    )
  }
  let fwd_old = old_stack(old_leaves, dim)
  let fwd_new = @ops.stack(new_leaves, dim~)
  let mismatches = count_equal(fwd_old.data, fwd_new.data)
  let seed_vals = Array::makei(fwd_old.numel(), i => {
    ((i * 43 + 7) % 29).to_double() * 0.125
  })
  let seed = @tensor.Tensor::from_data(seed_vals, fwd_old.shape)
  let old_ms = best_ms(fn() raise @core.TorchError {
    old_stack(old_leaves, dim).backward_with(seed)
  })
  let new_ms = best_ms(fn() raise @core.TorchError {
    @ops.stack(new_leaves, dim~).backward_with(seed)
  })
  println(
    "\{name}: old=\{old_ms} ms new=\{new_ms} ms speedup=\{old_ms / new_ms}x mismatches=\{mismatches}",
  )
}

///|
fn measure_index_select(
  name : String,
  t : @tensor.Tensor,
  dim : Int32,
  indices : Array[Int32],
) -> Unit raise @core.TorchError {
  let old_out = old_index_select(t, dim, indices)
  let new_out = @ops.index_select(t, dim, indices)
  let mismatches = count_equal(old_out.data, new_out.data)
  let old_ms = best_ms(fn() raise @core.TorchError {
    ignore(old_index_select(t, dim, indices))
  })
  let new_ms = best_ms(fn() raise @core.TorchError {
    ignore(@ops.index_select(t, dim, indices))
  })
  println(
    "\{name}: old=\{old_ms} ms new=\{new_ms} ms speedup=\{old_ms / new_ms}x mismatches=\{mismatches}",
  )
}

///|
fn measure_topk(
  name : String,
  t : @tensor.Tensor,
  k : Int32,
  dim : Int32,
) -> Unit raise @core.TorchError {
  let old_indices = old_topk(t, k, dim, true)
  let new_result = @ops.topk(t, k, dim~, largest=true)
  let mut mismatches = 0
  if old_indices.length() != new_result.indices.length() {
    mismatches = 1
  } else {
    for i in 0..<old_indices.length() {
      if old_indices[i] != new_result.indices[i] {
        mismatches = mismatches + 1
      }
    }
  }
  let old_ms = best_ms(fn() raise @core.TorchError {
    ignore(old_topk(t, k, dim, true))
  })
  let new_ms = best_ms(fn() raise @core.TorchError {
    ignore(@ops.topk(t, k, dim~, largest=true))
  })
  println(
    "\{name}: old=\{old_ms} ms new=\{new_ms} ms speedup=\{old_ms / new_ms}x mismatches=\{mismatches}",
  )
}

///|
fn measure_transpose(
  name : String,
  t : @tensor.Tensor,
  d0 : Int32,
  d1 : Int32,
) -> Unit raise @core.TorchError {
  let old_out = old_transpose(t, d0, d1)
  let new_out = t.transpose(d0, d1)
  let mismatches = count_equal(old_out.data, new_out.data)
  let old_ms = best_ms(fn() raise @core.TorchError {
    ignore(old_transpose(t, d0, d1))
  })
  let new_ms = best_ms(fn() raise @core.TorchError {
    ignore(t.transpose(d0, d1))
  })
  println(
    "\{name}: old=\{old_ms} ms new=\{new_ms} ms speedup=\{old_ms / new_ms}x mismatches=\{mismatches}",
  )
}

///|
fn stack_values(
  count : Int32,
  shape : Array[Int32],
  seed : Int32,
) -> Array[Array[Double]] raise @core.TorchError {
  let n = @core.numel(shape)
  let out : Array[Array[Double]] = []
  for c in 0..<count {
    out.push(
      Array::makei(n, i => {
        (((i * (seed + c) + 7) % 31).to_double() - 15.0) * 0.0625
      }),
    )
  }
  out
}

///|
fn run() -> Unit raise @core.TorchError {
  println(
    "recorded index-map A/B (native release, best of \{ROUNDS}, \{ITERS} iterations per round)",
  )
  // stack forward / forward+backward
  let sv1 = stack_values(8, [64, 128], 3)
  measure_stack("stack 8x[64,128] dim0 fwd", sv1, [64, 128], 0)
  measure_stack_backward("stack 8x[64,128] dim0 fwd+bwd", sv1, [64, 128], 0)
  let sv2 = stack_values(4, [32, 64, 48], 5)
  measure_stack("stack 4x[32,64,48] dim1 fwd", sv2, [32, 64, 48], 1)
  measure_stack_backward(
    "stack 4x[32,64,48] dim1 fwd+bwd",
    sv2,
    [32, 64, 48],
    1,
  )
  // index_select
  let a = data_tensor([512, 768], 3)
  let idx_rows = Array::makei(256, i => (i * 37 + 11) % 512)
  measure_index_select("index_select [512,768] dim0 m=256", a, 0, idx_rows)
  let idx_cols = Array::makei(384, i => (i * 73 + 5) % 768)
  measure_index_select("index_select [512,768] dim1 m=384", a, 1, idx_cols)
  let b = data_tensor([64, 128, 96], 5)
  let idx_mid = Array::makei(64, i => (i * 29 + 3) % 128)
  measure_index_select("index_select [64,128,96] dim1 m=64", b, 1, idx_mid)
  // topk
  measure_topk("topk [64,512] k=8 dim1", data_tensor([64, 512], 3), 8, 1)
  measure_topk("topk [32,64,96] k=16 dim2", b, 16, 2)
  measure_topk("topk [512,768] k=4 dim0", a, 4, 0)
  // transpose (rank != 2 fallback)
  measure_transpose("transpose [64,128,96] (0,2)", b, 0, 2)
  let q = data_tensor([16, 32, 24, 12], 7)
  measure_transpose("transpose [16,32,24,12] (1,3)", q, 1, 3)
  let p5 = data_tensor([8, 8, 8, 8, 8], 3)
  measure_transpose("transpose [8,8,8,8,8] (0,4)", p5, 0, 4)
}

///|
fn main {
  run() catch {
    e => println("indexmapbench failed: \{e.to_str()}")
  }
}
