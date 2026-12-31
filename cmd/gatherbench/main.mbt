///|
/// Recorded gather benchmark (S309): the pre-0.1.464 non-last-axis route
/// (every element recomputes `flat / out_strides[k] % out_shape[k]` for each
/// of the `rank` axes, with the index validation inline) kept in this process
/// as reference against 0.1.464's full-rank coordinate odometer, which keeps
/// the same ascending flat scan and the same refusal wording.

///|
const ROUNDS : Int32 = 5

///|
const ITERS : Int32 = 20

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
  t : @tensor.Tensor,
  dim : Int32,
  indices : @tensor.Tensor,
) -> Unit raise @core.TorchError {
  let old_out = old_gather(t, dim, indices)
  let new_out = @ops.gather(t, dim, indices)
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
    fn() raise @core.TorchError { ignore(old_gather(t, dim, indices)) },
    ROUNDS,
    ITERS,
  )
  let new_ms = best_ms(
    fn() raise @core.TorchError { ignore(@ops.gather(t, dim, indices)) },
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
    "recorded gather non-last-axis A/B (native release, best of \{ROUNDS}, \{ITERS} iterations per round)",
  )
  let x2 = @tensor.Tensor::from_data(data_vals([512, 768], 7), [512, 768])
  measure("gather [512,768] dim0", x2, 0, index_tensor([512, 768], 512, 7))
  measure(
    "gather [512,768] dim0 idx[256,384]",
    x2,
    0,
    index_tensor([256, 384], 512, 5),
  )
  let x2b = @tensor.Tensor::from_data(data_vals([1024, 1024], 11), [1024, 1024])
  measure(
    "gather [1024,1024] dim0",
    x2b,
    0,
    index_tensor([1024, 1024], 1024, 13),
  )
  let x3 = @tensor.Tensor::from_data(data_vals([64, 128, 96], 5), [64, 128, 96])
  measure("gather [64,128,96] dim0", x3, 0, index_tensor([64, 128, 96], 64, 3))
  measure(
    "gather [64,128,96] dim1",
    x3,
    1,
    index_tensor([64, 128, 96], 128, 11),
  )
  let x4 = @tensor.Tensor::from_data(data_vals([32, 64, 128, 96], 3), [
    32, 64, 128, 96,
  ])
  measure(
    "gather [32,64,128,96] dim1",
    x4,
    1,
    index_tensor([32, 64, 128, 96], 64, 7),
  )
  measure(
    "gather [32,64,128,96] dim2",
    x4,
    2,
    index_tensor([32, 64, 128, 96], 128, 9),
  )
  let x4b = @tensor.Tensor::from_data(data_vals([16, 32, 32, 16], 13), [
    16, 32, 32, 16,
  ])
  measure(
    "gather [16,32,32,16] dim0",
    x4b,
    0,
    index_tensor([16, 32, 32, 16], 16, 5),
  )
  let x5 = @tensor.Tensor::from_data(data_vals([8, 8, 8, 8, 8], 17), [
    8, 8, 8, 8, 8,
  ])
  measure("gather [8,8,8,8,8] dim2", x5, 2, index_tensor([8, 8, 8, 8, 8], 8, 3))
}

///|
fn main {
  run() catch {
    e => println("gatherbench failed: \{e.to_str()}")
  }
}
