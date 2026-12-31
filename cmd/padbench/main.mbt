///|
/// Recorded pad benchmark (S304): the pre-0.1.459 route — every output element
/// recomputes `flat / out_stride % out_dim` for each axis, in the forward copy
/// and again in the backward scatter — kept in this process as reference
/// against 0.1.459's row walk (outer-axis odometer over the row's source base
/// and out-of-range count, then prefix fill / inner copy / suffix fill).

///|
const ROUNDS : Int32 = 5

///|
const ITERS : Int32 = 20

///|
fn old_pad(
  t : @tensor.Tensor,
  pads : Array[Int32],
  value : Double,
) -> @tensor.Tensor raise @core.TorchError {
  let rank = t.rank()
  let out_shape = t.shape.copy()
  let mut axis = rank - 1
  let mut i = 0
  while i < pads.length() {
    out_shape[axis] = out_shape[axis] + pads[i] + pads[i + 1]
    axis = axis - 1
    i = i + 2
  }
  let in_strides = t.strides
  let out_strides = @core.contiguous_strides(out_shape)
  let n = @core.numel(out_shape)
  let xdata = t.data
  let data = Array::make(n, 0.0)
  let left = Array::make(rank, 0)
  let padded = Array::make(rank, false)
  let mut axis2 = rank - 1
  let mut j = 0
  while j < pads.length() {
    left[axis2] = pads[j]
    padded[axis2] = true
    axis2 = axis2 - 1
    j = j + 2
  }
  for flat in 0..<n {
    let mut src = 0
    let mut inside = true
    for k in 0..<rank {
      let coord = flat / out_strides[k] % out_shape[k]
      if padded[k] {
        let c = coord - left[k]
        if c < 0 || c >= t.shape[k] {
          inside = false
        } else {
          src = src + c * in_strides[k]
        }
      } else {
        src = src + coord * in_strides[k]
      }
    }
    data[flat] = if inside { xdata[src] } else { value }
  }
  @tensor.tracked_output(data, out_shape, t.dtype, t.device, [t], fn(g) {
    let gt = Array::make(t.numel(), 0.0)
    for flat in 0..<n {
      let mut src = 0
      let mut inside = true
      for k in 0..<rank {
        let coord = flat / out_strides[k] % out_shape[k]
        if padded[k] {
          let c = coord - left[k]
          if c < 0 || c >= t.shape[k] {
            inside = false
          } else {
            src = src + c * in_strides[k]
          }
        } else {
          src = src + coord * in_strides[k]
        }
      }
      if inside {
        gt[src] = gt[src] + g[flat]
      }
    }
    @tensor.acc_grad(t, gt)
  })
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
fn measure(
  name : String,
  t : @tensor.Tensor,
  pads : Array[Int32],
  value : Double,
) -> Unit raise @core.TorchError {
  let old_out = old_pad(t, pads, value)
  let new_out = @ops.pad(t, pads, value~)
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
  let old_ms = best_ms(fn() raise @core.TorchError {
    ignore(old_pad(t, pads, value))
  })
  let new_ms = best_ms(fn() raise @core.TorchError {
    ignore(@ops.pad(t, pads, value~))
  })
  println(
    "\{name}: old=\{old_ms} ms new=\{new_ms} ms speedup=\{old_ms / new_ms}x mismatches=\{mismatches}",
  )
}

///|
fn data_tensor(shape : Array[Int32]) -> @tensor.Tensor raise @core.TorchError {
  let n = @core.numel(shape)
  @tensor.Tensor::from_data(
    Array::makei(n, i => ((i * 17 % 31).to_double() - 15.0) * 0.0625),
    shape,
  )
}

///|
fn run() -> Unit raise @core.TorchError {
  println(
    "recorded pad A/B (native release, best of \{ROUNDS}, \{ITERS} iterations per round)",
  )
  let a = data_tensor([256, 512])
  measure("[256,512] pads [1,1] value 0", a, [1, 1], 0.0)
  measure("[256,512] pads [0,1,1,0] value 0", a, [0, 1, 1, 0], 0.0)
  measure("[256,512] pads [32,32,16,16] value -1", a, [32, 32, 16, 16], -1.0)
  let b = data_tensor([64, 128, 96])
  measure("[64,128,96] pads [2,2,2,2] value 0.5", b, [2, 2, 2, 2], 0.5)
  let c = data_tensor([32, 64, 32, 16])
  measure(
    "[32,64,32,16] pads [1,1,0,1,1,0,1,1] value 0",
    c,
    [1, 1, 0, 1, 1, 0, 1, 1],
    0.0,
  )
  let d = data_tensor([512, 256])
  let tr = @ops.permute(d, [1, 0])
  measure("transposed [256,512] pads [1,1,1,1] value 0", tr, [1, 1, 1, 1], 0.0)
}

///|
fn main {
  run() catch {
    e => println("padbench failed: \{e.to_str()}")
  }
}
