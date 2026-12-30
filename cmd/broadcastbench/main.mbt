///|
/// Recorded broadcast benchmark (S300): the pre-0.1.455 binary-op broadcast
/// route — two division/modulus index maps (`old_map`) allocated for both
/// operands — kept in this process as reference against 0.1.455's odometer map
/// plus the identity-operand skip in `ops.elementwise.binary_op`.

///|
const ROUNDS : Int32 = 5

///|
const ITERS : Int32 = 20

///|
fn old_map(
  out_shape : Array[Int32],
  target : Array[Int32],
) -> Array[Int32] raise @core.TorchError {
  let n = @core.numel(out_shape)
  let map = Array::make(n, 0)
  let out_strides = @core.contiguous_strides(out_shape)
  let target_strides = @core.contiguous_strides(target)
  let offset = out_shape.length() - target.length()
  let mut flat = 0
  while flat < n {
    let mut ti = 0
    let mut d = 0
    while d < target.length() {
      let od = d + offset
      let coord = flat / out_strides[od] % out_shape[od]
      let c = if target[d] == 1 { 0 } else { coord }
      ti = ti + c * target_strides[d]
      d = d + 1
    }
    map[flat] = ti
    flat = flat + 1
  }
  map
}

///|
fn old_binary(
  a : @tensor.Tensor,
  b : @tensor.Tensor,
  is_mul : Bool,
) -> @tensor.Tensor raise @core.TorchError {
  let out_shape = @core.broadcast_shape(a.shape, b.shape)
  let n = @core.numel(out_shape)
  let ai = old_map(out_shape, a.shape)
  let bi = old_map(out_shape, b.shape)
  let ad = a.data
  let bd = b.data
  let data = Array::make(n, 0.0)
  for k in 0..<n {
    let x = ad[ai[k]]
    let y = bd[bi[k]]
    data[k] = if is_mul { x * y } else { x + y }
  }
  @tensor.tracked_output(data, out_shape, a.dtype, a.device, [a, b], fn(_) {  })
}

///|
fn new_binary(
  a : @tensor.Tensor,
  b : @tensor.Tensor,
  is_mul : Bool,
) -> @tensor.Tensor raise @core.TorchError {
  if is_mul {
    @ops.mul(a, b)
  } else {
    @ops.add(a, b)
  }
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
  sa : Array[Int32],
  sb : Array[Int32],
  is_mul : Bool,
  label : String,
) -> Unit raise @core.TorchError {
  let na = @core.numel(sa)
  let nb = @core.numel(sb)
  let a = @tensor.Tensor::from_data(
    Array::makei(na, i => ((i * 17 % 31).to_double() - 15.0) * 0.0625),
    sa,
  )
  let b = @tensor.Tensor::from_data(
    Array::makei(nb, i => ((i * 11 % 23).to_double() - 11.0) * 0.0625),
    sb,
  )
  let old_out = old_binary(a, b, is_mul)
  let new_out = new_binary(a, b, is_mul)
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
    ignore(old_binary(a, b, is_mul))
  })
  let new_ms = best_ms(fn() raise @core.TorchError {
    ignore(new_binary(a, b, is_mul))
  })
  println(
    "\{label} \{@core.shape_to_str(sa)} + \{@core.shape_to_str(sb)}: old=\{old_ms} ms new=\{new_ms} ms speedup=\{old_ms / new_ms}x mismatches=\{mismatches}",
  )
}

///|
fn run() -> Unit raise @core.TorchError {
  println(
    "recorded broadcast binary-op A/B (native release, best of \{ROUNDS}, \{ITERS} iterations per round)",
  )
  // bias add [rows, n] + [n]: the full operand skips its identity map
  measure([64, 768], [768], false, "add")
  measure([512, 768], [768], false, "add")
  measure([2048, 1024], [1024], false, "add")
  // row scale [rows, n] * [rows, 1]
  measure([512, 768], [512, 1], false, "add")
  // scalar operand: only the scalar's zero-map is built now
  measure([1024, 1024], [], false, "add")
  // neither operand matches the output: two odometer maps instead of two division maps
  measure([1, 2048, 64], [2048, 1], false, "add")
  // mul shares the same binary_op path
  measure([512, 768], [768], true, "mul")
}

///|
fn main {
  run() catch {
    e => println("broadcastbench failed: \{e.to_str()}")
  }
}
