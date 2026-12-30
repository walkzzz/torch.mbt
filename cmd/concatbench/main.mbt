// KV-cache concat benchmark: old per-element coordinate walk vs block copy in
// `ops.concat`. Both sides run in the same process on the same inputs.

///|
const ROUNDS : Int32 = 5

///|
const ITERS : Int32 = 500

///|
/// The pre-0.1.437 forward loop (per-element `coords_of` + stride dot product),
/// kept here only as the A/B reference. No autograd node is built on either side.
fn concat_reference_old(
  a : @tensor.Tensor,
  b : @tensor.Tensor,
  dim : Int32,
) -> Array[Double] raise @core.TorchError {
  let rank = a.rank()
  let d = if dim < 0 { dim + rank } else { dim }
  let out_shape = a.shape.copy()
  out_shape[d] = a.shape[d] + b.shape[d]
  let out_strides = @core.contiguous_strides(out_shape)
  let n = @ops.numel_of(out_shape)
  let a_strides = a.strides
  let b_strides = b.strides
  let cut = a.shape[d]
  let data = Array::make(n, 0.0)
  for flat in 0..<n {
    let coords = @ops.coords_of(flat, out_shape, out_strides)
    let c = coords[d]
    if c < cut {
      let mut src = 0
      for k in 0..<rank {
        src = src + coords[k] * a_strides[k]
      }
      data[flat] = a.data[src]
    } else {
      coords[d] = c - cut
      let mut src = 0
      for k in 0..<rank {
        src = src + coords[k] * b_strides[k]
      }
      data[flat] = b.data[src]
    }
  }
  data
}

///|
fn best_ms(
  body : () -> Unit raise @core.TorchError,
) -> Double raise @core.TorchError {
  for _ in 0..<5 {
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
fn mismatches(a : Array[Double], b : Array[Double]) -> Int32 {
  if a.length() != b.length() {
    return -1
  }
  let mut count = 0
  for i in 0..<a.length() {
    if a[i] != b[i] {
      count = count + 1
    }
  }
  count
}

///|
fn measure(hd : Int32, s : Int32) -> Unit raise @core.TorchError {
  let shape_a : Array[Int32] = [1, 4, s, hd]
  let shape_b : Array[Int32] = [1, 4, 1, hd]
  let total_a = 1 * 4 * s * hd
  let total_b = 1 * 4 * hd
  let a = @tensor.arange(0.0, total_a.to_double()).reshape(shape_a)
  let b = @tensor.arange(1.0, (total_b + 1).to_double()).reshape(shape_b)
  let got = @ops.concat(a, b, dim=2)
  let reference = concat_reference_old(a, b, 2)
  let old_ms = best_ms(fn() raise @core.TorchError {
    ignore(concat_reference_old(a, b, 2))
  })
  let new_ms = best_ms(fn() raise @core.TorchError {
    ignore(@ops.concat(a, b, dim=2))
  })
  let speedup = old_ms / new_ms
  println(
    "hd=\{hd} S=\{s}: old=\{old_ms * 1000.0} us/call new=\{new_ms * 1000.0} us/call speedup=\{speedup}x step16_old=\{old_ms * 16.0} ms step16_new=\{new_ms * 16.0} ms mismatches=\{mismatches(got.data, reference)}",
  )
}

///|
fn run() -> Unit raise @core.TorchError {
  println(
    "concat A/B (native release, best of \{ROUNDS}, \{ITERS} calls per round)",
  )
  measure(96, 22)
  measure(64, 12)
}

///|
fn main {
  run() catch {
    _ => println("concatbench failed")
  }
}
