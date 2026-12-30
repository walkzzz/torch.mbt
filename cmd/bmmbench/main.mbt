///|
/// Recorded bmm benchmark: the composed narrow/reshape/matmul/stack path kept
/// in this process as the reference against 0.1.448's batched-kernel route.

///|
const ROUNDS : Int32 = 5

///|
const ITERS : Int32 = 20

///|
fn old_bmm(
  a : @tensor.Tensor,
  b : @tensor.Tensor,
) -> @tensor.Tensor raise @core.TorchError {
  let batch = a.shape[0]
  let rows = a.shape[1]
  let inner = a.shape[2]
  let cols = b.shape[2]
  let parts : Array[@tensor.Tensor] = []
  for i in 0..<batch {
    let ai = @ops.narrow(a, 0, i, 1).reshape([rows, inner])
    let bi = @ops.narrow(b, 0, i, 1).reshape([inner, cols])
    parts.push(@ops.matmul(ai, bi))
  }
  @ops.stack(parts, dim=0)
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
  shape_a : Array[Int32],
  shape_b : Array[Int32],
) -> Unit raise @core.TorchError {
  let na = shape_a[0] * shape_a[1] * shape_a[2]
  let nb = shape_b[0] * shape_b[1] * shape_b[2]
  let a = @tensor.Tensor::from_data(
    Array::makei(na, i => ((i * 13 % 29).to_double() - 14.0) * 0.0625),
    shape_a,
  )
  let b = @tensor.Tensor::from_data(
    Array::makei(nb, i => ((i * 17 % 31).to_double() - 15.0) * 0.0625),
    shape_b,
  )
  let old_out = old_bmm(a, b)
  let new_out = @ops.bmm(a, b)
  let mut mismatches = 0
  for i in 0..<old_out.numel() {
    if old_out.data[i] != new_out.data[i] {
      mismatches = mismatches + 1
    }
  }
  let old_ms = best_ms(fn() raise @core.TorchError { ignore(old_bmm(a, b)) })
  let new_ms = best_ms(fn() raise @core.TorchError { ignore(@ops.bmm(a, b)) })
  println(
    "\{@core.shape_to_str(shape_a)} @ \{@core.shape_to_str(shape_b)}: old=\{old_ms} ms new=\{new_ms} ms speedup=\{old_ms / new_ms}x mismatches=\{mismatches}",
  )
}

///|
fn run() -> Unit raise @core.TorchError {
  println(
    "recorded bmm A/B (native release, best of \{ROUNDS}, \{ITERS} iterations per round)",
  )
  measure([4, 32, 64], [4, 64, 32])
  measure([8, 65, 64], [8, 64, 64])
  measure([16, 1, 256], [16, 256, 256])
  measure([2, 128, 128], [2, 128, 128])
}

///|
fn main {
  run() catch {
    e => println("bmmbench failed: \{e.to_str()}")
  }
}
