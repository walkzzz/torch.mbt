///|
/// Recorded layer_norm benchmark: the composed primitive path kept in this
/// process as the reference against 0.1.443's fused no-grad fast path.

///|
const ROUNDS : Int32 = 5

///|
const ITERS : Int32 = 20

///|
fn old_layer_norm(
  input : @tensor.Tensor,
  gamma : @tensor.Tensor,
  beta : @tensor.Tensor,
) -> @tensor.Tensor raise @core.TorchError {
  let original = input.shape
  let d = input.shape[input.rank() - 1]
  let flat = input.reshape([-1, d])
  let mu = @ops.mean_dim(flat, 1, keepdim=true)
  let centered = @ops.sub(flat, mu)
  let variance = @ops.mean_dim(@ops.mul(centered, centered), 1, keepdim=true)
  let denom = @ops.sqrt(@ops.add_scalar(variance, 1.0e-5))
  let normed = @ops.div(centered, denom)
  let scaled = @ops.mul(normed, gamma)
  let out = @ops.add(scaled, beta)
  out.reshape(original)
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
  rows : Int32,
  d : Int32,
  dtype : @core.DType,
) -> Unit raise @core.TorchError {
  let x = @tensor.Tensor::from_data(
    Array::makei(rows * d, i => ((i * 17 % 37).to_double() - 18.0) * 0.0625),
    [rows, d],
    dtype~,
  )
  let g = @tensor.Tensor::from_data(
    Array::makei(d, i => 0.5 + (i % 11).to_double() * 0.125),
    [d],
    dtype~,
  )
  let b = @tensor.Tensor::from_data(
    Array::makei(d, i => -0.25 + (i % 13).to_double() * 0.0625),
    [d],
    dtype~,
  )
  let old_out = old_layer_norm(x, g, b)
  let new_out = @ops.layer_norm(x, g, b, eps=1.0e-5)
  let mut mismatches = 0
  for i in 0..<old_out.numel() {
    if old_out.data[i] != new_out.data[i] {
      mismatches = mismatches + 1
    }
  }
  let old_ms = best_ms(fn() raise @core.TorchError {
    ignore(old_layer_norm(x, g, b))
  })
  let new_ms = best_ms(fn() raise @core.TorchError {
    ignore(@ops.layer_norm(x, g, b, eps=1.0e-5))
  })
  println(
    "rows=\{rows} d=\{d} dtype=\{dtype.to_str()}: old=\{old_ms} ms new=\{new_ms} ms speedup=\{old_ms / new_ms}x mismatches=\{mismatches}",
  )
}

///|
fn run() -> Unit raise @core.TorchError {
  println(
    "recorded layer_norm A/B (native release, best of \{ROUNDS}, \{ITERS} iterations per round)",
  )
  measure(1, 768, @core.F32)
  measure(8, 768, @core.F32)
  measure(64, 768, @core.F32)
  measure(8, 768, @core.F64)
}

///|
fn main {
  run() catch {
    e => println("layernormbench failed: \{e.to_str()}")
  }
}
