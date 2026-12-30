///|
/// Recorded RMSNorm benchmark: the composed primitive path kept in this
/// process as the reference against 0.1.446's fused no-grad fast path.

///|
const ROUNDS : Int32 = 5

///|
const ITERS : Int32 = 20

///|
fn old_rms_norm(
  x : @tensor.Tensor,
  weight : @tensor.Tensor,
  eps : Double,
) -> @tensor.Tensor raise @core.TorchError {
  let rank = x.rank()
  let squares = @ops.mul(x, x)
  let ms = @ops.mean_dim(squares, rank - 1, keepdim=true)
  let denom = @ops.sqrt(@ops.add_scalar(ms, eps))
  @ops.mul(@ops.div(x, denom), weight)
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
  let rn = @nn.RMSNorm::new(d, eps=1.0e-6)
  for i in 0..<d {
    rn.weight.data[i] = 0.5 + (i % 11).to_double() * 0.125
  }
  let old_out = @core.no_grad(fn() raise @core.TorchError {
    old_rms_norm(x, rn.weight, 1.0e-6)
  })
  let new_out = @core.no_grad(fn() raise @core.TorchError { rn.apply(x) })
  let mut mismatches = 0
  for i in 0..<old_out.numel() {
    if old_out.data[i] != new_out.data[i] {
      mismatches = mismatches + 1
    }
  }
  let old_ms = best_ms(fn() raise @core.TorchError {
    ignore(
      @core.no_grad(fn() raise @core.TorchError {
        old_rms_norm(x, rn.weight, 1.0e-6)
      }),
    )
  })
  let new_ms = best_ms(fn() raise @core.TorchError {
    ignore(@core.no_grad(fn() raise @core.TorchError { rn.apply(x) }))
  })
  println(
    "rows=\{rows} d=\{d} dtype=\{dtype.to_str()}: old=\{old_ms} ms new=\{new_ms} ms speedup=\{old_ms / new_ms}x mismatches=\{mismatches}",
  )
}

///|
fn run() -> Unit raise @core.TorchError {
  println(
    "recorded RMSNorm A/B (native release, best of \{ROUNDS}, \{ITERS} iterations per round)",
  )
  measure(1, 768, @core.F32)
  measure(8, 768, @core.F32)
  measure(64, 768, @core.F32)
  measure(2, 2048, @core.F32)
}

///|
fn main {
  run() catch {
    e => println("rmsnormbench failed: \{e.to_str()}")
  }
}
