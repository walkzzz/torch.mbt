///|
/// Recorded group_norm benchmark: the composed primitive path kept in this
/// process as the reference against 0.1.444's fused no-grad fast path.

///|
const ROUNDS : Int32 = 5

///|
const ITERS : Int32 = 20

///|
fn old_group_norm(
  input : @tensor.Tensor,
  gamma : @tensor.Tensor,
  beta : @tensor.Tensor,
  eps : Double,
  num_groups : Int32,
) -> @tensor.Tensor raise @core.TorchError {
  let n = input.shape[0]
  let c = input.shape[1]
  let cg = c / num_groups
  let mut rest : Int32 = 1
  let mut ax = 2
  while ax < input.rank() {
    rest = rest * input.shape[ax]
    ax = ax + 1
  }
  let original = input.shape
  let flat = input.reshape([n * num_groups, cg * rest])
  let mu = @ops.mean_dim(flat, 1, keepdim=true)
  let centered = @ops.sub(flat, mu)
  let variance = @ops.mean_dim(@ops.mul(centered, centered), 1, keepdim=true)
  let denom = @ops.sqrt(@ops.add_scalar(variance, eps))
  let normed = @ops.div(centered, denom).reshape(original)
  let wide = [1, c] + Array::make(input.rank() - 2, 1)
  @ops.add(@ops.mul(normed, gamma.reshape(wide)), beta.reshape(wide))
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
  shape : Array[Int32],
  num_groups : Int32,
  dtype : @core.DType,
) -> Unit raise @core.TorchError {
  let mut n = 1
  for d in shape {
    n = n * d
  }
  let c = shape[1]
  let x = @tensor.Tensor::from_data(
    Array::makei(n, i => ((i * 17 % 37).to_double() - 18.0) * 0.0625),
    shape,
    dtype~,
  )
  let g = @tensor.Tensor::from_data(
    Array::makei(c, i => 0.5 + (i % 11).to_double() * 0.125),
    [c],
    dtype~,
  )
  let b = @tensor.Tensor::from_data(
    Array::makei(c, i => -0.25 + (i % 13).to_double() * 0.0625),
    [c],
    dtype~,
  )
  let old_out = old_group_norm(x, g, b, 1.0e-5, num_groups)
  let new_out = @ops.group_norm(x, Some(g), Some(b), num_groups~, eps=1.0e-5)
  let mut mismatches = 0
  for i in 0..<old_out.numel() {
    if old_out.data[i] != new_out.data[i] {
      mismatches = mismatches + 1
    }
  }
  let old_ms = best_ms(fn() raise @core.TorchError {
    ignore(old_group_norm(x, g, b, 1.0e-5, num_groups))
  })
  let new_ms = best_ms(fn() raise @core.TorchError {
    ignore(@ops.group_norm(x, Some(g), Some(b), num_groups~, eps=1.0e-5))
  })
  println(
    "shape=\{@core.shape_to_str(shape)} G=\{num_groups} dtype=\{dtype.to_str()}: old=\{old_ms} ms new=\{new_ms} ms speedup=\{old_ms / new_ms}x mismatches=\{mismatches}",
  )
}

///|
fn run() -> Unit raise @core.TorchError {
  println(
    "recorded group_norm A/B (native release, best of \{ROUNDS}, \{ITERS} iterations per round)",
  )
  measure([1, 32, 16, 16], 8, @core.F32)
  measure([2, 64, 8, 8], 16, @core.F32)
  measure([1, 16, 32, 32], 4, @core.F32)
  measure([2, 32, 8, 8], 8, @core.F64)
}

///|
fn main {
  run() catch {
    e => println("groupnormbench failed: \{e.to_str()}")
  }
}
