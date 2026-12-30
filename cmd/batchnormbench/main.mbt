///|
/// Recorded BatchNorm2d eval benchmark: the composed primitive eval path kept
/// in this process as the reference against 0.1.445's fused no-grad fast path.

///|
const ROUNDS : Int32 = 5

///|
const ITERS : Int32 = 20

///|
fn old_bn_eval(
  x : @tensor.Tensor,
  bn : @nn.BatchNorm2d,
  eps : Double,
) -> @tensor.Tensor raise @core.TorchError {
  let c = x.shape[1]
  let rm = bn.running_mean.reshape([1, c, 1, 1])
  let rv = bn.running_var.reshape([1, c, 1, 1])
  let gamma = bn.gamma.reshape([1, c, 1, 1])
  let beta = bn.beta.reshape([1, c, 1, 1])
  let centered = @ops.sub(x, rm)
  let denom = @ops.sqrt(@ops.add_scalar(rv, eps))
  let normed = @ops.div(centered, denom)
  @ops.add(@ops.mul(normed, gamma), beta)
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
fn measure(shape : Array[Int32]) -> Unit raise @core.TorchError {
  let mut numel = 1
  for d in shape {
    numel = numel * d
  }
  let c = shape[1]
  let x = @tensor.Tensor::from_data(
    Array::makei(numel, i => ((i * 17 % 37).to_double() - 18.0) * 0.0625),
    shape,
  )
  let bn = @nn.BatchNorm2d::new(c, eps=1.0e-5)
  for ci in 0..<c {
    bn.gamma.data[ci] = 0.5 + (ci % 11).to_double() * 0.125
    bn.beta.data[ci] = -0.25 + (ci % 13).to_double() * 0.0625
    bn.running_mean.data[ci] = -1.0 + (ci % 7).to_double() * 0.375
    bn.running_var.data[ci] = 0.5 + (ci % 5).to_double() * 0.25
  }
  bn.train(false)
  let old_out = old_bn_eval(x, bn, 1.0e-5)
  let new_out = @core.no_grad(fn() raise @core.TorchError { bn.apply(x) })
  let mut mismatches = 0
  for i in 0..<old_out.numel() {
    if old_out.data[i] != new_out.data[i] {
      mismatches = mismatches + 1
    }
  }
  let old_ms = best_ms(fn() raise @core.TorchError {
    ignore(old_bn_eval(x, bn, 1.0e-5))
  })
  let new_ms = best_ms(fn() raise @core.TorchError {
    ignore(@core.no_grad(fn() raise @core.TorchError { bn.apply(x) }))
  })
  println(
    "shape=\{@core.shape_to_str(shape)} F32: old=\{old_ms} ms new=\{new_ms} ms speedup=\{old_ms / new_ms}x mismatches=\{mismatches}",
  )
}

///|
fn run() -> Unit raise @core.TorchError {
  println(
    "recorded BatchNorm2d eval A/B (native release, best of \{ROUNDS}, \{ITERS} iterations per round)",
  )
  measure([2, 8, 16, 16])
  measure([4, 32, 8, 8])
  measure([2, 16, 32, 32])
  measure([8, 64, 4, 4])
}

///|
fn main {
  run() catch {
    e => println("batchnormbench failed: \{e.to_str()}")
  }
}
