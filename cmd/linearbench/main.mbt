// Recorded Linear benchmark: old `add(matmul(x, w.t()), b)` vs 0.1.438's
// `linear_transposed` graph node, same process and same tensors.

///|
const ROUNDS : Int32 = 5

///|
const ITERS : Int32 = 10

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
fn measure(rows : Int32, k : Int32, n : Int32) -> Unit raise @core.TorchError {
  let x = @tensor.Tensor::from_data(
    Array::makei(rows * k, i => (i % 17).to_double() * 0.25 - 2.0),
    [rows, k],
    dtype=@core.F64,
    requires_grad=true,
  )
  let w = @tensor.Tensor::from_data(
    Array::makei(n * k, i => (i % 13).to_double() * 0.125 - 0.75),
    [n, k],
    dtype=@core.F64,
    requires_grad=true,
  )
  let b = @tensor.Tensor::from_data(
    Array::makei(n, i => (i % 7).to_double() * 0.5 - 1.5),
    [n],
    dtype=@core.F64,
    requires_grad=true,
  )
  let g = @tensor.ones([rows, n], dtype=@core.F64)
  let fwd_old = best_ms(fn() raise @core.TorchError {
    ignore(@ops.add(@ops.matmul(x, w.t()), b))
  })
  let fwd_new = best_ms(fn() raise @core.TorchError {
    ignore(@ops.linear_transposed(x, w, Some(b)))
  })
  let step_old = best_ms(fn() raise @core.TorchError {
    x.zero_grad()
    w.zero_grad()
    b.zero_grad()
    let y = @ops.add(@ops.matmul(x, w.t()), b)
    y.backward_with(g)
  })
  let step_new = best_ms(fn() raise @core.TorchError {
    x.zero_grad()
    w.zero_grad()
    b.zero_grad()
    let y = @ops.linear_transposed(x, w, Some(b))
    y.backward_with(g)
  })
  println(
    "rows=\{rows} k=\{k} n=\{n}: fwd old=\{fwd_old} ms new=\{fwd_new} ms speedup=\{fwd_old / fwd_new}x | fwd+bwd old=\{step_old} ms new=\{step_new} ms speedup=\{step_old / step_new}x",
  )
}

///|
fn run() -> Unit raise @core.TorchError {
  println(
    "recorded Linear A/B (native release, best of \{ROUNDS}, \{ITERS} iterations per round)",
  )
  measure(1, 768, 768)
  measure(8, 768, 768)
  measure(32, 768, 768)
  measure(80, 768, 768)
}

///|
fn main {
  run() catch {
    _ => println("linearbench failed")
  }
}
