///|
/// Recorded Linear bias benchmark (S297): the pre-0.1.452 route
/// `linear_transposed(x, w, None)` followed by `add(y, b)` (broadcast path with
/// two index maps) against the fused bias fold inside `linear_transposed`, both
/// inside `no_grad` on weights that carry `requires_grad=true`. Also checks that
/// the two routes agree bit-for-bit on every configuration.

///|
const ROUNDS : Int32 = 5

///|
const ITERS : Int32 = 20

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
    Array::makei(rows * k, i => ((i * 13 % 29).to_double() - 14.0) * 0.03125),
    [rows, k],
    requires_grad=true,
  )
  let w = @tensor.Tensor::from_data(
    Array::makei(n * k, i => ((i * 7 % 23).to_double() - 11.0) * 0.015625),
    [n, k],
    requires_grad=true,
  )
  let b = @tensor.Tensor::from_data(
    Array::makei(n, i => ((i * 11 % 19).to_double() - 9.0) * 0.125),
    [n],
    requires_grad=true,
  )
  let old_out = @core.no_grad(fn() raise @core.TorchError {
    let y = @ops.linear_transposed(x, w, None)
    @ops.add(y, b)
  })
  let new_out = @core.no_grad(fn() raise @core.TorchError {
    @ops.linear_transposed(x, w, Some(b))
  })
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
    ignore(
      @core.no_grad(fn() raise @core.TorchError {
        let y = @ops.linear_transposed(x, w, None)
        @ops.add(y, b)
      }),
    )
  })
  let new_ms = best_ms(fn() raise @core.TorchError {
    ignore(
      @core.no_grad(fn() raise @core.TorchError {
        @ops.linear_transposed(x, w, Some(b))
      }),
    )
  })
  println(
    "[\{rows},\{k}] x [\{n},\{k}]^T: old=\{old_ms} ms new=\{new_ms} ms speedup=\{old_ms / new_ms}x mismatches=\{mismatches}",
  )
}

///|
fn run() -> Unit raise @core.TorchError {
  println(
    "recorded linear bias A/B (native release, no_grad, requires_grad weights, best of \{ROUNDS}, \{ITERS} iterations per round)",
  )
  measure(1, 768, 768)
  measure(16, 768, 768)
  measure(128, 768, 768)
  measure(512, 768, 768)
  measure(1, 2048, 2048)
  measure(48, 768, 768)
}

///|
fn main {
  run() catch {
    e => println("linear_biasbench failed: \{e.to_str()}")
  }
}
