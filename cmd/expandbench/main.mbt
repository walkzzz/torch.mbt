///|
/// Recorded expand benchmark (S299): the pre-0.1.454 source-map build via
/// `@ops.broadcast_index_map` (per-element/per-axis division and modulus plus an
/// extra map allocation) kept in this process as reference against 0.1.454's
/// incremental odometer walk.

///|
const ROUNDS : Int32 = 5

///|
const ITERS : Int32 = 20

///|
fn old_expand(
  t : @tensor.Tensor,
  out_shape : Array[Int32],
) -> @tensor.Tensor raise @core.TorchError {
  let n = @core.numel(out_shape)
  let map = @ops.broadcast_index_map(out_shape, t.shape)
  let data = Array::make(n, 0.0)
  for flat in 0..<n {
    data[flat] = t.data[map[flat]]
  }
  @tensor.Tensor::from_data(data, out_shape, dtype=t.dtype)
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
  target : Array[Int32],
) -> Unit raise @core.TorchError {
  let n = @core.numel(shape)
  let t = @tensor.Tensor::from_data(
    Array::makei(n, i => ((i * 17 % 31).to_double() - 15.0) * 0.0625),
    shape,
  )
  let old_out = old_expand(t, target)
  let new_out = @ops.expand(t, target)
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
    ignore(old_expand(t, target))
  })
  let new_ms = best_ms(fn() raise @core.TorchError {
    ignore(@ops.expand(t, target))
  })
  println(
    "\{@core.shape_to_str(shape)} -> \{@core.shape_to_str(target)}: old=\{old_ms} ms new=\{new_ms} ms speedup=\{old_ms / new_ms}x mismatches=\{mismatches}",
  )
}

///|
fn run() -> Unit raise @core.TorchError {
  println(
    "recorded expand A/B (native release, best of \{ROUNDS}, \{ITERS} iterations per round)",
  )
  measure([1, 1024, 64], [8, 1024, 64])
  measure([1, 1024, 64], [32, 1024, 64])
  measure([2048], [64, 2048])
  measure([32, 1, 256, 1], [32, 8, 256, 16])
  measure([1, 1, 64], [16, 8, 64])
  measure([512, 1], [512, 4096])
}

///|
fn main {
  run() catch {
    e => println("expandbench failed: \{e.to_str()}")
  }
}
