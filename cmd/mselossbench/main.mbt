///|
/// Recorded mse_loss benchmark: the composed sub/mul/reduce path kept in this
/// process as the reference against 0.1.449's single-pass no-grad route.

///|
const ROUNDS : Int32 = 5

///|
const ITERS : Int32 = 20

///|
fn old_mse(
  pred : @tensor.Tensor,
  target : @tensor.Tensor,
  reduction : String,
) -> @tensor.Tensor raise @core.TorchError {
  let diff = @ops.sub(pred, target)
  let squared = @ops.mul(diff, diff)
  match reduction {
    "none" => squared
    "sum" => @ops.sum(squared)
    _ => @ops.mean(squared)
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
  shape : Array[Int32],
  reduction : String,
) -> Unit raise @core.TorchError {
  let n = @core.numel(shape)
  let pred = @tensor.Tensor::from_data(
    Array::makei(n, i => ((i * 13 % 29).to_double() - 14.0) * 0.0625),
    shape,
  )
  let target = @tensor.Tensor::from_data(
    Array::makei(n, i => ((i * 17 % 31).to_double() - 15.0) * 0.0625),
    shape,
  )
  let old_out = old_mse(pred, target, reduction)
  let new_out = @ops.mse_loss(pred, target, reduction~)
  let mut mismatches = 0
  if old_out.numel() != new_out.numel() {
    mismatches = old_out.numel() + new_out.numel()
  } else {
    for i in 0..<old_out.numel() {
      if old_out.data[i] != new_out.data[i] {
        mismatches = mismatches + 1
      }
    }
  }
  let old_ms = best_ms(fn() raise @core.TorchError {
    ignore(old_mse(pred, target, reduction))
  })
  let new_ms = best_ms(fn() raise @core.TorchError {
    ignore(@ops.mse_loss(pred, target, reduction~))
  })
  println(
    "\{@core.shape_to_str(shape)} reduction=\{reduction}: old=\{old_ms} ms new=\{new_ms} ms speedup=\{old_ms / new_ms}x mismatches=\{mismatches}",
  )
}

///|
fn run() -> Unit raise @core.TorchError {
  println(
    "recorded mse_loss A/B (native release, best of \{ROUNDS}, \{ITERS} iterations per round)",
  )
  measure([256, 768], "mean")
  measure([1024, 1024], "mean")
  measure([4096, 512], "mean")
  measure([512, 512], "sum")
  measure([256, 256], "none")
}

///|
fn main {
  run() catch {
    e => println("mselossbench failed: \{e.to_str()}")
  }
}
