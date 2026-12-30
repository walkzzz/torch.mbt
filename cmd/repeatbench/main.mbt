///|
/// Recorded repeat benchmark: the old per-element/per-axis division+modulus
/// source map kept in this process as reference against 0.1.451's incremental
/// odometer walk.

///|
const ROUNDS : Int32 = 5

///|
const ITERS : Int32 = 20

///|
fn old_repeat(
  t : @tensor.Tensor,
  repeats : Array[Int32],
) -> @tensor.Tensor raise @core.TorchError {
  let rank = t.rank()
  let out_rank = repeats.length()
  let shift = out_rank - rank
  let out_shape = Array::make(out_rank, 0)
  for k in 0..<out_rank {
    let src_dim = if k < shift { 1 } else { t.shape[k - shift] }
    out_shape[k] = src_dim * repeats[k]
  }
  let n = @core.numel(out_shape)
  let out_strides = @core.contiguous_strides(out_shape)
  let data = Array::make(n, 0.0)
  let src = Array::make(n, 0)
  for flat in 0..<n {
    let mut s = 0
    for k in 0..<out_rank {
      let coord = flat / out_strides[k] % out_shape[k]
      if k >= shift {
        let d = k - shift
        let size = t.shape[d]
        s = s + coord % size * t.strides[d]
      }
    }
    src[flat] = s
    data[flat] = t.data[s]
  }
  @tensor.tracked_output(data, out_shape, t.dtype, t.device, [t], fn(g) {
    let gt = Array::make(t.numel(), 0.0)
    for flat in 0..<n {
      let s = src[flat]
      gt[s] = gt[s] + g[flat]
    }
    @tensor.acc_grad(t, gt)
  })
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
  repeats : Array[Int32],
) -> Unit raise @core.TorchError {
  let n = @core.numel(shape)
  let t = @tensor.Tensor::from_data(
    Array::makei(n, i => ((i * 17 % 31).to_double() - 15.0) * 0.0625),
    shape,
  )
  let old_out = old_repeat(t, repeats)
  let new_out = @ops.repeat(t, repeats)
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
  let mut rep_desc = ""
  for r in repeats {
    if rep_desc.length() > 0 {
      rep_desc = rep_desc + ","
    }
    rep_desc = rep_desc + r.to_string()
  }
  let old_ms = best_ms(fn() raise @core.TorchError {
    ignore(old_repeat(t, repeats))
  })
  let new_ms = best_ms(fn() raise @core.TorchError {
    ignore(@ops.repeat(t, repeats))
  })
  println(
    "\{@core.shape_to_str(shape)} repeats=[\{rep_desc}]: old=\{old_ms} ms new=\{new_ms} ms speedup=\{old_ms / new_ms}x mismatches=\{mismatches}",
  )
}

///|
fn run() -> Unit raise @core.TorchError {
  println(
    "recorded repeat A/B (native release, best of \{ROUNDS}, \{ITERS} iterations per round)",
  )
  measure([1, 4, 1, 1024, 64], [1, 1, 4, 1, 1])
  measure([1, 4, 1, 2048, 64], [1, 1, 4, 1, 1])
  measure([64, 128], [1, 4])
  measure([128, 128], [4, 1])
  measure([256], [64])
  measure([8, 16, 64], [2, 1, 3])
}

///|
fn main {
  run() catch {
    e => println("repeatbench failed: \{e.to_str()}")
  }
}
