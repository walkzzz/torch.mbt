///|
/// Recorded nonzero benchmark (S307): the pre-0.1.462 `nonzero` route (two
/// ascending flat scans, each recomputing `flat / logical[k] % shape[k]` per
/// axis) kept in this process as reference against 0.1.462's coordinate
/// odometer that advances `src` and the coordinates once per element.

///|
const ROUNDS : Int32 = 5

///|
const ITERS : Int32 = 20

///|
fn old_nonzero(t : @tensor.Tensor) -> @tensor.Tensor raise @core.TorchError {
  let rank = t.rank()
  if rank == 0 {
    raise @core.InvalidArgument("nonzero needs at least one axis")
  }
  let logical = @core.contiguous_strides(t.shape)
  let in_strides = t.strides
  let n = t.numel()
  let mut count = 0
  for flat in 0..<n {
    let mut src = 0
    for k in 0..<rank {
      src = src + flat / logical[k] % t.shape[k] * in_strides[k]
    }
    if t.data[src] != 0.0 {
      count = count + 1
    }
  }
  let out_shape : Array[Int32] = [count, rank]
  let data = Array::make(count * rank, 0.0)
  let mut row = 0
  for flat in 0..<n {
    let mut src = 0
    for k in 0..<rank {
      src = src + flat / logical[k] % t.shape[k] * in_strides[k]
    }
    if t.data[src] != 0.0 {
      for k in 0..<rank {
        data[row * rank + k] = (flat / logical[k] % t.shape[k]).to_double()
      }
      row = row + 1
    }
  }
  @tensor.Tensor::from_owned(data, out_shape, dtype=@core.I32, device=t.device)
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
fn measure(name : String, t : @tensor.Tensor) -> Unit raise @core.TorchError {
  let old_out = old_nonzero(t)
  let new_out = @ops.nonzero(t)
  let mut mismatches = 0
  if old_out.shape != new_out.shape {
    mismatches = 1
  } else {
    for i in 0..<old_out.numel() {
      if old_out.data[i] != new_out.data[i] {
        mismatches = mismatches + 1
      }
    }
  }
  let old_ms = best_ms(fn() raise @core.TorchError { ignore(old_nonzero(t)) })
  let new_ms = best_ms(fn() raise @core.TorchError { ignore(@ops.nonzero(t)) })
  println(
    "\{name}: old=\{old_ms} ms new=\{new_ms} ms speedup=\{old_ms / new_ms}x mismatches=\{mismatches}",
  )
}

///|
/// `zero_mod` entries out of every `zero_mod` are zero: larger values mean a
/// denser mask (more rows written in the second pass).
fn data_tensor(
  shape : Array[Int32],
  zero_mod : Int32,
) -> @tensor.Tensor raise @core.TorchError {
  let n = @core.numel(shape)
  @tensor.Tensor::from_data(
    Array::makei(n, i => {
      if i % zero_mod == 0 {
        0.0
      } else {
        ((i * 17 % 31).to_double() - 15.0) * 0.0625
      }
    }),
    shape,
  )
}

///|
fn run() -> Unit raise @core.TorchError {
  println(
    "recorded nonzero A/B (native release, best of \{ROUNDS}, \{ITERS} iterations per round)",
  )
  measure("[512,512] dense (1/13 zero)", data_tensor([512, 512], 13))
  measure("[512,512] sparse (1/97 zero)", data_tensor([512, 512], 97))
  measure("[1024,1024] dense (1/13 zero)", data_tensor([1024, 1024], 13))
  measure("[64,128,256] dense (1/13 zero)", data_tensor([64, 128, 256], 13))
  measure("[16,32,32,16] dense (1/13 zero)", data_tensor([16, 32, 32, 16], 13))
  measure("[8,8,8,8,8] dense (1/13 zero)", data_tensor([8, 8, 8, 8, 8], 13))
  measure("[256,1024] sparse (1/97 zero)", data_tensor([256, 1024], 97))
}

///|
fn main {
  run() catch {
    e => println("nonzerobench failed: \{e.to_str()}")
  }
}
