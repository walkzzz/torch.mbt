///|
/// Recorded RoPE benchmark: the composed table + ops path kept in this process
/// as the reference against 0.1.447's fused no-grad fast path.

///|
const ROUNDS : Int32 = 5

///|
const ITERS : Int32 = 20

///|
fn old_apply_rope(
  x : @tensor.Tensor,
  offset : Int32,
) -> @tensor.Tensor raise @core.TorchError {
  let rank = x.rank()
  let dim = x.shape[rank - 1]
  let len = x.shape[rank - 2]
  let (cos, sin) = @nn.rope_table(len, dim, offset~)
  let cos_shape : Array[Int32] = Array::make(rank, 1)
  cos_shape[rank - 2] = len
  cos_shape[rank - 1] = dim
  let cos_b = cos.reshape(cos_shape)
  let sin_b = sin.reshape(cos_shape)
  let last = rank - 1
  let half = dim / 2
  let first_part = @ops.narrow(x, last, 0, half)
  let second_part = @ops.narrow(x, last, half, half)
  let rot = @ops.concat(
    @ops.mul_scalar(second_part, -1.0),
    first_part,
    dim=last,
  )
  @ops.add(@ops.mul(x, cos_b), @ops.mul(rot, sin_b))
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
fn measure(shape : Array[Int32], offset : Int32) -> Unit raise @core.TorchError {
  let mut numel = 1
  for d in shape {
    numel = numel * d
  }
  let x = @tensor.Tensor::from_data(
    Array::makei(numel, i => ((i * 17 % 37).to_double() - 18.0) * 0.0625),
    shape,
  )
  let old_out = @core.no_grad(fn() raise @core.TorchError {
    old_apply_rope(x, offset)
  })
  let new_out = @core.no_grad(fn() raise @core.TorchError {
    @nn.apply_rope(x, offset~)
  })
  let mut mismatches = 0
  for i in 0..<old_out.numel() {
    if old_out.data[i] != new_out.data[i] {
      mismatches = mismatches + 1
    }
  }
  let old_ms = best_ms(fn() raise @core.TorchError {
    ignore(
      @core.no_grad(fn() raise @core.TorchError { old_apply_rope(x, offset) }),
    )
  })
  let new_ms = best_ms(fn() raise @core.TorchError {
    ignore(
      @core.no_grad(fn() raise @core.TorchError { @nn.apply_rope(x, offset~) }),
    )
  })
  println(
    "shape=\{@core.shape_to_str(shape)} offset=\{offset}: old=\{old_ms} ms new=\{new_ms} ms speedup=\{old_ms / new_ms}x mismatches=\{mismatches}",
  )
}

///|
fn run() -> Unit raise @core.TorchError {
  println(
    "recorded RoPE A/B (native release, best of \{ROUNDS}, \{ITERS} iterations per round)",
  )
  measure([1, 8, 64, 64], 0)
  measure([4, 32, 128, 64], 0)
  measure([1, 8, 1, 128], 37)
  measure([2, 12, 32, 128], 5)
}

///|
fn main {
  run() catch {
    e => println("ropebench failed: \{e.to_str()}")
  }
}
