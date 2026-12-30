///|
/// Recorded GQA benchmark: the explicit `repeat` expansion of `[B, kv_heads, S, Dh]`
/// to `[B, heads, S, Dh]` that `MultiheadAttention` used to do before every 4-D
/// attention call, versus handing the unexpanded KV straight to the kernel
/// (0.1.450's inference route).

///|
const ROUNDS : Int32 = 5

///|
const ITERS : Int32 = 20

///|
fn expand(
  kv : @tensor.Tensor,
  heads : Int32,
  kv_heads : Int32,
) -> @tensor.Tensor raise @core.TorchError {
  if kv_heads == heads {
    return kv
  }
  let group = heads / kv_heads
  let b = kv.shape[0]
  let s = kv.shape[2]
  let dh = kv.shape[3]
  @ops.repeat(kv.reshape([b, kv_heads, 1, s, dh]), [1, 1, group, 1, 1]).reshape([
      b, heads, s, dh,
    ],
  )
}

///|
fn old_attn(
  q : @tensor.Tensor,
  k : @tensor.Tensor,
  v : @tensor.Tensor,
  heads : Int32,
  kv_heads : Int32,
  causal : Bool,
) -> @tensor.Tensor raise @core.TorchError {
  @ops.scaled_dot_product_attention_4d(
    q,
    expand(k, heads, kv_heads),
    expand(v, heads, kv_heads),
    causal~,
  )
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
  b : Int32,
  heads : Int32,
  kv_heads : Int32,
  t : Int32,
  s : Int32,
  dh : Int32,
  causal : Bool,
) -> Unit raise @core.TorchError {
  let q = @tensor.Tensor::from_data(
    Array::makei(b * heads * t * dh, i => {
      ((i * 13 % 29).to_double() - 14.0) * 0.0625
    }),
    [b, heads, t, dh],
  )
  let k = @tensor.Tensor::from_data(
    Array::makei(b * kv_heads * s * dh, i => {
      ((i * 17 % 31).to_double() - 15.0) * 0.0625
    }),
    [b, kv_heads, s, dh],
  )
  let v = @tensor.Tensor::from_data(
    Array::makei(b * kv_heads * s * dh, i => {
      ((i * 11 % 23).to_double() - 11.0) * 0.0625
    }),
    [b, kv_heads, s, dh],
  )
  let old_out = old_attn(q, k, v, heads, kv_heads, causal)
  let new_out = @ops.scaled_dot_product_attention_4d(q, k, v, causal~)
  let mut mismatches = 0
  for i in 0..<old_out.numel() {
    if old_out.data[i] != new_out.data[i] {
      mismatches = mismatches + 1
    }
  }
  let old_ms = best_ms(fn() raise @core.TorchError {
    ignore(old_attn(q, k, v, heads, kv_heads, causal))
  })
  let new_ms = best_ms(fn() raise @core.TorchError {
    ignore(@ops.scaled_dot_product_attention_4d(q, k, v, causal~))
  })
  println(
    "B=\{b} heads=\{heads} kv=\{kv_heads} T=\{t} S=\{s} Dh=\{dh} causal=\{causal}: old=\{old_ms} ms new=\{new_ms} ms speedup=\{old_ms / new_ms}x mismatches=\{mismatches}",
  )
}

///|
fn run() -> Unit raise @core.TorchError {
  println(
    "recorded GQA-expand A/B (native release, best of \{ROUNDS}, \{ITERS} iterations per round)",
  )
  measure(1, 16, 4, 1, 512, 64, false)
  measure(1, 16, 4, 1, 1024, 64, false)
  measure(1, 16, 4, 1, 2048, 64, false)
  measure(1, 16, 4, 128, 128, 64, true)
  measure(1, 16, 8, 1, 1024, 64, false)
}

///|
fn main {
  run() catch {
    e => println("gqabench failed: \{e.to_str()}")
  }
}
