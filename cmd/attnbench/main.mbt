// Decode-shape 4-D attention benchmark: the composed per-head path (kept here
// as the reference) vs 0.1.440's T = 1 inference fast path. Same process, same
// inputs, same causal mask; output bits are compared before timing.

///|
const ROUNDS : Int32 = 5

///|
const ITERS : Int32 = 50

///|
const ITERS_PREFILL : Int32 = 20

///|
fn old_attention(
  query : @tensor.Tensor,
  key : @tensor.Tensor,
  value : @tensor.Tensor,
  block : @tensor.Tensor,
  causal : Bool,
) -> @tensor.Tensor raise @core.TorchError {
  let b = query.shape[0]
  let heads = query.shape[1]
  let dh = query.shape[3]
  let kv_heads = key.shape[1]
  let s = key.shape[2]
  let dv = value.shape[3]
  let n_rep = heads / kv_heads
  let sc = 1.0 / dh.to_double().sqrt()
  let qf = query.reshape([b * heads, 1, dh])
  let kf = key.reshape([b * kv_heads, s, dh])
  let vf = value.reshape([b * kv_heads, s, dv])
  let slices : Array[@tensor.Tensor] = []
  let mut i = 0
  while i < b * heads {
    let batch_idx = i / heads
    let head_idx = i % heads
    let kv_idx = batch_idx * kv_heads + head_idx / n_rep
    let q = @ops.narrow(qf, 0, i, 1).reshape([1, dh])
    let k = @ops.narrow(kf, 0, kv_idx, 1).reshape([s, dh])
    let v = @ops.narrow(vf, 0, kv_idx, 1).reshape([s, dv])
    let mut scores = @ops.mul_scalar(@ops.matmul(q, k.transpose(0, 1)), sc)
    if causal {
      scores = @ops.masked_fill(scores, block, value=-1.0e30)
    }
    let probs = @ops.softmax(scores, dim=-1)
    slices.push(@ops.matmul(probs, v).reshape([1, 1, dv]))
    i = i + 1
  }
  let mut acc = slices[0]
  let mut j = 1
  while j < b * heads {
    acc = @ops.concat(acc, slices[j], dim=0)
    j = j + 1
  }
  acc.reshape([b, heads, 1, dv])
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
  s : Int32,
  dh : Int32,
  dv : Int32,
  dtype : @core.DType,
) -> Unit raise @core.TorchError {
  let qd = Array::makei(b * heads * dh, i => {
    ((i * 7 % 19).to_double() - 9.0) * 0.125
  })
  let kd = Array::makei(b * kv_heads * s * dh, i => {
    ((i * 5 % 23).to_double() - 11.0) * 0.1
  })
  let vd = Array::makei(b * kv_heads * s * dv, i => {
    ((i * 3 % 17).to_double() - 8.0) * 0.15
  })
  let q = @tensor.Tensor::from_data(qd, [b, heads, 1, dh], dtype~)
  let k = @tensor.Tensor::from_data(kd, [b, kv_heads, s, dh], dtype~)
  let v = @tensor.Tensor::from_data(vd, [b, kv_heads, s, dv], dtype~)
  let blockd = Array::makei(s, j => if j > 0 { 1.0 } else { 0.0 })
  let block = @tensor.Tensor::from_data(blockd, [1, s], dtype~)
  let old_out = @core.no_grad(fn() raise @core.TorchError {
    old_attention(q, k, v, block, true)
  })
  let new_out = @core.no_grad(fn() raise @core.TorchError {
    @ops.scaled_dot_product_attention_4d(q, k, v, causal=true)
  })
  let mut mismatches = 0
  for i in 0..<old_out.numel() {
    if old_out.data[i] != new_out.data[i] {
      mismatches = mismatches + 1
    }
  }
  let old_ms = best_ms(fn() raise @core.TorchError {
    ignore(old_attention(q, k, v, block, true))
  })
  let new_ms = best_ms(fn() raise @core.TorchError {
    ignore(@ops.scaled_dot_product_attention_4d(q, k, v, causal=true))
  })
  let dtype_name = if dtype == @core.F64 { "f64" } else { "f32" }
  println(
    "B=\{b} H=\{heads} Hkv=\{kv_heads} S=\{s} dh=\{dh} dv=\{dv} \{dtype_name}: old=\{old_ms} ms new=\{new_ms} ms speedup=\{old_ms / new_ms} mismatches=\{mismatches}",
  )
}

///|
fn old_prefill_attention(
  query : @tensor.Tensor,
  key : @tensor.Tensor,
  value : @tensor.Tensor,
  block : @tensor.Tensor,
  causal : Bool,
) -> @tensor.Tensor raise @core.TorchError {
  let b = query.shape[0]
  let heads = query.shape[1]
  let t = query.shape[2]
  let dh = query.shape[3]
  let kv_heads = key.shape[1]
  let s = key.shape[2]
  let dv = value.shape[3]
  let n_rep = heads / kv_heads
  let sc = 1.0 / dh.to_double().sqrt()
  let qf = query.reshape([b * heads, t, dh])
  let kf = key.reshape([b * kv_heads, s, dh])
  let vf = value.reshape([b * kv_heads, s, dv])
  let slices : Array[@tensor.Tensor] = []
  let mut i = 0
  while i < b * heads {
    let batch_idx = i / heads
    let head_idx = i % heads
    let kv_idx = batch_idx * kv_heads + head_idx / n_rep
    let q = @ops.narrow(qf, 0, i, 1).reshape([t, dh])
    let k = @ops.narrow(kf, 0, kv_idx, 1).reshape([s, dh])
    let v = @ops.narrow(vf, 0, kv_idx, 1).reshape([s, dv])
    let mut scores = @ops.mul_scalar(@ops.matmul(q, k.transpose(0, 1)), sc)
    if causal {
      scores = @ops.masked_fill(scores, block, value=-1.0e30)
    }
    let probs = @ops.softmax(scores, dim=-1)
    slices.push(@ops.matmul(probs, v).reshape([1, t, dv]))
    i = i + 1
  }
  let mut acc = slices[0]
  let mut j = 1
  while j < b * heads {
    acc = @ops.concat(acc, slices[j], dim=0)
    j = j + 1
  }
  acc.reshape([b, heads, t, dv])
}

///|
fn best_ms_prefill(
  body : () -> Unit raise @core.TorchError,
) -> Double raise @core.TorchError {
  for _ in 0..<2 {
    body()
  }
  let mut best = 1.0e300
  for _ in 0..<ROUNDS {
    let start = @mbench.monotonic_clock_start()
    for _ in 0..<ITERS_PREFILL {
      body()
    }
    let ms = @mbench.monotonic_clock_end(start) /
      1000.0 /
      ITERS_PREFILL.to_double()
    if ms < best {
      best = ms
    }
  }
  best
}

///|
fn measure_prefill(
  b : Int32,
  heads : Int32,
  kv_heads : Int32,
  t : Int32,
  s : Int32,
  dh : Int32,
  dv : Int32,
  dtype : @core.DType,
) -> Unit raise @core.TorchError {
  let qd = Array::makei(b * heads * t * dh, i => {
    ((i * 7 % 19).to_double() - 9.0) * 0.125
  })
  let kd = Array::makei(b * kv_heads * s * dh, i => {
    ((i * 5 % 23).to_double() - 11.0) * 0.1
  })
  let vd = Array::makei(b * kv_heads * s * dv, i => {
    ((i * 3 % 17).to_double() - 8.0) * 0.15
  })
  let q = @tensor.Tensor::from_data(qd, [b, heads, t, dh], dtype~)
  let k = @tensor.Tensor::from_data(kd, [b, kv_heads, s, dh], dtype~)
  let v = @tensor.Tensor::from_data(vd, [b, kv_heads, s, dv], dtype~)
  let blockd = Array::makei(t * s, i => if i % s > i / s { 1.0 } else { 0.0 })
  let block = @tensor.Tensor::from_data(blockd, [t, s], dtype~)
  let old_out = @core.no_grad(fn() raise @core.TorchError {
    old_prefill_attention(q, k, v, block, true)
  })
  let new_out = @core.no_grad(fn() raise @core.TorchError {
    @ops.scaled_dot_product_attention_4d(q, k, v, causal=true)
  })
  let mut mismatches = 0
  for i in 0..<old_out.numel() {
    if old_out.data[i] != new_out.data[i] {
      mismatches = mismatches + 1
    }
  }
  let old_ms = best_ms_prefill(fn() raise @core.TorchError {
    ignore(old_prefill_attention(q, k, v, block, true))
  })
  let new_ms = best_ms_prefill(fn() raise @core.TorchError {
    ignore(@ops.scaled_dot_product_attention_4d(q, k, v, causal=true))
  })
  let dtype_name = if dtype == @core.F64 { "f64" } else { "f32" }
  println(
    "prefill B=\{b} H=\{heads} Hkv=\{kv_heads} T=\{t} S=\{s} dh=\{dh} dv=\{dv} \{dtype_name}: old=\{old_ms} ms new=\{new_ms} ms speedup=\{old_ms / new_ms} mismatches=\{mismatches}",
  )
}

///|
fn old_attention_3d(
  query : @tensor.Tensor,
  key : @tensor.Tensor,
  value : @tensor.Tensor,
) -> @tensor.Tensor raise @core.TorchError {
  let b = query.shape[0]
  let t = query.shape[1]
  let d = query.shape[2]
  let s = key.shape[1]
  let scale = 1.0 / d.to_double().sqrt()
  let heads : Array[@tensor.Tensor] = []
  let mut i = 0
  while i < b {
    let q = @ops.narrow(query, 0, i, 1).reshape([t, d])
    let k = @ops.narrow(key, 0, i, 1).reshape([s, d])
    let v = @ops.narrow(value, 0, i, 1).reshape([s, d])
    let scores = @ops.mul_scalar(@ops.matmul(q, k.transpose(0, 1)), scale)
    let probs = @ops.softmax(scores, dim=-1)
    heads.push(@ops.matmul(probs, v).reshape([1, t, d]))
    i = i + 1
  }
  let mut acc = heads[0]
  let mut j = 1
  while j < b {
    acc = @ops.concat(acc, heads[j], dim=0)
    j = j + 1
  }
  acc
}

///|
fn measure_3d(
  b : Int32,
  t : Int32,
  s : Int32,
  d : Int32,
  dtype : @core.DType,
) -> Unit raise @core.TorchError {
  let qd = Array::makei(b * t * d, i => ((i * 7 % 19).to_double() - 9.0) * 0.125)
  let kd = Array::makei(b * s * d, i => ((i * 5 % 23).to_double() - 11.0) * 0.1)
  let vd = Array::makei(b * s * d, i => ((i * 3 % 17).to_double() - 8.0) * 0.15)
  let q = @tensor.Tensor::from_data(qd, [b, t, d], dtype~)
  let k = @tensor.Tensor::from_data(kd, [b, s, d], dtype~)
  let v = @tensor.Tensor::from_data(vd, [b, s, d], dtype~)
  let old_out = @core.no_grad(fn() raise @core.TorchError {
    old_attention_3d(q, k, v)
  })
  let new_out = @core.no_grad(fn() raise @core.TorchError {
    @ops.scaled_dot_product_attention(q, k, v)
  })
  let mut mismatches = 0
  for i in 0..<old_out.numel() {
    if old_out.data[i] != new_out.data[i] {
      mismatches = mismatches + 1
    }
  }
  let old_ms = best_ms_prefill(fn() raise @core.TorchError {
    ignore(old_attention_3d(q, k, v))
  })
  let new_ms = best_ms_prefill(fn() raise @core.TorchError {
    ignore(@ops.scaled_dot_product_attention(q, k, v))
  })
  let dtype_name = if dtype == @core.F64 { "f64" } else { "f32" }
  println(
    "attn3d B=\{b} T=\{t} S=\{s} D=\{d} \{dtype_name}: old=\{old_ms} ms new=\{new_ms} ms speedup=\{old_ms / new_ms} mismatches=\{mismatches}",
  )
}

///|
fn main {
  try {
    measure(1, 8, 4, 32, 64, 64, @core.F32)
    measure(1, 8, 4, 64, 64, 64, @core.F32)
    measure(1, 8, 8, 22, 96, 96, @core.F32)
    measure(1, 4, 2, 32, 64, 64, @core.F64)
    measure_prefill(1, 8, 4, 32, 32, 64, 64, @core.F32)
    measure_prefill(1, 8, 4, 64, 64, 64, 64, @core.F32)
    measure_prefill(1, 8, 4, 128, 128, 64, 64, @core.F32)
    measure_prefill(1, 4, 2, 32, 32, 64, 64, @core.F64)
    measure_3d(4, 32, 32, 64, @core.F32)
    measure_3d(4, 64, 64, 64, @core.F32)
    measure_3d(2, 128, 128, 64, @core.F32)
    measure_3d(2, 1, 64, 64, @core.F64)
  } catch {
    e => println("bench failed: \{e.to_string()}")
  }
}
