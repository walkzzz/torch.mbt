///|
/// Recorded identity-map benchmark (S301): the pre-0.1.456 route — a division
/// map (`old_map`) built for every operand, including operands that already
/// have the output shape — kept in this process as reference against 0.1.456's
/// `optional_broadcast_index_map` skip in `cmp_mask`, `extremum`, `select`,
/// `masked_fill` and `masked_select`.

///|
const ROUNDS : Int32 = 5

///|
const ITERS : Int32 = 20

///|
fn old_map(
  out_shape : Array[Int32],
  target : Array[Int32],
) -> Array[Int32] raise @core.TorchError {
  let n = @core.numel(out_shape)
  let map = Array::make(n, 0)
  let out_strides = @core.contiguous_strides(out_shape)
  let target_strides = @core.contiguous_strides(target)
  let offset = out_shape.length() - target.length()
  let mut flat = 0
  while flat < n {
    let mut ti = 0
    let mut d = 0
    while d < target.length() {
      let od = d + offset
      let coord = flat / out_strides[od] % out_shape[od]
      let c = if target[d] == 1 { 0 } else { coord }
      ti = ti + c * target_strides[d]
      d = d + 1
    }
    map[flat] = ti
    flat = flat + 1
  }
  map
}

///|
fn old_cmp(
  a : @tensor.Tensor,
  b : @tensor.Tensor,
  is_less : Bool,
) -> @tensor.Tensor raise @core.TorchError {
  let out_shape = @core.broadcast_shape(a.shape, b.shape)
  let n = @core.numel(out_shape)
  let ai = old_map(out_shape, a.shape)
  let bi = old_map(out_shape, b.shape)
  let data = Array::make(n, 0.0)
  for k in 0..<n {
    let x = a.data[ai[k]]
    let y = b.data[bi[k]]
    let hit = if is_less { x < y } else { x == y }
    data[k] = if hit { 1.0 } else { 0.0 }
  }
  @tensor.tracked_output(data, out_shape, @core.F32, a.device, [], fn(_) { () })
}

///|
fn old_max(
  a : @tensor.Tensor,
  b : @tensor.Tensor,
) -> @tensor.Tensor raise @core.TorchError {
  let out_shape = @core.broadcast_shape(a.shape, b.shape)
  let n = @core.numel(out_shape)
  let ai = old_map(out_shape, a.shape)
  let bi = old_map(out_shape, b.shape)
  let data = Array::make(n, 0.0)
  let share_a = Array::make(n, 0.0)
  for k in 0..<n {
    let av = a.data[ai[k]]
    let bv = b.data[bi[k]]
    let no_winner = av != av || bv != bv || av == bv
    if no_winner {
      data[k] = if av != av { av } else { bv }
      share_a[k] = 0.5
    } else {
      let left_wins = av > bv
      data[k] = if left_wins { av } else { bv }
      share_a[k] = if left_wins { 1.0 } else { 0.0 }
    }
  }
  @tensor.tracked_output(data, out_shape, a.dtype, a.device, [a, b], fn(g) {
    let ga = Array::make(a.numel(), 0.0)
    let gb = Array::make(b.numel(), 0.0)
    for k in 0..<n {
      let to_a = g[k] * share_a[k]
      ga[ai[k]] = ga[ai[k]] + to_a
      gb[bi[k]] = gb[bi[k]] + (g[k] - to_a)
    }
    @tensor.acc_grad(a, ga)
    @tensor.acc_grad(b, gb)
  })
}

///|
fn old_select(
  condition : @tensor.Tensor,
  a : @tensor.Tensor,
  b : @tensor.Tensor,
) -> @tensor.Tensor raise @core.TorchError {
  let out_shape = @core.broadcast_shape(
    @core.broadcast_shape(condition.shape, a.shape),
    b.shape,
  )
  let n = @core.numel(out_shape)
  let ci = old_map(out_shape, condition.shape)
  let ai = old_map(out_shape, a.shape)
  let bi = old_map(out_shape, b.shape)
  let data = Array::make(n, 0.0)
  let take_a = Array::make(n, false)
  for k in 0..<n {
    let pick = condition.data[ci[k]] != 0.0
    take_a[k] = pick
    data[k] = if pick { a.data[ai[k]] } else { b.data[bi[k]] }
  }
  @tensor.tracked_output(data, out_shape, a.dtype, a.device, [a, b], fn(g) {
    let ga = Array::make(a.numel(), 0.0)
    let gb = Array::make(b.numel(), 0.0)
    for k in 0..<n {
      if take_a[k] {
        ga[ai[k]] = ga[ai[k]] + g[k]
      } else {
        gb[bi[k]] = gb[bi[k]] + g[k]
      }
    }
    @tensor.acc_grad(a, ga)
    @tensor.acc_grad(b, gb)
  })
}

///|
fn old_fill(
  t : @tensor.Tensor,
  mask : @tensor.Tensor,
) -> @tensor.Tensor raise @core.TorchError {
  let out_shape = @core.broadcast_shape(t.shape, mask.shape)
  let n = @core.numel(out_shape)
  let ti = old_map(out_shape, t.shape)
  let mi = old_map(out_shape, mask.shape)
  let data = Array::make(n, 0.0)
  let keep = Array::make(n, false)
  for k in 0..<n {
    let fill = mask.data[mi[k]] != 0.0
    keep[k] = !fill
    data[k] = if fill { -100.0 } else { t.data[ti[k]] }
  }
  @tensor.tracked_output(data, out_shape, t.dtype, t.device, [t], fn(g) {
    let gt = Array::make(t.numel(), 0.0)
    for k in 0..<n {
      if keep[k] {
        gt[ti[k]] = gt[ti[k]] + g[k]
      }
    }
    @tensor.acc_grad(t, gt)
  })
}

///|
fn old_pick(
  t : @tensor.Tensor,
  mask : @tensor.Tensor,
) -> @tensor.Tensor raise @core.TorchError {
  let out_shape = @core.broadcast_shape(t.shape, mask.shape)
  let n = @core.numel(out_shape)
  let ti = old_map(out_shape, t.shape)
  let mi = old_map(out_shape, mask.shape)
  let picked = Array(capacity=n)
  for k in 0..<n {
    if mask.data[mi[k]] != 0.0 {
      picked.push(ti[k])
    }
  }
  let m = picked.length()
  let data = Array::make(m, 0.0)
  for j in 0..<m {
    data[j] = t.data[picked[j]]
  }
  @tensor.tracked_output(data, [m], t.dtype, t.device, [t], fn(g) {
    let gt = Array::make(t.numel(), 0.0)
    for j in 0..<m {
      gt[picked[j]] = gt[picked[j]] + g[j]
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
fn data_vals(
  shape : Array[Int32],
  seed : Int32,
) -> Array[Double] raise @core.TorchError {
  let n = @core.numel(shape)
  Array::makei(n, i => ((i * seed % 31).to_double() - 15.0) * 0.0625)
}

///|
fn mask_vals(
  shape : Array[Int32],
  seed : Int32,
) -> Array[Double] raise @core.TorchError {
  let n = @core.numel(shape)
  Array::makei(n, i => if i * seed % 3 == 0 { 0.0 } else { 1.0 })
}

///|
fn measure(
  label : String,
  old_fn : () -> @tensor.Tensor raise @core.TorchError,
  new_fn : () -> @tensor.Tensor raise @core.TorchError,
) -> Unit raise @core.TorchError {
  let old_out = old_fn()
  let new_out = new_fn()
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
  let old_ms = best_ms(fn() raise @core.TorchError { ignore(old_fn()) })
  let new_ms = best_ms(fn() raise @core.TorchError { ignore(new_fn()) })
  println(
    "\{label}: old=\{old_ms} ms new=\{new_ms} ms speedup=\{old_ms / new_ms}x mismatches=\{mismatches}",
  )
}

///|
fn run() -> Unit raise @core.TorchError {
  println(
    "recorded identity-map A/B (native release, best of \{ROUNDS}, \{ITERS} iterations per round)",
  )
  // comparison masks: full-shape operands, old route built two division maps
  let eq_a = @tensor.Tensor::from_data(data_vals([512, 768], 17), [512, 768])
  let eq_b = @tensor.Tensor::from_data(data_vals([512, 768], 11), [512, 768])
  measure(
    "equal_mask [512,768] vs [512,768]",
    fn() raise @core.TorchError { old_cmp(eq_a, eq_b, false) },
    fn() raise @core.TorchError { @ops.equal_mask(eq_a, eq_b) },
  )
  measure(
    "less [512,768] vs [512,768]",
    fn() raise @core.TorchError { old_cmp(eq_a, eq_b, true) },
    fn() raise @core.TorchError { @ops.less(eq_a, eq_b) },
  )
  let cmp_bias = @tensor.Tensor::from_data(data_vals([768], 11), [768])
  measure(
    "less [512,768] vs [768]",
    fn() raise @core.TorchError { old_cmp(eq_a, cmp_bias, true) },
    fn() raise @core.TorchError { @ops.less(eq_a, cmp_bias) },
  )
  // maximum: same shape (two identity maps skipped) and bias broadcast (one)
  let mx_b = @tensor.Tensor::from_data(data_vals([512, 768], 11), [512, 768])
  measure(
    "maximum [512,768] vs [512,768]",
    fn() raise @core.TorchError { old_max(eq_a, mx_b) },
    fn() raise @core.TorchError { @ops.maximum(eq_a, mx_b) },
  )
  measure(
    "maximum [512,768] vs [768]",
    fn() raise @core.TorchError { old_max(eq_a, cmp_bias) },
    fn() raise @core.TorchError { @ops.maximum(eq_a, cmp_bias) },
  )
  // select: three full-shape operands (three identity maps skipped) and a mixed one
  let cond = @tensor.Tensor::from_data(mask_vals([512, 768], 5), [512, 768])
  let sel_a = @tensor.Tensor::from_data(data_vals([512, 768], 7), [512, 768])
  let sel_b = @tensor.Tensor::from_data(data_vals([512, 768], 11), [512, 768])
  measure(
    "select cond/a/b [512,768]",
    fn() raise @core.TorchError { old_select(cond, sel_a, sel_b) },
    fn() raise @core.TorchError { @ops.select(cond, sel_a, sel_b) },
  )
  let sel_col = @tensor.Tensor::from_data(data_vals([768], 11), [768])
  measure(
    "select cond[512,768] a[512,768] b[768]",
    fn() raise @core.TorchError { old_select(cond, sel_a, sel_col) },
    fn() raise @core.TorchError { @ops.select(cond, sel_a, sel_col) },
  )
  // masked_fill: same shape and row-broadcast mask
  let fill_t = @tensor.Tensor::from_data(data_vals([512, 768], 7), [512, 768])
  let fill_mask = @tensor.Tensor::from_data(mask_vals([512, 768], 5), [512, 768])
  measure(
    "masked_fill [512,768] mask[512,768]",
    fn() raise @core.TorchError { old_fill(fill_t, fill_mask) },
    fn() raise @core.TorchError {
      @ops.masked_fill(fill_t, fill_mask, value=-100.0)
    },
  )
  let row_mask = @tensor.Tensor::from_data(mask_vals([512, 1], 5), [512, 1])
  measure(
    "masked_fill [512,768] mask[512,1]",
    fn() raise @core.TorchError { old_fill(fill_t, row_mask) },
    fn() raise @core.TorchError {
      @ops.masked_fill(fill_t, row_mask, value=-100.0)
    },
  )
  // masked_select: same shape and column-broadcast mask
  measure(
    "masked_select [512,768] mask[512,768]",
    fn() raise @core.TorchError { old_pick(fill_t, fill_mask) },
    fn() raise @core.TorchError { @ops.masked_select(fill_t, fill_mask) },
  )
  let col_mask = @tensor.Tensor::from_data(mask_vals([1, 768], 5), [1, 768])
  measure(
    "masked_select [512,768] mask[1,768]",
    fn() raise @core.TorchError { old_pick(fill_t, col_mask) },
    fn() raise @core.TorchError { @ops.masked_select(fill_t, col_mask) },
  )
}

///|
fn main {
  run() catch {
    e => println("identitybench failed: \{e.to_str()}")
  }
}
