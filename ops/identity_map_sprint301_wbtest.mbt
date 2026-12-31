///|
/// S301: `optional_broadcast_index_map` lifts 0.1.455's "an operand that already
/// has the output shape needs no index map" rule out of `binary_op` and applies
/// it to every remaining broadcast pass: comparison masks (`cmp_mask`),
/// `maximum`/`minimum` (`extremum`), `select`, `masked_fill` and
/// `masked_select`. Outputs, gradients, NaN/tie rules, no_grad behaviour and
/// refusal messages must stay exactly what the old double-map route produced.

///|
/// The pre-0.1.455 map: every target coordinate is `flat / out_stride % out_dim`.
/// Kept here as the independent reference (the odometer map has its own
/// bit-for-bit comparison in `broadcast_odometer_sprint300_wbtest.mbt`), so these
/// tests check the *skip-identity* rule against the oldest known-good mapping.
fn s301_old_map(
  out_shape : Array[Int32],
  target : Array[Int32],
) -> Array[Int32] raise @core.TorchError {
  let n = numel_of(out_shape)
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
fn s301_expect_none(
  out_shape : Array[Int32],
  target : Array[Int32],
) -> Unit raise {
  match optional_broadcast_index_map(out_shape, target) {
    None => ()
    Some(_) => fail("expected None when target already has the output shape")
  }
}

///|
fn s301_expect_some(
  out_shape : Array[Int32],
  target : Array[Int32],
) -> Unit raise {
  let want = s301_old_map(out_shape, target)
  match optional_broadcast_index_map(out_shape, target) {
    None => fail("expected Some for a broadcast operand")
    Some(m) => {
      assert_eq(m.length(), want.length())
      for i in 0..<want.length() {
        assert_eq(m[i], want[i])
      }
    }
  }
}

///|
test "s301 optional_broadcast_index_map is None only for an identical shape" {
  // identical shapes: no map, including rank 0 and empty outputs
  s301_expect_none([4, 6], [4, 6])
  s301_expect_none([7], [7])
  s301_expect_none([2, 3, 4], [2, 3, 4])
  s301_expect_none([], [])
  s301_expect_none([2, 0, 3], [2, 0, 3])
  s301_expect_none([0], [0])
  // any shorter / stretched / scalar operand still gets a map whose values match
  // the old division formula
  s301_expect_some([4, 6], [6])
  s301_expect_some([4, 6], [4, 1])
  s301_expect_some([4, 6], [1, 6])
  s301_expect_some([4, 6], [])
  s301_expect_some([2, 3, 4], [3, 4])
  s301_expect_some([2, 3, 4], [1, 1, 4])
  s301_expect_some([2, 3, 4], [2, 1, 1])
  s301_expect_some([3, 4, 5, 2], [3, 1, 5, 1])
  s301_expect_some([7], [])
  // a leading size-1 axis the operand does not carry still differs in rank:
  // the shape is not identical, so it takes the map path (the map is identity)
  s301_expect_some([1, 4, 6], [4, 6])
  // empty outputs with a shorter target: map is Some but zero-length
  s301_expect_some([2, 0, 3], [1, 0, 1])
  s301_expect_some([2, 0], [2, 1])
}

///|
fn s301_vals(
  shape : Array[Int32],
  seed : Int32,
  dtype : @core.DType,
) -> @tensor.Tensor raise {
  let n = @core.numel(shape) catch { _ => 0 }
  let vals = Array::makei(n, i => {
    let raw = ((i * (seed + 3) % 31).to_double() - 15.0) * 0.25 + 1.0
    raw
  })
  @tensor.Tensor::from_data(vals, shape, dtype~)
}

///|
fn s301_leaf(
  shape : Array[Int32],
  seed : Int32,
  dtype : @core.DType,
) -> @tensor.Tensor raise {
  let t = s301_vals(shape, seed, dtype)
  @tensor.Tensor::from_data(t.data, shape, dtype~, requires_grad=true)
}

///|
fn s301_mask_vals(shape : Array[Int32], seed : Int32) -> Array[Double] {
  let n = @core.numel(shape) catch { _ => 0 }
  Array::makei(n, i => {
    let m = i * seed % 5
    if m == 0 {
      0.0
    } else if m == 1 {
      1.0
    } else if m == 2 {
      -1.5
    } else if m == 3 {
      0.0
    } else {
      2.0
    }
  })
}

///|
fn s301_mask(
  shape : Array[Int32],
  seed : Int32,
  dtype : @core.DType,
) -> @tensor.Tensor raise {
  let vals = if dtype == @core.BOOL {
    let n = @core.numel(shape) catch { _ => 0 }
    Array::makei(n, i => if i % 2 == 0 { 1.0 } else { 0.0 })
  } else {
    s301_mask_vals(shape, seed)
  }
  @tensor.Tensor::from_data(vals, shape, dtype~)
}

///|
fn s301_cmp_data(got : @tensor.Tensor, want : @tensor.Tensor) -> Unit raise {
  assert_eq(got.shape, want.shape)
  assert_true(got.dtype == want.dtype)
  assert_eq(got.numel(), want.numel())
  for i in 0..<want.numel() {
    let x = want.data[i]
    let y = got.data[i]
    assert_true(x.is_nan() == y.is_nan())
    if !x.is_nan() {
      assert_eq(y, x)
    }
  }
}

///|
fn s301_grad_like(t : @tensor.Tensor) -> @tensor.Tensor raise {
  let n = t.numel()
  let vals = Array::makei(n, i => ((i * 5 % 19).to_double() - 9.0) * 0.125)
  @tensor.Tensor::from_data(vals, t.shape, dtype=t.dtype)
}

///|
fn s301_cmp_grads(
  name : String,
  new_leaf : @tensor.Tensor,
  old_leaf : @tensor.Tensor,
  size : Int32,
) -> Unit raise {
  let gn = match new_leaf.grad {
    Some(x) => x
    None => fail("new grad missing: " + name)
  }
  let go = match old_leaf.grad {
    Some(x) => x
    None => fail("old grad missing: " + name)
  }
  assert_eq(gn.length(), size)
  assert_eq(go.length(), size)
  for i in 0..<size {
    assert_eq(gn[i], go[i])
  }
}

///|
fn s301_new_cmp(
  a : @tensor.Tensor,
  b : @tensor.Tensor,
  kind : Int32,
) -> @tensor.Tensor raise {
  match kind {
    0 => equal_mask(a, b)
    1 => less(a, b)
    2 => greater(a, b)
    3 => less_equal(a, b)
    _ => greater_equal(a, b)
  }
}

///|
fn s301_old_cmp(
  a : @tensor.Tensor,
  b : @tensor.Tensor,
  kind : Int32,
) -> Array[Double] raise {
  let out_shape = @core.broadcast_shape(a.shape, b.shape)
  let n = numel_of(out_shape)
  let ai = s301_old_map(out_shape, a.shape)
  let bi = s301_old_map(out_shape, b.shape)
  let data = Array::make(n, 0.0)
  for k in 0..<n {
    let x = a.data[ai[k]]
    let y = b.data[bi[k]]
    let hit = match kind {
      0 => x == y
      1 => x < y
      2 => x > y
      3 => x <= y
      _ => x >= y
    }
    data[k] = if hit { 1.0 } else { 0.0 }
  }
  data
}

///|
fn s301_cmp_forward(
  sa : Array[Int32],
  sb : Array[Int32],
  kind : Int32,
  dtype : @core.DType,
) -> Unit raise {
  let a = s301_vals(sa, 5, dtype)
  let b = s301_vals(sb, 11, dtype)
  let got = s301_new_cmp(a, b, kind)
  let want = s301_old_cmp(a, b, kind)
  assert_eq(got.shape, @core.broadcast_shape(sa, sb))
  assert_true(got.dtype == @core.F32)
  assert_false(got.requires_grad)
  assert_eq(got.numel(), want.length())
  for i in 0..<want.length() {
    assert_eq(got.data[i], want[i])
  }
}

///|
test "s301 comparison masks forward match the old map route" {
  for kind in 0..<5 {
    for dtype in [@core.F32, @core.I32] {
      // same shape on both sides: no map at all
      s301_cmp_forward([4, 6], [4, 6], kind, dtype)
      s301_cmp_forward([3], [3], kind, dtype)
      // bias / row / column broadcast on either side
      s301_cmp_forward([4, 6], [6], kind, dtype)
      s301_cmp_forward([6], [4, 6], kind, dtype)
      s301_cmp_forward([4, 6], [4, 1], kind, dtype)
      s301_cmp_forward([4, 6], [1, 6], kind, dtype)
      // scalar operand on either side
      s301_cmp_forward([4, 6], [], kind, dtype)
      s301_cmp_forward([], [4, 6], kind, dtype)
      // rank-3 and rank-4 mixed stretches
      s301_cmp_forward([2, 3, 4], [2, 1, 4], kind, dtype)
      s301_cmp_forward([2, 3, 4], [4], kind, dtype)
      s301_cmp_forward([2, 1, 4], [2, 3, 4], kind, dtype)
      s301_cmp_forward([3, 4, 5, 2], [3, 1, 5, 1], kind, dtype)
      s301_cmp_forward([1, 4, 1, 2], [3, 4, 5, 2], kind, dtype)
      // empty outputs stay empty on both sides
      s301_cmp_forward([2, 0], [2, 1], kind, dtype)
      s301_cmp_forward([2, 0], [2, 0], kind, dtype)
    }
  }
  // equal_mask(x, x) on identical shapes is the all-ones mask without any map
  let x = @tensor.Tensor::from_data([1.0, -0.0, 0.0 / 0.0, 2.5], [2, 2])
  let same = equal_mask(x, x)
  // NaN == NaN is false, so the NaN cell stays 0
  assert_eq(same.data, [1.0, 1.0, 0.0, 1.0])
}

///|
fn s301_old_extremum(
  a : @tensor.Tensor,
  b : @tensor.Tensor,
  take_bigger : Bool,
) -> @tensor.Tensor raise {
  let out_shape = @core.broadcast_shape(a.shape, b.shape)
  let n = numel_of(out_shape)
  let ai = s301_old_map(out_shape, a.shape)
  let bi = s301_old_map(out_shape, b.shape)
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
      let left_wins = if take_bigger { av > bv } else { av < bv }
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
fn s301_extremum_case(
  sa : Array[Int32],
  sb : Array[Int32],
  take_bigger : Bool,
) -> Unit raise {
  // forward only (no grad leaves)
  let a0 = s301_vals(sa, 7, @core.F32)
  let b0 = s301_vals(sb, 13, @core.F32)
  let got0 = if take_bigger { maximum(a0, b0) } else { minimum(a0, b0) }
  let want0 = s301_old_extremum(a0, b0, take_bigger)
  s301_cmp_data(got0, want0)
  assert_false(got0.requires_grad)
  // forward + backward with independent leaves on both routes
  let na = s301_leaf(sa, 7, @core.F32)
  let nb = s301_leaf(sb, 13, @core.F32)
  let oa = s301_leaf(sa, 7, @core.F32)
  let ob = s301_leaf(sb, 13, @core.F32)
  let got = if take_bigger { maximum(na, nb) } else { minimum(na, nb) }
  let want = s301_old_extremum(oa, ob, take_bigger)
  s301_cmp_data(got, want)
  let g = s301_grad_like(got)
  got.backward_with(g)
  want.backward_with(g)
  s301_cmp_grads("a", na, oa, na.numel())
  s301_cmp_grads("b", nb, ob, nb.numel())
}

///|
test "s301 maximum and minimum forward/backward match the old map route" {
  for take_bigger in [true, false] {
    s301_extremum_case([4, 6], [4, 6], take_bigger)
    s301_extremum_case([3], [3], take_bigger)
    s301_extremum_case([4, 6], [6], take_bigger)
    s301_extremum_case([6], [4, 6], take_bigger)
    s301_extremum_case([4, 6], [4, 1], take_bigger)
    s301_extremum_case([4, 6], [1, 6], take_bigger)
    s301_extremum_case([4, 6], [], take_bigger)
    s301_extremum_case([], [4, 6], take_bigger)
    s301_extremum_case([2, 3, 4], [2, 1, 4], take_bigger)
    s301_extremum_case([2, 3, 4], [4], take_bigger)
    s301_extremum_case([2, 1, 4], [2, 3, 4], take_bigger)
    s301_extremum_case([3, 4, 5, 2], [3, 1, 5, 1], take_bigger)
    s301_extremum_case([1, 4, 1, 2], [3, 4, 5, 2], take_bigger)
  }
  // empty outputs: forward agrees and stays empty
  let a0 = s301_vals([2, 0], 7, @core.F32)
  let b0 = s301_vals([2, 1], 13, @core.F32)
  let got = maximum(a0, b0)
  let want = s301_old_extremum(a0, b0, true)
  s301_cmp_data(got, want)
  assert_eq(got.numel(), 0)
}

///|
fn s301_old_select(
  condition : @tensor.Tensor,
  a : @tensor.Tensor,
  b : @tensor.Tensor,
) -> @tensor.Tensor raise {
  let out_shape = @core.broadcast_shape(
    @core.broadcast_shape(condition.shape, a.shape),
    b.shape,
  )
  let n = numel_of(out_shape)
  let ci = s301_old_map(out_shape, condition.shape)
  let ai = s301_old_map(out_shape, a.shape)
  let bi = s301_old_map(out_shape, b.shape)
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
fn s301_select_case(
  sc : Array[Int32],
  sa : Array[Int32],
  sb : Array[Int32],
  cond_dtype : @core.DType,
) -> Unit raise {
  let cond = s301_mask(sc, 3, cond_dtype)
  let got0 = select(
    cond,
    s301_vals(sa, 5, @core.F32),
    s301_vals(sb, 11, @core.F32),
  )
  let want0 = s301_old_select(
    cond,
    s301_vals(sa, 5, @core.F32),
    s301_vals(sb, 11, @core.F32),
  )
  s301_cmp_data(got0, want0)
  assert_false(got0.requires_grad)
  let na = s301_leaf(sa, 5, @core.F32)
  let nb = s301_leaf(sb, 11, @core.F32)
  let oa = s301_leaf(sa, 5, @core.F32)
  let ob = s301_leaf(sb, 11, @core.F32)
  let got = select(cond, na, nb)
  let want = s301_old_select(cond, oa, ob)
  s301_cmp_data(got, want)
  let g = s301_grad_like(got)
  got.backward_with(g)
  want.backward_with(g)
  s301_cmp_grads("a", na, oa, na.numel())
  s301_cmp_grads("b", nb, ob, nb.numel())
}

///|
test "s301 select forward/backward match the old map route" {
  s301_select_case([4, 6], [4, 6], [4, 6], @core.F32)
  s301_select_case([4, 6], [4, 6], [4, 6], @core.BOOL)
  s301_select_case([3], [3], [3], @core.F32)
  // scalar condition: picks one branch everywhere
  s301_select_case([], [4, 6], [4, 6], @core.F32)
  s301_select_case([], [4, 6], [4, 6], @core.BOOL)
  // scalar data on one side
  s301_select_case([4, 6], [], [4, 6], @core.F32)
  s301_select_case([4, 6], [4, 6], [], @core.F32)
  // mixed broadcast: condition rows, data columns
  s301_select_case([4, 1], [4, 6], [1, 6], @core.F32)
  s301_select_case([4, 6], [6], [4, 1], @core.F32)
  s301_select_case([6], [4, 6], [], @core.F32)
  // rank-3 and rank-4
  s301_select_case([2, 3, 4], [2, 1, 4], [4], @core.F32)
  s301_select_case([2, 1, 4], [2, 3, 4], [3, 4], @core.F32)
  s301_select_case([3, 4, 5, 2], [3, 1, 5, 1], [5, 2], @core.F32)
  s301_select_case([1, 4, 1, 2], [3, 4, 5, 2], [5, 2], @core.F32)
  // empty output: forward agrees
  let empty_cond = s301_mask([2, 0], 3, @core.F32)
  let got = select(
    empty_cond,
    s301_vals([2, 1], 5, @core.F32),
    s301_vals([2, 0], 11, @core.F32),
  )
  let want = s301_old_select(
    empty_cond,
    s301_vals([2, 1], 5, @core.F32),
    s301_vals([2, 0], 11, @core.F32),
  )
  s301_cmp_data(got, want)
  assert_eq(got.numel(), 0)
}

///|
fn s301_old_masked_fill(
  t : @tensor.Tensor,
  mask : @tensor.Tensor,
  value : Double,
) -> @tensor.Tensor raise {
  let out_shape = @core.broadcast_shape(t.shape, mask.shape)
  let n = numel_of(out_shape)
  let ti = s301_old_map(out_shape, t.shape)
  let mi = s301_old_map(out_shape, mask.shape)
  let data = Array::make(n, 0.0)
  let keep = Array::make(n, false)
  for k in 0..<n {
    let fill = mask.data[mi[k]] != 0.0
    keep[k] = !fill
    data[k] = if fill { value } else { t.data[ti[k]] }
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
fn s301_masked_fill_case(
  st : Array[Int32],
  sm : Array[Int32],
  mask_dtype : @core.DType,
) -> Unit raise {
  let mask = s301_mask(sm, 7, mask_dtype)
  let got0 = masked_fill(s301_vals(st, 5, @core.F32), mask, value=-100.0)
  let want0 = s301_old_masked_fill(s301_vals(st, 5, @core.F32), mask, -100.0)
  s301_cmp_data(got0, want0)
  assert_false(got0.requires_grad)
  let nt = s301_leaf(st, 5, @core.F32)
  let ot = s301_leaf(st, 5, @core.F32)
  let got = masked_fill(nt, mask, value=-100.0)
  let want = s301_old_masked_fill(ot, mask, -100.0)
  s301_cmp_data(got, want)
  let g = s301_grad_like(got)
  got.backward_with(g)
  want.backward_with(g)
  s301_cmp_grads("t", nt, ot, nt.numel())
}

///|
test "s301 masked_fill forward/backward match the old map route" {
  s301_masked_fill_case([4, 6], [4, 6], @core.F32)
  s301_masked_fill_case([4, 6], [4, 6], @core.BOOL)
  s301_masked_fill_case([4, 6], [4, 1], @core.F32)
  s301_masked_fill_case([4, 6], [1, 6], @core.F32)
  s301_masked_fill_case([4, 1], [4, 6], @core.F32)
  s301_masked_fill_case([4, 6], [6], @core.F32)
  s301_masked_fill_case([4, 6], [], @core.F32)
  s301_masked_fill_case([4, 6], [], @core.BOOL)
  s301_masked_fill_case([2, 3, 4], [2, 1, 4], @core.F32)
  s301_masked_fill_case([3, 4, 5, 2], [3, 1, 5, 1], @core.F32)
  s301_masked_fill_case([1, 4, 1, 2], [3, 4, 5, 2], @core.F32)
  // empty output: forward agrees
  let mask = s301_mask([2, 1], 7, @core.F32)
  let got = masked_fill(s301_vals([2, 0], 5, @core.F32), mask, value=-100.0)
  let want = s301_old_masked_fill(s301_vals([2, 0], 5, @core.F32), mask, -100.0)
  s301_cmp_data(got, want)
  assert_eq(got.numel(), 0)
}

///|
fn s301_old_masked_select(
  t : @tensor.Tensor,
  mask : @tensor.Tensor,
) -> @tensor.Tensor raise {
  let out_shape = @core.broadcast_shape(t.shape, mask.shape)
  let n = numel_of(out_shape)
  let ti = s301_old_map(out_shape, t.shape)
  let mi = s301_old_map(out_shape, mask.shape)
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
fn s301_masked_select_case(
  st : Array[Int32],
  sm : Array[Int32],
  mask_dtype : @core.DType,
) -> Unit raise {
  let mask = s301_mask(sm, 7, mask_dtype)
  let got0 = masked_select(s301_vals(st, 5, @core.F32), mask)
  let want0 = s301_old_masked_select(s301_vals(st, 5, @core.F32), mask)
  s301_cmp_data(got0, want0)
  assert_false(got0.requires_grad)
  let nt = s301_leaf(st, 5, @core.F32)
  let ot = s301_leaf(st, 5, @core.F32)
  let got = masked_select(nt, mask)
  let want = s301_old_masked_select(ot, mask)
  s301_cmp_data(got, want)
  if got.numel() > 0 {
    let g = s301_grad_like(got)
    got.backward_with(g)
    want.backward_with(g)
    s301_cmp_grads("t", nt, ot, nt.numel())
  }
}

///|
test "s301 masked_select forward/backward match the old map route" {
  s301_masked_select_case([4, 6], [4, 6], @core.F32)
  s301_masked_select_case([4, 6], [4, 6], @core.BOOL)
  s301_masked_select_case([3], [3], @core.F32)
  // mask broadcast over the rows / columns
  s301_masked_select_case([4, 6], [4, 1], @core.F32)
  s301_masked_select_case([4, 6], [1, 6], @core.BOOL)
  s301_masked_select_case([4, 6], [6], @core.F32)
  // scalar mask (all or nothing) and scalar data
  s301_masked_select_case([4, 6], [], @core.F32)
  s301_masked_select_case([], [4, 6], @core.F32)
  s301_masked_select_case([], [4, 6], @core.BOOL)
  // data broadcast against a full-shape mask
  s301_masked_select_case([6], [4, 6], @core.F32)
  s301_masked_select_case([4, 1], [4, 6], @core.BOOL)
  // rank-3 and rank-4
  s301_masked_select_case([2, 3, 4], [2, 1, 4], @core.F32)
  s301_masked_select_case([3, 4, 5, 2], [3, 1, 5, 1], @core.BOOL)
  // empty output: nothing selected, result is the zero-length vector
  let empty_mask = s301_mask([2, 0], 7, @core.F32)
  let got = masked_select(s301_vals([2, 0], 5, @core.F32), empty_mask)
  let want = s301_old_masked_select(s301_vals([2, 0], 5, @core.F32), empty_mask)
  s301_cmp_data(got, want)
  assert_eq(got.shape, [0])
}

///|
test "s301 special values, no_grad and refusals stay unchanged" {
  // NaN and ties: maximum keeps a NaN from either side, a plain tie keeps `a`
  // and splits the gradient in half; compare against the old route cell by cell.
  let a = @tensor.Tensor::from_data([0.0 / 0.0, 1.0, 1.0, -0.0, 0.0, 3.0], [
    2, 3,
  ])
  let b = @tensor.Tensor::from_data([2.0, 0.0 / 0.0, 1.0, 0.0, -0.0, -1.0], [
    2, 3,
  ])
  for take_bigger in [true, false] {
    let got = if take_bigger { maximum(a, b) } else { minimum(a, b) }
    let want = s301_old_extremum(a, b, take_bigger)
    s301_cmp_data(got, want)
  }
  let mx = maximum(a, b)
  assert_true(mx.data[0].is_nan())
  assert_true(mx.data[1].is_nan())
  assert_eq(mx.data[2], 1.0)
  assert_eq(mx.data[5], 3.0)
  // select reads any non-zero condition as true, NaN included
  let cond = @tensor.Tensor::from_data([0.0 / 0.0, 0.0, -1.5, 1.0], [2, 2])
  let sa = @tensor.Tensor::from_data([1.0, 2.0, 3.0, 4.0], [2, 2])
  let sb = @tensor.Tensor::from_data([10.0, 20.0, 30.0, 40.0], [2, 2])
  let picked = select(cond, sa, sb)
  s301_cmp_data(picked, s301_old_select(cond, sa, sb))
  assert_eq(picked.data, [1.0, 20.0, 3.0, 4.0])
  // no_grad around full-shape operands: no graph node, no grad flag, values kept
  let x = @tensor.Tensor::from_data(
    [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
    [2, 3],
    requires_grad=true,
  )
  let y = @tensor.Tensor::from_data(
    [6.0, 5.0, 4.0, 3.0, 2.0, 1.0],
    [2, 3],
    requires_grad=true,
  )
  let mask = @tensor.Tensor::from_data([0.0, 1.0, 0.0, 1.0, 0.0, 1.0], [2, 3])
  let ng_max = @core.no_grad(fn() raise @core.TorchError { maximum(x, y) })
  let ng_sel = @core.no_grad(fn() raise @core.TorchError { select(mask, x, y) })
  let ng_fill = @core.no_grad(fn() raise @core.TorchError {
    masked_fill(x, mask, value=-1.0)
  })
  let ng_pick = @core.no_grad(fn() raise @core.TorchError {
    masked_select(x, mask)
  })
  assert_false(ng_max.requires_grad)
  assert_eq(ng_max.graph_size(), 1)
  assert_false(ng_sel.requires_grad)
  assert_eq(ng_sel.graph_size(), 1)
  assert_false(ng_fill.requires_grad)
  assert_eq(ng_fill.graph_size(), 1)
  assert_false(ng_pick.requires_grad)
  assert_eq(ng_pick.graph_size(), 1)
  s301_cmp_data(ng_sel, s301_old_select(mask, x, y))
  s301_cmp_data(ng_fill, s301_old_masked_fill(x, mask, -1.0))
  s301_cmp_data(ng_pick, s301_old_masked_select(x, mask))
  // dtype and mask refusals keep their messages
  let i32 = @tensor.zeros([2, 3], dtype=@core.I32)
  let cmp_msg = try {
    ignore(less(x, i32))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(
    cmp_msg, "DTypeMismatch: operands have different dtypes: f32 vs i32",
  )
  let max_msg = try {
    ignore(maximum(x, i32))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(
    max_msg, "DTypeMismatch: operands have different dtypes: f32 vs i32",
  )
  let mask_msg = try {
    ignore(select(i32, x, y))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(
    mask_msg, "DTypeMismatch: operands have different dtypes: f32 vs i32",
  )
  let fill_msg = try {
    ignore(masked_fill(x, i32))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(
    fill_msg, "DTypeMismatch: operands have different dtypes: f32 vs i32",
  )
  let pick_msg = try {
    ignore(masked_select(x, i32))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(
    pick_msg, "DTypeMismatch: operands have different dtypes: f32 vs i32",
  )
  // bool is a mask, not a number: maximum still refuses it by name
  let bmask = @tensor.Tensor::from_data(
    [1.0, 0.0, 1.0, 0.0],
    [2, 2],
    dtype=@core.BOOL,
  )
  let bool_msg = try {
    ignore(maximum(bmask, bmask))
    ""
  } catch {
    e => e.to_str()
  }
  assert_true(
    bool_msg.contains(
      "maximum on a bool tensor is not defined: bool is a mask, not a number",
    ),
  )
}
