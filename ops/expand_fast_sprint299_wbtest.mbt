///|
/// S299: `ops.expand` now builds its source map with an incremental odometer
/// instead of `broadcast_index_map`'s per-element/per-axis division and modulus.
/// The source map, output values and backward accumulation must stay identical
/// to the old walk across shapes, widened axes, prepended axes and dtypes, and
/// the refusal wording is unchanged.

///|
fn s299_old_expand(
  t : @tensor.Tensor,
  shape : Array[Int32],
) -> @tensor.Tensor raise @core.TorchError {
  let rank = t.rank()
  let out_rank = shape.length()
  if out_rank < rank {
    raise @core.InvalidArgument(
      "expand cannot drop axes: source has \{rank}, target has \{out_rank}",
    )
  }
  let shift = out_rank - rank
  for k in 0..<out_rank {
    let want = shape[k]
    let have = if k < shift { 1 } else { t.shape[k - shift] }
    if want < 0 {
      continue
    }
    if have != want && have != 1 {
      raise @core.InvalidArgument(
        "expand cannot widen axis \{k} from \{have} to \{want}: only size 1 can grow",
      )
    }
  }
  let out_shape = Array::make(out_rank, 0)
  for k in 0..<out_rank {
    let have = if k < shift { 1 } else { t.shape[k - shift] }
    out_shape[k] = if shape[k] < 0 { have } else { shape[k] }
  }
  let n = numel_of(out_shape)
  let map = broadcast_index_map(out_shape, t.shape)
  let data = Array::make(n, 0.0)
  for flat in 0..<n {
    data[flat] = t.data[map[flat]]
  }
  @tensor.tracked_output(data, out_shape, t.dtype, t.device, [t], fn(g) {
    let gt = Array::make(t.numel(), 0.0)
    for flat in 0..<n {
      gt[map[flat]] = gt[map[flat]] + g[flat]
    }
    @tensor.acc_grad(t, gt)
  })
}

///|
fn s299_cmp_forward(
  shape : Array[Int32],
  target : Array[Int32],
  dtype : @core.DType,
) -> Unit raise {
  let n = @core.numel(shape)
  let vals = Array::makei(n, i => ((i * 13 % 29).to_double() - 14.0) * 0.1875)
  let t = @tensor.Tensor::from_data(vals, shape, dtype~)
  let old = s299_old_expand(t, target)
  let fresh = expand(t, target)
  assert_eq(fresh.shape, old.shape)
  assert_true(fresh.dtype == old.dtype)
  assert_eq(fresh.numel(), old.numel())
  assert_false(fresh.requires_grad)
  for i in 0..<old.numel() {
    assert_eq(fresh.data[i], old.data[i])
  }
}

///|
test "s298 expand forward matches old generic map across shapes and dtypes" {
  for dtype in [@core.F32, @core.F64, @core.F16, @core.BF16, @core.I32] {
    s299_cmp_forward([3], [4, 3], dtype)
    s299_cmp_forward([1, 4, 1], [2, 4, 3], dtype)
    s299_cmp_forward([3, 1], [-1, 5], dtype)
    s299_cmp_forward([1], [6], dtype)
    s299_cmp_forward([2, 1, 4, 1], [2, 3, 4, 5], dtype)
    s299_cmp_forward([5, 1, 2], [5, 6, 2], dtype)
    s299_cmp_forward([1, 1, 1], [3, 4, 5], dtype)
    s299_cmp_forward([2, 3], [2, 3], dtype)
  }
  // rank-0 scalar expanded into a matrix
  s299_cmp_forward([], [2, 3], @core.F32)
  // empty source axis keeps the output empty
  s299_cmp_forward([0, 1], [0, 4], @core.F32)
  s299_cmp_forward([2, 1], [2, 0], @core.F32)
}

///|
fn s299_cmp_backward(shape : Array[Int32], target : Array[Int32]) -> Unit raise {
  let n = @core.numel(shape)
  let vals = Array::makei(n, i => ((i * 7 % 23).to_double() - 11.0) * 0.125)
  let dt = @tensor.Tensor::from_data(vals, shape, requires_grad=true)
  let dr = @tensor.Tensor::from_data(vals, shape, requires_grad=true)
  let got = expand(dt, target)
  let want = s299_old_expand(dr, target)
  assert_eq(got.shape, want.shape)
  for i in 0..<want.numel() {
    assert_eq(got.data[i], want.data[i])
  }
  let gn = got.numel()
  let gvals = Array::makei(gn, i => ((i * 5 % 17).to_double() - 8.0) * 0.25)
  let g = @tensor.Tensor::from_data(gvals, target)
  got.backward_with(g)
  want.backward_with(g)
  let gg = match dt.grad {
    Some(a) => a
    None => fail("expanded input grad missing")
  }
  let wg = match dr.grad {
    Some(a) => a
    None => fail("reference input grad missing")
  }
  assert_eq(gg.length(), wg.length())
  for i in 0..<gg.length() {
    assert_eq(gg[i], wg[i])
  }
}

///|
test "s298 expand backward gradients match old map bit-for-bit" {
  s299_cmp_backward([1, 4, 1], [2, 4, 3])
  s299_cmp_backward([2, 1, 4, 1], [2, 3, 4, 5])
  s299_cmp_backward([5, 1, 2], [5, 6, 2])
  s299_cmp_backward([1, 1, 1], [3, 4, 5])
  s299_cmp_backward([1, 4], [0, 4])
}

///|
test "s298 expand no_grad leaf and special values" {
  let t = @tensor.Tensor::from_data(
    [1.0, -0.0, 1.0 / 0.0, -1.0 / 0.0, 0.0 / 0.0, 2.5],
    [3, 1, 2],
    requires_grad=true,
  )
  let got = @core.no_grad(fn() raise @core.TorchError {
    expand(t, [2, 3, 4, 2])
  })
  let want = @core.no_grad(fn() raise @core.TorchError {
    s299_old_expand(t, [2, 3, 4, 2])
  })
  assert_false(got.requires_grad)
  assert_eq(got.graph_size(), 1)
  for i in 0..<want.numel() {
    let a = want.data[i]
    let b = got.data[i]
    assert_true(a.is_nan() == b.is_nan())
    if !a.is_nan() {
      assert_eq(b, a)
      assert_true(1.0 / b == 1.0 / a)
    }
  }
}

///|
test "s298 expand refusals keep their wording" {
  let t = @tensor.ones([2, 3])
  let drop_new = try {
    ignore(expand(t, [3]))
    ""
  } catch {
    e => e.to_str()
  }
  let drop_old = try {
    ignore(s299_old_expand(t, [3]))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(drop_new, drop_old)
  assert_eq(
    drop_new, "InvalidArgument: expand cannot drop axes: source has 2, target has 1",
  )
  let wide_new = try {
    ignore(expand(t, [3, 3]))
    ""
  } catch {
    e => e.to_str()
  }
  let wide_old = try {
    ignore(s299_old_expand(t, [3, 3]))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(wide_new, wide_old)
  assert_eq(
    wide_new, "InvalidArgument: expand cannot widen axis 0 from 2 to 3: only size 1 can grow",
  )
}
