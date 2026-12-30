///|
/// S296: `ops.repeat` now builds its source offset map with an incremental
/// odometer instead of per-element/per-axis division and modulus. The output
/// buffer and the `src` map must stay identical to the old walk, backward must
/// keep the same ascending accumulation order (bit-for-bit gradients), and the
/// refusal wording is unchanged.

///|
fn s296_old_repeat(
  t : @tensor.Tensor,
  repeats : Array[Int32],
) -> @tensor.Tensor raise @core.TorchError {
  let rank = t.rank()
  for r in repeats {
    if r < 0 {
      raise @core.InvalidArgument("repeat count \{r} is negative")
    }
  }
  let out_rank = repeats.length()
  if out_rank < rank {
    raise @core.InvalidArgument(
      "repeat needs at least \{rank} counts, got \{out_rank}",
    )
  }
  let shift = out_rank - rank
  let out_shape = Array::make(out_rank, 0)
  for k in 0..<out_rank {
    let src_dim = if k < shift { 1 } else { t.shape[k - shift] }
    out_shape[k] = src_dim * repeats[k]
  }
  let n = numel_of(out_shape)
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
fn s296_cmp_forward(
  shape : Array[Int32],
  repeats : Array[Int32],
  dtype : @core.DType,
) -> Unit raise {
  let n = @core.numel(shape)
  let vals = Array::makei(n, i => ((i * 13 % 29).to_double() - 14.0) * 0.1875)
  let t = @tensor.Tensor::from_data(vals, shape, dtype~)
  let old = s296_old_repeat(t, repeats)
  let fresh = repeat(t, repeats)
  assert_eq(fresh.shape, old.shape)
  assert_true(fresh.dtype == old.dtype)
  assert_eq(fresh.data.length(), old.data.length())
  assert_false(fresh.requires_grad)
  for i in 0..<old.numel() {
    assert_eq(fresh.data[i], old.data[i])
  }
}

///|
test "s296 repeat forward matches old generic walk across ranks, shapes and dtypes" {
  s296_cmp_forward([7], [4], @core.F32)
  s296_cmp_forward([7], [3], @core.F64)
  s296_cmp_forward([3, 5], [2, 3], @core.F32)
  s296_cmp_forward([3, 5], [2, 3], @core.F16)
  s296_cmp_forward([3, 5], [2, 3], @core.BF16)
  s296_cmp_forward([3, 5], [2, 3], @core.I32)
  // more repeats than rank prepends leading axes
  s296_cmp_forward([3, 4], [2, 1, 3], @core.F32)
  s296_cmp_forward([2, 3], [2, 2, 3, 1], @core.F64)
  // rank-3 / rank-5 with mixed repeat counts on several axes
  s296_cmp_forward([2, 3, 4], [2, 1, 3], @core.F32)
  s296_cmp_forward([2, 1, 3, 1, 2], [1, 4, 2, 3, 1], @core.F32)
  s296_cmp_forward([4, 3], [1, 1], @core.F32)
}

///|
test "s296 repeat backward gradients match old accumulation order" {
  for cfg in 0..<3 {
    let data = Array::makei(24, i => ((i * 7 % 11).to_double() - 5.0) * 0.25)
    let x_old = @tensor.Tensor::from_data(data, [2, 3, 4], requires_grad=true)
    let x_new = @tensor.Tensor::from_data(data, [2, 3, 4], requires_grad=true)
    let repeats = if cfg == 0 {
      [2, 1, 3]
    } else if cfg == 1 {
      [1, 2, 2]
    } else {
      [3, 2, 1]
    }
    let y_old = s296_old_repeat(x_old, repeats)
    let y_new = repeat(x_new, repeats)
    assert_eq(y_new.shape, y_old.shape)
    for i in 0..<y_old.numel() {
      assert_eq(y_new.data[i], y_old.data[i])
    }
    let w = @tensor.Tensor::from_data(
      Array::makei(y_old.numel(), i => (i * 5 % 13).to_double() * 0.125),
      y_old.shape,
    )
    let loss_old = sum(mul(y_old, w))
    loss_old.backward()
    let loss_new = sum(mul(y_new, w))
    loss_new.backward()
    match (x_old.grad, x_new.grad) {
      (Some(go), Some(gn)) => {
        assert_eq(gn.length(), go.length())
        for i in 0..<go.length() {
          assert_eq(gn[i], go[i])
        }
      }
      _ => fail("repeat gradient missing")
    }
  }
  let leaf = repeat(@tensor.Tensor::from_data([1.0, 2.0], [2]), [3])
  assert_false(leaf.requires_grad)
  assert_eq(leaf.graph_size(), 1)
}

///|
test "s296 repeat keeps zero repeats and empty dimensions" {
  s296_cmp_forward([0, 3], [2, 1], @core.F32)
  s296_cmp_forward([3], [0], @core.F32)
  s296_cmp_forward([2, 3], [0, 2], @core.F32)
  s296_cmp_forward([2, 3], [2, 0], @core.F32)
  let empty = @tensor.zeros([0])
  let out = repeat(empty, [2])
  assert_eq(out.shape, [0])
  assert_eq(out.data.length(), 0)
  let x = @tensor.ones([2, 3], requires_grad=true)
  let y = repeat(x, [0, 2])
  assert_eq(y.shape, [0, 6])
}

///|
test "s296 repeat preserves NaN, infinities and signed zero" {
  let vals = [0.0, -0.0, 1.0 / 0.0, -1.0 / 0.0, 0.0 / 0.0, 1.5, -2.25, 0.125]
  let t = @tensor.Tensor::from_data(vals, [2, 4])
  let old = s296_old_repeat(t, [3, 2])
  let fresh = repeat(t, [3, 2])
  assert_eq(fresh.numel(), old.numel())
  for i in 0..<old.numel() {
    let a = old.data[i]
    let b = fresh.data[i]
    assert_true(a.is_nan() == b.is_nan())
    if !a.is_nan() {
      assert_true(a == b)
      assert_true(1.0 / a == 1.0 / b)
    }
  }
}

///|
test "s296 repeat refusals keep their wording" {
  let t = @tensor.ones([2, 3])
  let neg_new = try {
    ignore(repeat(t, [2, -1]))
    ""
  } catch {
    e => e.to_str()
  }
  let neg_old = try {
    ignore(s296_old_repeat(t, [2, -1]))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(neg_new, neg_old)
  assert_eq(neg_new, "InvalidArgument: repeat count -1 is negative")
  let short_new = try {
    ignore(repeat(t, [2]))
    ""
  } catch {
    e => e.to_str()
  }
  let short_old = try {
    ignore(s296_old_repeat(t, [2]))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(short_new, short_old)
  assert_eq(short_new, "InvalidArgument: repeat needs at least 2 counts, got 1")
}
