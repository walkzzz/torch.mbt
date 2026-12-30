///|
/// S300: `ops.broadcast_index_map` walks the output as an odometer (no per-axis
/// division/modulus), and `binary_op`'s broadcast branch no longer allocates an
/// identity map for the operand that already has the output shape. The map,
/// forward values and backward gradients must stay bit-for-bit what the old
/// division-based map produced, across species, dtypes and operand orders.

///|
/// The 0.1.454 map: every target coordinate is `flat / out_stride % out_dim`.
fn s300_old_map(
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
fn s300_cmp_map(out_shape : Array[Int32], target : Array[Int32]) -> Unit raise {
  let got = broadcast_index_map(out_shape, target)
  let want = s300_old_map(out_shape, target)
  assert_eq(got.length(), want.length())
  for i in 0..<want.length() {
    assert_eq(got[i], want[i])
  }
}

///|
test "s300 broadcast_index_map odometer matches the division reference" {
  // trailing, leading, scalar
  s300_cmp_map([2, 3], [3])
  s300_cmp_map([2, 3], [1, 3])
  s300_cmp_map([2, 3], [2, 1])
  s300_cmp_map([2, 3], [])
  s300_cmp_map([2, 3], [2, 3])
  // mixed stretch in the middle
  s300_cmp_map([2, 2, 2], [2, 1, 2])
  s300_cmp_map([3, 2, 4], [3, 1, 4])
  // shorter operand missing leading axes
  s300_cmp_map([2, 3, 4], [3, 4])
  s300_cmp_map([2, 3, 4], [1, 1, 4])
  s300_cmp_map([2, 3, 4], [2, 1, 1])
  s300_cmp_map([2, 3, 4], [1, 4])
  s300_cmp_map([2, 3, 4], [4])
  s300_cmp_map([2, 3, 4], [1])
  // rank-4 with carries crossing several axes at once
  s300_cmp_map([5, 6, 7, 8], [6, 1, 8])
  s300_cmp_map([5, 6, 7, 8], [1, 6, 7, 1])
  s300_cmp_map([5, 6, 7, 8], [7, 8])
  s300_cmp_map([5, 6, 7, 8], [5, 1, 7, 1])
  s300_cmp_map([1, 1, 1, 1], [1, 1, 1, 1])
  s300_cmp_map([4, 1, 3, 1, 2], [4, 1, 1, 1, 2])
  // single axis
  s300_cmp_map([7], [1])
  s300_cmp_map([7], [7])
  s300_cmp_map([7], [])
  // empty outputs: zero elements, map is empty
  s300_cmp_map([2, 0, 3], [1, 0, 1])
  s300_cmp_map([0], [0])
  s300_cmp_map([0], [1])
  s300_cmp_map([2, 0], [2, 1])
}

///|
fn s300_apply(x : Double, y : Double, kind : Int32) -> Double {
  match kind {
    0 => x + y
    1 => x - y
    2 => x * y
    _ => x / y
  }
}

///|
fn s300_apply_grad(
  g : Double,
  av : Double,
  bv : Double,
  kind : Int32,
) -> (Double, Double) {
  match kind {
    0 => (g, g)
    1 => (g, -g)
    2 => (g * bv, g * av)
    _ => (g / bv, -g * av / (bv * bv))
  }
}

///|
/// The pre-0.1.455 broadcast route: both operands indexed through the old map.
fn s300_old_binary(
  a : @tensor.Tensor,
  b : @tensor.Tensor,
  kind : Int32,
) -> @tensor.Tensor raise @core.TorchError {
  let out_shape = @core.broadcast_shape(a.shape, b.shape)
  let n = numel_of(out_shape)
  let ai = s300_old_map(out_shape, a.shape)
  let bi = s300_old_map(out_shape, b.shape)
  let ad = a.data
  let bd = b.data
  let data = Array::make(n, 0.0)
  for k in 0..<n {
    data[k] = s300_apply(ad[ai[k]], bd[bi[k]], kind)
  }
  @tensor.tracked_output(data, out_shape, a.dtype, a.device, [a, b], fn(g) {
    let ga = Array::make(ad.length(), 0.0)
    let gb = Array::make(bd.length(), 0.0)
    for k in 0..<n {
      let (da, db) = s300_apply_grad(g[k], ad[ai[k]], bd[bi[k]], kind)
      ga[ai[k]] = ga[ai[k]] + da
      gb[bi[k]] = gb[bi[k]] + db
    }
    @tensor.acc_grad(a, ga)
    @tensor.acc_grad(b, gb)
  })
}

///|
fn s300_new_binary(
  a : @tensor.Tensor,
  b : @tensor.Tensor,
  kind : Int32,
) -> @tensor.Tensor raise @core.TorchError {
  match kind {
    0 => add(a, b)
    1 => sub(a, b)
    2 => mul(a, b)
    _ => div(a, b)
  }
}

///|
fn s300_vals(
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
fn s300_cmp_forward(
  sa : Array[Int32],
  sb : Array[Int32],
  kind : Int32,
  dtype : @core.DType,
) -> Unit raise {
  let a = s300_vals(sa, 5, dtype)
  let b = s300_vals(sb, 11, dtype)
  let got = s300_new_binary(a, b, kind)
  let want = s300_old_binary(a, b, kind)
  assert_eq(got.shape, want.shape)
  assert_true(got.dtype == want.dtype)
  assert_eq(got.numel(), want.numel())
  assert_false(got.requires_grad)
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
test "s300 binary_op broadcast forward matches the old map route" {
  for dtype in [@core.F32, @core.F64, @core.F16, @core.BF16] {
    for kind in 0..<4 {
      // bias add: full operand first, short operand last
      s300_cmp_forward([4, 6], [6], kind, dtype)
      // short operand first: add(bias, x)
      s300_cmp_forward([6], [4, 6], kind, dtype)
      // row broadcast, column broadcast
      s300_cmp_forward([4, 6], [4, 1], kind, dtype)
      s300_cmp_forward([4, 6], [1, 6], kind, dtype)
      // scalar operand on either side
      s300_cmp_forward([4, 6], [], kind, dtype)
      s300_cmp_forward([], [4, 6], kind, dtype)
      // rank-3: middle stretch, leading axes, 3-D against 1-D
      s300_cmp_forward([2, 3, 4], [2, 1, 4], kind, dtype)
      s300_cmp_forward([2, 3, 4], [4], kind, dtype)
      s300_cmp_forward([2, 1, 4], [2, 3, 4], kind, dtype)
      // rank-4 mixed
      s300_cmp_forward([3, 4, 5, 2], [3, 1, 5, 1], kind, dtype)
      s300_cmp_forward([1, 4, 1, 2], [3, 4, 5, 2], kind, dtype)
      // empty axis stays empty on both sides
      s300_cmp_forward([2, 0], [2, 1], kind, dtype)
      s300_cmp_forward([2, 1], [2, 0], kind, dtype)
    }
  }
  // integer add/mul keep working on the broadcast path
  s300_cmp_forward([5, 4], [4], 0, @core.I32)
  s300_cmp_forward([5, 4], [5, 1], 2, @core.I32)
}

///|
fn s300_cmp_backward(
  sa : Array[Int32],
  sb : Array[Int32],
  kind : Int32,
) -> Unit raise {
  let a0 = s300_vals(sa, 7, @core.F32)
  let b0 = s300_vals(sb, 13, @core.F32)
  let na = @core.numel(sa) catch { _ => 0 }
  let nb = @core.numel(sb) catch { _ => 0 }
  let a_new = @tensor.Tensor::from_data(a0.data, sa, requires_grad=true)
  let b_new = @tensor.Tensor::from_data(b0.data, sb, requires_grad=true)
  let a_old = @tensor.Tensor::from_data(a0.data, sa, requires_grad=true)
  let b_old = @tensor.Tensor::from_data(b0.data, sb, requires_grad=true)
  let got = s300_new_binary(a_new, b_new, kind)
  let want = s300_old_binary(a_old, b_old, kind)
  assert_eq(got.shape, want.shape)
  for i in 0..<want.numel() {
    assert_eq(got.data[i], want.data[i])
  }
  let gn = got.numel()
  let gvals = Array::makei(gn, i => ((i * 5 % 19).to_double() - 9.0) * 0.125)
  let g = @tensor.Tensor::from_data(gvals, got.shape, dtype=@core.F32)
  got.backward_with(g)
  want.backward_with(g)
  let ga_new = match a_new.grad {
    Some(x) => x
    None => fail("new a grad missing")
  }
  let ga_old = match a_old.grad {
    Some(x) => x
    None => fail("old a grad missing")
  }
  assert_eq(ga_new.length(), na)
  assert_eq(ga_new.length(), ga_old.length())
  for i in 0..<ga_old.length() {
    assert_eq(ga_new[i], ga_old[i])
  }
  let gb_new = match b_new.grad {
    Some(x) => x
    None => fail("new b grad missing")
  }
  let gb_old = match b_old.grad {
    Some(x) => x
    None => fail("old b grad missing")
  }
  assert_eq(gb_new.length(), nb)
  assert_eq(gb_new.length(), gb_old.length())
  for i in 0..<gb_old.length() {
    assert_eq(gb_new[i], gb_old[i])
  }
}

///|
test "s300 binary_op broadcast backward gradients match the old map route" {
  for kind in 0..<4 {
    s300_cmp_backward([4, 6], [6], kind)
    s300_cmp_backward([6], [4, 6], kind)
    s300_cmp_backward([4, 6], [4, 1], kind)
    s300_cmp_backward([4, 6], [1, 6], kind)
    s300_cmp_backward([4, 6], [], kind)
    s300_cmp_backward([], [4, 6], kind)
    s300_cmp_backward([2, 3, 4], [2, 1, 4], kind)
    s300_cmp_backward([2, 3, 4], [4], kind)
    s300_cmp_backward([3, 4, 5, 2], [3, 1, 5, 1], kind)
    s300_cmp_backward([1, 4, 1, 2], [3, 4, 5, 2], kind)
  }
}

///|
test "s300 binary_op special values keep their sign and NaN position" {
  let x = @tensor.Tensor::from_data(
    [1.0, -0.0, 1.0 / 0.0, -1.0 / 0.0, 0.0 / 0.0, 2.5, -2.5, 0.0],
    [2, 4],
  )
  let bias = @tensor.Tensor::from_data([-0.0, 0.0, 1.0 / 0.0, 1.0], [4])
  for kind in [0, 2] {
    let got = s300_new_binary(x, bias, kind)
    let want = s300_old_binary(x, bias, kind)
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
}

///|
test "s300 binary_op untracked leaf and dtype refusal unchanged" {
  // no_grad around a broadcast add over leaves that require grad: no graph node,
  // one node total, and the values match the plain route.
  let x = @tensor.Tensor::from_data(
    [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
    [2, 3],
    requires_grad=true,
  )
  let b = @tensor.Tensor::from_data([10.0, 20.0, 30.0], [3], requires_grad=true)
  let got = @core.no_grad(fn() raise @core.TorchError { add(x, b) })
  let want = s300_old_binary(x, b, 0)
  assert_false(got.requires_grad)
  assert_eq(got.graph_size(), 1)
  for i in 0..<want.numel() {
    assert_eq(got.data[i], want.data[i])
  }
  // dtype mismatch is still the dtype refusal, not a map failure
  let i32 = @tensor.zeros([3], dtype=@core.I32)
  let msg = try {
    ignore(add(x, i32))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(msg, "DTypeMismatch: operands have different dtypes: f32 vs i32")
  // 0.1.316 shape judge still fires from inside add via broadcast_index_map
  let wide = @tensor.ones([2, 3])
  let big = try {
    ignore(add(wide, @tensor.ones([65536, 65536])))
    ""
  } catch {
    e => e.to_str()
  }
  assert_true(big != "")
}
