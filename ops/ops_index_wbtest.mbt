///|
test "clamp saturates outside the range and keeps the interior" {
  let t = @tensor.Tensor::from_data([-2.0, -0.5, 0.5, 3.0], [4])
  let y = clamp(t, min=-1.0, max=1.0)
  assert_eq(y.shape.length(), 1)
  assert_true(y.get1(0) == -1.0)
  assert_true(y.get1(1) == -0.5)
  assert_true(y.get1(2) == 0.5)
  assert_true(y.get1(3) == 1.0)
}

///|
test "clamp backward is zero where the input saturated" {
  let x = @tensor.Tensor::from_data(
    [-3.0, -0.25, 0.75, 5.0],
    [4],
    requires_grad=true,
  )
  let loss = sum(clamp(x, min=-1.0, max=1.0))
  loss.backward()
  let g = match x.grad {
    Some(v) => v
    None => abort("clamp did not produce a gradient")
  }
  assert_true(g[0] == 0.0)
  assert_true(g[1] == 1.0)
  assert_true(g[2] == 1.0)
  assert_true(g[3] == 0.0)
  // Interior points only, so central differences stay on the same branch.
  check_grad(
    v => sum(clamp(v, min=-1.0, max=1.0)),
    @tensor.Tensor::from_data([-0.9, -0.3, 0.2, 0.8], [4], requires_grad=true),
  )
}

///|
test "clamp rejects an inverted range" {
  let rejected = try {
    ignore(clamp(@tensor.ones([2]), min=1.0, max=-1.0))
    false
  } catch {
    @core.InvalidArgument(_) => true
    _ => false
  }
  assert_true(rejected)
}

///|
test "permute transposes a matrix" {
  let t = @tensor.Tensor::from_data([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3])
  let p = permute(t, [1, 0])
  assert_true(p.shape[0] == 3)
  assert_true(p.shape[1] == 2)
  assert_true(p.get2(0, 0) == 1.0)
  assert_true(p.get2(0, 1) == 4.0)
  assert_true(p.get2(2, 1) == 6.0)
}

///|
test "permute round-trips a 3-D tensor with the inverse permutation" {
  let t = @tensor.arange(0.0, 24.0).reshape([2, 3, 4])
  let p = permute(t, [2, 0, 1])
  assert_true(p.shape[0] == 4)
  assert_true(p.shape[1] == 2)
  assert_true(p.shape[2] == 3)
  let back = permute(p, [1, 2, 0])
  for i in 0..<24 {
    assert_true(back.data[i] == t.data[i])
  }
}

///|
test "permute backward matches finite differences" {
  let x = @tensor.Tensor::from_data(
    [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
    [2, 3],
    requires_grad=true,
  )
  // Weighting keeps the two axes distinguishable, so a transposed gradient fails.
  let w = @tensor.Tensor::from_data([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [3, 2])
  check_grad(v => sum(mul(permute(v, [1, 0]), w)), x)
}

///|
test "permute rejects repeated or miscounted dimensions" {
  let t = @tensor.arange(0.0, 6.0).reshape([2, 3])
  let repeated = try {
    ignore(permute(t, [0, 0]))
    false
  } catch {
    @core.InvalidArgument(_) => true
    _ => false
  }
  assert_true(repeated)
  let miscounted = try {
    ignore(permute(t, [0]))
    false
  } catch {
    @core.InvalidArgument(_) => true
    _ => false
  }
  assert_true(miscounted)
}

///|
test "narrow slices a dimension and keeps the rest intact" {
  let t = @tensor.arange(0.0, 12.0).reshape([3, 4])
  let cols = narrow(t, 1, 1, 2)
  assert_true(cols.shape[0] == 3)
  assert_true(cols.shape[1] == 2)
  assert_true(cols.get2(0, 0) == 1.0)
  assert_true(cols.get2(0, 1) == 2.0)
  assert_true(cols.get2(2, 1) == 10.0)
  let rows = narrow(t, 0, 1, 2)
  assert_true(rows.shape[0] == 2)
  assert_true(rows.shape[1] == 4)
  assert_true(rows.get2(0, 0) == 4.0)
}

///|
test "narrow backward only fills the window it sliced" {
  let x = @tensor.Tensor::from_data(
    Array::make(12, 1.0),
    [3, 4],
    requires_grad=true,
  )
  let loss = sum(narrow(x, 1, 1, 2))
  loss.backward()
  let g = match x.grad {
    Some(v) => v
    None => abort("narrow did not produce a gradient")
  }
  for r in 0..<3 {
    let base = r * 4
    assert_true(g[base] == 0.0)
    assert_true(g[base + 1] == 1.0)
    assert_true(g[base + 2] == 1.0)
    assert_true(g[base + 3] == 0.0)
  }
}

///|
test "narrow rejects windows outside the dimension" {
  let t = @tensor.arange(0.0, 12.0).reshape([3, 4])
  let negative = try {
    ignore(narrow(t, 1, 0, -1))
    false
  } catch {
    @core.InvalidArgument(_) => true
    _ => false
  }
  assert_true(negative)
  let overshoot = try {
    ignore(narrow(t, 1, 2, 3))
    false
  } catch {
    @core.InvalidArgument(_) => true
    _ => false
  }
  assert_true(overshoot)
}

///|
/// S209：上界 `start + length` 曾在 `Int32` 里回绕。`start = 2^31 - 1`、`length = 1` 时
/// 上界是 `2^31`，回绕成 `-2^31`，判据通过，接着 `xdata[start * dim_stride]` 是越界读——
/// `PanicError` 而不是 `TorchError`，调用方的 `try` 救不了。参数里写个大数就能让进程退出。
test "narrow rejects a window whose end overflows Int32" {
  let t = @tensor.arange(0.0, 12.0).reshape([3, 4])
  let overflowed = try {
    ignore(narrow(t, 0, 2147483647, 1))
    "<accepted>"
  } catch {
    e => e.to_str()
  }
  assert_eq(
    overflowed, "InvalidArgument: narrow [2147483647, 2147483648) out of range for size 3",
  )
}

///|
test "stack joins tensors along a new leading axis" {
  let a = @tensor.Tensor::from_data([1.0, 2.0, 3.0, 4.0], [2, 2])
  let b = @tensor.Tensor::from_data([5.0, 6.0, 7.0, 8.0], [2, 2])
  let s = stack([a, b])
  assert_true(s.shape[0] == 2)
  assert_true(s.shape[1] == 2)
  assert_true(s.shape[2] == 2)
  assert_true(s.data[0] == 1.0)
  assert_true(s.data[3] == 4.0)
  assert_true(s.data[4] == 5.0)
  assert_true(s.data[7] == 8.0)
  // `dim=1` interleaves whole rows: `out[i, s, :]` is row `i` of input `s`.
  let mid = stack([a, b], dim=1)
  assert_true(mid.shape[0] == 2)
  assert_true(mid.shape[1] == 2)
  assert_true(mid.shape[2] == 2)
  assert_true(mid.data[0] == 1.0)
  assert_true(mid.data[1] == 2.0)
  assert_true(mid.data[2] == 5.0)
  assert_true(mid.data[3] == 6.0)
  assert_true(mid.data[4] == 3.0)
  assert_true(mid.data[7] == 8.0)
  // `dim=2` interleaves element by element.
  let last = stack([a, b], dim=2)
  assert_true(last.shape[2] == 2)
  assert_true(last.data[0] == 1.0)
  assert_true(last.data[1] == 5.0)
  assert_true(last.data[2] == 2.0)
  assert_true(last.data[3] == 6.0)
  assert_true(last.data[7] == 8.0)
}

///|
test "stack backward routes each slice to its own input" {
  let b = @tensor.Tensor::from_data([5.0, 6.0, 7.0, 8.0], [2, 2])
  let w = @tensor.arange(1.0, 9.0).reshape([2, 2, 2])
  check_grad(
    v => sum(mul(stack([v, b]), w)),
    @tensor.Tensor::from_data([1.0, 2.0, 3.0, 4.0], [2, 2], requires_grad=true),
  )
  let a = @tensor.Tensor::from_data(
    [1.0, 2.0, 3.0, 4.0],
    [2, 2],
    requires_grad=true,
  )
  let loss = sum(mul(stack([a, b]), w))
  loss.backward()
  let g = match a.grad {
    Some(v) => v
    None => abort("stack did not produce a gradient")
  }
  // `w[0]` is exactly the gradient of the first slice.
  assert_true(g[0] == 1.0)
  assert_true(g[1] == 2.0)
  assert_true(g[2] == 3.0)
  assert_true(g[3] == 4.0)
}

///|
test "stack rejects mismatched shapes" {
  let a = @tensor.ones([2, 2])
  let b = @tensor.ones([2, 3])
  let rejected = try {
    ignore(stack([a, b]))
    false
  } catch {
    @core.ShapeMismatch(_) => true
    _ => false
  }
  assert_true(rejected)
}

///|
test "avg_pool2d averages disjoint 2x2 windows" {
  let x = @tensor.arange(0.0, 16.0).reshape([1, 1, 4, 4])
  let y = avg_pool2d(x, 2)
  assert_true(y.shape[2] == 2)
  assert_true(y.shape[3] == 2)
  assert_true(y.data[0] == 2.5)
  assert_true(y.data[1] == 4.5)
  assert_true(y.data[2] == 10.5)
  assert_true(y.data[3] == 12.5)
}

///|
test "avg_pool2d backward spreads and accumulates on overlap" {
  let disjoint = @tensor.Tensor::from_data(
    Array::make(16, 1.0),
    [1, 1, 4, 4],
    requires_grad=true,
  )
  let loss = sum(avg_pool2d(disjoint, 2))
  loss.backward()
  let g = match disjoint.grad {
    Some(v) => v
    None => abort("avg_pool2d did not produce a gradient")
  }
  for i in 0..<16 {
    assert_true(g[i] == 0.25)
  }
  // stride 1 overlaps: a corner belongs to one window, the centre to four.
  let overlapping = @tensor.Tensor::from_data(
    Array::make(16, 1.0),
    [1, 1, 4, 4],
    requires_grad=true,
  )
  let loss2 = sum(avg_pool2d(overlapping, 2, stride=1))
  loss2.backward()
  let g2 = match overlapping.grad {
    Some(v) => v
    None => abort("avg_pool2d did not produce a gradient")
  }
  assert_true(g2[0] == 0.25)
  assert_true(g2[5] == 1.0)
  assert_true(g2[15] == 0.25)
}

///|
test "avg_pool2d rejects a kernel larger than the input" {
  let x = @tensor.ones([1, 1, 2, 2])
  let rejected = try {
    ignore(avg_pool2d(x, 3))
    false
  } catch {
    @core.InvalidArgument(_) => true
    _ => false
  }
  assert_true(rejected)
}

///|
test "max_pool2d rejects a kernel larger than the input" {
  // Regression: with `stride = 3` the truncated `(2 - 3) / 3 + 1` used to be
  // `1`, so the window ran past the buffer instead of raising.
  let x = @tensor.ones([1, 1, 2, 2])
  let rejected = try {
    ignore(max_pool2d(x, 3, stride=3))
    false
  } catch {
    @core.InvalidArgument(_) => true
    _ => false
  }
  assert_true(rejected)
}

///|
test "conv2d rejects a kernel larger than the padded input" {
  let x = @tensor.ones([1, 1, 2, 2])
  let w = @tensor.ones([1, 1, 3, 3])
  let rejected = try {
    ignore(conv2d(x, w, None, stride=3))
    false
  } catch {
    @core.InvalidArgument(_) => true
    _ => false
  }
  assert_true(rejected)
}

///|
test "silu matches x*sigmoid(x) and passes the finite-difference check" {
  let x = @tensor.Tensor::from_data([-2.0, 0.0, 1.0, 3.0], [2, 2])
  let y = silu(x)
  assert_true(y.data[0].abs() < 0.24)
  assert_true(y.data[1] == 0.0)
  // 1 * sigmoid(1) = 0.7310585786...
  assert_true((y.data[2] - 0.7310585786300049).abs() < 1.0e-6)
  check_grad(
    v => sum(silu(v)),
    @tensor.Tensor::from_data([-2.0, 0.0, 1.0, 3.0], [2, 2], requires_grad=true),
  )
}

///|
test "concat joins along an existing axis and splits the gradient back" {
  let a = @tensor.Tensor::from_data([1.0, 2.0, 3.0, 4.0], [2, 2])
  let b = @tensor.Tensor::from_data([5.0, 6.0], [1, 2])
  let c = concat(a, b)
  assert_true(c.shape[0] == 3)
  assert_true(c.shape[1] == 2)
  assert_true(c.data[4] == 5.0)
  assert_true(c.data[5] == 6.0)
  // Along axis 1 the halves alternate by row.
  let side = concat(a, a, dim=1)
  assert_true(side.shape[1] == 4)
  assert_true(side.data[0] == 1.0)
  assert_true(side.data[1] == 2.0)
  assert_true(side.data[2] == 1.0)
  let w = @tensor.arange(1.0, 7.0).reshape([3, 2])
  check_grad(
    v => sum(mul(concat(v, b), w)),
    @tensor.Tensor::from_data([1.0, 2.0, 3.0, 4.0], [2, 2], requires_grad=true),
  )
  let x = @tensor.Tensor::from_data(
    [1.0, 2.0, 3.0, 4.0],
    [2, 2],
    requires_grad=true,
  )
  let y = @tensor.Tensor::from_data([5.0, 6.0], [1, 2], requires_grad=true)
  let loss = sum(mul(concat(x, y), w))
  loss.backward()
  let gx = match x.grad {
    Some(v) => v
    None => abort("concat did not produce a gradient for the first operand")
  }
  let gy = match y.grad {
    Some(v) => v
    None => abort("concat did not produce a gradient for the second operand")
  }
  assert_true(gx[0] == 1.0)
  assert_true(gx[3] == 4.0)
  assert_true(gy[0] == 5.0)
  assert_true(gy[1] == 6.0)
}

///|
test "concat rejects mismatched non-cat axes and ranks" {
  let a = @tensor.ones([2, 2])
  let b = @tensor.ones([1, 3])
  let bad_axis = try {
    ignore(concat(a, b))
    false
  } catch {
    @core.ShapeMismatch(_) => true
    _ => false
  }
  assert_true(bad_axis)
  let flat = @tensor.ones([4])
  let bad_rank = try {
    ignore(concat(a, flat))
    false
  } catch {
    @core.ShapeMismatch(_) => true
    _ => false
  }
  assert_true(bad_rank)
}

///|
test "pad fills the border and crops the gradient back" {
  let t = @tensor.Tensor::from_data(
    [1.0, 2.0, 3.0, 4.0],
    [2, 2],
    requires_grad=true,
  )
  let out = pad(t, [1, 1, 0, 0], value=9.0)
  assert_eq(out.shape, [2, 4])
  assert_eq(out.data, [9.0, 1.0, 2.0, 9.0, 9.0, 3.0, 4.0, 9.0])
  let loss = sum(mul(out, out))
  loss.backward()
  // Only the copied cells reach the input: 1, 2, 3, 4 doubled.
  assert_eq(t.grad.unwrap(), [2.0, 4.0, 6.0, 8.0])
}

///|
test "pad honours the per-axis amounts and its rejections" {
  let t = @tensor.ones([2, 3])
  let out = pad(t, [0, 2, 1, 0])
  assert_eq(out.shape, [3, 5])
  // Top row is inserted, the right two columns of every row are filled.
  assert_eq(out.data[0], 0.0)
  assert_eq(out.data[5], 1.0)
  assert_eq(out.data[12], 1.0)
  assert_eq(out.data[14], 0.0)
  let odd = try {
    ignore(pad(t, [1, 1, 1]))
    false
  } catch {
    @core.InvalidArgument(_) => true
    _ => false
  }
  assert_true(odd)
  let negative = try {
    ignore(pad(t, [-1, 1]))
    false
  } catch {
    @core.InvalidArgument(_) => true
    _ => false
  }
  assert_true(negative)
  let too_many = try {
    ignore(pad(t, [1, 1, 1, 1, 1, 1]))
    false
  } catch {
    @core.InvalidArgument(_) => true
    _ => false
  }
  assert_true(too_many)
}

///|
test "topk picks the largest and smallest entries per line" {
  let t = @tensor.Tensor::from_data([1.0, 5.0, 3.0, 4.0, 0.0, 2.0], [2, 3])
  let big = topk(t, 2)
  assert_eq(big.values.shape, [2, 2])
  assert_eq(big.values.data, [5.0, 3.0, 4.0, 2.0])
  assert_eq(big.indices, [1, 2, 0, 2])
  let small = topk(t, 2, largest=false)
  assert_eq(small.values.data, [1.0, 3.0, 0.0, 2.0])
  assert_eq(small.indices, [0, 2, 1, 2])
}

///|
test "topk routes the gradient to the selected positions" {
  let t = @tensor.Tensor::from_data(
    [1.0, 5.0, 3.0, 4.0, 0.0, 2.0],
    [2, 3],
    requires_grad=true,
  )
  let picked = topk(t, 2)
  let loss = sum(picked.values)
  loss.backward()
  // Line 0 keeps 5.0 and 3.0, line 1 keeps 4.0 and 2.0.
  assert_eq(t.grad.unwrap(), [0.0, 1.0, 1.0, 1.0, 0.0, 1.0])
}

///|
test "topk rejects a k outside the axis size" {
  let t = @tensor.ones([2, 3])
  let too_large = try {
    ignore(topk(t, 4))
    false
  } catch {
    @core.InvalidArgument(_) => true
    _ => false
  }
  assert_true(too_large)
  let zero = try {
    ignore(topk(t, 0))
    false
  } catch {
    @core.InvalidArgument(_) => true
    _ => false
  }
  assert_true(zero)
}

///|
test "scatter add accumulates repeated targets and routes gradients" {
  let base = @tensor.Tensor::from_data(
    [0.0, 0.0, 0.0, 0.0],
    [2, 2],
    requires_grad=true,
  )
  let src = @tensor.Tensor::from_data(
    [1.0, 2.0, 3.0, 4.0],
    [2, 2],
    requires_grad=true,
  )
  // Row 0 writes 1 to column 1 then 2 to the same column; row 1 writes 3 to 0
  // and 4 to 1.
  let out = scatter_add(base, [1, 1, 0, 1], src)
  assert_eq(out.shape, [2, 2])
  assert_eq(out.data, [0.0, 3.0, 3.0, 4.0])
  let loss = sum(out)
  loss.backward()
  // The base gets the incoming gradient unchanged.
  assert_eq(base.grad.unwrap(), [1.0, 1.0, 1.0, 1.0])
  // Each source takes the gradient of the cell it wrote to, so the two that
  // both wrote to column 1 share it.
  assert_eq(src.grad.unwrap(), [1.0, 1.0, 1.0, 1.0])
}

///|
test "scatter add rejects out-of-range indices and mismatched shapes" {
  let base = @tensor.zeros([2, 3])
  let src = @tensor.ones([2, 3])
  let out_of_range = try {
    ignore(scatter_add(base, [0, 0, 0, 0, 0, 5], src))
    false
  } catch {
    @core.IndexOutOfBounds(_) => true
    _ => false
  }
  assert_true(out_of_range)
  let short = try {
    ignore(scatter_add(base, [0, 0, 0], src))
    false
  } catch {
    @core.ShapeMismatch(_) => true
    _ => false
  }
  assert_true(short)
  let wrong_shape = try {
    ignore(scatter_add(base, [0, 0, 0, 0, 0, 0], @tensor.ones([3, 2])))
    false
  } catch {
    @core.ShapeMismatch(_) => true
    _ => false
  }
  assert_true(wrong_shape)
}
