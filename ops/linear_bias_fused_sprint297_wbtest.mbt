///|
/// S297: `ops.linear_transposed` folds the bias into its own output buffer when
/// the result is not tracked by autograd, instead of calling `add(y, b)` whose
/// broadcast path builds two index maps and a second output buffer. Every element
/// must stay bit-for-bit what the two-step path produced across shapes/dtypes,
/// the gate must leave tracked calls (including a bias-only graph and the rows
/// 33..64 fallback) and refused inputs on the original route, and gradients must
/// be unchanged.

///|
fn s297_old_bias(
  x : @tensor.Tensor,
  weight : @tensor.Tensor,
  bias : @tensor.Tensor?,
) -> @tensor.Tensor raise @core.TorchError {
  let y = linear_transposed(x, weight, None)
  match bias {
    Some(b) => add(y, b)
    None => y
  }
}

///|
fn s297_make(
  rows : Int32,
  k : Int32,
  n : Int32,
  dtype : @core.DType,
  requires_grad : Bool,
) -> (@tensor.Tensor, @tensor.Tensor, @tensor.Tensor) raise @core.TorchError {
  let xd = Array::makei(rows * k, i => {
    ((i * 13 % 29).to_double() - 14.0) * 0.1875
  })
  let wd = Array::makei(n * k, i => ((i * 7 % 23).to_double() - 11.0) * 0.0625)
  let bd = Array::makei(n, i => ((i * 11 % 19).to_double() - 9.0) * 0.25)
  let x = @tensor.Tensor::from_data(xd, [rows, k], dtype~, requires_grad~)
  let w = @tensor.Tensor::from_data(wd, [n, k], dtype~, requires_grad~)
  let b = @tensor.Tensor::from_data(bd, [n], dtype~, requires_grad~)
  (x, w, b)
}

///|
fn s297_cmp_forward(
  shape : Array[Int32],
  n : Int32,
  dtype : @core.DType,
) -> Unit raise {
  let k = shape[shape.length() - 1]
  let rows = @core.numel(shape) / k
  let (x, w, b) = s297_make(rows, k, n, dtype, false)
  let xv = x.reshape(shape)
  let old = s297_old_bias(xv, w, Some(b))
  let fresh = linear_transposed(xv, w, Some(b))
  assert_eq(fresh.shape, shape[0:shape.length() - 1].to_owned() + [n])
  assert_eq(fresh.shape, old.shape)
  assert_true(fresh.dtype == old.dtype)
  assert_false(fresh.requires_grad)
  assert_eq(fresh.numel(), old.numel())
  for i in 0..<old.numel() {
    assert_eq(fresh.data[i], old.data[i])
  }
}

///|
test "s297 fused bias matches add bit-for-bit across shapes and dtypes" {
  for dtype in [@core.F32, @core.F64, @core.F16, @core.BF16] {
    // rows 1..32 row kernel, rows 33..64 matmul fallback, rows >= 65 tiled kernel
    s297_cmp_forward([1, 64], 48, dtype)
    s297_cmp_forward([17, 32], 40, dtype)
    s297_cmp_forward([32, 16], 24, dtype)
    s297_cmp_forward([48, 24], 16, dtype)
    s297_cmp_forward([65, 24], 12, dtype)
    s297_cmp_forward([3, 40, 16], 20, dtype)
    s297_cmp_forward([2, 65, 8], 9, dtype)
  }
}

///|
test "s297 no_grad with requires_grad inputs still uses the fused leaf" {
  for rows in [1, 12, 32, 48, 65, 128] {
    let (x, w, b) = s297_make(rows, 24, 20, @core.F32, true)
    let got = @core.no_grad(fn() raise @core.TorchError {
      linear_transposed(x, w, Some(b))
    })
    let want = @core.no_grad(fn() raise @core.TorchError {
      s297_old_bias(x, w, Some(b))
    })
    assert_false(got.requires_grad)
    assert_eq(got.graph_size(), 1)
    assert_eq(got.shape, want.shape)
    for i in 0..<want.numel() {
      assert_eq(got.data[i], want.data[i])
    }
  }
}

///|
fn s297_grad_cmp(rows : Int32, k : Int32, n : Int32) -> Unit raise {
  let (x, w, b) = s297_make(rows, k, n, @core.F32, true)
  let out = linear_transposed(x, w, Some(b))
  assert_true(out.requires_grad)
  let g = @tensor.Tensor::from_data(
    Array::makei(rows * n, i => ((i * 5 % 17).to_double() - 8.0) * 0.125),
    [rows, n],
  )
  out.backward_with(g)
  let gx = match x.grad {
    Some(a) => a
    None => fail("x grad missing")
  }
  let gw = match w.grad {
    Some(a) => a
    None => fail("weight grad missing")
  }
  let gb = match b.grad {
    Some(a) => a
    None => fail("bias grad missing")
  }
  let (x2, w2, b2) = s297_make(rows, k, n, @core.F32, true)
  let want_out = s297_old_bias(x2, w2, Some(b2))
  want_out.backward_with(g)
  let gx2 = match x2.grad {
    Some(a) => a
    None => fail("want_out x grad missing")
  }
  let gw2 = match w2.grad {
    Some(a) => a
    None => fail("want_out weight grad missing")
  }
  let gb2 = match b2.grad {
    Some(a) => a
    None => fail("want_out bias grad missing")
  }
  assert_eq(out.data.length(), want_out.data.length())
  for i in 0..<want_out.numel() {
    assert_eq(out.data[i], want_out.data[i])
  }
  assert_eq(gx.length(), gx2.length())
  for i in 0..<gx.length() {
    assert_eq(gx[i], gx2[i])
  }
  assert_eq(gw.length(), gw2.length())
  for i in 0..<gw.length() {
    assert_eq(gw[i], gw2[i])
  }
  assert_eq(gb.length(), gb2.length())
  for i in 0..<gb.length() {
    assert_eq(gb[i], gb2[i])
  }
}

///|
test "s297 tracked path keeps graph and gradients identical" {
  for rows in [1, 16, 48, 80] {
    s297_grad_cmp(rows, 24, 20)
  }
  // x/w do not need gradients, only the bias does: the output must stay tracked.
  let (x, w, _) = s297_make(8, 24, 20, @core.F32, false)
  let b_tracked = @tensor.Tensor::from_data(
    @tensor.Tensor::from_data(Array::makei(20, j => j.to_double() * 0.125), [20]).data,
    [20],
    requires_grad=true,
  )
  let out = linear_transposed(x, w, Some(b_tracked))
  assert_true(out.requires_grad)
  let g = @tensor.ones([8, 20])
  out.backward_with(g)
  match b_tracked.grad {
    Some(gb) => {
      assert_eq(gb.length(), 20)
      for j in 0..<20 {
        assert_eq(gb[j], 8.0)
      }
    }
    None => fail("bias-only grad missing")
  }
}

///|
test "s297 fused gate leaves refusals and fallback on the add route" {
  let (x, w, _) = s297_make(4, 8, 6, @core.F32, false)
  let b64 = @tensor.ones([6], dtype=@core.F64)
  let mixed = try {
    ignore(
      @core.no_grad(fn() raise @core.TorchError {
        linear_transposed(x, w, Some(b64))
      }),
    )
    ""
  } catch {
    e => e.to_str()
  }
  let mixed_old = try {
    ignore(
      @core.no_grad(fn() raise @core.TorchError {
        s297_old_bias(x, w, Some(b64))
      }),
    )
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(mixed, mixed_old)
  let mask = @tensor.Tensor::from_data(
    [1.0, 0.0, 1.0, 0.0, 1.0, 0.0],
    [6],
    dtype=@core.BOOL,
  )
  let bool_new = try {
    ignore(
      @core.no_grad(fn() raise @core.TorchError {
        linear_transposed(x, w, Some(mask))
      }),
    )
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(
    bool_new, "DTypeMismatch: operands have different dtypes: f32 vs bool",
  )
  let bad = @tensor.ones([5])
  let shape_new = try {
    ignore(
      @core.no_grad(fn() raise @core.TorchError {
        linear_transposed(x, w, Some(bad))
      }),
    )
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(
    shape_new, "ShapeMismatch: linear_transposed bias must be [6], got [5]",
  )
  // bias = None keeps the plain projection unchanged
  let none_new = @core.no_grad(fn() raise @core.TorchError {
    linear_transposed(x, w, None)
  })
  let none_old = s297_old_bias(x, w, None)
  for i in 0..<none_old.numel() {
    assert_eq(none_new.data[i], none_old.data[i])
  }
}
